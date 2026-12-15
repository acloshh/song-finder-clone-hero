# Runbook V12 — Entrenamiento Cloud GPU (RTX 4090 / 5090) -> Inferencia RX 6600 8 GB ROCm

Guía exacta, paso a paso y lista para copiar y pegar, para entrenar **Pro Drums V12** (`DrumsConformerV11` + Temperature Scaling + `DrumOnsetRefinerV11`) y **Guitarra V12** (`GuitarTransformerV12` 47M + YourMT3+ + Best-of-8 Verifier) en una GPU NVIDIA en la nube (RunPod / Vast.ai) y desplegar los pesos finales en tu **AMD RX 6600 8 GB ROCm**.

---

## Arquitectura del flujo y requisitos de instancia

| Recurso | Mínimo recomendado (RunPod / Vast.ai) | Notas |
|---|---|---|
| **GPU** | 1× NVIDIA RTX 4090 (24 GB) o RTX 5090 (32 GB) | `setup_cloud.sh` detecta automáticamente `cu124` (4090) o `cu128` (5090 Blackwell) y verifica `bfloat16` + SDPA FlashAttention. |
| **CPU / RAM** | ≥ 16 vCPU, ≥ 64 GB RAM | `num_workers` se ajusta automáticamente; si `/dev/shm` tiene espacio libre + 10 GB de margen podés pasar `--use-shm`. |
| **Disco NVMe** | ≥ 250 GB en `/workspace` (volumen persistente) | ~45–60 GB shards `.tar` + ~50 GB descomprimidos + ~75 GB caché `float16` + checkpoints/release. |
| **Costo estimado** | ~8–12 h totales en RTX 4090 (~USD 4–8 en Spot/Community) | Todo el pipeline tiene **auto-resume estricto** por canción y por epoch/step ante cualquier corte. |

---

## Paso 1: Empaquetado local (CPU-only, en tu PC Linux)

Primero validá 5 canciones diversas con `--dry-run` (verifica exclusión de `crowd.*`/`preview.*`, mezcla `drums_1..4 -> drums.ogg` y rutas 100% relativas):

```bash
cd /home/santi/proyectos/song-finder-clone-hero
source ml/.venv_rocm/bin/activate

# 1A. Verificación rápida de 5 canciones (tarda ~15s, solo CPU)
python ml/cloud/pack_raw_for_cloud.py --dry-run --workers 4
```

Si `Verify dry_run_shard_0000.tar: PASS`, empaquetá las **4.037 canciones** del catálogo V12 en shards `.tar` de ~2 GB (ajustá `--out-dir` a un disco con ≥ 70 GB libres):

```bash
# 1B. Empaquetado completo del catálogo RB + RBN (CPU-only, rutas 100% relativas)
export SHARDS_OUT="/run/media/santi/1TB 1/v12_cloud_shards"

python ml/cloud/pack_raw_for_cloud.py \
  --catalog ml/data/v12/v12_catalog.json \
  --splits ml/data/v12/v12_splits.json \
  --out-dir "$SHARDS_OUT" \
  --audio-format ogg \
  --max-shard-mb 2048 \
  --max-songs-per-shard 150 \
  --workers 6
```

Empaquetá también los **pesos preentrenados** necesarios en la nube (`audio_separator` ~1,2 GB + `yourmt3` ~540 MB = ~1,7 GB total) para que `cloud_prepare_cache.py` no tenga que descargar nada externo:

```bash
# 1C. Paquete único de modelos preentrenados (BS-Roformer-SW, Mel-Guitar, DrumSep, YourMT3+)
tar --zstd -cf "$SHARDS_OUT/v12_pretrained_models.tar.zst" \
  -C ml \
  models/audio_separator/BS-Roformer-SW.ckpt \
  models/audio_separator/BS-Roformer-SW.yaml \
  models/audio_separator/becruily_guitar.ckpt \
  models/audio_separator/config_guitar_becruily.yaml \
  models/audio_separator/MDX23C-DrumSep-aufr33-jarredou.ckpt \
  models/audio_separator/config_drumsep_mdx23c.yaml \
  models/yourmt3

ls -lh "$SHARDS_OUT"
```

---

## Paso 2: Subida a la nube (elegí 1 opción)

### Opción A (Recomendada): Hugging Face Hub privado (`hf_transfer`, máxima velocidad en RunPod/Vast.ai)

```bash
# En tu PC local (una sola vez: crear dataset privado en huggingface.co -> ej. TU_USUARIO/chb-v12-raw)
pip install -U huggingface_hub hf_transfer
huggingface-cli login

export HF_HUB_ENABLE_HF_TRANSFER=1
huggingface-cli repo create chb-v12-raw --type dataset --private || true
huggingface-cli upload-large-folder TU_USUARIO/chb-v12-raw "$SHARDS_OUT" --repo-type dataset --num-workers 4
```

> Para bajarlo luego en el pod RTX 4090:
> ```bash
> export HF_HUB_ENABLE_HF_TRANSFER=1
> huggingface-cli login
> huggingface-cli download TU_USUARIO/chb-v12-raw --repo-type dataset --local-dir /workspace/v12_shards
> ```

### Opción B: `rclone` (Cloudflare R2 / Backblaze B2 / S3 / Google Drive)

```bash
# En tu PC local (asumiendo remote configurado con `rclone config`, ej. `r2:chb-v12`)
rclone copy "$SHARDS_OUT" r2:chb-v12/v12_shards \
  --transfers 6 --checkers 8 --progress --retries 10
```

> Para bajarlo luego en el pod RTX 4090:
> ```bash
> rclone copy r2:chb-v12/v12_shards /workspace/v12_shards \
>   --transfers 8 --checkers 12 --progress
> ```

### Opción C: `rsync` directo por SSH al pod (sin almacenamiento intermedio)

```bash
# Reemplazá POD_PORT y POD_HOST con los datos SSH de RunPod / Vast.ai
export POD_PORT=22222
export POD_HOST="root@123.45.67.89"

rsync -avhP --partial --append-verify \
  -e "ssh -p $POD_PORT" \
  "$SHARDS_OUT/" \
  "$POD_HOST:/workspace/v12_shards/"
```

---

## Paso 3: Ejecución en la RTX 4090 / 5090 (RunPod / Vast.ai)

> **IMPORTANTE:** corré todo dentro de `tmux` para que un corte de SSH nunca mate el proceso:
> ```bash
> tmux new -s v12
> ```

### 3.1 Clonar repo, preparar entorno CUDA `bf16` y descomprimir shards

```bash
cd /workspace
git clone <URL_DE_TU_REPO> song-finder-clone-hero
cd /workspace/song-finder-clone-hero

# Descomprimir modelos preentrenados (BS-Roformer-SW, Mel-Guitar, DrumSep, YourMT3+)
tar --zstd -xf /workspace/v12_shards/v12_pretrained_models.tar.zst -C ml/

# Setup idempotente (instala deps CUDA, verifica bf16 + SDPA FlashAttention y extrae todos los .tar)
# Agregá --use-shm si tu pod tiene >= 128 GB de /dev/shm libre; si no, usa NVMe automáticamente.
bash ml/cloud/setup_cloud.sh \
  --shards-dir /workspace/v12_shards \
  --extract-dir /workspace/v12_data/raw_songs \
  --extract-jobs 6

source ml/.venv_cloud/bin/activate
```

### 3.2 Preparar caché híbrida `float16` + YourMT3+ obligatorio (`cloud_prepare_cache.py`)

- **~1.350 canciones estratificadas** (incluyendo 100% del Blind Test congelado + Val + Train estratificado RB/RBN/toms/rápidas): corre `BS-Roformer-SW` + `Mel-Band Guitar` + `MDX23C-DrumSep` (`overlap=2`) sobre `full_mix.ogg`.
- **Resto del catálogo (~2.687 canciones):** extrae features desde los stems originales (`drums.ogg`, `guitar.ogg`) y guarda stems residuales (`residuals/*_non_guitar.ogg`, `residuals/*_non_drums.ogg`, `bleed_mel`) para bleed sintético al vuelo.
- **Obligatorio Guitarra V12:** precalcula y guarda los rolls de `YourMT3+` en `ymt3_cache/<id>.json` para todas las canciones con guitarra válida.
- **Auto-resume estricto:** si se corta el pod, relanzás exactamente el mismo comando y salta todas las canciones ya completas.

```bash
python ml/cloud/cloud_prepare_cache.py \
  --songs-root /workspace/v12_data/raw_songs \
  --cache-dir /workspace/v12_cache \
  --catalog ml/data/v12/v12_catalog.json \
  --splits ml/data/v12/v12_splits.json \
  --sep-count 1350 \
  --overlap 2 \
  --mini-batch 16 \
  --sep-batch-size 2 \
  --ymt3-bsz 16
```

*(Tiempo estimado en RTX 4090: ~2,5–4 h; ~1,5–2,5 h en RTX 5090.)*

### 3.3 Entrenar Pro Drums V12 (`DrumsConformerV11` -> Temperature Scaling -> `DrumOnsetRefinerV11`)

```bash
python ml/cloud/train_drums_v12.py \
  --cache-dir /workspace/v12_cache \
  --catalog ml/data/v12/v12_catalog.json \
  --splits ml/data/v12/v12_splits.json \
  --out-dir /workspace/v12_checkpoints \
  --work-dir /workspace/v12_work/drums \
  --stages all \
  --conformer-epochs 24 \
  --refiner-epochs 18 \
  --batch-size 16 \
  --refiner-batch-size 512 \
  --lr 4e-4 \
  --refiner-lr 8e-4 \
  --scheduler onecycle \
  --loss-mode asl+focal \
  --precision bf16 \
  --ema-decay 0.996
```

*(Auto-resume activo por defecto desde `/workspace/v12_work/drums/*_last.pt`. Para re-correr solo calibración o refiner: `--stages calibrate refiner`. Tiempo estimado RTX 4090: ~2–3 h.)*

### 3.4 Entrenar Guitarra V12 (`GuitarTransformerV12` 47M + YourMT3+ + bleed sintético)

```bash
python ml/cloud/train_guitar_v12.py \
  --songs-root /workspace/v12_data/raw_songs \
  --cache-dir /workspace/v12_cache \
  --catalog ml/data/v12/v12_catalog.json \
  --splits ml/data/v12/v12_splits.json \
  --out-dir /workspace/v12_checkpoints \
  --work-dir /workspace/v12_work/guitar \
  --max-steps 60000 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 3e-4 \
  --scheduler onecycle \
  --precision bf16 \
  --ema-decay 0.996 \
  --eval-every 2000 \
  --save-every 1000
```

*(Verifica automáticamente la cobertura de `ymt3_cache/<id>.json` al arrancar y retoma desde `/workspace/v12_work/guitar/guitar_transformer_v12_last.pt` ante cortes. Tiempo estimado RTX 4090: ~3–4 h.)*

### 3.5 Evaluación Blind Test (60 canciones) y empaquetado para RX 6600 (`v12_release_artifacts.tar.zst`)

```bash
python ml/cloud/export_for_rx6600.py \
  --drums-ckpt /workspace/v12_checkpoints/drums_conformer_v12_best.pt \
  --refiner-pt /workspace/v12_checkpoints/drum_onset_refiner_v11_best.pt \
  --guitar-ckpt /workspace/v12_checkpoints/guitar_transformer_v12_best.pt \
  --songs-root /workspace/v12_data/raw_songs \
  --cache-dir /workspace/v12_cache \
  --catalog ml/data/v12/v12_catalog.json \
  --splits ml/data/v12/v12_splits.json \
  --out-dir /workspace/v12_release \
  --n-candidates 8

ls -lh /workspace/v12_release/v12_release_artifacts.tar.zst
cat /workspace/v12_release/v12_blind_eval_report.json | head -n 60
```

---

## Paso 4: Descarga y verificación E2E en tu RX 6600 8 GB ROCm

### 4.1 Descargar `v12_release_artifacts.tar.zst` a tu PC Linux

Elegí el mismo canal que usaste para subir:

```bash
cd /home/santi/proyectos/song-finder-clone-hero

# Opción A (rsync directo desde el pod — ~250-300 MB, tarda segundos):
rsync -avhP -e "ssh -p $POD_PORT" \
  "$POD_HOST:/workspace/v12_release/v12_release_artifacts.tar.zst" \
  ./v12_release_artifacts.tar.zst

# Opción B (si lo subiste desde el pod a rclone/HF):
# rclone copy r2:chb-v12/v12_release/v12_release_artifacts.tar.zst ./
# huggingface-cli download TU_USUARIO/chb-v12-release v12_release_artifacts.tar.zst --local-dir ./
```

### 4.2 Verificar integridad y descomprimir directo en `ml/`

```bash
# Test de integridad zstd y listado de contenidos
zstd -t v12_release_artifacts.tar.zst
tar --zstd -tvf v12_release_artifacts.tar.zst

# Extraer checkpoints y reportes (coloca todo en ml/checkpoints/ y ml/reports/)
tar --zstd -xvf v12_release_artifacts.tar.zst -C ml/

# Verificar SHA-256 de todos los pesos contra release_manifest.json
ml/.venv_rocm/bin/python - <<'PY'
import hashlib, json
from pathlib import Path

m = json.loads(Path("ml/reports/release_manifest.json").read_text(encoding="utf-8"))
for rel, info in m["files"].items():
    fp = Path("ml") / rel
    got = hashlib.sha256(fp.read_bytes()).hexdigest()
    assert got == info["sha256"], f"SHA-256 mismatch on {rel}"
    print(f"  [OK] {rel} ({info['size_mb']} MB)")
print("Todos los checksums SHA-256 verificados OK!")
PY
```

### 4.3 Verificación E2E en vivo en tu AMD RX 6600 8 GB (ROCm)

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0
source ml/.venv_rocm/bin/activate

# 1. Confirmar que server.py activa automáticamente V12 Clean Drums + V12 Gen Guitar
python -c '
import sys; sys.path.insert(0, "ml")
import server
print("WINNING_DRUMS_MODE:     ", server.WINNING_DRUMS_MODE)
print("WINNING_GUITAR_ENSEMBLE:", server.WINNING_GUITAR_ENSEMBLE)
assert server.WINNING_DRUMS_MODE == "v12_clean"
assert server.WINNING_GUITAR_ENSEMBLE == "v12_gen"
print("Detección automática V12 OK!")
'

# 2. Correr toda la suite de regresión V12 (Phases 1 a 5)
for t in ml/tests/test_phase*.py; do
  echo "=== $t ==="
  python "$t"
done

# 3. Levantar el servidor local en RX 6600 8 GB ROCm
python ml/server.py
```

En otra terminal, consultá `/api/ai/status` y verificá una canción real E2E (confirmando `drumsMode: "v12_clean"`, `guitarMode: "v12_gen"`, VRAM pico < 7.5 GB y Phase SNR > 25 dB):

```bash
curl -s http://127.0.0.1:8080/api/ai/status | python3 -m json.tool
```

Si querés validar en paralelo el consumo de VRAM en tu RX 6600 durante la generación de un `.sng`:

```bash
watch -n 1 rocm-smi --showmemuse --showuse
```
