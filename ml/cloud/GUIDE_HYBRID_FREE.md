# Guía Híbrida \$0 — CH Buscador IA V12 (Tu RX 6600 Linux + Kaggle 2× T4 Gratis)

Flujo completo a **\$0** usando dos carriles en paralelo, con **auto-resume estricto** y **backup automático a Hugging Face** para que jamás vuelvas a perder progreso.

- **Carril 1 (Tu PC Linux · AMD RX 6600 8 GB ROCm · 202 GB libres en `1TB 1`):** **Pro Drums V12 completo** (Caché Drums + `DrumsConformerV11` + Temperature Scaling + `DrumOnsetRefinerV11` + ONNX).
- **Carril 2 (Kaggle Gratis · 2× NVIDIA T4 15 GB · 30 h/semana):** **Guitar V12 completo** (Caché Guitarra + `YourMT3+` + `GuitarTransformerV12` 47M con **DDP en 2× T4**).

Repos privados en Hugging Face usados:
1. `santiagod912/chb-v12-raw` *(ya lo subiste: 32 shards + `v12_pretrained_models.tar.zst` + manifiestos)*
2. `santiagod912/chb-v12-guitar-cache` *(se crea automáticamente al correr Notebook 1; ~12–16 GB totales)*
3. `santiagod912/chb-v12-checkpoints` *(se crea automáticamente al correr Notebook 2; guarda `_last.pt` y `_best.pt` cada 1.000 steps)*

---

## Paso 0 (1 sola vez, ~10 segundos): Subir `v12_code.tar.gz` (~200 KB) a tu repo de HF

Para que Kaggle descargue el código exacto de V12 (con soporte 2× T4 DDP y auto-sync) sin tocar GitHub:

```bash
cd /home/santi/proyectos/song-finder-clone-hero
source ml/.venv_rocm/bin/activate

# 1. Empaquetar el código liviano (~200 KB)
bash ml/cloud/pack_code_for_kaggle.sh

# 2. Subir v12_code.tar.gz a tu dataset privado existente en Hugging Face
python -c '
from huggingface_hub import HfApi
HfApi().upload_file(
    path_or_fileobj="/run/media/santi/1TB 1/chb_v12_cloud_upload/v12_code.tar.gz",
    path_in_repo="v12_code.tar.gz",
    repo_id="santiagod912/chb-v12-raw",
    repo_type="dataset",
    commit_message="Upload V12 Kaggle 2xT4 code bundle",
)
print("v12_code.tar.gz subido OK!")
'
```

*(Si aún no iniciaste sesión en HF en esta terminal, corré antes `huggingface-cli login` o `hf auth login` con un token de tipo **Write** creado en https://huggingface.co/settings/tokens).*

---

## Carril 1 — Pro Drums V12 en tu PC Linux (RX 6600 8 GB ROCm)

Podés arrancarlo hoy mismo a la noche dentro de `tmux`. Si querés usar la PC o jugar, apretás `Ctrl+C` (o cerrás) y al volver a correr el mismo comando **retoma exactamente en la canción o epoch donde quedó**.

```bash
cd /home/santi/proyectos/song-finder-clone-hero
tmux new -s drums_v12

# Corre caché solo de Drums (--mode drums, ~55 GB en 1TB 1) y luego entrena Pro Drums V12
bash ml/cloud/run_local_drums_v12.sh --sep-count 700
```

- Para desacoplarte de `tmux` y dejarlo corriendo: `Ctrl+B` y después `D`.
- Para volver a ver el progreso: `tmux attach -t drums_v12`.
- Para correr solo caché o solo entrenamiento: `--only-cache` o `--only-train`.
- Al terminar, tus checkpoints finales quedan directo en `ml/checkpoints/`:
  - `drums_conformer_v12_best.pt`
  - `drum_onset_refiner_v11.onnx` / `drum_onset_refiner_v11_best.pt`

---

## Carril 2 — Guitar V12 (47M + YourMT3+) en Kaggle 2× T4 Gratis

### Configuración previa en Kaggle (1 sola vez, 1 minuto)
1. En Hugging Face (https://huggingface.co/settings/tokens) creá un token **Write** (tiene que poder subir a tus repos privados `chb-v12-guitar-cache` y `chb-v12-checkpoints`).
2. En Kaggle, abrí cualquier notebook → menú superior **Add-ons → Secrets → Add a new secret**:
   - **Label:** `HF_TOKEN`
   - **Value:** tu token `hf_...`
   - Activá el check para adjuntarlo al notebook.
3. En el panel derecho (**Session options**):
   - **Accelerator:** **`GPU T4 x2`** *(muy importante: x2, no P100!)*
   - **Internet:** **`On`**

### Paso 2A — Notebook 1: Caché Guitarra + YourMT3+ (`ml/cloud/kaggle_1_guitar_cache.ipynb`)
1. En Kaggle: **File → Import Notebook** → subí `ml/cloud/kaggle_1_guitar_cache.ipynb`.
2. Verificá **Accelerator = GPU T4 x2**, **Internet = On** y el Secret **`HF_TOKEN`** tildado.
3. Apretá **Save Version → Save & Run All (Commit)** *(NO lo corras en modo interactivo — con Commit corre en segundo plano hasta 12 h aunque apagues tu PC!)*.
4. **Qué hace solo:**
   - Procesa los 32 shards **de a 2 en paralelo** (GPU 0 + GPU 1), usando solo ~8 GB de `/tmp` por vez.
   - Sube cada shard terminado (`guitar_cache_shard_0000.tar` … `0031.tar`) inmediatamente a `santiagod912/chb-v12-guitar-cache`.
   - Si a las **10 h** todavía faltan shards, se detiene limpio sin perder nada: volvés a apretar **Save & Run All** y salta todos los shards ya subidos en HF hasta llegar a **32/32**.

### Paso 2B — Notebook 2: Entrenamiento `GuitarTransformerV12` 47M en 2× T4 DDP (`ml/cloud/kaggle_2_train_guitar_v12.ipynb`)
*(Correr recién cuando Notebook 1 muestre `32/32 shards complete` en `santiagod912/chb-v12-guitar-cache`.)*

1. En Kaggle: **File → Import Notebook** → subí `ml/cloud/kaggle_2_train_guitar_v12.ipynb`.
2. Verificá **Accelerator = GPU T4 x2**, **Internet = On** y el Secret **`HF_TOKEN`** tildado.
3. Apretá **Save Version → Save & Run All (Commit)**.
4. **Qué hace solo:**
   - Descarga y descomprime el caché compacto de Guitarra (~12–16 GB) en `/tmp/v12_guitar_data`.
   - Entrena en **ambas T4 a la vez** (`torchrun --nproc_per_node=2`, FP16 Tensor Cores, batch efectivo 32).
   - **Cada 1.000 steps (~15–20 min)** sube automáticamente `guitar_transformer_v12_last.pt`, `_best.pt` e `_history.json` a `santiagod912/chb-v12-checkpoints`.
   - A las **10h30m** guarda, sincroniza a Hugging Face y frena limpio (90 min antes del corte de 12 h).
5. Cuando termine la Sesión 1 (ej. step ~30.000–38.000/60.000), apretás **Save Version → Save & Run All (Commit)** una vez más: descarga `_last.pt` de Hugging Face y continúa hasta el **step 60.000/60.000** (`completed=True`).

---

## Paso Final — Descargar Guitar V12 a tu Linux y validar E2E en RX 6600

Cuando los dos carriles terminen:

```bash
cd /home/santi/proyectos/song-finder-clone-hero
source ml/.venv_rocm/bin/activate
export HSA_OVERRIDE_GFX_VERSION=10.3.0

# 1. Descargar solo el checkpoint final de Guitar V12 (~190 MB) desde Hugging Face
python -c '
import shutil
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id="santiagod912/chb-v12-checkpoints",
    repo_type="dataset",
    filename="guitar_v12/guitar_transformer_v12_best.pt",
)
shutil.copy2(p, "ml/checkpoints/guitar_transformer_v12_best.pt")
print("Descargado ml/checkpoints/guitar_transformer_v12_best.pt OK!")
'

# 2. Confirmar que server.py detecta automáticamente V12 Clean Drums + V12 Gen Guitar
python -c '
import sys; sys.path.insert(0, "ml")
import server
print("WINNING_DRUMS_MODE:     ", server.WINNING_DRUMS_MODE)
print("WINNING_GUITAR_ENSEMBLE:", server.WINNING_GUITAR_ENSEMBLE)
assert server.WINNING_DRUMS_MODE == "v12_clean"
assert server.WINNING_GUITAR_ENSEMBLE == "v12_gen"
print("Detección automática V12 OK!")
'

# 3. Correr la suite de regresión V12
for t in ml/tests/test_phase*.py; do
  echo "=== $t ==="
  python "$t"
done
```

*(Si también querés correr la evaluación Blind Test de 60 canciones completa con `export_for_rx6600.py`, solo necesitás bajar además los `ymt3_cache` de los 60 temas blind desde `santiagod912/chb-v12-guitar-cache`, o correr `export_for_rx6600.py` directo con tus checkpoints locales).*
