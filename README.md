# ⚡ CH AI Studio · by acloshh

[![Live Web App](https://img.shields.io/badge/▶_Open_CH_AI_Studio-Live_Web_App-06b6d4?style=for-the-badge)](https://acloshh.github.io/song-finder-clone-hero/)
[![Fork of CH Buscador](https://img.shields.io/badge/Fork_of-alejandrocastellanos%2Fsong--finder--clone--hero-8b5cf6?style=for-the-badge)](https://github.com/alejandrocastellanos/song-finder-clone-hero)
[![Hugging Face Weights](https://img.shields.io/badge/🤗_AI_Weights-Hugging_Face-ffd21e?style=for-the-badge)](https://huggingface.co/datasets/santiagod912/chb-v12-checkpoints)
[![Support on Ko-fi](https://img.shields.io/badge/☕_Support_acloshh-Ko--fi-ff5e5b?style=for-the-badge)](https://ko-fi.com/acloshh)

> **Fork Notice:** This repository is a **fork of [`alejandrocastellanos/song-finder-clone-hero`](https://github.com/alejandrocastellanos/song-finder-clone-hero)** (*CH Buscador*). Starting from that Chorus Encore web finder, **[acloshh](https://github.com/acloshh)** expanded it into **CH AI Studio**, adding a full custom-trained neural charting engine (**Pro Drums + Guitar + Bass**), an **in-browser WebGPU ONNX engine** (runs directly on the visitor's own GPU with zero installs and zero daily limits), community chart Drums & Bass injection, recalibrated EMHX difficulties, 1-click browser downloads, automatic EN/ES localization, and Local GPU execution.

**▶ Launch the Web App (no install required):** https://acloshh.github.io/song-finder-clone-hero/

---

## ✨ What's Included in CH AI Studio

- ⚡ **In-Browser WebGPU Neural Engine (Zero Server, Unlimited):**
  - Runs **`Beat This!`** (`39.8 MB` FP16), **`MelSplitDrumsV1`** (`8.0 MB` FP16, distilled from BS-RoFormer + DrumSep with anti-hallucination drumless silence training), **`Drums Conformer`** (`90.0 MB` FP16), **`Drum Onset Refiner`** (`5.9 MB` FP16, 2-pass), **`GuitarWebGPU_V1`** (`16.3 MB` FP16) + **Spotify Basic Pitch** (`225 KB`, polyphonic pitch contour + Viterbi/Riff-Lock/HOPO-TAP), and **`Bass V1`** (`7.4 MB`) directly on the user's GPU via **ONNX Runtime Web (`WebGPU` with automatic `WASM` fallback)**.
  - **One-time `168 MB` cached download** from public Hugging Face directly into browser Cache API; zero queues, zero daily quotas.
  - **Frozen 60-Song Pro Drums Blind Test (raw full-mix audio, zero BS-RoFormer/DrumSep, ±50 ms):** **`75.77%` Total** (`82.89%` Micro / `68.65%` Macro / **`80.88%` on standard tracks** / **`77.65%` on fast & dense tracks** / `0` false drum hits on drumless acoustic intros).
  - **Frozen 20-Song Neural Guitar Blind Test (raw full-mix audio, 10 standard + 10 fast metal, ±50 ms):** **`64.06%` V12 Score** (`81.60%` Onset F1 / `69.30%` Chord F1 / `47.84%` Sustain F1 / `54.54%` Riff Consistency / `0.0055%` ergonomic violations; `75.55%` on isolated guitar stems).
- 🥁 **Full Local Pro Drums (2-Model Pipeline + BS-RoFormer/DrumSep):**
  - **Stage 1:** Custom 46M-parameter **Drums Conformer** with Rotary Positional Embeddings (RoPE), 7-channel DrumSep Log-Mel + 3-channel Tom CQT features, and per-class Temperature Calibration.
  - **Stage 2:** 2-pass song-relative **Drum Onset Refiner** (`SE-ResNet` + neighbor context) for 8-class Pro Drums detection (`Kick`, `Snare`, `Hi-Hat`, `Ride`, `Crash`, `Tom 1`, `Tom 2`, `Floor Tom`), Viterbi cymbal groove coherence, and dynamic tempo beat-grid alignment (**Beat This!**).
  - **Frozen 60-Song Blind Test (zero leakage, ±50 ms):** **`78.43%` Total** (`84.26%` Micro / `72.61%` Macro / **`83.04%` on standard tracks** / **`80.68%` on fast & dense tracks**), beating our previous 8-model ensemble on **8/8 drum classes** (`+4.32 pts` Toms overall, **`+11.09 pts` Toms** on fast/dense tracks) while running **4× leaner**.
- 🎸 **Neural Guitar Transformer:**
  - Autoregressive Transformer trained on thousands of official Rock Band / Guitar Hero charts with **Best-of-8 + Neural Verifier**, riff-lock repetition coherence, sustains, chords, and Star Power / Solo phrase generation.
- 🎸 **Neural Bass Charter:**
  - Dedicated neural Bass model automatically generated alongside Guitar and Pro Drums—both in **Audio → Chart** and when enriching community Clone Hero songs.
- 🎯 **Recalibrated EMHX Downcharter (Real Hard vs. Expert Gap):**
  - Hierarchical `Expert → Hard → Medium → Easy` reduction calibrated so **Hard sits naturally at ~70–79% of Expert** (fixing tiny 15–30 note gaps), while preserving original Expert notes, Star Power, and Solos.
- 🥁 **Add Pro Drums & Bass (+ EMHX) to Community Songs:**
  - Drag & drop any community Clone Hero folder (`song.ogg`, `song.ini`, `notes.chart` / `notes.mid`) or `.sng` to inject beat-synced **Pro Drums (EMHX)**, generate or complete **AI Bass (EMHX)**, and fill missing **Easy / Medium / Hard Guitar** on Expert-only charts—without touching original Expert guitar/bass notes.
- ⬇️ **1-Click Direct Browser Downloads & Auto EN/ES:**
  - Downloads straight in **Chrome, Edge, Firefox, and Safari** without forcing folder selection (optional `Songs` folder link still available in Chrome/Edge). Automatically opens in Spanish or English based on browser language.
- 🔍 **Chorus Encore Search, Playable Highway Preview, Packs & Library Tools:**
  - Search by song/artist/genre, preview any chart (including generated EMHX levels) on a playable Clone Hero highway, download curated Packs, auto-fetch synced lyrics via [LRCLIB](https://lrclib.net), and embed custom song backgrounds/videos.

---

## 🚀 Two Ways to Run the AI Engine

### 1. Plug & Play in the Browser — WebGPU (No Install, Unlimited)
Open **https://acloshh.github.io/song-finder-clone-hero/** directly (recommended: **Chrome / Edge** for hardware WebGPU acceleration):
- **Neural Pro Drums + Neural Guitar + Neural Bass + Beat This! Tempo Map:** runs **100% locally on your own GPU via WebGPU** (with automatic WASM fallback), with **zero daily limits and zero queues**. Models (`~168 MB`) download once from Hugging Face and stay cached in your browser.
- **Search, Packs, Highway Preview, EMHX generation & 1-click downloads:** 100% free & unlimited in your browser.
- Want to help fund future neural training? Support the project on **[Ko-fi](https://ko-fi.com/acloshh)**!

### 2. Local AI Engine (Unlimited, 100% Private, GPU Accelerated)
Run the exact same neural models on your own PC (**NVIDIA CUDA**, **AMD ROCm Linux**, **Windows DirectML**, or **CPU**) with **zero limits** and **zero file size / duration caps**:

```bash
# 1. Clone the repository
git clone https://github.com/acloshh/song-finder-clone-hero.git
cd song-finder-clone-hero

# 2. Create a Python 3.10–3.11 virtual environment and install dependencies
python -m venv ml/.venv
# Linux/macOS: source ml/.venv/bin/activate
# Windows:     ml\.venv\Scripts\activate
pip install torch torchaudio fastapi uvicorn python-multipart librosa soundfile mido scipy soxr einops rotary-embedding-torch demucs pyloudnorm onnxruntime huggingface_hub audio-separator
pip install https://github.com/CPJKU/beat_this/archive/main.zip

# 3. Download the public model weights from Hugging Face (no token required)
python -c "
import shutil; from pathlib import Path; from huggingface_hub import hf_hub_download
dst = Path('ml/checkpoints'); dst.mkdir(parents=True, exist_ok=True)
files = [
  ('guitar_v12/guitar_transformer_v12_best.pt', 'guitar_transformer_v12_best.pt'),
  ('drums_v12/drums_conformer_v12_best.pt', 'drums_conformer_v12_best.pt'),
  ('drums_v12/drums_conformer_v12_calibration.json', 'drums_conformer_v12_calibration.json'),
  ('drums_v12/drum_onset_refiner_v11.onnx', 'drum_onset_refiner_v11.onnx'),
  ('drums_v12/drum_onset_refiner_v11_meta.json', 'drum_onset_refiner_v11_meta.json'),
  ('bass_v1/bass_v1.onnx', 'bass_v1.onnx'),
  ('bass_v1/bass_v1_meta.json', 'bass_v1_meta.json'),
]
for remote, local in files:
    shutil.copy2(hf_hub_download('santiagod912/chb-v12-checkpoints', remote, repo_type='dataset'), dst / local)
print('AI weights ready!')
"

# 4. Start the local server and open http://127.0.0.1:8080
python ml/server.py
```

*(Interactive OS-specific commands for Windows NVIDIA, Linux AMD ROCm, and CPU are also built into the **Local Engine** tab inside the web app.)*

---

## 🛠️ CLI & Self-Hosting

- **CLI tool (Node.js 18+):**
  ```bash
  node cli/chb.js buscar --artista "Soda Stereo" --niveles facil,medio,dificil --cantidad 20
  node cli/chb.js descargar --numeros 1,3,5-8 --carpeta "/path/to/Clone Hero/Songs"
  node cli/chb.js arreglar --carpeta "/path/to/Clone Hero/Songs"
  ```
- **Serverless Cloud Deploy (Modal.com):** ready-to-deploy setup in [`ml/modal_app.py`](ml/modal_app.py) and [`ml/cloud/deploy_modal.sh`](ml/cloud/deploy_modal.sh) with persistent daily quotas, anti-spoofing IP checks, upload/duration caps, and Origin/CORS allowlisting.

---

## ☕ Support the Project

Training neural chart models and keeping free cloud inference online takes real compute time and resources. If **CH AI Studio** saves you hours or lets you play songs that didn't exist in Clone Hero before, you can support the project here:

👉 **https://ko-fi.com/acloshh**

---

## 🙏 Credits & Fork Attribution

- **Original Upstream Project:** Forked from **[CH Buscador (`alejandrocastellanos/song-finder-clone-hero`)](https://github.com/alejandrocastellanos/song-finder-clone-hero)** by **Alejandro Castellanos**, which created the original Chorus Encore web search, `.sng` handling, browser downcharter foundation, packs, and highway preview.
- **Built with Autochart:** Local **Fretformer 3** (`Guitar`, `Pro Drums`, `Bass`, `Melsplit`, `md-beat-1`) integration powered by **[Autochart (`dvar0/autochart`)](https://github.com/dvar0/autochart)** and **[Dvaro/fretformer-3](https://huggingface.co/Dvaro/fretformer-3)** (non-commercial, **Fretformer 3 Model License 1.0** — see `ml/vendor/autochart/LICENSE-MODELS.md` and `NOTICE`).
- **CH AI Studio (Neural Pro Drums, Guitar & Bass AI Engine, Community Drums & Bass Injector, EMHX Calibration, Studio UI, EN/ES i18n & Cloud/Local Server):** Built and trained by **[acloshh](https://github.com/acloshh)**.
- **Song Database & Search API:** [Chorus Encore](https://www.enchor.us) and all community charters (original charter credits are always preserved).
- **Audio Separation & Beat Tracking:** [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer-SW & MDX23C-DrumSep), [Demucs](https://github.com/facebookresearch/demucs), and [Beat This!](https://github.com/CPJKU/beat_this).
- **`.sng` Packaging:** [SngFileFormat](https://github.com/mdsitton/SngFileFormat) · **Lyrics:** [LRCLIB](https://lrclib.net).

*This project is not affiliated with Clone Hero, Harmonix, or Chorus Encore.*
