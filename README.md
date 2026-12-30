# ⚡ CH AI Studio (V12) · by acloshh

[![Live Web App](https://img.shields.io/badge/▶_Open_CH_AI_Studio-Live_Web_App-06b6d4?style=for-the-badge)](https://acloshh.github.io/song-finder-clone-hero/)
[![Hugging Face V12 Weights](https://img.shields.io/badge/🤗_V12_Weights-Hugging_Face-ffd21e?style=for-the-badge)](https://huggingface.co/datasets/santiagod912/chb-v12-checkpoints)
[![Support on Ko-fi](https://img.shields.io/badge/☕_Support_acloshh-Ko--fi-ff5e5b?style=for-the-badge)](https://ko-fi.com/acloshh)

**▶ Launch the Web App (no install required):** https://acloshh.github.io/song-finder-clone-hero/

**CH AI Studio** is a full-stack **Clone Hero** studio and neural auto-charting platform built and trained by **[acloshh](https://github.com/acloshh)**. Generate complete **Pro Drums + Guitar + Bass (EMHX)** charts straight from any MP3/WAV/OGG/FLAC, inject AI **Pro Drums** & missing **EMHX Guitar difficulties** into community Clone Hero songs, or browse and 1-click download charts from Chorus Encore with automatic Easy / Medium / Hard generation.

> 🌐 **Auto-language (EN / ES):** opens automatically in Spanish or English based on your browser language, with a 1-click toggle in the top bar.

---

## ✨ What's New in V12 (by acloshh)

- 🥁 **Pro Drums V12 (`v12_clean` — 2-Model Neural Pipeline):**
  - **Stage 1:** Custom 46M-parameter **Drums Conformer V12** with Rotary Positional Embeddings (RoPE), 7-channel DrumSep Log-Mel + 3-channel Tom CQT features, and per-class Temperature Calibration.
  - **Stage 2:** 2-pass song-relative **Drum Onset Refiner** (`SE-ResNet` + neighbor context) for crisp 8-class Pro Drums detection (`Kick`, `Snare`, `Hi-Hat`, `Ride`, `Crash`, `Tom 1`, `Tom 2`, `Floor Tom`) with Viterbi cymbal groove coherence and dynamic tempo beat-grid alignment (**Beat This!**).
  - **Frozen 60-Song Blind Test (zero leakage, ±50 ms):** **`78.43%` Total** (`84.26%` Micro / `72.61%` Macro / **`83.04%` on standard tracks** / **`80.68%` on fast & dense tracks**), beating our previous 8-model V11 ensemble on **8/8 drum classes** (`+4.32 pts` Toms overall, **`+11.09 pts` Toms** on fast/dense songs) while running **4× leaner**.
- 🎸 **Guitar Transformer V12 (`v12_gen`):**
  - Autoregressive Transformer trained on thousands of official Rock Band / Guitar Hero charts with **Best-of-8 + Neural Verifier V12**, riff-lock repetition coherence, sustains, chords, and Star Power / Solo phrase generation.
- 🎸 **Bass V1 Neural (`bass_v1.onnx`):**
  - Dedicated neural Bass transcriber automatically included alongside Guitar and Pro Drums.
- 🎯 **Recalibrated EMHX Downcharter (Real Hard vs. Expert Gap):**
  - Hierarchical `Expert → Hard → Medium → Easy` reduction tuned so **Hard sits naturally at ~70–79% of Expert** (no more 15-note difference between Hard and Expert), preserving original Expert notes, Star Power, and Solos.
- 🥁 **Add Pro Drums + EMHX Guitar to Community Songs:**
  - Drag & drop any community Clone Hero folder (`song.ogg`, `song.ini`, `notes.chart` / `notes.mid`) or `.sng` to inject beat-synced **Pro Drums V12 (EMHX)** and optionally fill in **Easy / Medium / Hard Guitar** on Expert-only charts—without touching the original Expert guitar track.
- ⬇️ **1-Click Direct Browser Downloads:**
  - Works out of the box in **Chrome, Edge, Firefox, and Safari** without mandatory folder prompts; Chrome/Edge users can still optionally link their `Songs` folder for direct saving.
- 🔍 **Chorus Encore Search, Playable Highway Preview, Packs & Library Tools:**
  - Search by song/artist/genre, preview any chart (including generated EMHX levels) on a playable Clone Hero highway, download curated Packs, auto-fetch synced lyrics via [LRCLIB](https://lrclib.net), and add custom song backgrounds/videos.

---

## 🚀 Two Ways to Run the AI Engine

### 1. Plug & Play in the Browser (No Install)
Open **https://acloshh.github.io/song-finder-clone-hero/** directly:
- **Search, Packs, Highway Preview, EMHX generation & 1-click downloads:** 100% free & unlimited in your browser.
- **Cloud AI Generation (Audio → Chart & Add Pro Drums):** powered by serverless cloud compute with fair daily community quotas (`2 songs/day per user`, `35/day global`) so it stays free for everyone. If you find it useful and want to help fund more GPU capacity, consider supporting the project on **[Ko-fi](https://ko-fi.com/acloshh)**!

### 2. Local AI Engine (Unlimited, 100% Private, GPU Accelerated)
Run the exact same V12 models on your own PC (**NVIDIA CUDA**, **AMD ROCm Linux**, **Windows DirectML**, or **CPU**) with **zero limits** and **zero file size / duration caps**:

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

# 3. Download the public V12 model weights from Hugging Face (no token required)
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
print('V12 weights ready!')
"

# 4. Start the local server and open http://127.0.0.1:8080
python ml/server.py
```

*(Full interactive instructions are also built into the **Local Engine** tab inside the web app.)*

---

## 🛠️ CLI & Self-Hosting

- **CLI tool (Node.js 18+):**
  ```bash
  node cli/chb.js buscar --artista "Soda Stereo" --niveles facil,medio,dificil --cantidad 20
  node cli/chb.js descargar --numeros 1,3,5-8 --carpeta "/path/to/Clone Hero/Songs"
  node cli/chb.js arreglar --carpeta "/path/to/Clone Hero/Songs"
  ```
- **Serverless GPU deploy (Modal.com):** ready-to-deploy configuration included in [`ml/modal_app.py`](ml/modal_app.py) and [`ml/cloud/deploy_modal.sh`](ml/cloud/deploy_modal.sh) with persistent daily quotas, anti-spoofing IP checks, upload/duration caps, and Origin/CORS allowlisting.

---

## ☕ Support the Project

Training V12 neural models, curating datasets, and keeping cloud GPU inference online takes real compute time and resources. If **CH AI Studio** saves you hours or lets you play songs that didn't exist in Clone Hero before, you can buy me a coffee here:

👉 **https://ko-fi.com/acloshh**

---

## 🙏 Credits & Acknowledgments

- **CH AI Studio V12 (AI Engine, Pro Drums V12, Guitar Transformer V12, Bass V1, Community Pro Drums Injector, EMHX Calibration & Studio UI):** Built and trained by **[acloshh](https://github.com/acloshh)**.
- **Original Base Web Finder:** Forked from [CH Buscador](https://github.com/alejandrocastellanos/song-finder-clone-hero) by Alejandro Castellanos.
- **Song Database & Search API:** [Chorus Encore](https://www.enchor.us) and all community charters (original charter credits are always preserved).
- **Audio Separation & Beat Tracking:** [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer-SW & MDX23C-DrumSep), [Demucs](https://github.com/facebookresearch/demucs), and [Beat This!](https://github.com/CPJKU/beat_this).
- **`.sng` Packaging:** [SngFileFormat](https://github.com/mdsitton/SngFileFormat) · **Lyrics:** [LRCLIB](https://lrclib.net).

*This project is not affiliated with Clone Hero, Harmonix, or Chorus Encore.*
