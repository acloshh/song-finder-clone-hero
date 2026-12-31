"""End-to-End Parity & Smoke Test: JS webgpu-dsp.js + Exported WebGPU ONNX Models on Real Song (Jaze).

Runs the EXACT browser WebGPU data flow:
  1. Extract real song audio from `Jaze_-_las_consecuencias.sng`
  2. Call Node.js `webgpu-dsp.js` to compute BeatThis Mel, Drums Mel, and Bass V1 features
  3. Run the actual exported ONNX models (`beat_this_final0_fp16.onnx`, `melsplit_drums_v1_fp16.onnx`,
     `drums_conformer_v12_fp16.onnx`, `drum_onset_refiner_v11_fp16.onnx`, `bass_v1.onnx`) via onnxruntime
  4. Call Node.js `webgpu-dsp.js` for BeatThis grid decoding, 2-pass Refiner context/patches/splice,
     `probsToDrumHits`, `quantizeDrumHits`, `decodeBassV1Probs`, `downchartProDrumsEMHX`,
     `downchartFiveFretEMHX`, and `.sng` writing + `CHB.readSng` round-trip validation!
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
from features import load_mono_audio

ONNX_DIR = Path("/run/media/santi/1TB 1/v12_work/webgpu_onnx")
JAZE_SNG = Path(
    "/home/santi/.gemini/antigravity/brain/11a51de8-9557-4d63-b1b6-38a90a5d3de9/.user_uploaded/media_1798652144335_4409c0bd.sng"
)


def _extract_jaze_mix(td: Path) -> tuple[np.ndarray, float]:
    raw = JAZE_SNG.read_bytes()
    assert raw[:6] == b"SNGPKG"
    mask = np.frombuffer(raw[10:26], dtype=np.uint8)
    pos = 26
    meta_len = struct.unpack_from("<Q", raw, pos)[0]
    pos += 8 + meta_len
    pos += 8  # idx_len
    n_files = struct.unpack_from("<Q", raw, pos)[0]
    pos += 8
    mix = None
    for _ in range(n_files):
        nlen = raw[pos]
        pos += 1
        fname = raw[pos : pos + nlen].decode("utf-8")
        pos += nlen
        flen, foff = struct.unpack_from("<QQ", raw, pos)
        pos += 16
        if not fname.endswith((".ogg", ".opus", ".mp3", ".wav")):
            continue
        enc = np.frombuffer(raw[foff : foff + flen], dtype=np.uint8)
        idx = np.arange(flen, dtype=np.uint64)
        dec = (enc ^ (mask[idx & 15] ^ (idx & 255).astype(np.uint8))).tobytes()
        fp = td / fname
        fp.write_bytes(dec)
        wavp = td / (fname + ".wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(fp), "-ac", "1", "-ar", "44100", str(wavp)], check=True)
        a = load_mono_audio(wavp, 44100)
        if mix is None:
            mix = a.copy()
        else:
            n = max(len(mix), len(a))
            if len(mix) < n:
                mix = np.pad(mix, (0, n - len(mix)))
            mix[: len(a)] += a
    assert mix is not None and len(mix) > 44100
    pk = float(np.max(np.abs(mix)))
    if pk > 1e-6:
        mix = mix * (0.95 / pk)
    return mix.astype(np.float32), len(mix) / 44100.0


def _chunk_starts(T: int, seg: int, overlap: float) -> list[int]:
    hop = max(8, int(round(seg * (1.0 - overlap))))
    starts = list(range(0, max(1, T - seg + 1), hop))
    if not starts or starts[-1] + seg < T:
        starts.append(max(0, T - seg))
    return starts


def _hann(n: int) -> np.ndarray:
    return np.maximum(np.hanning(n).astype(np.float32), 0.15)


def main() -> None:
    man = json.loads((ONNX_DIR / "webgpu_manifest.json").read_text(encoding="utf-8"))
    print("Manifest total MB:", man.get("phase1_total_mb") or man.get("phase1_existing_total_mb"))
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        # Use first 45s of Jaze full mix for fast thorough E2E verification
        full_mix, full_dur = _extract_jaze_mix(td)
        mono = full_mix[: 44100 * 45].copy()
        dur = len(mono) / 44100.0
        mono.tofile(td / "mono.bin")
        print(f"Extracted Jaze full mix: total={full_dur:.1f}s, testing first {dur:.1f}s")

        # Stage 1: JS DSP computes BeatThis Mel, Drums Mel, Bass V1, and Guitar 3-ch + BasicPitch windows
        js_dsp = f"""
const fs = require('fs');
const DSP = require('./webgpu-dsp.js');
const banks = JSON.parse(fs.readFileSync('{ONNX_DIR}/mel_banks.json', 'utf8'));
const b = fs.readFileSync('{td}/mono.bin');
const mono = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
const mono22 = DSP.resampleMono(mono, 44100, 22050);
const bt = DSP.computeMelFromBank(mono22, banks.beat_this_mel);
const dm = DSP.computeMelFromBank(DSP.peakNormalizeMono(mono, 0.95), banks.drums_mel);
const ba = DSP.computeBassV1Features(mono, banks.bass_wide_mel, banks.bass_tight_mel);
const g3 = DSP.computeGuitarAudioFeatures(mono, banks.guitar_fast_mel, banks.guitar_cq);
const bpw = DSP.prepareBasicPitchWindows(mono, mono22);
fs.writeFileSync('{td}/bt_spect.bin', Buffer.from(bt.data.buffer, bt.data.byteOffset, bt.data.byteLength));
fs.writeFileSync('{td}/dm_mel.bin', Buffer.from(dm.data.buffer, dm.data.byteOffset, dm.data.byteLength));
fs.writeFileSync('{td}/ba_f3.bin', Buffer.from(ba.data.buffer, ba.data.byteOffset, ba.data.byteLength));
fs.writeFileSync('{td}/g_ch0.bin', Buffer.from(g3.ch0.buffer, g3.ch0.byteOffset, g3.ch0.byteLength));
fs.writeFileSync('{td}/g_ch1.bin', Buffer.from(g3.ch1.buffer, g3.ch1.byteOffset, g3.ch1.byteLength));
fs.writeFileSync('{td}/g_ch2.bin', Buffer.from(g3.ch2.buffer, g3.ch2.byteOffset, g3.ch2.byteLength));
fs.writeFileSync('{td}/bp_pad.bin', Buffer.from(bpw.padded.buffer, bpw.padded.byteOffset, bpw.padded.byteLength));
fs.writeFileSync('{td}/shapes.json', JSON.stringify({{ btT: bt.T, dmT: dm.T, baT: ba.T, gT: g3.T, origLen: bpw.origLen, nWin: bpw.nWin, winLen: bpw.winLen, hopSize: bpw.hopSize }}));
"""
        subprocess.run(["node", "-e", js_dsp], check=True)
        sh = json.loads((td / "shapes.json").read_text())
        bt_spect = np.fromfile(td / "bt_spect.bin", dtype=np.float32).reshape(sh["btT"], 128)
        dm_mel = np.fromfile(td / "dm_mel.bin", dtype=np.float32).reshape(sh["dmT"], 128)
        ba_f3 = np.fromfile(td / "ba_f3.bin", dtype=np.float32).reshape(3, sh["baT"], 96)
        g_ch0 = np.fromfile(td / "g_ch0.bin", dtype=np.float32).reshape(sh["gT"], 128)
        g_ch1 = np.fromfile(td / "g_ch1.bin", dtype=np.float32).reshape(sh["gT"], 128)
        g_ch2 = np.fromfile(td / "g_ch2.bin", dtype=np.float32).reshape(sh["gT"], 128)
        bp_pad = np.fromfile(td / "bp_pad.bin", dtype=np.float32)

        # Stage 2: Run exported Beat This! ONNX FP16
        s_bt = ort.InferenceSession(str(ONNX_DIR / man["models"]["beat_this"]["file"]), providers=["CPUExecutionProvider"])
        chunk, border = 1500, 6
        T_bt = sh["btT"]
        bt_b = np.zeros(T_bt, dtype=np.float32)
        bt_d = np.zeros(T_bt, dtype=np.float32)
        filled = np.zeros(T_bt, dtype=bool)
        starts = [0] if T_bt <= chunk else list(range(0, T_bt - chunk, chunk - 2 * border)) + [T_bt - chunk]
        for ci, st in enumerate(starts):
            en = min(T_bt, st + chunk)
            lg = s_bt.run(["logits"], {"spect": bt_spect[st:en][None]})[0][0]
            k0 = 0 if ci == 0 else border
            k1 = len(lg) if ci == len(starts) - 1 else len(lg) - border
            for k in range(k0, k1):
                if not filled[st + k]:
                    bt_b[st + k] = lg[k, 0]
                    bt_d[st + k] = lg[k, 1]
                    filled[st + k] = True
        bt_b.tofile(td / "bt_b.bin")
        bt_d.tofile(td / "bt_d.bin")
        del s_bt

        # Stage 3: Run MelSplitDrumsV1 FP16 ONNX
        ms_file = ONNX_DIR / man["models"]["melsplit_drums"]["file"]
        s_ms = ort.InferenceSession(str(ms_file), providers=["CPUExecutionProvider"])
        T = sh["dmT"]
        acc_f7 = np.zeros((7, T, 128), dtype=np.float32)
        acc_q3 = np.zeros((3, T, 96), dtype=np.float32)
        acc_e6 = np.zeros((6, T), dtype=np.float32)
        w_ms = np.zeros(T, dtype=np.float32)
        win = _hann(512)
        m_ft = dm_mel.T
        for st in _chunk_starts(T, 512, 0.5):
            en = min(T, st + 512)
            sl = m_ft[:, st:en]
            alen = sl.shape[1]
            if alen < 512:
                sl = np.pad(sl, ((0, 0), (0, 512 - alen)), mode="edge")
            x_in = np.stack([sl, np.zeros((128, 512), dtype=np.float32)], axis=0)[None]
            pf7, pq3, pe6 = s_ms.run(["feat7", "tom_cqt", "ds_envs"], {"mix_and_iso": x_in})
            w = win[:alen]
            if st == 0:
                w = np.ones(alen, dtype=np.float32) if T <= 512 else np.where(np.arange(alen) < 256, 1.0, w)
            if en == T and T > 512:
                w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
            acc_f7[:, st:en, :] += np.transpose(pf7[0, :, :, :alen], (0, 2, 1)) * w[None, :, None]
            acc_q3[:, st:en, :] += np.transpose(pq3[0, :, :, :alen], (0, 2, 1)) * w[None, :, None]
            acc_e6[:, st:en] += pe6[0, :, :alen] * w[None, :]
            w_ms[st:en] += w
        inv = 1.0 / np.maximum(w_ms, 1e-6)
        acc_f7 *= inv[None, :, None]
        acc_q3 *= inv[None, :, None]
        acc_e6 *= inv[None, :]
        del s_ms

        # Stage 4: Run DrumsConformerV12 FP16 ONNX
        s_cf = ort.InferenceSession(str(ONNX_DIR / man["models"]["drums_conformer"]["file"]), providers=["CPUExecutionProvider"])
        acc_p = np.zeros((T, 8), dtype=np.float32)
        w_cf = np.zeros(T, dtype=np.float32)
        w1024 = _hann(1024)
        for st in _chunk_starts(T, 1024, 0.5):
            en = min(T, st + 1024)
            alen = en - st
            f7s = np.transpose(acc_f7[:, st:en, :], (0, 2, 1))
            q3s = np.transpose(acc_q3[:, st:en, :], (0, 2, 1))
            if alen < 1024:
                f7s = np.pad(f7s, ((0, 0), (0, 0), (0, 1024 - alen)), mode="edge")
                q3s = np.pad(q3s, ((0, 0), (0, 0), (0, 1024 - alen)), mode="edge")
            pr = s_cf.run(["probs"], {"f7_bf_t": f7s[None], "cqt3_bf_t": q3s[None]})[0][0, :alen]
            w = w1024[:alen]
            if st == 0:
                w = np.ones(alen, dtype=np.float32) if T <= 1024 else np.where(np.arange(alen) < 512, 1.0, w)
            if en == T and T > 1024:
                w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
            acc_p[st:en] += pr * w[:, None]
            w_cf[st:en] += w
        acc_p /= np.maximum(w_cf[:, None], 1e-6)
        del s_cf

        # Stage 5: Run Bass V1 ONNX
        s_ba = ort.InferenceSession(str(ONNX_DIR / man["models"]["bass_v1"]["file"]), providers=["CPUExecutionProvider"])
        Tb = sh["baT"]
        acc_b = np.zeros((Tb, 27), dtype=np.float32)
        w_ba = np.zeros(Tb, dtype=np.float32)
        for st in _chunk_starts(Tb, 1024, 0.25):
            en = min(Tb, st + 1024)
            alen = en - st
            seg = ba_f3[:, st:en, :]
            if alen < 1024:
                seg = np.pad(seg, ((0, 0), (0, 1024 - alen), (0, 0)), mode="edge")
            pr = s_ba.run(["probs"], {"mel": seg[None]})[0][0, :alen]
            w = w1024[:alen]
            if st == 0:
                w = np.ones(alen, dtype=np.float32) if Tb <= 1024 else np.where(np.arange(alen) < 512, 1.0, w)
            if en == Tb and Tb > 1024:
                w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
            acc_b[st:en] += pr * w[:, None]
            w_ba[st:en] += w
        acc_b /= np.maximum(w_ba[:, None], 1e-6)
        del s_ba

        # Stage 5b: Run Basic Pitch ONNX (225 KB) -> JS Projection -> GuitarWebGPU_V1 FP16 ONNX!
        Tg = sh["gT"]
        s_bp = ort.InferenceSession(str(ONNX_DIR / man["models"]["basic_pitch"]["file"]), providers=["CPUExecutionProvider"])
        wins = []
        for wi in range(sh["nWin"]):
            st_w = wi * sh["hopSize"]
            sl = bp_pad[st_w : st_w + sh["winLen"]]
            if len(sl) < sh["winLen"]:
                sl = np.pad(sl, (0, sh["winLen"] - len(sl)))
            wins.append(sl[:, None])
        raw_n, raw_o = s_bp.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": np.stack(wins, axis=0).astype(np.float32)},
        )
        raw_n.astype(np.float32).tofile(td / "bp_rn.bin")
        raw_o.astype(np.float32).tofile(td / "bp_ro.bin")
        del s_bp

        js_bp = f"""
const fs = require('fs');
const DSP = require('./webgpu-dsp.js');
const rf = p => {{ const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }};
const out = DSP.projectBasicPitchTo128(rf('{td}/bp_rn.bin'), rf('{td}/bp_ro.bin'), {sh['nWin']}, {sh['origLen']}, {Tg});
fs.writeFileSync('{td}/g_bpn.bin', Buffer.from(out.bpNote128.buffer));
fs.writeFileSync('{td}/g_bpo.bin', Buffer.from(out.bpOnset128.buffer));
"""
        subprocess.run(["node", "-e", js_bp], check=True)
        g_bpn = np.fromfile(td / "g_bpn.bin", dtype=np.float32).reshape(Tg, 128)
        g_bpo = np.fromfile(td / "g_bpo.bin", dtype=np.float32).reshape(Tg, 128)
        g_f5 = np.stack([g_ch0, g_ch1, g_ch2, g_bpn, g_bpo], axis=0)

        s_g = ort.InferenceSession(str(ONNX_DIR / man["models"]["guitar_v1"]["file"]), providers=["CPUExecutionProvider"])
        acc_g = np.zeros((Tg, 29), dtype=np.float32)
        w_g = np.zeros(Tg, dtype=np.float32)
        for st in _chunk_starts(Tg, 1024, 0.25):
            en = min(Tg, st + 1024)
            alen = en - st
            seg = g_f5[:, st:en, :]
            if alen < 1024:
                seg = np.pad(seg, ((0, 0), (0, 1024 - alen), (0, 0)), mode="edge")
            pr = s_g.run(["probs"], {"mel": seg[None]})[0][0, :alen]
            w = w1024[:alen]
            if st == 0:
                w = np.ones(alen, dtype=np.float32) if Tg <= 1024 else np.where(np.arange(alen) < 512, 1.0, w)
            if en == Tg and Tg > 1024:
                w = np.where(np.arange(alen) >= alen // 2, 1.0, w)
            acc_g[st:en] += pr * w[:, None]
            w_g[st:en] += w
        acc_g /= np.maximum(w_g[:, None], 1e-6)
        acc_g.astype(np.float32).tofile(td / "gtr_p.bin")
        del s_g

        # Stage 6: Run JS Refiner Prep -> Refiner FP16 ONNX (2-pass) -> JS Decoders -> EMHX -> .sng round-trip!
        acc_f7.astype(np.float32).tofile(td / "f7.bin")
        acc_q3.astype(np.float32).tofile(td / "q3.bin")
        acc_e6.astype(np.float32).tofile(td / "e6.bin")
        acc_p.astype(np.float32).tofile(td / "probs.bin")
        acc_b.astype(np.float32).tofile(td / "bass_p.bin")

        # Prepare refiner pass 1 in JS
        js_ref1 = f"""
const fs = require('fs');
const DSP = require('./webgpu-dsp.js');
const rf = p => {{ const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }};
const f7 = rf('{td}/f7.bin'), q3 = rf('{td}/q3.bin'), e6 = rf('{td}/e6.bin'), pr = rf('{td}/probs.bin');
const prep = DSP.prepareRefinerCandidates(pr, f7, q3, e6, {T}, 0.20);
const c1 = DSP.buildRefinerContext(prep.cands, e6, pr, prep.centroids, {T}, null);
fs.writeFileSync('{td}/ref_meta.json', JSON.stringify({{ N: prep.N, cands: prep.cands }}));
fs.writeFileSync('{td}/ref_m.bin', Buffer.from(prep.melBatch.buffer));
fs.writeFileSync('{td}/ref_q.bin', Buffer.from(prep.cqtBatch.buffer));
fs.writeFileSync('{td}/ref_c1.bin', Buffer.from(c1.ctx.buffer));
fs.writeFileSync('{td}/ref_base.bin', Buffer.from(c1.baseAt.buffer));
fs.writeFileSync('{td}/ref_cent.bin', Buffer.from(prep.centroids.buffer));
"""
        subprocess.run(["node", "-e", js_ref1], check=True)
        rm = json.loads((td / "ref_meta.json").read_text())
        N_c = rm["N"]
        s_ref = ort.InferenceSession(str(ONNX_DIR / man["models"]["drum_refiner"]["file"]), providers=["CPUExecutionProvider"])
        mel_b = np.fromfile(td / "ref_m.bin", dtype=np.float32).reshape(N_c, 7, 32, 64)
        cqt_b = np.fromfile(td / "ref_q.bin", dtype=np.float32).reshape(N_c, 6, 32, 96)
        ctx1 = np.fromfile(td / "ref_c1.bin", dtype=np.float32).reshape(N_c, 108)
        pred1 = s_ref.run(["probs"], {"mel_p": mel_b, "cqt_p": cqt_b, "ctx": ctx1})[0]
        pred1.tofile(td / "ref_pred1.bin")

        # Pass 2 context in JS + ONNX pass 2
        js_ref2 = f"""
const fs = require('fs');
const DSP = require('./webgpu-dsp.js');
const rf = p => {{ const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }};
const e6 = rf('{td}/e6.bin'), pr = rf('{td}/probs.bin'), base = rf('{td}/ref_base.bin'), p1 = rf('{td}/ref_pred1.bin'), cent = rf('{td}/ref_cent.bin');
const rm = JSON.parse(fs.readFileSync('{td}/ref_meta.json', 'utf8'));
const nb = new Float32Array(base.length);
for (let i = 0; i < nb.length; i++) nb[i] = 0.5 * base[i] + 0.5 * p1[i];
const c2 = DSP.buildRefinerContext(rm.cands, e6, pr, cent, {T}, nb);
fs.writeFileSync('{td}/ref_c2.bin', Buffer.from(c2.ctx.buffer));
"""
        subprocess.run(["node", "-e", js_ref2], check=True)
        ctx2 = np.fromfile(td / "ref_c2.bin", dtype=np.float32).reshape(N_c, 108)
        pred2 = s_ref.run(["probs"], {"mel_p": mel_b, "cqt_p": cqt_b, "ctx": ctx2})[0]
        pred2.tofile(td / "ref_pred2.bin")
        del s_ref

        # Final JS decode + EMHX + .sng round-trip check
        js_final = f"""
const fs = require('fs');
const DSP = require('./webgpu-dsp.js');
const CHB = require('./core/chb-core.js');
const rf = p => {{ const b = fs.readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }};
const btB = rf('{td}/bt_b.bin'), btD = rf('{td}/bt_d.bin'), pr = rf('{td}/probs.bin'), p2 = rf('{td}/ref_pred2.bin'), bp = rf('{td}/bass_p.bin'), gp = rf('{td}/gtr_p.bin'), gch1 = rf('{td}/g_ch1.bin'), gbpn = rf('{td}/g_bpn.bin');
const rm = JSON.parse(fs.readFileSync('{td}/ref_meta.json', 'utf8'));
const man = JSON.parse(fs.readFileSync('{ONNX_DIR}/webgpu_manifest.json', 'utf8'));

const beatRes = DSP.decodeBeatThisLogits(btB, btD, {dur:.3f}, null);
const refined = DSP.spliceRefinedProbs(pr, rm.cands, p2, man.models.drum_refiner.class_weights, {T});
const hits = DSP.probsToDrumHits(refined, {T}, man.models.drums_conformer.val_thresholds, {{ sensitivity: 2, bpm: beatRes.bpm }});
const introDrumHits = hits.filter(h => h.t < 25.0).length;
const grooveDrumHits = hits.filter(h => h.t >= 25.0).length;
const qDrums = DSP.quantizeDrumHits(hits, beatRes.clock.toTick, beatRes.clock.toSec, {{ res: 192 }});
const dEmhx = DSP.downchartProDrumsEMHX(qDrums, {{ bpm: beatRes.bpm, downbeatTick: beatRes.clock.downbeatTick, res: 192 }});

const bExp = DSP.decodeBassV1Probs(bp, {Tb}, beatRes.clock.toTick, beatRes.clock.toSec, {{ duration: {dur:.3f}, sensitivity: 2, res: 192, onsetTh: 0.40 }});
const bEmhx = DSP.downchartFiveFretEMHX(bExp, {{ bpm: beatRes.bpm, downbeatTick: beatRes.clock.downbeatTick, res: 192, isBass: true }});

const gExp = DSP.decodeGuitarV9Probs(gp, {Tg}, beatRes.clock.toTick, beatRes.clock.toSec, {{ ch1Cq: gch1, bpNote128: gbpn, duration: {dur:.3f}, sensitivity: 2, res: 192, downbeatTick: beatRes.clock.downbeatTick, onsetTh: Math.min(0.49, man.models.guitar_v1.onset_th || 0.48) }});
const gEmhx = DSP.downchartFiveFretEMHX(gExp, {{ bpm: beatRes.bpm, downbeatTick: beatRes.clock.downbeatTick, res: 192, isBass: false }});
const gShapes = {{}};
for (const n of gEmhx.expert) {{ const k = n.lanes.join(','); gShapes[k] = (gShapes[k] || 0) + 1; }}

const chartTxt = DSP.buildFullChartText({{ name: 'Las Consecuencias', artist: 'Jaze', musicStream: 'song.ogg', clock: beatRes.clock, drumsEmhx: dEmhx, bassEmhx: bEmhx, guitarEmhx: gEmhx }});
const stMatch = chartTxt.match(/\\[SyncTrack\\]\\r?\\n\\{{([\\s\\S]*?)\\}}/);
if (!stMatch) throw new Error('Missing [SyncTrack]!');
let prevTk = -1, prevKo = -1;
for (const ln of stMatch[1].trim().split(/\\r?\\n/)) {{
  const m = ln.trim().match(/^(\\d+)\\s*=\\s*(B|TS)\\s+(\\d+)$/);
  if (!m) throw new Error('Bad SyncTrack line: ' + ln);
  const tk = +m[1], ko = m[2] === 'B' ? 0 : 1;
  if (tk < prevTk || (tk === prevTk && ko < prevKo)) throw new Error('Unsorted SyncTrack: ' + ln);
  prevTk = tk; prevKo = ko;
}}
const sngOut = CHB.writeSng({{ version: 1, meta: [['name', 'Las Consecuencias'], ['artist', 'Jaze'], ['pro_drums', 'True']], files: [{{ name: 'notes.chart', data: new TextEncoder().encode(chartTxt) }}] }});
const parsed = CHB.readSng(sngOut);
const diffs = CHB.sngDifficulties(parsed);
console.log(JSON.stringify({{
  bpm: beatRes.bpm, isClick: beatRes.isClick, timeSig: beatRes.timeSig,
  refinerCands: rm.N,
  jazeIntroDrums_0_25s: introDrumHits,
  jazeGrooveDrums_25_45s: grooveDrumHits,
  drums: {{ X: dEmhx.expert.length, H: dEmhx.hard.length, M: dEmhx.medium.length, E: dEmhx.easy.length }},
  guitar: {{ X: gEmhx.expert.length, H: gEmhx.hard.length, M: gEmhx.medium.length, E: gEmhx.easy.length, chords: gEmhx.expert.filter(n => n.lanes.length >= 2).length, sus: gEmhx.expert.filter(n => n.len > 0).length, taps: gEmhx.expert.filter(n => n.tap).length, hopos: gEmhx.expert.filter(n => n.hopo).length, topShapes: Object.entries(gShapes).sort((a,b) => b[1]-a[1]).slice(0,8) }},
  bass: {{ X: bEmhx.expert.length, H: bEmhx.hard.length, M: bEmhx.medium.length, E: bEmhx.easy.length }},
  parsedDiffs: diffs,
}}, null, 2));
"""
        subprocess.run(["node", "-e", js_final], check=True)


if __name__ == "__main__":
    main()
