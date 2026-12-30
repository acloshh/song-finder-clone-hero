"""Autoregressive 1/16 Beat-Synced GuitarTransformerV5 Decoder & Hybrid V5+V1234 Fusion."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import onnxruntime as ort

from beat_grid_utils import SUSTAIN_TOKEN, beats_list_to_16th_grid, pool_features_to_16th
from guitar_config import GUITAR_FPS
from guitar_decoder import GUITAR_STATES


def rollout_guitar_v5_tokens_onnx(
    feat_5ch_16: np.ndarray,
    pos_in_bar: np.ndarray,
    bar_mod4: np.ndarray,
    bpm_norm: np.ndarray,
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    style_id: int = 0,
    win_len: int = 256,
    overlap: int = 64,
    onset_temp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run causal block-by-block autoregressive decoding with fixed window shapes for fast DML/CPU ONNX."""
    s_total = feat_5ch_16.shape[1]
    if s_total == 0:
        return np.zeros(0, dtype=np.uint8), np.zeros((0, 17), dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    out_tok = np.zeros(s_total, dtype=np.uint8)
    out_probs = np.zeros((s_total, 17), dtype=np.float32)
    out_hopo = np.zeros(s_total, dtype=np.float32)
    out_tap = np.zeros(s_total, dtype=np.float32)

    stride = max(32, win_len - overlap)
    start = 0
    last_fret_global = 0
    steps_since_onset_global = 16

    while start < s_total:
        end = min(s_total, start + win_len)
        w = end - start

        # Pad audio window to fixed win_len (zero-compile overhead on DirectML!)
        f_pad = np.zeros((1, 5, win_len, 128), dtype=np.float32)
        f_pad[0, :, :w, :] = feat_5ch_16[:, start:end, :].astype(np.float32)
        pib = np.zeros((1, win_len), dtype=np.int64)
        pib[0, :w] = pos_in_bar[start:end]
        bm4 = np.zeros((1, win_len), dtype=np.int64)
        bm4[0, :w] = bar_mod4[start:end]
        bpm = np.zeros((1, win_len), dtype=np.float32)
        bpm[0, :w] = bpm_norm[start:end].astype(np.float32)
        sid = np.asarray([int(style_id)], dtype=np.int64)

        audio_enc = enc_sess.run(
            ["audio_enc"],
            {"feat": f_pad, "pos_in_bar": pib, "bar_mod4": bm4, "bpm_norm": bpm, "style_id": sid},
        )[0]  # (1, win_len, D)

        # Initialize causal inputs with left-context tokens from previous block when overlapping
        prev_tok = np.zeros((1, win_len), dtype=np.int64)
        prev_fret = np.zeros((1, win_len), dtype=np.int64)
        gap_idx = np.zeros((1, win_len), dtype=np.int64)

        prefix_k = overlap if start > 0 else 0
        pf = last_fret_global
        gap = steps_since_onset_global
        if prefix_k > 0:
            # Reconstruct exact hand-position state over [start, start + prefix_k) using already decoded tokens
            pf_scan = 0
            gap_scan = 16
            back0 = max(0, start - 32)
            for bi in range(back0, max(0, start - 1)):
                bt = int(out_tok[bi])
                if 1 <= bt <= 15:
                    pf_scan = bt
                    gap_scan = 1
                else:
                    gap_scan = min(31, gap_scan + 1)
            for k in range(prefix_k):
                pt = int(out_tok[start + k - 1]) if (start + k > 0) else 0
                if 1 <= pt <= 15:
                    pf_scan = pt
                    gap_scan = 1
                else:
                    gap_scan = min(31, gap_scan + 1)
                prev_tok[0, k] = pt
                prev_fret[0, k] = pf_scan
                gap_idx[0, k] = gap_scan
            last_p_tok = int(out_tok[start + prefix_k - 1])
            if 1 <= last_p_tok <= 15:
                pf = last_p_tok
                gap = 1
            else:
                pf = pf_scan
                gap = min(31, gap_scan + 1)

        for k in range(prefix_k, w):
            prev_tok[0, k] = int(out_tok[start + k - 1]) if (start + k > 0) else 0
            prev_fret[0, k] = pf
            gap_idx[0, k] = gap

            pr_all, h_all, t_all = dec_sess.run(
                ["probs", "hopo", "tap"],
                {"audio_enc": audio_enc, "prev_tok": prev_tok, "prev_fret": prev_fret, "gap_idx": gap_idx},
            )
            p17 = pr_all[0, k].copy()
            # Temperature scaling on non-rest logits/probs if needed
            if abs(onset_temp - 1.0) > 1e-3:
                p_on = float(np.sum(p17[1:16]))
                p17[1:16] *= float(onset_temp)
                s_tot = float(np.sum(p17))
                if s_tot > 0:
                    p17 /= s_tot
            # Disallow SUSTAIN immediately following REST
            last_t = int(prev_tok[0, k])
            if last_t == 0:
                p17[SUSTAIN_TOKEN] = 0.0
            tok = int(np.argmax(p17))
            out_tok[start + k] = tok
            out_probs[start + k] = p17
            out_hopo[start + k] = float(h_all[0, k])
            out_tap[start + k] = float(t_all[0, k])

            if 1 <= tok <= 15:
                pf = tok
                gap = 1
            else:
                gap = min(31, gap + 1)

        last_fret_global = pf
        steps_since_onset_global = gap
        if end == s_total:
            break
        start += stride

    return out_tok, out_probs, out_hopo, out_tap


def _apply_section_chord_mask(lanes: list[int], state15: int, sec_kind: str, is_strong_beat: bool) -> list[int]:
    """Respect Solo single-note phrasing and keep chords natural."""
    if sec_kind == "solo" and len(lanes) >= 2:
        return [lanes[-1]]
    return lanes


def tokens_to_guitar_notes(
    tokens: np.ndarray,
    probs_17: np.ndarray,
    hopo_probs: np.ndarray,
    tap_probs: np.ndarray,
    grid_t: np.ndarray,
    to_tick: Callable[[float], float] | None = None,
    duration: float = 0.0,
    res: int = 192,
    sections: list[dict] | None = None,
    sensitivity: int = 2,
) -> list[dict]:
    """Convert autoregressive 1/16 token rollout into Clone Hero guitar note dicts."""
    s_len = len(tokens)
    if s_len == 0:
        return []
    step16 = res // 4
    notes: list[dict] = []
    i = 0
    while i < s_len:
        tok = int(tokens[i])
        if 1 <= tok <= 15:
            t_sec = float(grid_t[i])
            if duration > 0 and t_sec >= duration - 0.1:
                i += 1
                continue
            tk = int(round(to_tick(t_sec) / step16) * step16) if to_tick is not None else int(i * step16)
            state15 = tok - 1
            # Sustain count across subsequent SUSTAIN_TOKEN steps
            j = i + 1
            while j < s_len and int(tokens[j]) == SUSTAIN_TOKEN:
                j += 1
            sust_steps = j - (i + 1)
            dur_tk = sust_steps * step16 if sust_steps >= 2 else 0
            lanes = list(GUITAR_STATES[state15])
            # Avoid duplicate identical tick
            if notes and notes[-1]["tick"] == tk:
                i += 1
                continue
            notes.append({
                "tick": tk,
                "t": t_sec,
                "lanes": sorted(set(lanes)),
                "len": int(dur_tk),
                "is_sustain": bool(dur_tk > 0),
                "midi": None,
                "hopo_p": float(hopo_probs[i]),
                "tap_p": float(tap_probs[i]),
            })
            i = j
        else:
            i += 1

    # Cap consecutive sustain overlap cleanly before next note
    for k in range(len(notes) - 1):
        if notes[k]["len"] > 0:
            max_l = max(0, notes[k + 1]["tick"] - notes[k]["tick"] - step16 // 2)
            if notes[k]["len"] > max_l:
                notes[k]["len"] = max_l if max_l >= step16 else 0
    return notes


def decode_guitar_v5_hybrid(
    v5_probs_17: np.ndarray,
    v5_hopo: np.ndarray,
    v5_tap: np.ndarray,
    grid_t: np.ndarray,
    v1234_probs_27: np.ndarray,
    g_probs_v1: np.ndarray,
    to_tick: Callable[[float], float] | None,
    to_sec: Callable[[float], float] | None,
    guitar_mono: np.ndarray,
    beats: list[float],
    downbeat_tick: int,
    duration: float,
    sensitivity: int = 2,
    res: int = 192,
    is_click_grid: bool = True,
    bp_notes: Optional[list[dict]] = None,
    repeating_sections: Optional[list[tuple[int, int, int]]] = None,
    sections: Optional[list[dict]] = None,
    fps: float = GUITAR_FPS,
) -> list[dict]:
    """Fuse V5 32-bar Transformer fret/chord/sustain context into 100-fps V1+V2+V3+V4 decoding."""
    from guitar_decoder import decode_guitar_ensemble_probs

    n_f = len(v1234_probs_27)
    fused = v1234_probs_27.copy()
    if len(v5_probs_17) > 0 and len(grid_t) >= len(v5_probs_17) and n_f > 0:
        # Project 1/16 V5 onset, state15, and chord probabilities smoothly (+-35ms window) onto 100-fps tensor
        v5_on = np.zeros(n_f, dtype=np.float32)
        v5_su = np.zeros(n_f, dtype=np.float32)
        v5_st15 = np.zeros((n_f, 15), dtype=np.float32)
        v5_ct3 = np.zeros((n_f, 3), dtype=np.float32)
        half_w = max(2, int(round(0.035 * fps)))
        for k in range(len(v5_probs_17)):
            p17 = v5_probs_17[k]
            f_c = int(round(float(grid_t[k]) * fps))
            if f_c < 0 or f_c >= n_f:
                continue
            f0, f1 = max(0, f_c - half_w), min(n_f, f_c + half_w + 1)
            on_k = float(np.sum(p17[1:16]))
            su_k = float(p17[SUSTAIN_TOKEN])
            st_k = p17[1:16] / max(1e-5, on_k)
            # Single states: 0..4 (len=1); 2-note power/bar: 5..11; 3-note: 12..14
            c1 = float(np.sum(st_k[:5]))
            c2 = float(np.sum(st_k[5:12]))
            c3 = float(np.sum(st_k[12:15]))
            v5_on[f0:f1] = np.maximum(v5_on[f0:f1], on_k)
            v5_su[f0:f1] = np.maximum(v5_su[f0:f1], su_k)
            v5_st15[f0:f1] = np.maximum(v5_st15[f0:f1], st_k[None, :])
            v5_ct3[f0:f1, 0] = np.maximum(v5_ct3[f0:f1, 0], c1)
            v5_ct3[f0:f1, 1] = np.maximum(v5_ct3[f0:f1, 1], c2)
            v5_ct3[f0:f1, 2] = np.maximum(v5_ct3[f0:f1, 2], c3)

        # Blend: leverage V5's superior 32-bar rhythmic onset & sustain phrasing while preserving v1234 chord accuracy
        act = (v5_on > 0.25).astype(np.float32)[:, None]
        fused[:, 0] = 0.78 * fused[:, 0] + 0.22 * v5_on
        fused[:, 1] = 0.70 * fused[:, 1] + 0.30 * np.maximum(v5_su, fused[:, 1])
        fused[:, 5:20] = (1.0 - 0.12 * act) * fused[:, 5:20] + (0.12 * act) * v5_st15

    return decode_guitar_ensemble_probs(
        g_probs_v1,
        fused,
        to_tick=to_tick,
        to_sec=to_sec,
        guitar_mono=guitar_mono,
        beats=beats,
        downbeat_tick=downbeat_tick,
        duration=duration,
        sensitivity=sensitivity,
        res=res,
        onset_th=0.35,
        is_click_grid=is_click_grid,
        bp_notes=bp_notes,
        repeating_sections=repeating_sections,
        sections=sections,
    )


def project_v5_onsets_to_100fps(
    v5_probs_17: np.ndarray,
    grid_t: np.ndarray,
    n_f: int,
    fps: float = GUITAR_FPS,
    half_win_sec: float = 0.030,
) -> np.ndarray:
    """Project 1/16 beat-synced V5 onset probabilities (+-half_win_sec) onto a 100-fps vector."""
    v5_on = np.zeros(n_f, dtype=np.float32)
    if len(v5_probs_17) == 0 or len(grid_t) < len(v5_probs_17) or n_f <= 0:
        return v5_on
    half_w = max(2, int(round(half_win_sec * fps)))
    for k in range(len(v5_probs_17)):
        f_c = int(round(float(grid_t[k]) * fps))
        if 0 <= f_c < n_f:
            on_k = float(np.sum(v5_probs_17[k, 1:16]))
            f0, f1 = max(0, f_c - half_w), min(n_f, f_c + half_w + 1)
            v5_on[f0:f1] = np.maximum(v5_on[f0:f1], on_k)
    return v5_on
