"""Beat grid estimation, smart lead-stem selection, downbeat alignment, and tick/second converters."""
from __future__ import annotations

from bisect import bisect_right
import logging
from typing import Callable

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from config import FPS, HOP_LENGTH, SAMPLE_RATE
from metrics import pick_peaks
from pipeline.audio_io import RES

log = logging.getLogger("pipeline.beat_grid")


def _build_steady_beats(t_0: float, dt_exact: float, duration: float) -> list[float]:
    t_anchor = t_0 % dt_exact
    if t_anchor < 0.015:
        beats = [0.0]
        t = dt_exact
    elif t_anchor < max(0.15, 0.25 * dt_exact):
        beats = [0.0]
        t = t_anchor + dt_exact
    else:
        beats = [0.0]
        t = t_anchor
    while t < duration + 2.0 * dt_exact:
        beats.append(float(round(t, 6)))
        t += dt_exact
    if len(beats) < 2:
        beats = [0.0, dt_exact]
    return beats


def ensure_beats_start_at_zero(
    beats: list[float],
    downbeat_p: int = 0,
    time_sig: int = 4,
) -> tuple[list[float], int]:
    """Guarantee beats[0] == 0.0 (required by render_chart_text Offset=0) without shifting musical beats."""
    ts = max(1, int(time_sig))
    db = int(downbeat_p) % ts
    if not beats:
        return [0.0, 0.5], 0

    arr = [float(b) for b in beats]
    # Drop any negative timestamps while preserving downbeat alignment
    n_neg = 0
    while len(arr) > 2 and arr[0] < -1e-6:
        arr.pop(0)
        n_neg += 1
    if n_neg:
        db = (db - n_neg) % ts

    if arr[0] <= 1e-6:
        arr[0] = 0.0
        return arr, db

    dt0 = float(arr[1] - arr[0]) if len(arr) >= 2 and (arr[1] - arr[0]) > 0.05 else 0.5
    # If beats[0] is more than a full beat past 0.0, step backward by dt0 first
    while arr[0] - dt0 > 0.015:
        arr.insert(0, float(round(arr[0] - dt0, 6)))
        db = (db + 1) % ts

    if arr[0] <= 0.015:
        arr[0] = 0.0
    elif arr[0] < max(0.15, 0.25 * dt0):
        # Absorb tiny lead-in into beat 0->1 so beats[1:] keep exact timestamps without >400 BPM spike
        arr[0] = 0.0
    else:
        # Insert a clean lead-in beat [0.0 -> arr[0]]; tick 192 lands at original arr[0] with 0 ms error
        arr.insert(0, 0.0)
        db = (db + 1) % ts

    return arr, db


def canonicalize_sync_track(
    beats: list[float],
    res: int = RES,
    time_sig: int = 4,
    downbeat_p: int = 0,
) -> tuple[list[float], list[str]]:
    """Build strictly-sorted Clone Hero [SyncTrack] lines (B before TS at identical ticks) AND
    integrate exact `sync_beats` from those rounded milli-BPM values so `to_tick`/`to_sec` has
    0.000 ms divergence from Clone Hero / YARG / Moonscraper."""
    ts = max(1, int(time_sig))
    arr, db = ensure_beats_start_at_zero(beats, downbeat_p=downbeat_p, time_sig=ts)
    # If beat 0->1 is shorter than 350 BPM (~0.1714s), drop the tiny lead-in anchor so BPM stays legal
    while len(arr) >= 3 and (arr[1] - arr[0]) < 0.172:
        arr.pop(1)
        db = (db - 1) % ts
    if len(arr) < 2:
        arr = [0.0, 0.5]
        db = 0

    bpm_events: list[tuple[int, int]] = []
    sync_beats: list[float] = [0.0]
    cur_sec = 0.0
    prev_milli: int | None = None
    for i in range(len(arr) - 1):
        # Target arr[i+1] from actual integrated cur_sec so rounding never accumulates drift!
        dt_target = float(arr[i + 1]) - cur_sec
        if dt_target < 0.1715:
            dt_target = max(0.1715, float(arr[i + 1] - arr[i]))
        elif dt_target > 2.0:
            dt_target = 2.0
        bpm_milli = max(30_000, min(350_000, int(round((60.0 / dt_target) * 1000.0))))
        if bpm_milli != prev_milli:
            bpm_events.append((i * res, bpm_milli))
            prev_milli = bpm_milli
        dt_actual = 60_000.0 / float(bpm_milli)
        cur_sec += dt_actual
        sync_beats.append(cur_sec)

    # Strictly sorted [SyncTrack]: ascending tick, with B (0) ALWAYS before TS (1) at the same tick!
    events: list[tuple[int, int, str]] = [(tk, 0, f"{tk} = B {bm}") for tk, bm in bpm_events]
    if db > 0 and db < ts and len(sync_beats) > db:
        events.append((0, 1, f"0 = TS {db}"))
        events.append((db * res, 1, f"{db * res} = TS {ts}"))
    else:
        events.append((0, 1, f"0 = TS {ts}"))
    events.sort(key=lambda x: (x[0], x[1]))
    return sync_beats, [line for _, _, line in events]


def _best_phase_for_dt(env: np.ndarray, dt_exact: float, duration: float, fps: float) -> float:
    if len(env) == 0:
        return 0.0
    phases = np.linspace(0.0, dt_exact, 100, endpoint=False)
    best_phi = 0.0
    best_score = -1.0
    n_beats = max(1, int(duration / dt_exact))
    ks = np.arange(n_beats, dtype=np.float64)
    for phi in phases:
        frames = np.round((phi + ks * dt_exact) * fps).astype(np.int64)
        frames = frames[(frames >= 0) & (frames < len(env))]
        if len(frames):
            sc = float(env[frames].sum())
            if sc > best_score:
                best_score = sc
                best_phi = float(phi)
    return best_phi


def _build_elastic_bar_beats(
    beat_times: np.ndarray,
    env: np.ndarray,
    duration: float,
    fps: float,
) -> tuple[list[float], float]:
    """Convert raw tracker beats into a drift-free, 4-beat bar-anchored elastic tempo map."""
    med_dt = float(np.median(np.diff(beat_times)))
    med_dt = float(np.clip(med_dt, 60.0 / 185.0, 60.0 / 70.0))

    # 1. Clean beat_times into uniformly spaced 1-beat steps (no skipped or split beats)
    cleaned: list[float] = [float(beat_times[0])]
    for raw_b in beat_times[1:]:
        b = float(raw_b)
        loc_dt = float(np.median(np.diff(cleaned[-9:]))) if len(cleaned) >= 4 else med_dt
        loc_dt = float(np.clip(loc_dt, 0.7 * med_dt, 1.4 * med_dt))
        gap = b - cleaned[-1]
        if gap < 0.6 * loc_dt:
            if len(env) > 0:
                f_old = min(len(env) - 1, max(0, int(round(cleaned[-1] * fps))))
                f_new = min(len(env) - 1, max(0, int(round(b * fps))))
                if env[f_new] > env[f_old] and (len(cleaned) < 2 or b - cleaned[-2] >= 0.7 * loc_dt):
                    cleaned[-1] = b
            continue
        if gap > 1.5 * loc_dt:
            n_steps = max(2, int(round(gap / loc_dt)))
            prev_b = cleaned[-1]
            for s in range(1, n_steps):
                cleaned.append(prev_b + gap * (s / n_steps))
        cleaned.append(b)

    m = len(cleaned)
    med_dt = float(np.clip(np.median(np.diff(cleaned)), 60.0 / 185.0, 60.0 / 70.0))
    if m < 5:
        return _build_steady_beats(cleaned[0], med_dt, duration), float(60.0 / med_dt)

    # 2. Local weighted linear regression at every 4-beat bar boundary
    arr = np.asarray(cleaned, dtype=np.float64)
    anchor_ks = list(range(0, m, 4))
    if anchor_ks[-1] != m - 1:
        anchor_ks.append(m - 1)

    anchors: list[tuple[int, float]] = []
    for km in anchor_ks:
        lo = max(0, km - 4)
        hi = min(m, km + 5)
        ks_win = np.arange(lo, hi, dtype=np.float64)
        ts_win = arr[lo:hi]
        if len(ks_win) >= 2:
            w = np.maximum(0.3, 1.0 - 0.15 * np.abs(ks_win - km))
            slope, intercept = np.polyfit(ks_win, ts_win, 1, w=w)
            t_m = float(slope * km + intercept)
        else:
            t_m = float(arr[km])
        anchors.append((km, t_m))

    # 3. Clamp per-bar beat duration & interpolate linear beats per bar (<= 1 BPM marker per bar)
    dt_min = max(0.25, 0.72 * med_dt)
    dt_max = min(1.05, 1.35 * med_dt)
    body: list[float] = [anchors[0][1]]
    for idx in range(len(anchors) - 1):
        ka, _ = anchors[idx]
        kb, tb_raw = anchors[idx + 1]
        ta = body[-1]
        dk = kb - ka
        tb = float(np.clip(tb_raw, ta + dk * dt_min, ta + dk * dt_max))
        dt_bar = (tb - ta) / dk
        for s in range(1, dk + 1):
            body.append(ta + s * dt_bar)

    # 4. Extend backwards to 0.0 cleanly (avoiding extreme BPM0 spikes) and forwards past duration
    dt0 = max(dt_min, min(dt_max, body[1] - body[0]))
    first = body[0]
    while first - dt0 > 0.025:
        first -= dt0
        body.insert(0, first)

    if body[0] < 0.025:
        body[0] = 0.0
    elif body[0] < 0.15:
        hi_pre = max(1, int(round((body[0] - 0.02) * fps)))
        has_strong_pre = len(env) > hi_pre and float(np.max(env[:hi_pre])) >= 0.50
        if not has_strong_pre:
            body[0] = 0.0
        else:
            body.insert(0, 0.0)
    else:
        body.insert(0, 0.0)

    dt_last = max(dt_min, min(dt_max, body[-1] - body[-2]))
    while body[-1] < duration + med_dt:
        body.append(body[-1] + dt_last)

    diffs_clean = np.diff(arr)
    primary_bpm = 60.0 / float(np.median(diffs_clean)) if len(diffs_clean) else (60.0 / med_dt)
    return body, float(primary_bpm)


def estimate_beat_grid(
    probs: np.ndarray,
    drums_mono: np.ndarray,
    duration: float,
    fps: float = FPS,
    bpm_override: float | None = None,
    full_mix_mono: np.ndarray | None = None,
) -> tuple[list[float], float]:
    """Estimate a drift-free Kick+Snare anchored beat grid [0.0, ...] and primary BPM."""
    if len(probs) > 0:
        env = (1.0 * probs[:, 0] + 1.0 * probs[:, 1] + 0.25 * probs[:, 2]).astype(np.float32)
    else:
        env = np.zeros(0, dtype=np.float32)

    if full_mix_mono is not None and len(full_mix_mono) > 0:
        mix_env = librosa.onset.onset_strength(y=full_mix_mono, sr=SAMPLE_RATE, hop_length=HOP_LENGTH).astype(np.float32)
        if len(mix_env) > 0:
            scale = float(np.percentile(mix_env, 95)) or 1.0
            mix_env = np.clip(mix_env / scale, 0.0, 2.0)
            if len(env) == 0:
                env = mix_env
            else:
                m = min(len(env), len(mix_env))
                win = max(1, int(round(1.0 * fps)))
                local_drum = np.convolve(env[:m], np.ones(win, dtype=np.float32) / win, mode="same")
                weights = np.where(local_drum < 0.04, np.float32(0.35), np.float32(0.15))
                env[:m] = env[:m] + weights * mix_env[:m]

    if len(env) < 10 or float(env.sum()) < 2.0:
        env = librosa.onset.onset_strength(y=drums_mono, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)

    if bpm_override is not None and 40.0 <= float(bpm_override) <= 300.0:
        bpm = float(bpm_override)
        dt_exact = 60.0 / bpm
        phi = _best_phase_for_dt(env, dt_exact, duration, fps)
        return _build_steady_beats(phi, dt_exact, duration), bpm

    # Backbeat-aware autocorrelation estimate for start_bpm (avoids 3:2 metric confusion near 120 BPM)
    start_bpm = 120.0
    if len(env) > int(4.0 * fps):
        e = env.astype(np.float64) - float(env.mean())
        n_fft_acf = 1 << int(np.ceil(np.log2(len(e) * 2)))
        spec = np.fft.rfft(e, n=n_fft_acf)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft_acf)[: len(e)]
        if acf[0] > 0:
            acf = acf / acf[0]
        if len(probs) == len(env):
            s = probs[:, 1].astype(np.float64) - float(probs[:, 1].mean())
            sp_s = np.fft.rfft(s, n=n_fft_acf)
            acf_s = np.fft.irfft(sp_s * np.conj(sp_s), n=n_fft_acf)[: len(s)]
            if acf_s[0] > 0:
                acf_s = acf_s / acf_s[0]
        else:
            acf_s = acf

        best_sc = -1e9
        for cand in np.arange(72.0, 186.0, 0.5):
            lag = 60.0 * fps / cand
            l1 = int(round(lag))
            l2 = int(round(2.0 * lag))
            l4 = int(round(4.0 * lag))
            l15 = int(round(1.5 * lag))
            if l4 >= len(acf):
                continue
            sc = (
                0.7 * acf[l1]
                + 1.1 * acf[l2]
                + 0.9 * acf[l4]
                + 0.7 * acf_s[l2]
                - 0.45 * acf[l15]
            ) * (1.0 - 0.08 * abs(np.log2(cand / 118.0)))
            if sc > best_sc:
                best_sc = sc
                start_bpm = float(cand)

    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=env,
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        start_bpm=start_bpm,
        tightness=100,
        trim=False,
    )
    bpm = float(np.atleast_1d(tempo_raw)[0]) if np.size(tempo_raw) else 120.0
    if bpm <= 0:
        bpm = 120.0
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 185.0:
        bpm /= 2.0

    beat_times = np.asarray(beat_frames, dtype=np.float64) / fps
    beat_times = beat_times[(beat_times >= 0.0) & (beat_times <= duration + 1.0)]

    if len(beat_times) >= 6:
        # Fold extreme beat rates into [70, 185] BPM
        dt_min_bpm, dt_max_bpm = 60.0 / 185.0, 60.0 / 70.0
        while len(beat_times) >= 2 and float(np.median(np.diff(beat_times))) > dt_max_bpm:
            mids = 0.5 * (beat_times[:-1] + beat_times[1:])
            beat_times = np.sort(np.concatenate([beat_times, mids]))
        while len(beat_times) >= 12 and float(np.median(np.diff(beat_times))) < dt_min_bpm:
            even_b = beat_times[::2]
            odd_b = beat_times[1::2]
            fe = np.clip(np.round(even_b * fps).astype(np.int64), 0, max(0, len(env) - 1))
            fo = np.clip(np.round(odd_b * fps).astype(np.int64), 0, max(0, len(env) - 1))
            beat_times = even_b if (len(env) == 0 or float(env[fe].mean()) >= float(env[fo].mean())) else odd_b

        # Kick + Snare Micro-Anchoring (+-35 ms)
        if len(probs) > 0:
            ks_env = np.maximum(probs[:, 0], probs[:, 1])
            ks_peaks = pick_peaks(ks_env, 0.45, 5, fps=fps)
            if len(ks_peaks) > 0:
                idxs = np.searchsorted(ks_peaks, beat_times)
                for i in range(len(beat_times)):
                    b = float(beat_times[i])
                    best_p = None
                    best_d = 0.036
                    for c_i in (idxs[i] - 1, idxs[i]):
                        if 0 <= c_i < len(ks_peaks):
                            d = abs(float(ks_peaks[c_i]) - b)
                            if d < best_d:
                                best_d = d
                                best_p = float(ks_peaks[c_i])
                    if best_p is not None:
                        beat_times[i] = 0.7 * best_p + 0.3 * b
                beat_times.sort()

        med_dt = float(np.median(np.diff(beat_times)))
        if med_dt > 0.15:
            k = np.round((beat_times - beat_times[0]) / med_dt)
            if k[-1] >= 4:
                slope, intercept = np.polyfit(k, beat_times, 1)
                resid_all = np.abs(beat_times - (intercept + slope * k))
                inliers = resid_all <= 0.06
                if int(inliers.sum()) >= max(4, len(beat_times) // 2) and np.ptp(k[inliers]) >= 4:
                    slope, intercept = np.polyfit(k[inliers], beat_times[inliers], 1)
                resid_all = np.abs(beat_times - (intercept + slope * k))
                rms_resid = float(np.sqrt(np.mean(resid_all ** 2)))
                p95_resid = float(np.percentile(resid_all, 95))

                # Strictly lock constant BPM only for genuine click-tracked recordings
                if rms_resid < 0.012 and p95_resid < 0.022 and slope > 0.15:
                    dt_exact = float(slope)
                    while 60.0 / dt_exact < 70.0:
                        dt_exact /= 2.0
                    while 60.0 / dt_exact > 185.0:
                        dt_exact *= 2.0
                    bpm_exact = 60.0 / dt_exact
                    phi0 = float(intercept % dt_exact)
                    phi1 = float((intercept + 0.5 * dt_exact) % dt_exact)
                    s0 = float(env[np.clip(np.round((phi0 + np.arange(max(1, int(duration / dt_exact))) * dt_exact) * fps).astype(int), 0, len(env) - 1)].sum())
                    s1 = float(env[np.clip(np.round((phi1 + np.arange(max(1, int(duration / dt_exact))) * dt_exact) * fps).astype(int), 0, len(env) - 1)].sum())
                    best_phi = phi0 if s0 >= s1 else phi1
                    return _build_steady_beats(best_phi, dt_exact, duration), float(bpm_exact)

            return _build_elastic_bar_beats(beat_times, env, duration, fps)

    step = 60.0 / bpm
    phi = _best_phase_for_dt(env, step, duration, fps)
    return _build_steady_beats(phi, step, duration), float(bpm)


def build_smart_lead_stem(
    stems: dict[str, np.ndarray],
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an adaptive per-frame lead track mixing guitar + piano + synths whenever keys lead."""
    g = stems.get("guitar")
    p = stems.get("piano")
    o = stems.get("other")
    if g is None:
        lead = (o if o is not None else p).astype(np.float32)
        backing = np.zeros_like(lead)
        for k, arr in stems.items():
            if k not in ("drums", "other" if o is not None else "piano"):
                backing += arr
        return lead, backing.astype(np.float32)

    n = g.shape[1]
    if p is None:
        p = np.zeros_like(g)
    if o is None:
        o = np.zeros_like(g)

    hop = HOP_LENGTH
    n_frames = n // hop
    if n_frames < 4:
        backing = np.zeros_like(g)
        for k, arr in stems.items():
            if k not in ("drums", "guitar"):
                backing += arr
        return g.astype(np.float32), backing.astype(np.float32)

    def _env_100(arr: np.ndarray) -> np.ndarray:
        m = arr.mean(axis=0)[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(m * m, axis=1) + 1e-12).astype(np.float32)
        return uniform_filter1d(rms, size=65, mode="nearest")

    eg, ep, eo = _env_100(g), _env_100(p), _env_100(o)

    wp = np.clip((ep / (eg + 0.015) - 0.72) / 0.50, 0.0, 1.0)
    wp = np.maximum(wp, np.where((eg < 0.035) & (ep > 0.012), 1.0, 0.0))
    wo = np.clip((eo / (eg + 0.020) - 0.90) / 0.60, 0.0, 0.95)
    wo = np.maximum(wo, np.where((eg < 0.025) & (eo > 0.025), 1.0, 0.0))
    wg = np.clip((eg - 0.004) / 0.010, 0.0, 1.0)

    wg = uniform_filter1d(wg.astype(np.float32), size=45, mode="nearest")
    wp = uniform_filter1d(wp.astype(np.float32), size=45, mode="nearest")
    wo = uniform_filter1d(wo.astype(np.float32), size=45, mode="nearest")

    xs = np.linspace(0, n_frames - 1, n, dtype=np.float32)
    idx = np.arange(n_frames, dtype=np.float32)
    wg_s = np.interp(xs, idx, wg).astype(np.float32)
    wp_s = np.interp(xs, idx, wp).astype(np.float32)
    wo_s = np.interp(xs, idx, wo).astype(np.float32)

    lead = (g * wg_s[None, :] + p * wp_s[None, :] + o * wo_s[None, :]).astype(np.float32)
    backing = np.zeros_like(lead)
    for k, arr in stems.items():
        if k != "drums":
            backing += arr
    backing = (backing - lead).astype(np.float32)
    return lead, backing


def estimate_smart_beat_grid(
    probs: np.ndarray,
    drums_mono: np.ndarray,
    lead_mono: np.ndarray,
    duration: float,
    bpm_override: float | None = None,
    full_mix_mono: np.ndarray | None = None,
    fps: float = FPS,
) -> tuple[list[float], float, bool]:
    """Detect genuine click-track studio grids (anchoring drumless intros) vs elastic live tempos."""
    beats_el, bpm_el = estimate_beat_grid(
        probs, drums_mono, duration, bpm_override=bpm_override, full_mix_mono=full_mix_mono, fps=fps
    )
    if bpm_override is not None and 40.0 <= float(bpm_override) <= 300.0:
        return beats_el, bpm_el, True
    if len(probs) < int(4.0 * fps) or len(beats_el) < 8:
        return beats_el, bpm_el, False

    ks_env = np.maximum(probs[:, 0], probs[:, 1]).astype(np.float32)
    l_env = librosa.onset.onset_strength(y=lead_mono, sr=SAMPLE_RATE, hop_length=HOP_LENGTH).astype(np.float32)
    if len(l_env) == 0:
        return beats_el, bpm_el, False
    l_env = l_env / (float(np.percentile(l_env, 98)) + 1e-6)
    m = min(len(ks_env), len(l_env))
    d_act = uniform_filter1d((ks_env[:m] > 0.35).astype(np.float32), size=200, mode="nearest")
    comb_env = np.where(d_act > 0.02, ks_env[:m], 0.7 * np.clip(l_env[:m], 0.0, 1.5))

    pks = pick_peaks(comb_env, 0.38, min_gap_frames=20, fps=fps)
    if len(pks) < 16:
        return beats_el, bpm_el, False

    med_bpm = float(
        np.median([60.0 / max(1e-3, beats_el[i + 1] - beats_el[i]) for i in range(len(beats_el) - 1)])
    )
    best_score, best_bpm, best_t0 = -1.0, med_bpm, 0.0
    for step_b, span, center in ((0.05, 2.5, med_bpm), (0.005, 0.12, None)):
        c = best_bpm if center is None else center
        for cand_bpm in np.arange(c - span, c + span + 1e-9, step_b):
            period = 60.0 / float(cand_bpm)
            ang = 2.0 * np.pi * (pks / period)
            t0 = (np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) / (2.0 * np.pi)) * period
            if t0 < 0:
                t0 += period
            rem = np.abs(((pks - t0 + 0.5 * period) % period) - 0.5 * period)
            rem8 = np.abs(((pks - t0 + 0.25 * period) % (0.5 * period)) - 0.25 * period)
            sc = float(np.mean(np.exp(-0.5 * (rem / 0.018) ** 2) + 0.35 * np.exp(-0.5 * (rem8 / 0.015) ** 2)))
            if sc > best_score:
                best_score, best_bpm, best_t0 = sc, float(cand_bpm), float(t0)

    period = 60.0 / best_bpm
    strong_d = pick_peaks(ks_env, 0.50, min_gap_frames=22, fps=fps)
    eval_pks = strong_d if len(strong_d) >= 20 else pks
    rem_beat = np.abs(((eval_pks - best_t0 + 0.25 * period) % (0.5 * period)) - 0.25 * period)
    med_err = float(np.median(rem_beat))
    p80_err = float(np.percentile(rem_beat, 80))
    if med_err <= 0.015 and p80_err <= 0.024 and float(np.percentile(rem_beat, 90)) <= 0.030:
        return _build_steady_beats(best_t0, period, duration), best_bpm, True

    return beats_el, bpm_el, False


def _beat_grid_alignment_err(beats_list: list[float], probs: np.ndarray, fps: float = FPS) -> float:
    """Measure median alignment error (sec) of kick/snare peaks against a beat/8th grid."""
    if len(beats_list) < 8 or len(probs) < 10:
        return 1.0
    ks = pick_peaks(np.maximum(probs[:, 0], probs[:, 1]), 0.45, 5, fps=fps)
    if len(ks) < 12:
        return 1.0
    b_arr = np.asarray(beats_list, dtype=np.float64)
    # Include eighth-note midpoints for fair comparison on syncopated grooves
    mids = 0.5 * (b_arr[:-1] + b_arr[1:])
    grid = np.sort(np.concatenate([b_arr, mids]))
    idx = np.clip(np.searchsorted(grid, ks), 1, len(grid) - 1)
    d_l = np.abs(ks - grid[idx - 1])
    d_r = np.abs(grid[idx] - ks)
    return float(np.median(np.minimum(d_l, d_r)))


def _align_downbeat(beats: list[float], probs: np.ndarray, fps: float = FPS) -> int:
    """Choose best downbeat phase (0..3) so measure lines match kick+crash on beat 1 and snare on 2&4."""
    if len(beats) < 8 or len(probs) < 10:
        return 0
    nf = len(probs)
    rad3 = max(1, int(round(0.030 * fps)))
    rad4 = max(1, int(round(0.040 * fps)))

    beat_kick = np.zeros(len(beats), dtype=np.float32)
    beat_snare = np.zeros(len(beats), dtype=np.float32)
    beat_crash = np.zeros(len(beats), dtype=np.float32)
    for k, b in enumerate(beats):
        f = int(round(b * fps))
        if f < 0 or f >= nf:
            continue
        k0, k1 = max(0, f - rad3), min(nf, f + rad3 + 1)
        c0, c1 = max(0, f - rad4), min(nf, f + rad4 + 1)
        beat_kick[k] = float(np.max(probs[k0:k1, 0]))
        beat_snare[k] = float(np.max(probs[k0:k1, 1]))
        beat_crash[k] = float(np.max(probs[c0:c1, 6]))

    best_p, best_sc = 0, -1e9
    for p in range(4):
        sc = 0.0
        for k in range(p, len(beats) - 3, 4):
            sc += beat_kick[k] + 1.5 * beat_crash[k] - 0.4 * beat_snare[k]
            sc += 0.9 * (beat_snare[k + 1] + beat_snare[k + 3])
        if sc > best_sc:
            best_sc = sc
            best_p = p
    return best_p


def make_tick_converter(beats: list[float], res: int = RES) -> Callable[[float], float]:
    """Return function mapping seconds -> fractional chart ticks consistent with [SyncTrack]."""
    arr = np.asarray(beats, dtype=np.float64)

    def to_tick(sec: float) -> float:
        if sec <= 0.0:
            return 0.0
        idx = bisect_right(arr, sec) - 1
        idx = max(0, min(len(arr) - 2, idx))
        dt = max(1e-4, float(arr[idx + 1] - arr[idx]))
        return (idx + (sec - float(arr[idx])) / dt) * res

    return to_tick


def make_sec_converter(beats: list[float], res: int = RES) -> Callable[[float], float]:
    """Return function mapping chart ticks -> seconds consistent with [SyncTrack]."""
    arr = np.asarray(beats, dtype=np.float64)

    def to_sec(tick: float) -> float:
        if tick <= 0.0 or len(arr) < 2:
            return 0.0
        beat = tick / res
        idx = min(len(arr) - 2, max(0, int(beat)))
        return float(arr[idx] + (beat - idx) * max(1e-4, arr[idx + 1] - arr[idx]))

    return to_sec


