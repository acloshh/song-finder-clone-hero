"""Phase 3 verification tests: Pro Drums V12 clean 2-model pipeline, bleed/SpecAugment/tom pitch-shift,
Asymmetric/Focal Loss, tom & fast-song (>165 BPM) sampler, per-class Temperature Scaling, and dynamic MIN_GAP_FRAMES.

Runs fast on CPU with zero long training.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


def test_code_hygiene_phase3() -> None:
    targets = [
        ML_DIR / "drums_v12_core.py",
        ML_DIR / "metrics.py",
        ML_DIR / "drums_conformer_v11.py",
        ML_DIR / "drum_onset_refiner_v11.py",
        ML_DIR / "pipeline" / "drums_pipeline.py",
    ]
    win_pat = re.compile(r"""(['"])[A-Za-z]:\\|ffmpeg\.exe""", re.IGNORECASE)
    silent_pat = re.compile(r"except\s+Exception[^:]*:\s*\n\s*pass\b")
    for fp in targets:
        assert fp.is_file(), f"Missing Phase 3 file: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not win_pat.search(txt), f"Hardcoded Windows path/exe found in {fp}"
        assert not silent_pat.search(txt), f"Silent except Exception: pass found in {fp}"


def test_v12_clean_pipeline_prunes_legacy_models() -> None:
    from drum_onset_refiner_v11 import DrumOnsetRefinerV11
    from drums_conformer_v11 import DrumsConformerV11
    from pipeline.drums_pipeline import V12_DRUM_THRESHOLDS, infer_pro_drums_probs

    class _PoisonLegacySession:
        def __init__(self, name: str):
            self._name = name

        def __getattr__(self, item: str):
            raise AssertionError(f"Legacy model {self._name!r} must NOT be touched in v12_clean (accessed {item!r})")

    torch.manual_seed(123)
    rng = np.random.default_rng(123)
    # 1.2 seconds of synthetic stereo drums + DrumSep parts at 44.1 kHz
    n_samp = int(44100 * 1.2)
    drums_stereo = (rng.standard_normal((2, n_samp)) * 0.12).astype(np.float32)
    ds_parts = {
        k: (rng.standard_normal((2, n_samp)) * 0.04).astype(np.float32)
        for k in ("kick", "snare", "toms", "hh", "ride", "crash")
    }

    conformer = DrumsConformerV11(d_model=64, n_layers=1, n_heads=4, ffn_dim=128, dropout=0.0).eval()
    refiner = DrumOnsetRefinerV11(dropout=0.0).eval()

    extras_t1: dict = {}
    probs_t1, ths, ds_used, mode = infer_pro_drums_probs(
        drums_stereo,
        sess=_PoisonLegacySession("drums_pro_v1"),
        meta={"thresholds": [0.5] * 8},
        drums_v4_sess=_PoisonLegacySession("drums_pro_v4"),
        drums_v4_meta={"thresholds": [0.5] * 8},
        drums_v5_sess=_PoisonLegacySession("drums_pro_v5"),
        drums_v7_sess=_PoisonLegacySession("drums_pro_v7"),
        drums_v8_sess=_PoisonLegacySession("drums_pro_v8"),
        tom_cqt_sess=_PoisonLegacySession("TomCQTNetV8"),
        drum_refiner_v10_sess=_PoisonLegacySession("DrumOnsetRefinerV10"),
        drum_refiner_v11_sess=refiner,
        use_drumsep=False,
        use_strum_drums=True,  # must be ignored in v12_clean
        strum_device="cpu",
        drums_mode="v12_clean",
        extras_out=extras_t1,
        conformer_model=conformer,
        v12_temperatures=[1.0] * 8,
        ds_parts_override=ds_parts,
    )

    assert mode == "v12_clean"
    assert ds_used is True
    assert len(ths) == 8 and ths == V12_DRUM_THRESHOLDS
    assert probs_t1.ndim == 2 and probs_t1.shape[1] == 8 and probs_t1.shape[0] > 100
    assert np.isfinite(probs_t1).all()
    assert float(probs_t1.min()) >= 0.0 and float(probs_t1.max()) <= 1.0
    assert extras_t1["v12_clean"] is True
    assert extras_t1["conformer_v12_used"] is True
    assert extras_t1["refiner_v11_used"] is True
    assert extras_t1["strum_used"] is False
    assert extras_t1["tom_cqt_used"] is False
    assert extras_t1["refiner_v10_used"] is False
    assert extras_t1["legacy_models_used"] == []

    # Verify Temperature Scaling alters Stage-1 probabilities before Stage-2 Refiner
    extras_t2: dict = {}
    probs_t2, _, _, _ = infer_pro_drums_probs(
        drums_stereo,
        drum_refiner_v11_sess=refiner,
        use_drumsep=False,
        strum_device="cpu",
        drums_mode="v12_clean",
        extras_out=extras_t2,
        conformer_model=conformer,
        v12_temperatures=[3.0] * 8,
        ds_parts_override=ds_parts,
    )
    assert not np.allclose(probs_t1, probs_t2, atol=1e-4), "Temperature scaling did not affect v12_clean output"
    assert extras_t2["temperatures"] == [3.0] * 8


def test_forward_backward_one_batch_conformer_and_refiner() -> None:
    from drum_onset_refiner_v11 import CQT_BINS, CQT_IN_CH, CTX_DIM, MEL_POOLED_BINS, WIN_FRAMES, DrumOnsetRefinerV11
    from drums_conformer_v11 import DrumsConformerV11
    from drums_v12_core import AsymmetricDrumLoss, DrumsV12MultiTaskLoss, FocalDrumLoss

    torch.manual_seed(77)

    # 1. DrumsConformerV11 forward + backward (1 batch, CPU)
    B, T = 2, 128
    conformer = DrumsConformerV11(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, dropout=0.1)
    opt_c = torch.optim.AdamW(conformer.parameters(), lr=1e-3)
    loss_fn = DrumsV12MultiTaskLoss(mode="asl+focal")

    f7 = torch.randn(B, 7, 128, T)
    cqt3 = torch.randn(B, 3, 96, T)
    has_cqt = torch.ones(B)
    y_hard = torch.zeros(B, T, 8)
    for b in range(B):
        for t in (16, 32, 48, 64, 80, 96):
            y_hard[b, t, (t // 16) % 8] = 1.0
    y_soft = y_hard.clone()

    opt_c.zero_grad()
    out = conformer(f7, cqt3, has_cqt=has_cqt)
    assert out["mc_onset_logits"].shape == (B, T, 8)
    assert out["onset_logits"].shape == (B, T, 1)
    assert out["class_logits"].shape == (B, T, 8)
    loss_dict = loss_fn(out, y_soft, y_hard)
    loss = loss_dict["loss"]
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    w_before = conformer.mc_head[1].weight.detach().clone()
    loss.backward()
    grads_present = sum(1 for p in conformer.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grads_present > 20
    opt_c.step()
    assert not torch.allclose(w_before, conformer.mc_head[1].weight.detach())

    # Verify set_class_temperatures & apply_temperature mode
    conformer.eval()
    conformer.set_class_temperatures([1.5, 1.2, 0.9, 2.0, 1.1, 1.8, 1.0, 2.2])
    with torch.no_grad():
        out_raw = conformer(f7, cqt3, apply_temperature=False)
        out_cal = conformer(f7, cqt3, apply_temperature=True)
    assert not torch.allclose(out_raw["mc_onset_probs"], out_cal["mc_onset_probs"])

    # 2. DrumOnsetRefinerV11 forward + backward (1 batch, CPU) with ASL & Focal
    refiner = DrumOnsetRefinerV11(dropout=0.1)
    opt_r = torch.optim.AdamW(refiner.parameters(), lr=1e-3)
    asl = AsymmetricDrumLoss()
    focal = FocalDrumLoss()

    N = 8
    mel_p = torch.randn(N, 7, WIN_FRAMES, MEL_POOLED_BINS)
    cqt_p = torch.randn(N, CQT_IN_CH, WIN_FRAMES, CQT_BINS)
    ctx = torch.randn(N, CTX_DIM)
    y_ref = torch.zeros(N, 8)
    for i in range(N):
        y_ref[i, i % 8] = 1.0

    opt_r.zero_grad()
    r_logits = refiner(mel_p, cqt_p, ctx)
    assert r_logits.shape == (N, 8)
    r_loss = 0.6 * asl(r_logits, y_ref) + 0.4 * focal(r_logits, y_ref)
    assert torch.isfinite(r_loss) and float(r_loss.item()) > 0.0
    r_before = refiner.head[-1].weight.detach().clone()
    r_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in refiner.parameters() if p.requires_grad)
    opt_r.step()
    assert not torch.allclose(r_before, refiner.head[-1].weight.detach())


def test_bleed_specaugment_tom_pitch_and_sampler() -> None:
    from drums_v12_core import (
        BLEED_RATIO_RANGE,
        DrumsV12Dataset,
        apply_mild_tom_pitch_shift,
        apply_soft_spec_augment,
        build_drums_v12_sampler,
        compute_segment_sampling_weights,
        inject_synthetic_bleed_features,
        inject_synthetic_bleed_waveform,
    )

    rng = np.random.default_rng(2026)

    # 1. Waveform bleed injection (5%-18% with random EQ)
    t_ax = np.linspace(0.0, 1.0, 44100, dtype=np.float32)
    drums_st = np.stack([0.25 * np.sin(2 * np.pi * 60.0 * t_ax), 0.25 * np.sin(2 * np.pi * 60.0 * t_ax)], axis=0)
    guitar_st = np.stack([0.30 * np.sin(2 * np.pi * 440.0 * t_ax), 0.30 * np.sin(2 * np.pi * 660.0 * t_ax)], axis=0)

    ratios = []
    for _ in range(12):
        mixed, info = inject_synthetic_bleed_waveform(drums_st, guitar_st, rng=rng, return_info=True)
        assert mixed.shape == drums_st.shape
        assert np.isfinite(mixed).all() and float(np.max(np.abs(mixed))) <= 0.991
        assert BLEED_RATIO_RANGE[0] <= info["ratio"] <= BLEED_RATIO_RANGE[1]
        assert not np.allclose(mixed, drums_st)
        ratios.append(info["ratio"])
    assert max(ratios) - min(ratios) > 0.02

    # 2. Feature-domain bleed injection (7-ch Log-Mel)
    f7 = rng.uniform(-6.0, -1.0, size=(7, 128, 160)).astype(np.float32)
    bleed_mel = rng.uniform(-5.0, -0.5, size=(128, 200)).astype(np.float32)
    f7_b, b_info = inject_synthetic_bleed_features(f7, bleed_mel, rng=rng, return_info=True)
    assert f7_b.shape == f7.shape and np.isfinite(f7_b).all()
    assert BLEED_RATIO_RANGE[0] <= b_info["ratio"] <= BLEED_RATIO_RANGE[1]
    assert float(f7_b[0].mean()) > float(f7[0].mean())  # adding positive bleed power increases log-mel energy

    # 3. Soft SpecAugment
    cqt3 = rng.uniform(0.0, 2.0, size=(3, 96, 160)).astype(np.float32)
    f7_s, cqt_s = apply_soft_spec_augment(f7, cqt3, freq_mask_prob=1.0, time_mask_prob=1.0, rng=rng)
    assert f7_s.shape == f7.shape and cqt_s is not None and cqt_s.shape == cqt3.shape
    assert np.isfinite(f7_s).all() and np.isfinite(cqt_s).all()
    assert not np.allclose(f7_s, f7)

    # 4. Mild tom pitch shift (modifies tom CQT ch0 & f7[3], leaves kick/snare intact)
    f7_p, cqt_p, semi = apply_mild_tom_pitch_shift(f7, cqt3, max_semitones=1.0, prob=1.0, rng=rng, return_shift=True)
    assert abs(semi) <= 1.0 and abs(semi) >= 0.15
    assert not np.allclose(cqt_p[0], cqt3[0])
    assert np.allclose(cqt_p[1], cqt3[1]) and np.allclose(cqt_p[2], cqt3[2])
    assert not np.allclose(f7_p[3], f7[3])
    assert np.allclose(f7_p[1], f7[1]) and np.allclose(f7_p[2], f7[2])

    # 5. Oversampling sampler for toms + fast songs (>165 BPM)
    segments = [
        {"id": "slow_plain", "bpm": 110.0, "drum_counts": {"kick": 50, "snare": 40, "tom1": 0, "tom2": 0, "floor_tom": 0}},
        {"id": "slow_toms", "bpm": 115.0, "drum_counts": {"kick": 40, "snare": 30, "tom1": 8, "tom2": 6, "floor_tom": 0}},
        {"id": "slow_ft", "bpm": 120.0, "drum_counts": {"kick": 40, "snare": 30, "tom1": 4, "tom2": 4, "floor_tom": 10}},
        {"id": "fast_plain", "bpm": 185.0, "drum_counts": {"kick": 80, "snare": 60, "tom1": 0, "tom2": 0, "floor_tom": 0}},
        {"id": "fast_ft", "bpm": 195.0, "drum_counts": {"kick": 80, "snare": 60, "tom1": 6, "tom2": 6, "floor_tom": 12}},
    ]
    weights = compute_segment_sampling_weights(segments)
    assert weights[1] > weights[0]  # tom1/tom2 boosted
    assert weights[2] > weights[1]  # floor_tom boosted even higher
    assert weights[3] > weights[0]  # fast (>165 BPM) boosted
    assert weights[4] > weights[2] and weights[4] > weights[3]  # fast + floor_tom highest

    gen = torch.Generator().manual_seed(42)
    sampler = build_drums_v12_sampler(segments, num_samples=2000, generator=gen)
    draws = list(sampler)
    counts = np.bincount(draws, minlength=len(segments))
    assert counts[4] > counts[0] * 3.0
    assert counts[2] > counts[0] * 2.0
    assert counts[3] > counts[0] * 1.5

    # 6. DrumsV12Dataset + DataLoader end-to-end batch
    records = [
        {
            "feat": f7,
            "tom_cqt": cqt3,
            "event_frames": np.array([10, 25, 40, 55, 70, 85], dtype=np.int32),
            "event_classes": np.array([0, 1, 2, 3, 5, 7], dtype=np.uint8),
            "bleed_mel": bleed_mel,
            "bpm": 180.0,
            "is_clean_stem": True,
        }
        for _ in range(4)
    ]
    ds = DrumsV12Dataset(records, seg_frames=128, augment=True, seed=99)
    dl = DataLoader(ds, batch_size=2, sampler=build_drums_v12_sampler(records, num_samples=4))
    batch = next(iter(dl))
    assert batch["f7"].shape == (2, 7, 128, 128)
    assert batch["cqt3"].shape == (2, 3, 96, 128)
    assert batch["y_soft"].shape == (2, 128, 8)
    assert batch["y_hard"].shape == (2, 128, 8)


def test_asymmetric_loss_easy_vs_hard_negatives() -> None:
    from drums_v12_core import AsymmetricDrumLoss

    asl = AsymmetricDrumLoss(gamma_pos=0.0, gamma_neg=3.0, clip=0.05, class_weights=[1.0] * 8, pos_weights=[1.0] * 8)
    # Easy negative (logit=-4 -> p≈0.018 < clip=0.05) should incur ~0 loss due to probability shifting!
    easy_neg_loss = float(asl(torch.full((1, 8), -4.0), torch.zeros(1, 8)).item())
    hard_neg_loss = float(asl(torch.full((1, 8), 1.5), torch.zeros(1, 8)).item())
    assert easy_neg_loss < 1e-4, f"Expected near-zero easy-negative ASL, got {easy_neg_loss}"
    assert hard_neg_loss > 0.3, f"Expected strong hard-negative ASL, got {hard_neg_loss}"


def test_temperature_scaling_calibration() -> None:
    from drums_v12_core import (
        PerClassTemperatureScaler,
        apply_temperature_scaling_logits_np,
        apply_temperature_scaling_probs_np,
    )

    rng = np.random.default_rng(314)
    n_samples = 4000
    true_logits = rng.normal(loc=-1.4, scale=1.5, size=(n_samples, 8)).astype(np.float32)
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    y = (rng.random(size=(n_samples, 8)) < true_probs).astype(np.float32)

    # Distort logits: classes 0..3 overconfident (2.4x), classes 4..7 underconfident (0.55x)
    distort = np.array([2.4, 2.4, 2.4, 2.4, 0.55, 0.55, 0.55, 0.55], dtype=np.float32)
    raw_val_logits = true_logits * distort[None, :]

    scaler = PerClassTemperatureScaler()
    rep = scaler.fit(raw_val_logits, y)
    temps = rep["temperatures"]

    assert rep["mean_nll_after"] < rep["mean_nll_before"]
    assert rep["mean_ece_after"] < rep["mean_ece_before"]
    for c in range(4):
        assert temps[c] > 1.8, f"Expected T > 1.8 for overconfident class {c}, got {temps[c]}"
    for c in range(4, 8):
        assert temps[c] < 0.75, f"Expected T < 0.75 for underconfident class {c}, got {temps[c]}"

    # Numpy logits vs probs equivalence
    p_from_lg = apply_temperature_scaling_logits_np(raw_val_logits[:50], temps)
    raw_p = 1.0 / (1.0 + np.exp(-raw_val_logits[:50]))
    p_from_pr = apply_temperature_scaling_probs_np(raw_p, temps)
    assert np.allclose(p_from_lg, p_from_pr, atol=1e-4)


def test_min_gap_frames_and_dynamic_fast_suppression() -> None:
    from metrics import MIN_GAP_FRAMES, compute_dynamic_min_gap_frames, pick_peaks
    from pipeline.drums_pipeline import probs_to_hits

    assert MIN_GAP_FRAMES == [2, 2, 2, 3, 3, 3, 4, 3]

    # Dynamic gap rules: fast BPM or dense burst -> tight floor; slow sparse -> wider gap
    assert compute_dynamic_min_gap_frames(bpm=190.0, local_density_hz=3.0) == [2, 2, 2, 3, 3, 3, 4, 3]
    assert compute_dynamic_min_gap_frames(bpm=90.0, local_density_hz=12.0) == [2, 2, 2, 3, 3, 3, 4, 3]
    slow_gaps = compute_dynamic_min_gap_frames(bpm=88.0, local_density_hz=1.5)
    assert slow_gaps[0] == 4 and slow_gaps[3] == 5

    # 1. Fast blast beat / double bass at 195 BPM: snare hits every 20ms (2 frames) -> all preserved!
    probs_blast = np.zeros((300, 8), dtype=np.float32)
    expected_frames = [50, 52, 54, 56, 58, 60, 62, 64]
    for f in expected_frames:
        probs_blast[f, 1] = 0.90  # snare blast beat (20ms spacing)
        probs_blast[f, 0] = 0.88  # kick double bass (20ms spacing)

    snare_t = pick_peaks(probs_blast[:, 1], 0.5, MIN_GAP_FRAMES[1], bpm=195.0, dynamic_suppression=True)
    assert len(snare_t) == len(expected_frames), f"Blast beat truncated: got {len(snare_t)}/{len(expected_frames)}"

    hits_fast = probs_to_hits(probs_blast, [0.5] * 8, bpm=195.0, use_dynamic_gap=True)
    snare_hits = [h for h in hits_fast if h["cls"] == "snare"]
    kick_hits = [h for h in hits_fast if h["cls"] == "kick"]
    assert len(snare_hits) == len(expected_frames), f"probs_to_hits dropped blast beat snares: {len(snare_hits)}"
    assert len(kick_hits) == len(expected_frames), f"probs_to_hits dropped double-bass kicks: {len(kick_hits)}"

    # 2. Rapid 30ms tom fill inside a slow 90 BPM song -> local density preserves all tom fill hits!
    probs_fill = np.zeros((300, 8), dtype=np.float32)
    tom_frames = [80, 83, 86, 89, 92, 95, 98, 101, 104]  # 9 hits in 0.24s -> high local density
    for f in tom_frames:
        probs_fill[f, 3] = 0.88  # tom1
    tom_t = pick_peaks(probs_fill[:, 3], 0.5, MIN_GAP_FRAMES[3], bpm=90.0, dynamic_suppression=True)
    assert len(tom_t) == len(tom_frames), f"Fast tom fill in slow song dropped hits: {len(tom_t)}/{len(tom_frames)}"

    # 3. Slow sparse groove (88 BPM): isolated kick at f=100 + weak rebound at f=103 (30ms) -> rebound suppressed!
    probs_slow = np.zeros((300, 8), dtype=np.float32)
    probs_slow[100, 0] = 0.92
    probs_slow[103, 0] = 0.62
    kick_slow = pick_peaks(probs_slow[:, 0], 0.5, MIN_GAP_FRAMES[0], bpm=88.0, dynamic_suppression=True)
    assert len(kick_slow) == 1 and abs(kick_slow[0] - 1.00) < 1e-6


def test_v12_anti_ghost_snare_and_kick_gates() -> None:
    from pipeline.drums_pipeline import V12_DRUM_DECODER_CFG, get_drum_decoder_cfg, probs_to_hits

    assert get_drum_decoder_cfg("v12_clean")["kick_companion_rescue"] is False
    assert V12_DRUM_DECODER_CFG["snare_silence_gate"] > 0.0
    assert V12_DRUM_DECODER_CFG["snare_kick_bleed_gate"] > 0.0
    assert V12_DRUM_DECODER_CFG["snare_ghost_burst_gate"] > 0.0
    assert V12_DRUM_DECODER_CFG["kick_silence_gate"] > 0.0

    T = 400
    probs = np.zeros((T, 8), dtype=np.float32)
    ds = {k: np.zeros(T, dtype=np.float32) for k in ("kick", "snare", "toms", "hh", "ride", "crash")}

    # Case 1: -24 dB ghost snare at f=50 (p=0.62, e_sn=0.02) -> MUST be suppressed
    probs[50, 1] = 0.62
    ds["snare"][50] = 0.02

    # Case 2: Kick-bleed fake snare at f=100 (strong kick p=0.92 e_kk=0.95, weak snare p=0.64 e_sn=0.07) -> kick kept, fake snare suppressed
    probs[100, 0] = 0.92
    ds["kick"][100] = 0.95
    probs[100, 1] = 0.64
    ds["snare"][100] = 0.07

    # Case 3: Ghost echo at f=150 (e_sn=0.10) right before real loud snare at f=158 (80ms later, e_sn=0.92) -> only f=158 kept
    probs[150, 1] = 0.60
    ds["snare"][150] = 0.10
    probs[158, 1] = 0.88
    ds["snare"][158] = 0.92

    # Case 4: Genuine rapid snare double/roll at f=220, 224, 228 (all with real snare energy e_sn=0.85) -> ALL 3 preserved!
    for f in (220, 224, 228):
        probs[f, 1] = 0.72
        ds["snare"][f] = 0.85

    # Case 5: Ghost kick at f=300 (p=0.58, e_kk=0.01) -> suppressed
    probs[300, 0] = 0.58
    ds["kick"][300] = 0.01

    hits = probs_to_hits(probs, [0.50] * 8, drumsep_envs=ds, bpm=193.0, **V12_DRUM_DECODER_CFG)
    sn_frames = [int(round(h["t"] * 100)) for h in hits if h["cls"] == "snare"]
    kk_frames = [int(round(h["t"] * 100)) for h in hits if h["cls"] == "kick"]

    assert sn_frames == [158, 220, 224, 228], f"Unexpected snare frames after V12 anti-ghost gates: {sn_frames}"
    assert kk_frames == [100], f"Unexpected kick frames after V12 anti-ghost gates: {kk_frames}"


if __name__ == "__main__":
    test_code_hygiene_phase3()
    test_v12_clean_pipeline_prunes_legacy_models()
    test_forward_backward_one_batch_conformer_and_refiner()
    test_bleed_specaugment_tom_pitch_and_sampler()
    test_asymmetric_loss_easy_vs_hard_negatives()
    test_temperature_scaling_calibration()
    test_min_gap_frames_and_dynamic_fast_suppression()
    test_v12_anti_ghost_snare_and_kick_gates()
    print("PHASE 3 VERIFICATION: ALL 8 TESTS PASSED!", flush=True)
