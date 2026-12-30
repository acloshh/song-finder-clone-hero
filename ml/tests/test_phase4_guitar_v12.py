"""Phase 4 verification tests: Guitar V12 Seq2Seq Transformer + Best-of-N verifier (CPU smoke, zero real training).

Covers: tokenizer round-trip, forward/backward of one batch, KV-cache correctness, Best-of-N (N=8) + verifier scoring,
RB/RBN balanced sampler + bleed, and that ``v12_gen`` never calls the legacy guitar_v1..v7 / guitar_decoder flow.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

SR = 44100


def _tiny_cfg():
    from guitar_transformer_v12 import GuitarV12Config

    return GuitarV12Config(d_model=64, n_heads=4, enc_layers=1, dec_layers=2, ffn_dim=128, dropout=0.0, max_ref_tokens=128)


def _synthetic_stem(seconds: float = 9.0, bpm: float = 120.0, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Guitar-like stem: decaying noisy plucks on every 8th note; beats at ``bpm``."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    y = np.zeros(n, dtype=np.float32)
    beat = 60.0 / bpm
    t = 0.0
    while t < seconds - 0.3:
        i = int(t * SR)
        L = int(0.12 * SR)
        env = np.exp(-np.linspace(0, 6, L)).astype(np.float32)
        y[i : i + L] += (rng.standard_normal(L).astype(np.float32) * 0.3 + np.sin(2 * np.pi * 196 * np.arange(L) / SR)) * env
        t += beat / 2
    beats = [k * beat for k in range(int(seconds / beat))]
    return y, beats


def _events_from_beats(beats: list[float], frets_cycle=((0,), (1,), (2,), (0, 2), (3,), (1, 3))) -> list[dict]:
    ev = []
    for i, b in enumerate(beats[:-1]):
        for half in (0.0, 0.5):
            fr = frets_cycle[(2 * i + int(half * 2)) % len(frets_cycle)]
            dt = beats[i + 1] - b
            ev.append({"t": b + half * dt, "dur": 0.0, "frets": fr, "is_sustain": False, "is_hopo": False, "is_tap": False})
    return ev


def test_code_hygiene_phase4() -> None:
    files = [
        ML_DIR / "guitar_transformer_v12.py",
        ML_DIR / "guitar_verifier_v12.py",
        ML_DIR / "guitar_v12_dataset.py",
        ML_DIR / "train_guitar_v12.py",
    ]
    win_pat = re.compile(r"""(['"])[A-Za-z]:\\|ffmpeg\.exe""", re.IGNORECASE)
    silent_pat = re.compile(r"except\s+Exception[^:]*:\s*\n\s*pass\b")
    for fp in files:
        assert fp.is_file(), f"Missing Phase 4 file: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not win_pat.search(txt), f"Hardcoded Windows path in {fp}"
        assert not silent_pat.search(txt), f"Silent except in {fp}"
    core = (ML_DIR / "guitar_transformer_v12.py").read_text(encoding="utf-8")
    assert "nn.LSTM" not in core and "nn.GRU" not in core and "nn.RNN" not in core, "V12 must be LSTM-free"
    assert "scaled_dot_product_attention" in core
    # the new modules must be importable WITHOUT dragging in any legacy guitar decoder code
    code = (
        "import sys; sys.path.insert(0, %r); import guitar_transformer_v12, guitar_verifier_v12, guitar_v12_dataset;"
        "bad=[m for m in sys.modules if m=='guitar_decoder' or m.startswith(('guitar_v1','guitar_v2','guitar_v4','guitar_v5','guitar_v6','guitar_v7','guitar_v10'))"
        " and m not in ('guitar_v12_dataset',)];"
        "bad=[m for m in bad if m!='guitar_v12_dataset'];"
        "assert not bad, bad; print('CLEAN')"
    ) % str(ML_DIR)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0 and "CLEAN" in res.stdout, res.stderr[-800:]


def test_tokenizer_roundtrip_notes_tokens() -> None:
    from guitar_transformer_v12 import (
        BOS, EOS, FRET_STATES, MAX_STEP, STEP_BASE, SUSTAIN_BINS_SLOTS, VOCAB_SIZE, SlotNote,
        events_to_slot_notes, frets_to_state, quantize_sustain_slots, slot_notes_to_tokens, tokens_to_slot_notes,
    )

    rng = np.random.default_rng(7)
    n_slots = 12 * 32
    for _ in range(40):
        slots = sorted(rng.choice(n_slots, size=int(rng.integers(0, 60)), replace=False).tolist())
        if rng.random() < 0.3:  # force huge gaps and a note at slot 0
            slots = sorted(set([0] + [s for s in slots if s > 250]))
        notes = []
        for s in slots:
            st = int(rng.integers(0, len(FRET_STATES)))
            single = len(FRET_STATES[st]) == 1
            sus = int(rng.choice([0, 0] + list(SUSTAIN_BINS_SLOTS)))
            flag = rng.random()
            notes.append(SlotNote(s, st, sus, hopo=bool(single and flag < 0.2), tap=bool(single and 0.2 <= flag < 0.3)))
        toks = slot_notes_to_tokens(notes, n_slots)
        assert toks[0] == BOS and toks[-1] == EOS and all(0 <= t < VOCAB_SIZE for t in toks)
        assert tokens_to_slot_notes(toks, n_slots) == notes, "notes -> tokens -> notes must be lossless"
        assert slot_notes_to_tokens(tokens_to_slot_notes(toks, n_slots), n_slots) == toks, "tokens -> notes -> tokens canonical"
    # large gap chained STEP tokens
    toks = slot_notes_to_tokens([SlotNote(300, 2)], 400)
    assert toks.count(STEP_BASE + MAX_STEP) == 3 and tokens_to_slot_notes(toks, 400)[0].slot == 300
    # chart events -> slot notes quantization + unusual chord reduction + sustain bins
    assert frets_to_state((0, 1, 2, 3)) in range(len(FRET_STATES))
    assert quantize_sustain_slots(2) == 0 and quantize_sustain_slots(11) in SUSTAIN_BINS_SLOTS
    times = np.arange(24) * 0.04
    evs = [{"t": 0.001, "dur": 0.4, "frets": (1,), "is_sustain": True, "is_hopo": False, "is_tap": False},
           {"t": 0.205, "dur": 0.0, "frets": (0, 2), "is_sustain": False, "is_hopo": True, "is_tap": False}]
    sn = events_to_slot_notes(evs, times, 0.96)
    assert [n.slot for n in sn] == [0, 5] and sn[0].sus_slots > 0 and sn[1].state == frets_to_state((0, 2))


def test_forward_backward_one_batch_and_param_budget() -> None:
    from guitar_transformer_v12 import GuitarTransformerV12, GuitarV12Config, sequence_loss
    from guitar_v12_dataset import build_training_example, collate_guitar_v12

    # production config: decoder ~35M-50M params
    big = GuitarTransformerV12(GuitarV12Config())
    pc = big.count_params()
    assert 35e6 <= pc["decoder"] <= 50e6, pc
    assert pc["total"] <= 60e6, pc
    del big

    torch.manual_seed(0)
    stem, beats = _synthetic_stem(9.0)
    ev = _events_from_beats(beats)
    rng = np.random.default_rng(3)
    bleed = np.random.default_rng(1).standard_normal(len(stem)).astype(np.float32) * 0.2
    items = [
        build_training_example(stem, ev, beats, 0, 4, rng, bleed_audio=bleed, bleed_prob=1.0, block=(0, 16)),
        build_training_example(stem, ev, beats, 0, 4, rng, ymt3_notes=[{"start": 0.1, "end": 0.4, "pitch": 55, "amp": 0.8}], block=(0, 16)),
    ]
    assert items[0]["bleed"] is True and items[1]["feats"]["ymt3_present"] is True and items[0]["feats"]["ymt3_present"] is False
    feats, toks = collate_guitar_v12(items)
    model = GuitarTransformerV12(_tiny_cfg()).train()
    loss = sequence_loss(model, feats, toks)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert float(sum(g.abs().sum() for g in grads)) > 0


def test_kv_cache_matches_full_forward_and_grammar() -> None:
    from guitar_transformer_v12 import (
        BOS, EOS, GuitarTransformerV12, SlotNote, collate_features, token_slot_positions, slot_notes_to_tokens,
        grammar_mask, K_START, VOCAB_SIZE, STEP_BASE, FRET_BASE,
    )
    from guitar_verifier_v12 import prepare_block
    from guitar_transformer_v12 import build_block_grid, compute_stem_features

    torch.manual_seed(1)
    stem, beats = _synthetic_stem(6.0)
    sf = compute_stem_features(stem, SR, 441)
    grid = build_block_grid(beats, 0, 8, 4, 0, bpm=120.0)
    feats, _ = prepare_block(sf, None, grid)
    feats["ref_tokens"] = slot_notes_to_tokens([SlotNote(0, 1), SlotNote(12, 5)], 96)
    batch = collate_features([feats], max_ref=64)
    model = GuitarTransformerV12(_tiny_cfg()).eval()
    toks = torch.tensor([slot_notes_to_tokens([SlotNote(0, 2, 12), SlotNote(6, 7), SlotNote(30, 1, hopo=True)], grid.n_slots)])
    with torch.no_grad():
        full = model(batch, toks)
        mem, am = model.encode(batch)
        st = model.init_decode_state(mem)
        slots = token_slot_positions(toks, model.cfg.max_slots)
        inc = [model.decode_step(toks[:, i : i + 1], slots[:, i : i + 1], mem, am, st) for i in range(toks.shape[1])]
    inc = torch.stack(inc, dim=1)
    assert torch.allclose(full, inc, atol=1e-4, rtol=1e-3), float((full - inc).abs().max())
    # grammar: start state only allows STEP / EOS
    m = grammar_mask(torch.tensor([K_START]), torch.tensor([0]), torch.tensor([96]), torch.tensor([False]))[0]
    assert m[EOS] and m[STEP_BASE] and not m[FRET_BASE] and not m[BOS]


def test_best_of_n_8_and_verifier_scoring() -> None:
    from guitar_transformer_v12 import GuitarTransformerV12, SlotNote, build_block_grid, compute_stem_features, tokens_to_slot_notes
    from guitar_verifier_v12 import (
        BlockContext, N_CANDIDATES, RiffMemory, RiffRef, best_of_n_block, ergonomic_violations, prepare_block,
        score_candidate, select_winner,
    )

    assert N_CANDIDATES == 8
    torch.manual_seed(5)
    stem, beats = _synthetic_stem(7.0)
    sf = compute_stem_features(stem, SR, 441)
    grid = build_block_grid(beats, 0, 12, 4, 0, bpm=120.0)
    model = GuitarTransformerV12(_tiny_cfg()).eval()
    mem = RiffMemory()
    gen = torch.Generator().manual_seed(11)
    ymt3 = [{"start": 0.5 * k, "end": 0.5 * k + 0.2, "pitch": 52 + (k % 5) * 2, "amp": 0.8} for k in range(12)]
    res = best_of_n_block(model, sf, ymt3, grid, mem, n=8, generator=gen)
    assert len(res.scores) == 8 and 0 <= res.winner < 8 and len(mem) == 1
    for sc in res.scores:  # every candidate grammar-valid and scored in [0,1]
        assert 0.0 <= sc.total <= 1.0 and 0.0 <= sc.onset <= 1.0 and 0.0 <= sc.ergo <= 1.0
    assert all(n.slot < grid.n_slots for n in res.notes)
    # greedy anchor (candidate 0) is deterministic across seeds
    res2 = best_of_n_block(model, sf, ymt3, grid, RiffMemory(), n=8, generator=torch.Generator().manual_seed(99), update_memory=False)
    res1 = best_of_n_block(model, sf, ymt3, grid, RiffMemory(), n=8, generator=torch.Generator().manual_seed(1), update_memory=False)
    assert res1.scores[0].n_notes == res2.scores[0].n_notes
    # second block now receives the previous winner as reference context
    res3 = best_of_n_block(model, sf, None, grid, mem, n=8, generator=gen)
    assert res3.ref_rho >= 0.0 and len(mem) == 2
    assert res3.scores[0].contour is None, "without YourMT3+ the contour term must be skipped"

    # --- deterministic scorer sanity: aligned/ergonomic/melodic candidate beats an off-grid/unplayable one
    feats, ctx = prepare_block(sf, ymt3, grid)
    peaks = np.flatnonzero(ctx.peaks)
    assert len(peaks) >= 8
    good = [SlotNote(int(s), (0, 1, 2, 3, 4, 3, 2)[i % 7]) for i, s in enumerate(peaks)]
    # Off-peak rapid alternating triads (<0.08s chord jump + flag on chord = genuinely unplayable)
    bad = []
    for i, s in enumerate(peaks[::1]):
        st_slot = max(0, min(grid.n_slots - 2, int(s) + 5 - (s % 3)))
        bad.append(SlotNote(st_slot, 12 if i % 2 else 13))
        bad.append(SlotNote(st_slot + 1, 14 if i % 2 else 11))
    ref = RiffRef(tokens=[], notes=good, sim=0.95, rho=1.0)
    s_good = score_candidate(0, good, ctx, ref)
    s_bad = score_candidate(1, bad, ctx, ref)
    assert s_good.violations == 0 and s_bad.violations > 0
    assert s_good.onset > s_bad.onset and s_good.ergo > s_bad.ergo and s_good.riff > s_bad.riff
    assert select_winner([s_bad, s_good]) == s_good.index
    # ergonomic rules
    times = np.arange(48) * 0.02
    v = ergonomic_violations([SlotNote(0, 12), SlotNote(3, 11)], times)
    rules = {r for _, r in v}
    assert {"fast_triad", "awkward_chord", "fast_chord_change"} & rules
    assert not ergonomic_violations([SlotNote(0, 0), SlotNote(30, 5)], times)


def test_sampler_balance_and_catalog_splits() -> None:
    from guitar_v12_dataset import compute_guitar_sampling_weights, load_split_records

    data = ML_DIR / "data" / "v12"
    recs = load_split_records(data / "v12_catalog.json", data / "v12_splits.json", "train")
    assert len(recs) > 1000
    w = compute_guitar_sampling_weights(recs)
    is_rb = np.array([r["source"] == "rb_official" for r in recs])
    assert abs(w.sum() - 1.0) < 1e-6 and abs(w[is_rb].sum() - 0.70) < 1e-6 and abs(w[~is_rb].sum() - 0.30) < 1e-6
    hard = np.array([(r.get("bpm_median") or 0) >= 150 or (r.get("guitar_nps") or 0) >= 4 for r in recs]) & ~is_rb
    assert hard.any() and w[hard].mean() > w[~is_rb & ~hard].mean() * 2.0, "fast/dense RBN must be prioritized"
    blind = set(__import__("json").loads((data / "v12_splits.json").read_text())["splits"]["blind_standard"])
    assert not blind & {r["id"] for r in recs}, "train split must not leak blind songs"


def test_v12_gen_never_calls_legacy_guitar_flow() -> None:
    import pipeline.guitar_pipeline as gp
    from guitar_transformer_v12 import GuitarTransformerV12

    def _poison(name):
        def _f(*a, **k):
            raise AssertionError(f"v12_gen must NOT call legacy {name}")
        return _f

    legacy = ["predict_guitar_onnx", "predict_guitar_v2_onnx", "blend_guitar_v7_split_heads", "build_guitar_from_other_stem"]
    saved = {n: getattr(gp, n) for n in legacy}
    for n in legacy:
        setattr(gp, n, _poison(n))
    try:
        torch.manual_seed(2)
        stem, beats = _synthetic_stem(8.0)
        model = GuitarTransformerV12(_tiny_cfg()).eval()
        ymt3 = [{"start": 0.5 * k, "end": 0.5 * k + 0.2, "pitch": 50 + (k % 4), "amp": 0.8} for k in range(14)]
        for y in (ymt3, None):  # with and without YourMT3+
            notes, info = gp.run_guitar_v12_gen(model, stem, beats, 0, 4, 120.0, y, n_candidates=8, block_bars=2, seed=3)
            assert info["mode"] == "v12_gen" and info["blocks"] >= 2 and info["candidates"] == 8 and info["ymt3"] == bool(y)
            ticks = [n["tick"] for n in notes]
            assert ticks == sorted(ticks) and all(0 <= l for n in notes for l in [n["len"]])
            assert all(set(n["lanes"]) <= {0, 1, 2, 3, 4} and n["lanes"] for n in notes)
    finally:
        for n, f in saved.items():
            setattr(gp, n, f)
    assert gp.resolve_guitar_mode("v12_gen", True) == "v12_gen"
    assert gp.resolve_guitar_mode("v12_gen", False) == "v10_ens"

    # wiring: renderer takes the V12 branch before the legacy chain; server passes the model through
    rend = (ML_DIR / "pipeline" / "chart_renderer.py").read_text(encoding="utf-8")
    assert rend.index("use_v12_gen:") < rend.index("guitar_sess is not None and guitar_meta is not None")
    assert "run_guitar_v12_gen(" in rend and "guitar_v12_model" in rend
    srv = (ML_DIR / "server.py").read_text(encoding="utf-8")
    assert "guitar_v12_model=_MODELS.get(\"guitar_v12_model\")" in srv and "load_guitar_v12_model" in srv
    import pipeline.chart_renderer  # noqa: F401
    import server  # noqa: F401


if __name__ == "__main__":
    test_code_hygiene_phase4()
    test_tokenizer_roundtrip_notes_tokens()
    test_forward_backward_one_batch_and_param_budget()
    test_kv_cache_matches_full_forward_and_grammar()
    test_best_of_n_8_and_verifier_scoring()
    test_sampler_balance_and_catalog_splits()
    test_v12_gen_never_calls_legacy_guitar_flow()
    print("PHASE 4 VERIFICATION: ALL 7 TESTS PASSED!", flush=True)
