"""Phase 5 verification tests: Cloud GPU Training Kit (CPU-only smoke tests, zero heavy GPU work).

Covers in `--dry-run` / 1-synthetic-step mode:
  1. Code hygiene across all Phase 5 files & `bash -n ml/cloud/setup_cloud.sh` syntax check.
  2. Stratified hybrid separation plan on the real V12 catalog/splits (0% Blind leakage).
  3. `cloud_prepare_cache.py` (--dry-run): float16 features (7-ch DrumSep, 3-ch TomCQT, Mel-Guitar),
     residual stems for bleed, mandatory `ymt3_cache/<id>.json`, and strict per-song auto-resume.
  4. `train_drums_v12.py` (--dry-run): 1-step Conformer -> PerClassTemperatureScaler -> 1-step RefinerV11
     -> ONNX parity (< 1e-4) -> auto-resume verification.
  5. `train_guitar_v12.py` (--dry-run): unpacked cloud shards + `ymt3_cache/<id>.json` + synthetic bleed
     + EMA + auto-resume + mandatory YourMT3+ guard.
  6. `export_for_rx6600.py` (--dry-run): `eval_v12_suite.py` over Blind slices, RX 6600 ROCm weight export,
     `v12_release_artifacts.tar.zst` compression, extraction, SHA-256 verification, and model reload.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import mido
import numpy as np
import onnxruntime as ort
import torch

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

SR = 44100


# ---------------------------------------------------------------------------
# Helpers to synthesize a realistic mini unpacked-shard Rock Band dataset
# ---------------------------------------------------------------------------

def _write_synthetic_rb_midi(path: Path, *, duration_sec: float = 9.0, bpm: float = 120.0) -> None:
    """Create a valid Rock Band MIDI with tempo track, PART DRUMS (8 classes + 110/111/112), and PART GUITAR."""
    mid = mido.MidiFile(ticks_per_beat=480)
    tpb = 480
    tempo = mido.bpm2tempo(bpm)

    # Track 0: tempo & time signature
    tr0 = mido.MidiTrack()
    tr0.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    tr0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr0.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr0)

    n_beats = int(duration_sec * (bpm / 60.0))

    # Track 1: PART DRUMS (all 8 Pro Drums classes including tom markers 110/111/112)
    tr_d = mido.MidiTrack()
    tr_d.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    d_events: list[tuple[int, str, int, int]] = []
    # Pattern over beats: kick(96), snare(97), hihat(98), tom1(98+110), ride(99), tom2(99+111), crash(100), floor_tom(100+112)
    for b in range(1, max(2, n_beats - 1)):
        tk = b * tpb
        # Kick on every beat
        d_events.append((tk, "note_on", 96, 100))
        d_events.append((tk + 60, "note_off", 96, 0))
        # Snare on off-beats
        if b % 2 == 0:
            d_events.append((tk, "note_on", 97, 100))
            d_events.append((tk + 60, "note_off", 97, 0))
        # Rotate cymbals & toms so all 8 classes appear multiple times
        rem = b % 6
        if rem == 0:  # hihat
            d_events.append((tk + 240, "note_on", 98, 95))
            d_events.append((tk + 300, "note_off", 98, 0))
        elif rem == 1:  # tom1 (98 + marker 110)
            d_events.append((tk + 220, "note_on", 110, 100))
            d_events.append((tk + 240, "note_on", 98, 95))
            d_events.append((tk + 300, "note_off", 98, 0))
            d_events.append((tk + 320, "note_off", 110, 0))
        elif rem == 2:  # ride
            d_events.append((tk + 240, "note_on", 99, 95))
            d_events.append((tk + 300, "note_off", 99, 0))
        elif rem == 3:  # tom2 (99 + marker 111)
            d_events.append((tk + 220, "note_on", 111, 100))
            d_events.append((tk + 240, "note_on", 99, 95))
            d_events.append((tk + 300, "note_off", 99, 0))
            d_events.append((tk + 320, "note_off", 111, 0))
        elif rem == 4:  # crash
            d_events.append((tk + 240, "note_on", 100, 95))
            d_events.append((tk + 300, "note_off", 100, 0))
        else:  # floor_tom (100 + marker 112)
            d_events.append((tk + 220, "note_on", 112, 100))
            d_events.append((tk + 240, "note_on", 100, 95))
            d_events.append((tk + 300, "note_off", 100, 0))
            d_events.append((tk + 320, "note_off", 112, 0))

    d_events.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1))
    cur = 0
    for tk, typ, note, vel in d_events:
        tr_d.append(mido.Message(typ, note=note, velocity=vel, time=max(0, tk - cur)))
        cur = tk
    tr_d.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr_d)

    # Track 2: PART GUITAR (Expert 96..100 with repeated riffs, chords, and sustains)
    tr_g = mido.MidiTrack()
    tr_g.append(mido.MetaMessage("track_name", name="PART GUITAR", time=0))
    g_events: list[tuple[int, str, int, int]] = []
    motif = ((96,), (97,), (98,), (96, 98))
    for b in range(1, max(2, n_beats - 1)):
        for half in (0, 240):
            tk = b * tpb + half
            notes = motif[(2 * b + (1 if half else 0)) % len(motif)]
            dur_tk = 360 if (half == 240 and b % 4 == 0) else 80
            for n in notes:
                g_events.append((tk, "note_on", n, 100))
                g_events.append((tk + dur_tk, "note_off", n, 0))
    g_events.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1))
    cur = 0
    for tk, typ, note, vel in g_events:
        tr_g.append(mido.Message(typ, note=note, velocity=vel, time=max(0, tk - cur)))
        cur = tk
    tr_g.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr_g)

    mid.save(str(path))


def _build_synthetic_cloud_fixture(root: Path) -> dict[str, Path]:
    """Create 6 unpacked-shard songs + catalog + splits covering train, val, and 2 blind slices."""
    from cloud.cloud_utils import write_audio_ogg

    songs_root = root / "raw_songs"
    songs_root.mkdir(parents=True, exist_ok=True)

    specs = [
        ("rb_train_01", "rb_official", "train", 120.0, 12, "Artist A"),
        ("rbn_train_02", "rbn", "train", 172.0, 20, "Artist B"),
        ("rb_train_03", "rb_official", "train", 132.0, 8, "Artist C"),
        ("rb_val_01", "rb_official", "val", 128.0, 14, "Artist D"),
        ("rb_blind_std_01", "rb_official", "blind_standard", 124.0, 10, "Artist E"),
        ("rbn_blind_tom_01", "rbn", "blind_toms_rich", 145.0, 25, "Artist F"),
    ]

    rng = np.random.default_rng(42)
    dur = 9.0
    n_samp = int(dur * SR)
    t_ax = np.arange(n_samp, dtype=np.float32) / SR

    catalog_songs = []
    splits_map: dict[str, list[str]] = {
        "train": [],
        "val": [],
        "blind_standard": [],
        "blind_toms_rich": [],
        "blind_fast_dense": [],
    }

    for idx, (sid, source, split, bpm, ft_cnt, artist) in enumerate(specs):
        sdir = songs_root / sid
        sdir.mkdir(parents=True, exist_ok=True)

        # Synthesize distinct percussive drums, harmonic guitar, and bass/vocal residual
        beat = 60.0 / bpm
        drums = np.zeros((2, n_samp), dtype=np.float32)
        guitar = np.zeros((2, n_samp), dtype=np.float32)
        other = 0.08 * np.stack([np.sin(2 * np.pi * (110 + 10 * idx) * t_ax), np.cos(2 * np.pi * (165 + 10 * idx) * t_ax)], axis=0).astype(np.float32)

        t = beat
        k = 0
        while t < dur - 0.3:
            i = int(t * SR)
            L = min(int(0.10 * SR), n_samp - i)
            env = np.exp(-np.linspace(0, 7, L)).astype(np.float32)
            # Percussive drum hit
            d_hit = (0.35 * np.sin(2 * np.pi * (65 + 40 * (k % 4)) * np.arange(L) / SR) + 0.15 * rng.standard_normal(L)) * env
            drums[0, i : i + L] += d_hit.astype(np.float32)
            drums[1, i : i + L] += d_hit.astype(np.float32)
            # Guitar pluck
            g_hit = (0.30 * np.sin(2 * np.pi * (196 * (1.0 + 0.12 * (k % 5))) * np.arange(L) / SR) + 0.08 * rng.standard_normal(L)) * env
            guitar[0, i : i + L] += g_hit.astype(np.float32)
            guitar[1, i : i + L] += g_hit.astype(np.float32)
            t += beat * 0.5
            k += 1

        full_mix = np.clip(drums + guitar + other, -0.95, 0.95).astype(np.float32)

        write_audio_ogg(drums, sdir / "drums.ogg", sr=SR, quality=4)
        write_audio_ogg(guitar, sdir / "guitar.ogg", sr=SR, quality=4)
        write_audio_ogg(full_mix, sdir / "full_mix.ogg", sr=SR, quality=4)
        _write_synthetic_rb_midi(sdir / "notes.mid", duration_sec=dur, bpm=bpm)

        splits_map[split].append(sid)
        catalog_songs.append({
            "id": sid,
            "pack": "RB3" if source == "rb_official" else "RBN",
            "source": source,
            "artist": artist,
            "artist_key": artist.lower(),
            "name": f"Song {sid}",
            "dedup_key": f"{artist.lower()}::{sid}",
            "rel_song_dir": sid,
            "chart_format": "mid",
            "rel_chart_path": f"{sid}/notes.mid",
            "rel_drum_stems": [f"{sid}/drums.ogg"],
            "rel_guitar_stems": [f"{sid}/guitar.ogg"],
            "rel_full_mix_stems": [f"{sid}/full_mix.ogg"],
            "delay_sec": 0.0,
            "duration_sec": dur,
            "bpm_median": bpm,
            "has_valid_drums": True,
            "has_valid_guitar": True,
            "drum_counts": {"kick": 14, "snare": 8, "hihat": 5, "tom1": 5, "ride": 5, "tom2": 5, "crash": 5, "floor_tom": ft_cnt},
            "drum_nps": 4.2,
            "guitar_nps": 4.5 if bpm > 150 else 2.5,
            "split": split,
        })

    cat_path = root / "v12_catalog.json"
    sp_path = root / "v12_splits.json"
    cat_path.write_text(json.dumps({"version": "v12_test", "songs": catalog_songs}, indent=2), encoding="utf-8")
    sp_path.write_text(json.dumps({"version": "v12_test_splits", "splits": splits_map}, indent=2), encoding="utf-8")
    return {"songs_root": songs_root, "catalog": cat_path, "splits": sp_path}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_code_hygiene_and_setup_script_phase5() -> None:
    cloud_dir = ML_DIR / "cloud"
    py_files = [
        cloud_dir / "cloud_utils.py",
        cloud_dir / "cloud_prepare_cache.py",
        cloud_dir / "train_drums_v12.py",
        cloud_dir / "train_guitar_v12.py",
        cloud_dir / "export_for_rx6600.py",
        ML_DIR / "train_guitar_v12.py",
        ML_DIR / "guitar_v12_dataset.py",
    ]
    win_pat = re.compile(r"""(['"])[A-Za-z]:\\|ffmpeg\.exe""", re.IGNORECASE)
    silent_pat = re.compile(r"except\s+Exception[^:]*:\s*\n\s*pass\b")
    for fp in py_files:
        assert fp.is_file(), f"Missing Phase 5 Python file: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not win_pat.search(txt), f"Hardcoded Windows path/exe found in {fp}"
        assert not silent_pat.search(txt), f"Silent except Exception: pass found in {fp}"

    setup_sh = cloud_dir / "setup_cloud.sh"
    assert setup_sh.is_file(), "Missing ml/cloud/setup_cloud.sh"
    sh_txt = setup_sh.read_text(encoding="utf-8")
    for token in ("torch.cuda.is_available()", "bfloat16", "scaled_dot_product_attention", "/dev/shm", ".extracted_markers"):
        assert token in sh_txt, f"setup_cloud.sh missing required check/feature: {token}"
    chk = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"bash -n setup_cloud.sh failed: {chk.stderr}"

    runbook = cloud_dir / "RUNBOOK_CLOUD.md"
    assert runbook.is_file(), "Missing ml/cloud/RUNBOOK_CLOUD.md"
    rb_txt = runbook.read_text(encoding="utf-8")
    for token in (
        "pack_raw_for_cloud.py",
        "rclone",
        "rsync",
        "huggingface-cli",
        "setup_cloud.sh",
        "cloud_prepare_cache.py",
        "train_drums_v12.py",
        "train_guitar_v12.py",
        "export_for_rx6600.py",
        "v12_release_artifacts.tar.zst",
        "RX 6600",
    ):
        assert token in rb_txt, f"RUNBOOK_CLOUD.md missing section/command for {token}"


def test_hybrid_plan_real_catalog_stratification() -> None:
    from cloud.cloud_prepare_cache import build_hybrid_separation_plan

    data_v12 = ML_DIR / "data" / "v12"
    cat = json.loads((data_v12 / "v12_catalog.json").read_text(encoding="utf-8"))
    sp = json.loads((data_v12 / "v12_splits.json").read_text(encoding="utf-8"))

    plan_a = build_hybrid_separation_plan(cat, sp, target_sep_songs=1350, seed=20261214)
    plan_b = build_hybrid_separation_plan(cat, sp, target_sep_songs=1350, seed=20261214)
    assert plan_a["separated_ids"] == plan_b["separated_ids"], "Hybrid plan must be deterministic"

    sep_set = set(plan_a["separated_ids"])
    clean_set = set(plan_a["clean_ids"])
    assert len(sep_set) == 1350
    assert len(sep_set & clean_set) == 0
    assert len(sep_set) + len(clean_set) == len(cat["songs"])

    # All 60 Blind Test songs and all Val songs must be in the separated tier
    for sl in ("blind_standard", "blind_toms_rich", "blind_fast_dense", "val"):
        for sid in sp["splits"][sl]:
            assert sid in sep_set, f"{sl} song {sid} missing from separated tier!"

    assert plan_a["separated_by_source"]["rb_official"] > 600
    assert plan_a["separated_by_source"]["rbn"] > 300


def test_end_to_end_dry_run_cloud_kit() -> None:
    from cloud.cloud_prepare_cache import prepare_cloud_cache
    from cloud.cloud_utils import sha256_file
    from cloud.export_for_rx6600 import (
        build_arg_parser as build_export_parser,
        extract_tar_zst_archive,
        run_export_for_rx6600,
    )
    from cloud.train_drums_v12 import (
        build_arg_parser as build_drums_parser,
        run_drums_v12_training,
    )
    from cloud.train_guitar_v12 import (
        build_arg_parser as build_guitar_parser,
        run_guitar_v12_training,
    )
    from drums_conformer_v11 import load_drums_conformer_v11
    from guitar_transformer_v12 import load_guitar_v12_model
    from guitar_v12_dataset import GuitarV12Dataset, load_split_records

    with tempfile.TemporaryDirectory(prefix="v12_phase5_smoke_") as td:
        root = Path(td)
        fx = _build_synthetic_cloud_fixture(root)
        cache_dir = root / "cache"
        ckpt_dir = root / "checkpoints"
        work_drums = root / "work_drums"
        work_guitar = root / "work_guitar"
        release_dir = root / "release"

        # --- 1. cloud_prepare_cache.py (--dry-run) + strict auto-resume ---
        # sep_count=4 -> 2 blind + 1 val + 1 train separated; 2 train clean_stem
        prep1 = prepare_cloud_cache(
            catalog_path=fx["catalog"],
            splits_path=fx["splits"],
            songs_root=fx["songs_root"],
            cache_dir=cache_dir,
            sep_count=4,
            mini_batch=2,
            dry_run=True,
        )
        assert prep1["processed_this_run"] == 6 and prep1["failed_this_run"] == 0
        assert prep1["artifacts"]["drums_npz"] == 6
        assert prep1["artifacts"]["guitar_npz"] == 6
        assert prep1["artifacts"]["ymt3_json"] == 6
        assert prep1["artifacts"]["guitar_sep_ogg"] == 4
        assert prep1["artifacts"]["residuals_non_guitar_ogg"] == 6
        assert prep1["artifacts"]["residuals_non_drums_ogg"] == 2

        # Verify float16 dtypes & shapes in drums & guitar cache
        for sid in ("rb_train_01", "rbn_train_02", "rb_blind_std_01"):
            with np.load(cache_dir / "drums" / f"{sid}.npz") as z:
                assert z["feat"].dtype == np.float16 and z["feat"].shape[0] == 7 and z["feat"].shape[2] == 128
                assert z["tom_cqt"].dtype == np.float16 and z["tom_cqt"].shape[0] == 3 and z["tom_cqt"].shape[2] == 96
                assert z["ds_envs"].dtype == np.float16 and z["ds_envs"].shape[0] == 6
                assert "bleed_mel" in z.files and z["bleed_mel"].dtype == np.float16 and z["bleed_mel"].shape[0] == 128
                assert len(z["event_frames"]) > 10
            with np.load(cache_dir / "guitar" / f"{sid}.npz") as z:
                assert z["mel"].dtype == np.float16 and z["mel"].shape[1] == 64
                assert z["onset"].dtype == np.float16 and z["rms"].dtype == np.float16
            ymt3 = json.loads((cache_dir / "ymt3_cache" / f"{sid}.json").read_text(encoding="utf-8"))
            assert isinstance(ymt3, list) and len(ymt3) > 0
            assert {"start", "end", "pitch", "amp"} <= set(ymt3[0].keys())

        # Strict auto-resume: second run skips all 6 songs with 0 recomputed
        prep2 = prepare_cloud_cache(
            catalog_path=fx["catalog"],
            splits_path=fx["splits"],
            songs_root=fx["songs_root"],
            cache_dir=cache_dir,
            sep_count=4,
            mini_batch=2,
            dry_run=True,
        )
        assert prep2["processed_this_run"] == 0 and prep2["skipped_auto_resume"] == 6

        # --- 2. train_drums_v12.py (--dry-run: Conformer -> Calibration -> Refiner + ONNX + auto-resume) ---
        d_args = build_drums_parser().parse_args([
            "--cache-dir", str(cache_dir),
            "--catalog", str(fx["catalog"]),
            "--splits", str(fx["splits"]),
            "--out-dir", str(ckpt_dir),
            "--work-dir", str(work_drums),
            "--stages", "all",
            "--dry-run",
        ])
        d_res = run_drums_v12_training(d_args)
        assert d_res["train_songs"] == 3 and d_res["val_songs"] == 1
        assert (ckpt_dir / "drums_conformer_v12_best.pt").is_file()
        assert (ckpt_dir / "drums_conformer_v12_calibration.json").is_file()
        assert (ckpt_dir / "drum_onset_refiner_v11_best.pt").is_file()
        assert (ckpt_dir / "drum_onset_refiner_v11.onnx").is_file()
        assert (ckpt_dir / "drum_onset_refiner_v11_meta.json").is_file()
        assert d_res["stages"]["refiner"]["onnx_max_diff"] < 1e-4

        loaded_conf = load_drums_conformer_v11(ckpt_dir / "drums_conformer_v12_best.pt", device="cpu")
        temps = loaded_conf.class_temperatures.tolist()
        assert len(temps) == 8 and all(0.25 <= t <= 5.0 for t in temps)

        # Auto-resume Conformer from step 1 -> step 2 (also testing cosine scheduler & EMA)
        from cloud.train_drums_v12 import collect_drums_split_records, train_stage1_conformer

        tr_r, va_r = collect_drums_split_records(cache_dir, fx["catalog"], fx["splits"])
        d_res2 = train_stage1_conformer(
            tr_r,
            va_r,
            out_dir=ckpt_dir,
            work_dir=work_drums,
            model_cfg={"d_model": 64, "n_layers": 1, "n_heads": 4, "ffn_dim": 128},
            epochs=2,
            samples_per_epoch=2,
            batch_size=2,
            grad_accum=1,
            lr=4e-4,
            weight_decay=2e-4,
            scheduler_name="cosine",
            loss_mode="asl+focal",
            ema_decay=0.996,
            seg_frames=128,
            precision="bf16",
            use_compile=False,
            num_workers=0,
            device="cpu",
            resume=True,
            max_steps=2,
            max_val_songs=1,
            seed=20261214,
        )
        assert d_res2["global_step"] == 2, f"Expected resumed global_step=2, got {d_res2['global_step']}"
        # Re-run calibration after step-2 overwrite so checkpoint has calibrated temperatures before export
        d_cal_args = build_drums_parser().parse_args([
            "--cache-dir", str(cache_dir),
            "--catalog", str(fx["catalog"]),
            "--splits", str(fx["splits"]),
            "--out-dir", str(ckpt_dir),
            "--work-dir", str(work_drums),
            "--stages", "calibrate",
            "--dry-run",
        ])
        run_drums_v12_training(d_cal_args)

        # --- 3. train_guitar_v12.py (--dry-run: ymt3_cache + synthetic bleed + EMA + auto-resume) ---
        g_recs = load_split_records(fx["catalog"], fx["splits"], "train")
        g_ds = GuitarV12Dataset(
            g_recs,
            fx["songs_root"],
            cache_dir=cache_dir,
            bleed_prob=1.0,
            sep_bleed_prob=1.0,
            seed=7,
        )
        ex = g_ds[0]
        assert ex is not None
        assert ex["feats"]["ymt3_present"] is True, "GuitarV12Dataset must load ymt3_cache/<id>.json"
        assert ex["bleed"] is True, "GuitarV12Dataset must apply synthetic bleed from residuals"

        # Guard: --require-ymt3-cache must fail fast on empty ymt3 dir
        empty_ymt3 = root / "empty_ymt3"
        empty_ymt3.mkdir()
        try:
            g_bad = build_guitar_parser().parse_args([
                "--songs-root", str(fx["songs_root"]),
                "--ymt3-cache", str(empty_ymt3),
                "--catalog", str(fx["catalog"]),
                "--splits", str(fx["splits"]),
                "--out-dir", str(ckpt_dir),
                "--max-steps", "1",
                "--dry-run",
            ])
            run_guitar_v12_training(g_bad)
            raise AssertionError("Expected RuntimeError when ymt3_cache is empty and required")
        except RuntimeError as exc:
            assert "YourMT3+" in str(exc)

        # Step 1 training with real cache_dir
        g_args1 = build_guitar_parser().parse_args([
            "--songs-root", str(fx["songs_root"]),
            "--cache-dir", str(cache_dir),
            "--catalog", str(fx["catalog"]),
            "--splits", str(fx["splits"]),
            "--out-dir", str(ckpt_dir),
            "--work-dir", str(work_guitar),
            "--max-steps", "1",
            "--dry-run",
        ])
        g_res1 = run_guitar_v12_training(g_args1)
        assert g_res1["final_step"] == 1
        assert g_res1["train_coverage"]["with_ymt3_cache"] == 3
        assert g_res1["train_coverage"]["with_bleed_source"] == 3
        assert (ckpt_dir / "guitar_transformer_v12_best.pt").is_file()
        assert (work_guitar / "guitar_transformer_v12_last.pt").is_file()

        # Auto-resume Guitar from step 1 -> step 2
        g_args2 = build_guitar_parser().parse_args([
            "--songs-root", str(fx["songs_root"]),
            "--cache-dir", str(cache_dir),
            "--catalog", str(fx["catalog"]),
            "--splits", str(fx["splits"]),
            "--out-dir", str(ckpt_dir),
            "--work-dir", str(work_guitar),
            "--max-steps", "2",
            "--dry-run",
        ])
        g_res2 = run_guitar_v12_training(g_args2)
        assert g_res2["final_step"] == 2
        g_loaded = load_guitar_v12_model(ckpt_dir / "guitar_transformer_v12_best.pt", device="cpu")
        assert g_loaded.cfg.d_model == 64

        # Verify legacy ml/train_guitar_v12.py shim delegates cleanly
        import train_guitar_v12 as g_shim

        assert g_shim.run_guitar_v12_training is run_guitar_v12_training

        # --- 4. export_for_rx6600.py (--dry-run: eval_v12_suite + RX 6600 export + .tar.zst) ---
        e_args = build_export_parser().parse_args([
            "--drums-ckpt", str(ckpt_dir / "drums_conformer_v12_best.pt"),
            "--refiner-pt", str(ckpt_dir / "drum_onset_refiner_v11_best.pt"),
            "--guitar-ckpt", str(ckpt_dir / "guitar_transformer_v12_best.pt"),
            "--songs-root", str(fx["songs_root"]),
            "--cache-dir", str(cache_dir),
            "--catalog", str(fx["catalog"]),
            "--splits", str(fx["splits"]),
            "--out-dir", str(release_dir),
            "--slices", "blind_standard", "blind_toms_rich",
            "--dry-run",
        ])
        e_res = run_export_for_rx6600(e_args)

        eval_rep = e_res["eval_report"]
        assert eval_rep["overall"]["drums"]["n_songs"] == 2
        assert eval_rep["overall"]["guitar"]["n_songs"] == 2
        assert (release_dir / "v12_blind_eval_report.json").is_file()

        archive_path = Path(e_res["archive"]["archive_path"])
        assert archive_path.is_file() and archive_path.name == "v12_release_artifacts.tar.zst"
        assert e_res["manifest"]["rx6600_vram_budget_ok"] is True

        # Extract .tar.zst into clean dir, verify every SHA-256 & reload every exported model!
        unpack_dir = root / "rx6600_unpacked"
        members = extract_tar_zst_archive(archive_path, unpack_dir)
        expected_members = {
            "checkpoints/drums_conformer_v12_best.pt",
            "checkpoints/drum_onset_refiner_v11.onnx",
            "checkpoints/drum_onset_refiner_v11_best.pt",
            "checkpoints/drum_onset_refiner_v11_meta.json",
            "checkpoints/guitar_transformer_v12_best.pt",
            "reports/v12_blind_eval_report.json",
            "reports/release_manifest.json",
        }
        assert expected_members <= set(members), f"Missing archive members: {expected_members - set(members)}"

        unpacked_manifest = json.loads((unpack_dir / "reports" / "release_manifest.json").read_text(encoding="utf-8"))
        for rel, info in unpacked_manifest["files"].items():
            fp = unpack_dir / rel
            assert fp.is_file(), f"Missing extracted file {rel}"
            assert sha256_file(fp) == info["sha256"], f"SHA-256 mismatch on {rel}"

        # Reload all 3 inference artifacts cleanly on CPU (identical to RX 6600 loader paths)
        c_final = load_drums_conformer_v11(unpack_dir / "checkpoints" / "drums_conformer_v12_best.pt", device="cpu")
        assert c_final.class_temperatures.shape == (8,)
        r_sess = ort.InferenceSession(str(unpack_dir / "checkpoints" / "drum_onset_refiner_v11.onnx"), providers=["CPUExecutionProvider"])
        assert [i.name for i in r_sess.get_inputs()] == ["mel_p", "cqt_p", "ctx"]
        g_final = load_guitar_v12_model(unpack_dir / "checkpoints" / "guitar_transformer_v12_best.pt", device="cpu")
        assert g_final.cfg.d_model == 64


if __name__ == "__main__":
    test_code_hygiene_and_setup_script_phase5()
    test_hybrid_plan_real_catalog_stratification()
    test_end_to_end_dry_run_cloud_kit()
    print("PHASE 5 VERIFICATION: ALL 3 TEST SUITES PASSED!", flush=True)
