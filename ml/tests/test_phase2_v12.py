"""Phase 2 verification tests: RB+RBN catalog, strict RBN filter, 60-song blind splits, eval_v12_suite, and cloud packer."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


def test_no_windows_paths_or_silent_except() -> None:
    targets = [
        ML_DIR / "dataset_rb_catalog.py",
        ML_DIR / "eval_v12_suite.py",
        ML_DIR / "cloud" / "pack_raw_for_cloud.py",
    ]
    win_pat = re.compile(r"""(['"])[A-Za-z]:\\|ffmpeg\.exe""", re.IGNORECASE)
    silent_pat = re.compile(r"except\s+Exception[^:]*:\s*\n\s*pass\b")
    for fp in targets:
        assert fp.is_file(), f"Missing Phase 2 file: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not win_pat.search(txt), f"Hardcoded Windows path/exe found in {fp}"
        assert not silent_pat.search(txt), f"Silent except Exception: pass found in {fp}"


def test_rbn_strict_pro_drums_filter() -> None:
    from dataset_rb_catalog import validate_pro_drums_quality

    base = {
        "has_drums_track": True,
        "has_five_lane": False,
        "has_tom_markers": True,
        "tom_marker_counts": {"110": 15, "111": 12, "112": 10},
        "duration_sec": 210.0,
        "drum_counts": {
            "kick": 250,
            "snare": 180,
            "hihat": 200,
            "tom1": 18,
            "ride": 60,
            "tom2": 15,
            "crash": 28,
            "floor_tom": 22,
        },
    }
    ok, reason = validate_pro_drums_quality(base, source="rbn", has_drum_stem=True, chart_format="mid")
    assert ok and reason is None, f"Valid RBN rejected: {reason}"

    # 1. Missing 110/111/112 markers
    no_markers = {**base, "has_tom_markers": False, "tom_marker_counts": {"110": 0, "111": 0, "112": 0}}
    ok, reason = validate_pro_drums_quality(no_markers, source="rbn", has_drum_stem=True, chart_format="mid")
    assert not ok and reason == "rbn_no_110_111_112_markers"

    # 2. Only 2 stray markers
    few_markers = {**base, "tom_marker_counts": {"110": 1, "111": 1, "112": 0}}
    ok, reason = validate_pro_drums_quality(few_markers, source="rbn", has_drum_stem=True, chart_format="mid")
    assert not ok and reason == "rbn_too_few_tom_markers"

    # 3. All cymbals, zero tom hits
    all_cym = {**base, "drum_counts": {**base["drum_counts"], "tom1": 0, "tom2": 0, "floor_tom": 0}}
    ok, reason = validate_pro_drums_quality(all_cym, source="rbn", has_drum_stem=True, chart_format="mid")
    assert not ok and reason == "rbn_low_tom_or_cymbal_count"

    # 4. Inverted / all-tom chart (90% toms)
    all_toms = {
        **base,
        "drum_counts": {
            "kick": 200, "snare": 150,
            "hihat": 10, "ride": 5, "crash": 8,
            "tom1": 120, "tom2": 120, "floor_tom": 120,
        },
    }
    ok, reason = validate_pro_drums_quality(all_toms, source="rbn", has_drum_stem=True, chart_format="mid")
    assert not ok and reason == "rbn_abnormal_tom_cymbal_ratio"

    # 5. Five-lane GH drums
    five_lane = {**base, "has_five_lane": True}
    ok, reason = validate_pro_drums_quality(five_lane, source="rbn", has_drum_stem=True, chart_format="mid")
    assert not ok and reason == "five_lane_gh_drums"


def test_dedup_prefers_rb_official() -> None:
    from dataset_rb_catalog import deduplicate_songs, make_dedup_key

    k1 = make_dedup_key("Avenged Sevenfold", "Almost Easy (2x Bass Pedal Expert+)")
    k2 = make_dedup_key("Avenged Sevenfold", "Almost Easy")
    assert k1 == k2

    e_rbn = {
        "id": "rbn_almost_easy",
        "pack": "RBN",
        "source": "rbn",
        "dedup_priority": 1,
        "dedup_key": k2,
        "has_valid_drums": True,
        "has_valid_guitar": True,
        "rel_drum_stems": ["a/drums.ogg"],
        "rel_guitar_stems": ["a/guitar.ogg"],
        "has_tom_markers": True,
        "total_drum_hits": 1200,
        "rel_song_dir": "Rock Band Network/a",
    }
    e_rb2 = {
        **e_rbn,
        "id": "rb2_almost_easy",
        "pack": "RB2",
        "source": "rb_official",
        "dedup_priority": 7,
        "rel_song_dir": "Rock Band 2/a",
    }
    kept, removed = deduplicate_songs([e_rbn, e_rb2])
    assert len(kept) == 1 and kept[0]["id"] == "rb2_almost_easy"
    assert len(removed) == 1 and removed[0]["dropped_id"] == "rbn_almost_easy"


def test_eval_v12_suite_unit_metrics() -> None:
    from eval_v12_suite import (
        compute_guitar_ergonomic_violations,
        evaluate_guitar,
        evaluate_pro_drums,
        evaluate_pro_drums_from_probs,
    )

    # --- Pro Drums ---
    ref_drums = [
        (0.50, 0), (1.00, 1), (1.00, 2), (1.50, 3),
        (2.00, 4), (2.50, 5), (3.00, 6), (3.50, 7),
    ]
    res_d = evaluate_pro_drums([ref_drums], [ref_drums])
    assert res_d["micro_f1"] == 1.0 and res_d["macro_f1"] == 1.0
    assert all(res_d["per_class"][c]["f1"] == 1.0 for c in res_d["per_class"])

    # From probs
    probs = np.zeros((450, 8), dtype=np.float32)
    for t, c in ref_drums:
        probs[int(round(t * 100)), c] = 0.92
    res_p = evaluate_pro_drums_from_probs([probs], [ref_drums], [0.5] * 8)
    assert res_p["micro_f1"] == 1.0 and res_p["macro_f1"] == 1.0

    # --- Guitar: repeated riff + contour + sustains + chords ---
    # Two repetitions of a 4-note riff: (0,) -> (1,) -> (2,) -> (0, 2)
    ref_guitar = [
        {"t": 1.00, "frets": (0,), "dur": 0.0, "is_sustain": False},
        {"t": 1.25, "frets": (1,), "dur": 0.0, "is_sustain": False},
        {"t": 1.50, "frets": (2,), "dur": 0.0, "is_sustain": False},
        {"t": 1.75, "frets": (0, 2), "dur": 0.50, "is_sustain": True},
        # Second occurrence at +3.0s
        {"t": 4.00, "frets": (0,), "dur": 0.0, "is_sustain": False},
        {"t": 4.25, "frets": (1,), "dur": 0.0, "is_sustain": False},
        {"t": 4.50, "frets": (2,), "dur": 0.0, "is_sustain": False},
        {"t": 4.75, "frets": (0, 2), "dur": 0.50, "is_sustain": True},
    ]
    res_g_ok = evaluate_guitar([ref_guitar], [ref_guitar])
    assert res_g_ok["onset_f1"] == 1.0
    assert res_g_ok["chord_f1"] == 1.0
    assert res_g_ok["sustain_f1"] == 1.0
    assert res_g_ok["contour_acc"] == 1.0
    assert res_g_ok["riff_consistency"] == 1.0
    assert res_g_ok["riff_pairs_evaluated"] >= 1
    assert res_g_ok["ergonomic_violations"] == 0

    # Break consistency on second occurrence
    pred_inconsistent = [dict(n) for n in ref_guitar]
    pred_inconsistent[4]["frets"] = (2,)
    pred_inconsistent[5]["frets"] = (3,)
    pred_inconsistent[6]["frets"] = (4,)
    pred_inconsistent[7]["frets"] = (2, 4)
    res_g_bad = evaluate_guitar([pred_inconsistent], [ref_guitar])
    assert res_g_bad["riff_consistency"] == 0.0

    # Deliberate ergonomic violations
    bad_erg_notes = [
        {"t": 1.00, "lanes": [0, 2]},
        {"t": 1.10, "lanes": [2, 4]},       # impossible_chord_jump (dt=0.10, jump=2.0)
        {"t": 1.22, "lanes": [0, 1, 2]},    # fast_triad (dt_prev=0.12, dt_next=0.12)
        {"t": 1.34, "lanes": [1, 3]},
        {"t": 2.00, "lanes": [0, 4]},       # awkward_chord (G+O stretch)
        {"t": 3.00, "lanes": [0]},
        {"t": 3.06, "lanes": [4]},          # impossible_single_jump (G->O in 60ms)
        {"t": 3.07, "lanes": [4]},          # sub_25ms_duplicate (10ms)
    ]
    erg = compute_guitar_ergonomic_violations(bad_erg_notes)
    assert erg["breakdown"]["impossible_chord_jump"] >= 1
    assert erg["breakdown"]["fast_triad"] >= 1
    assert erg["breakdown"]["awkward_chord"] >= 1
    assert erg["breakdown"]["impossible_single_jump"] >= 1
    assert erg["breakdown"]["sub_25ms_duplicate"] >= 1
    assert erg["total_violations"] >= 5


def test_cloud_packer_stem_classification() -> None:
    from cloud.pack_raw_for_cloud import classify_song_audio_files

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        for fn in [
            "drums_1.ogg",
            "drums_2.ogg",
            "drums_3.ogg",
            "drums_1 org.ogg",
            "drums_1 album2x.ogg",
            "guitar .ogg",
            "rhythm.ogg",
            "vocals.ogg",
            "song.ogg",
            "crowd.ogg",
            "preview.ogg",
            "notes.mid",
        ]:
            (p / fn).write_bytes(b"dummy")

        cls = classify_song_audio_files(p)
        assert [x.name for x in cls["drum_stems"]] == ["drums_1.ogg", "drums_2.ogg", "drums_3.ogg"]
        assert [x.name for x in cls["guitar_stems"]] == ["guitar .ogg"]
        full_names = {x.name for x in cls["full_mix_stems"]}
        excl_names = {x.name for x in cls["excluded_stems"]}
        assert "crowd.ogg" in excl_names and "crowd.ogg" not in full_names
        assert "preview.ogg" in excl_names and "preview.ogg" not in full_names
        assert "drums_1 org.ogg" in excl_names and "drums_1 org.ogg" not in full_names
        assert "drums_1 album2x.ogg" in excl_names and "drums_1 album2x.ogg" not in full_names
        assert {"drums_1.ogg", "drums_2.ogg", "drums_3.ogg", "guitar .ogg", "rhythm.ogg", "vocals.ogg", "song.ogg"} == full_names


def test_real_catalog_splits_and_oracle_suite() -> None:
    from config import DATA_DIR
    from dataset_rb_catalog import resolve_songs_root
    from eval_v12_suite import evaluate_v12_suite

    cat_path = DATA_DIR / "v12" / "v12_catalog.json"
    sp_path = DATA_DIR / "v12" / "v12_splits.json"
    assert cat_path.is_file(), f"Missing generated catalog: {cat_path}"
    assert sp_path.is_file(), f"Missing generated splits: {sp_path}"

    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    sp = json.loads(sp_path.read_text(encoding="utf-8"))

    # 1. All paths strictly relative (POSIX, no drive letter, no leading /)
    for s in cat["songs"]:
        for key in ("rel_song_dir", "rel_chart_path"):
            val = s[key]
            assert not val.startswith("/") and "\\" not in val and ":" not in val, f"Bad relative path {key}={val}"

    # 2. Frozen 60-song Blind Test constraints
    assert sp["blind_total"] == 60
    assert len(sp["splits"]["blind_standard"]) == 20
    assert len(sp["splits"]["blind_toms_rich"]) == 20
    assert len(sp["splits"]["blind_fast_dense"]) == 20
    assert sp["summary"]["blind_toms_rich"]["floor_toms_total"] >= 250
    assert sp["summary"]["blind_fast_dense"]["bpm_min"] > 165.0

    # 3. Mathematical 0% song & artist leakage across train, val, and all 3 blind slices
    by_id = {s["id"]: s for s in cat["songs"]}
    active = ("train", "val", "blind_standard", "blind_toms_rich", "blind_fast_dense")
    artist_sets = {k: {by_id[sid]["artist_key"] for sid in sp["splits"][k]} for k in active}
    dedup_sets = {k: {by_id[sid]["dedup_key"] for sid in sp["splits"][k]} for k in active}
    for i, a in enumerate(active):
        for b in active[i + 1 :]:
            assert not (artist_sets[a] & artist_sets[b]), f"Artist leak {a} <-> {b}"
            assert not (dedup_sets[a] & dedup_sets[b]), f"Song leak {a} <-> {b}"

    # 4. Oracle self-check on the full 60-song Blind Test
    songs_root = resolve_songs_root()
    rep = evaluate_v12_suite(cat_path, sp_path, songs_root, oracle_self_check=True)
    assert rep["overall"]["drums"]["n_songs"] == 60
    assert rep["overall"]["drums"]["micro_f1"] == 1.0
    assert rep["overall"]["drums"]["macro_f1"] == 1.0
    assert rep["overall"]["guitar"]["n_songs"] == 60
    assert rep["overall"]["guitar"]["onset_f1"] == 1.0
    assert rep["overall"]["guitar"]["chord_f1"] == 1.0
    assert rep["overall"]["guitar"]["sustain_f1"] == 1.0
    assert rep["overall"]["guitar"]["contour_acc"] == 1.0
    assert rep["overall"]["guitar"]["riff_consistency"] == 1.0


if __name__ == "__main__":
    test_no_windows_paths_or_silent_except()
    test_rbn_strict_pro_drums_filter()
    test_dedup_prefers_rb_official()
    test_eval_v12_suite_unit_metrics()
    test_cloud_packer_stem_classification()
    test_real_catalog_splits_and_oracle_suite()
    print("PHASE 2 VERIFICATION: ALL 6 TESTS PASSED!", flush=True)
