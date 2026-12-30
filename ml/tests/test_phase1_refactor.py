"""Phase 1 verification tests: modular ml/pipeline split, pro_separator defaults, no double separation, server import."""
from __future__ import annotations

import inspect
from pathlib import Path
import re
import sys

import numpy as np

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


def test_imports_and_facade() -> None:
    import chart_builder
    import extract_pack_drums
    import fix_redonditos_alignment
    import inject_pack_pro_drums
    import pipeline
    import pro_separator
    import server
    from pipeline import audio_io, beat_grid, chart_renderer, drums_pipeline, guitar_pipeline

    facade_size = (ML_DIR / "chart_builder.py").stat().st_size
    assert facade_size < 2048, f"chart_builder.py facade too large: {facade_size} bytes"

    required_symbols = [
        "RES",
        "decode_audio_ffmpeg",
        "decode_audio_bytes_ffmpeg",
        "normalize_loudness_stereo",
        "_soft_limit_stereo",
        "encode_ogg_ffmpeg",
        "build_4stem_view_from_roformer",
        "infer_pro_drums_probs",
        "probs_to_hits",
        "quantize_drum_hits",
        "render_chart_text",
        "build_sng_package",
        "process_audio_to_sng",
        "V7_DRUM_DECODER_CFG",
        "V7_GUITAR_DECODER_CFG",
        "V11_DRUM_THRESHOLDS",
    ]
    for sym in required_symbols:
        assert hasattr(chart_builder, sym), f"chart_builder facade missing {sym}"
    assert server.WINNING_DRUMS_MODE in ("v11_ens", "v12_clean")
    assert server.WINNING_GUITAR_ENSEMBLE in ("v10_ens", "v12_gen")
    _ = (pipeline, audio_io, beat_grid, chart_renderer, drums_pipeline, guitar_pipeline, pro_separator, extract_pack_drums, inject_pack_pro_drums, fix_redonditos_alignment)


def test_pro_separator_defaults() -> None:
    import pro_separator

    sig_ro = inspect.signature(pro_separator.separate_roformer_6s)
    assert sig_ro.parameters["overlap"].default == 2, f"Expected overlap=2, got {sig_ro.parameters['overlap'].default}"
    assert sig_ro.parameters["fast_mode"].default is False

    sig_mel = inspect.signature(pro_separator.separate_guitar_mel_roformer)
    assert sig_mel.parameters["overlap"].default == 2
    assert sig_mel.parameters["fast_mode"].default is False


def test_no_double_separation_and_4stem_view() -> None:
    from pipeline.audio_io import build_4stem_view_from_roformer

    cr_src = (ML_DIR / "pipeline" / "chart_renderer.py").read_text(encoding="utf-8")
    # Ensure Fretformer 2 branch reuses build_4stem_view_from_roformer and never re-calls separate_with_htdemucs
    ff_idx = cr_src.index("FretformerV2")
    ff_slice = cr_src[ff_idx : ff_idx + 1500]
    assert "build_4stem_view_from_roformer" in ff_slice
    assert "separate_with_htdemucs" not in ff_slice

    rng = np.random.default_rng(42)
    n = 4410
    d = rng.standard_normal((2, n)).astype(np.float32) * 0.1
    b = rng.standard_normal((2, n)).astype(np.float32) * 0.1
    v = rng.standard_normal((2, n)).astype(np.float32) * 0.1
    g = rng.standard_normal((2, n)).astype(np.float32) * 0.1
    p = rng.standard_normal((2, n)).astype(np.float32) * 0.05
    o = rng.standard_normal((2, n)).astype(np.float32) * 0.05
    mix = d + b + v + g + p + o
    view = build_4stem_view_from_roformer({"drums": d, "bass": b, "vocals": v, "guitar": g, "piano": p, "other": o}, mix)
    assert set(view.keys()) == {"drums", "bass", "vocals", "other"}
    assert np.allclose(view["drums"] + view["bass"] + view["vocals"] + view["other"], mix, atol=1e-5)


def test_no_silent_except_pass() -> None:
    targets = [
        ML_DIR / "server.py",
        ML_DIR / "pro_separator.py",
        *sorted((ML_DIR / "pipeline").glob("*.py")),
    ]
    pat = re.compile(r"except\s+Exception[^:]*:\s*\n\s*pass\b")
    for fp in targets:
        txt = fp.read_text(encoding="utf-8")
        assert not pat.search(txt), f"Silent except Exception: pass found in {fp}"


def test_chart_and_sng_roundtrip() -> None:
    from chart_builder import build_sng_package, render_chart_text
    from sng_format import read_sng

    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    drum_notes = [(0, 0, False), (192, 1, False), (384, 2, True), (576, 3, False)]
    guitar_notes = [{"tick": 0, "lanes": [0, 2], "len": 0}, {"tick": 192, "lanes": [1], "len": 96}]
    txt = render_chart_text("Test Song", "Test Artist", beats, drum_notes, guitar_notes)
    assert "[ExpertDrums]" in txt and "[ExpertSingle]" in txt
    sng = build_sng_package("Test Song", "Test Artist", 4.0, txt, [], has_drums=True, has_guitar=True)
    parsed = read_sng(sng)
    names = [f["name"] for f in parsed["files"]]
    assert "notes.chart" in names


def test_beat_grid_zero_offset_sync() -> None:
    """Regression test: beats[0] must ALWAYS be 0.0 so Offset=0 SyncTrack matches tick times within <1ms."""
    from chart_builder import render_chart_text
    from pipeline.beat_grid import _build_steady_beats, ensure_beats_start_at_zero, make_tick_converter

    def _synctrack_to_sec(chart_txt: str, tick: float, res: int = 192) -> float:
        m = re.search(r"\[SyncTrack\]\s*\{([^}]*)\}", chart_txt)
        assert m is not None
        tempos = [(int(tk), int(bm)) for tk, bm in re.findall(r"^\s*(\d+)\s*=\s*B\s+(\d+)", m.group(1), re.M)]
        assert tempos and tempos[0][0] == 0
        sec = 0.0
        for idx, (tk0, bm0) in enumerate(tempos):
            tk1 = tempos[idx + 1][0] if idx + 1 < len(tempos) else float("inf")
            if tick <= tk1:
                return sec + ((tick - tk0) / res) * (60000.0 / bm0)
            sec += ((tk1 - tk0) / res) * (60000.0 / bm0)
        return sec

    # Case A: Lazy Song exact scenario (bpm=87.5, phase=0.3121s -> must emit lead-in beat at 0.0 and 192=B 87500)
    dt_lazy = 60.0 / 87.5
    raw_unanchored = [0.3121 + k * dt_lazy for k in range(80)]
    beats_a, db_a = ensure_beats_start_at_zero(raw_unanchored, downbeat_p=0, time_sig=4)
    assert beats_a[0] == 0.0 and abs(beats_a[1] - 0.3121) < 1e-6 and db_a == 1
    assert ensure_beats_start_at_zero(beats_a, downbeat_p=db_a, time_sig=4) == (beats_a, db_a)  # idempotent
    txt_a = render_chart_text("Lazy", "Bruno", beats_a, [(192, 0, False)], [{"tick": 192, "lanes": [0], "len": 0}])
    to_tick_a = make_tick_converter(beats_a, res=192)
    for t_real in (0.3121, 10.255, 30.826, 50.0):
        tk = to_tick_a(t_real)
        t_played = _synctrack_to_sec(txt_a, tk)
        assert abs(t_played - t_real) < 0.001, f"Sync drift at {t_real}s: played={t_played}s"

    # Case B: Short lead-in (t_anchor=0.08s, bpm=120 -> absorbed into beat 0->1 without >400 BPM spike)
    beats_b = _build_steady_beats(0.08, 0.5, 30.0)
    assert beats_b[0] == 0.0 and abs(beats_b[1] - 0.58) < 1e-6
    txt_b = render_chart_text("ShortLead", "Test", beats_b, [(192, 0, False)], [{"tick": 192, "lanes": [0], "len": 0}])
    to_tick_b = make_tick_converter(beats_b, res=192)
    for t_real in (0.08, 0.58, 12.58, 25.08):
        t_played = _synctrack_to_sec(txt_b, to_tick_b(t_real))
        assert abs(t_played - t_real) < 0.001, f"ShortLead drift at {t_real}s: played={t_played}s"

    # Case C: Far-offset unanchored grid [1.5, 2.0, 2.5, ...] -> steps backward cleanly to 0.0
    beats_c, db_c = ensure_beats_start_at_zero([1.5 + 0.5 * k for k in range(20)], downbeat_p=0, time_sig=4)
    assert beats_c[0] == 0.0 and abs(beats_c[3] - 1.5) < 1e-6 and db_c == 3


if __name__ == "__main__":
    test_imports_and_facade()
    test_pro_separator_defaults()
    test_no_double_separation_and_4stem_view()
    test_no_silent_except_pass()
    test_chart_and_sng_roundtrip()
    test_beat_grid_zero_offset_sync()
    print("PHASE 1 VERIFICATION: ALL 6 TESTS PASSED!", flush=True)
