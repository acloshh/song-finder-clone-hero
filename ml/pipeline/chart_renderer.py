"""Clone Hero notes.chart renderer, .sng packager, and full end-to-end process_audio_to_sng orchestrator."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
import torch

from config import FPS, NUM_CLASSES, SAMPLE_RATE
from guitar_decoder import (
    decode_guitar_ensemble_probs,
    decode_guitar_probs,
    decode_guitar_v2_probs,
)
from sng_format import write_sng
from pipeline.audio_io import (
    RES,
    _soft_limit_stereo,
    build_4stem_view_from_roformer,
    decode_audio_ffmpeg,
    encode_ogg_ffmpeg,
    normalize_loudness_stereo,
    predict_drums_onnx,
    predict_multichannel_onnx,
    separate_with_htdemucs,
)
from pipeline.beat_grid import (
    _align_downbeat,
    _beat_grid_alignment_err,
    _build_steady_beats,
    build_smart_lead_stem,
    canonicalize_sync_track,
    ensure_beats_start_at_zero,
    estimate_smart_beat_grid,
    make_sec_converter,
    make_tick_converter,
)
from pipeline.drums_pipeline import (
    V7_DRUM_DECODER_CFG,
    _apply_section_drum_dynamics,
    get_drum_decoder_cfg,
    infer_pro_drums_probs,
    probs_to_hits,
    quantize_drum_hits,
)
from pipeline.guitar_pipeline import (
    GUITAR_MODE_CONFORMER_V1,
    GUITAR_MODE_FF2_DIRECT,
    GUITAR_MODE_V12_GEN,
    resolve_guitar_mode,
    run_guitar_conformer_v1,
    run_guitar_ff2_direct,
    run_guitar_v12_gen,
    V7_GUITAR_DECODER_CFG,
    V8_YOURMT3_FUSE_WEIGHTS,
    V9_BASS_ONSET_TH,
    V10_FF2_ADD_V8_MIN,
    V10_FF2_TEMPERATURE,
    V10_FF2_TOP_P,
    blend_guitar_v7_split_heads,
    build_guitar_from_other_stem,
    predict_guitar_onnx,
    predict_guitar_v2_onnx,
)

log = logging.getLogger("pipeline.chart_renderer")


def render_chart_text(
    name: str,
    artist: str,
    beats: list[float],
    drum_notes: list[tuple[int, int, bool]],
    guitar_notes: list[dict],
    res: int = RES,
    charter_label: str = "CH Buscador IA (V11 EMHX + Pro Drums Conformer V11 + Fretformer 2 + Bass IA)",
    sections: list[dict] | None = None,
    star_power_guitar: list[tuple[int, int]] | None = None,
    star_power_drums: list[tuple[int, int]] | None = None,
    solo_ranges: list[tuple[int, int]] | None = None,
    bass_notes: list[dict] | None = None,
    star_power_bass: list[tuple[int, int]] | None = None,
    time_sig: int = 4,
    downbeat_p: int = 0,
    sync_lines: list[str] | None = None,
    guitar_diffs: dict[str, list[dict]] | None = None,
    bass_diffs: dict[str, list[dict]] | None = None,
    drum_diffs: dict[str, list[tuple[int, int, bool]]] | None = None,
) -> str:
    """Render complete Clone Hero notes.chart with SyncTrack, [Events] sections, Solos, Star Power, HOPOs/Taps, and full EMHX (Expert/Hard/Medium/Easy) for Guitar, Bass, and Pro Drums."""
    if beats and abs(float(beats[0])) > 0.005:
        log.warning("render_chart_text received beats[0]=%.4fs != 0.0 with Offset=0; chart would drift early!", float(beats[0]))
    q = lambda s: str(s).replace('"', "'")
    if sync_lines is not None:
        sync = list(sync_lines)
    else:
        _, sync = canonicalize_sync_track(beats, res=res, time_sig=time_sig, downbeat_p=downbeat_p)

    last_tick = 0
    if drum_notes:
        last_tick = max(last_tick, drum_notes[-1][0])
    if guitar_notes:
        last_tick = max(last_tick, guitar_notes[-1]["tick"])
    if bass_notes:
        last_tick = max(last_tick, bass_notes[-1]["tick"])

    if sections:
        events = [f'{int(sec["tick"])} = E "section {q(sec["label"])}"' for sec in sections]
    else:
        events = []
        b = 0
        k = 1
        while b * res <= last_tick:
            events.append(f'{b * res} = E "section Parte {k}"')
            b += 32
            k += 1

    chart_secs = [
        "[Song]", "{",
        f'  Name = "{q(name)}"',
        f'  Artist = "{q(artist)}"',
        f'  Charter = "{q(charter_label)}"',
        "  Offset = 0",
        f"  Resolution = {res}",
        "  Player2 = bass",
        "  Difficulty = 0",
        "  PreviewStart = 0",
        "  PreviewEnd = 0",
        '  Genre = "rock"',
        '  MediaType = "cd"',
        "}",
        "[SyncTrack]", "{", *[f"  {s}" for s in sync], "}",
        "[Events]", "{", *[f"  {s}" for s in events], "}",
    ]

    def _emit_5fret_track(
        sec_header: str,
        notes_list: list[dict],
        sp_list: list[tuple[int, int]] | None,
        solos: list[tuple[int, int]] | None = None,
        fallback_sp: bool = False,
    ) -> None:
        if not notes_list:
            return
        lines = []
        for n in notes_list:
            tk = int(n["tick"])
            ln_len = int(n.get("len", 0))
            for ln in n["lanes"]:
                lines.append((tk, int(ln), f"{tk} = N {int(ln)} {ln_len}"))
            if n.get("tap"):
                lines.append((tk, 6, f"{tk} = N 6 0"))
            elif n.get("hopo"):
                lines.append((tk, 5, f"{tk} = N 5 0"))
        if solos:
            for s_tk, e_tk in solos:
                if any(s_tk <= int(n["tick"]) <= e_tk for n in notes_list):
                    lines.append((s_tk, -1, f"{s_tk} = E solo"))
                    lines.append((e_tk, 998, f"{e_tk} = E soloend"))
        if sp_list:
            for sp_tk, sp_len in sp_list:
                if any(sp_tk <= int(n["tick"]) < sp_tk + sp_len for n in notes_list):
                    lines.append((sp_tk, 999, f"{sp_tk} = S 2 {sp_len}"))
        elif fallback_sp:
            b = 16
            while b * res < last_tick:
                a, z = b * res, (b + 8) * res
                if any(a <= int(n["tick"]) < z for n in notes_list):
                    lines.append((a, 999, f"{a} = S 2 {z - a}"))
                b += 64
        lines.sort(key=lambda x: (x[0], x[1]))
        chart_secs.extend([sec_header, "{", *[f"  {l[2]}" for l in lines], "}"])

    def _emit_drum_track(
        sec_header: str,
        d_notes: list[tuple[int, int, bool]],
        sp_list: list[tuple[int, int]] | None,
    ) -> None:
        if not d_notes:
            return
        d_lines = []
        for tick, lane, is_cymbal in d_notes:
            d_lines.append((tick, lane, f"{tick} = N {lane} 0"))
            if is_cymbal and lane in (2, 3, 4):
                d_lines.append((tick, lane + 64, f"{tick} = N {64 + lane} 0"))
        if sp_list:
            for sp_tk, sp_len in sp_list:
                if any(sp_tk <= dt < sp_tk + sp_len for dt, _, _ in d_notes):
                    d_lines.append((sp_tk, 999, f"{sp_tk} = S 2 {sp_len}"))
        else:
            b = 16
            while b * res < last_tick:
                a, z = b * res, (b + 8) * res
                if any(a <= dt < z for dt, _, _ in d_notes):
                    d_lines.append((a, 999, f"{a} = S 2 {z - a}"))
                b += 64
        d_lines.sort(key=lambda x: (x[0], x[1]))
        chart_secs.extend([sec_header, "{", *[f"  {l[2]}" for l in d_lines], "}"])

    _DIFF_PREFIXES = (("expert", "Expert"), ("hard", "Hard"), ("medium", "Medium"), ("easy", "Easy"))

    if guitar_diffs:
        for dk, pref in _DIFF_PREFIXES:
            _emit_5fret_track(
                f"[{pref}Single]",
                guitar_diffs.get(dk) or [],
                star_power_guitar,
                solos=solo_ranges,
                fallback_sp=True,
            )
    elif guitar_notes:
        _emit_5fret_track("[ExpertSingle]", guitar_notes, star_power_guitar, solos=solo_ranges, fallback_sp=True)

    if bass_diffs:
        for dk, pref in _DIFF_PREFIXES:
            _emit_5fret_track(
                f"[{pref}DoubleBass]",
                bass_diffs.get(dk) or [],
                star_power_bass,
                solos=None,
                fallback_sp=False,
            )
    elif bass_notes:
        _emit_5fret_track("[ExpertDoubleBass]", bass_notes, star_power_bass, solos=None, fallback_sp=False)

    if drum_diffs:
        for dk, pref in _DIFF_PREFIXES:
            _emit_drum_track(f"[{pref}Drums]", drum_diffs.get(dk) or [], star_power_drums)
    elif drum_notes:
        _emit_drum_track("[ExpertDrums]", drum_notes, star_power_drums)

    return "\r\n".join(chart_secs) + "\r\n"




def build_sng_package(
    name: str,
    artist: str,
    duration: float,
    chart_text: str,
    audio_files: list[dict],
    has_drums: bool,
    has_guitar: bool,
    has_bass: bool = False,
    charter_label: str = "CH Buscador IA (HTDemucs 6s + Pro Drums + Guitar IA)",
) -> bytes:
    """Package chart text, metadata, and audio files/stems into a Clone Hero .sng container."""
    meta = [
        ["name", name],
        ["artist", artist],
        ["charter", charter_label],
        ["genre", "rock"],
        ["song_length", str(int(round(duration * 1000)))],
        ["diff_guitar", "3" if has_guitar else "-1"],
        ["diff_bass", "2" if has_bass else "-1"],
        ["diff_drums", "3" if has_drums else "-1"],
        ["diff_drums_real", "3" if has_drums else "-1"],
        ["pro_drums", "True" if has_drums else "False"],
        ["loading_phrase", "Chart generado con MDX VocalClean + HTDemucs + Pro Drums + Guitar & Bass IA"],
    ]
    files = [{"name": "notes.chart", "data": chart_text.encode("utf-8")}, *audio_files]
    return write_sng({"version": 1, "meta": meta, "files": files})




def process_audio_to_sng(
    audio_path: Path,
    orig_filename: str,
    orig_bytes: bytes,
    demucs_model,
    onnx_sess: ort.InferenceSession,
    meta: dict,
    name: str,
    artist: str,
    sensitivity: int = 2,
    want_drums: bool = True,
    want_guitar: bool = True,
    want_bass: bool = True,
    include_stems: bool = True,
    demucs_device: str = "cpu",
    bpm_override: float | None = None,
    guitar_sess: ort.InferenceSession | None = None,
    guitar_meta: dict | None = None,
    guitar_v1_sess: ort.InferenceSession | None = None,
    guitar_v1_meta: dict | None = None,
    guitar_v2_sess: ort.InferenceSession | None = None,
    drums_v4_sess: ort.InferenceSession | None = None,
    drums_v4_meta: dict | None = None,
    drums_v5_sess: ort.InferenceSession | None = None,
    drums_v5_meta: dict | None = None,
    drums_v7_sess: ort.InferenceSession | None = None,
    drums_v7_meta: dict | None = None,
    drums_v8_sess: ort.InferenceSession | None = None,
    drums_v8_meta: dict | None = None,
    tom_cqt_sess: ort.InferenceSession | None = None,
    drum_refiner_v10_sess: ort.InferenceSession | None = None,
    drum_refiner_v11_sess: ort.InferenceSession | None = None,
    drums_mode: str = "v11_ens",
    guitar_v4_sess: ort.InferenceSession | None = None,
    guitar_v4_meta: dict | None = None,
    guitar_v6_sess: ort.InferenceSession | None = None,
    guitar_v6_meta: dict | None = None,
    guitar_v7_sess: ort.InferenceSession | None = None,
    guitar_v7_meta: dict | None = None,
    guitar_v5_enc_sess: ort.InferenceSession | None = None,
    guitar_v5_dec_sess: ort.InferenceSession | None = None,
    guitar_ensemble_mode: str = "v10_ens",
    guitar_v12_model: object | None = None,
    guitar_conformer_v1: object | None = None,
    fretformer_v2: object | None = None,
    bass_v1_sess: ort.InferenceSession | None = None,
    use_neural_beats: bool = True,
    use_drumsep: bool = True,
    use_strum_drums: bool = True,
    use_conformer_v11: bool = True,
    use_fretformer_v2: bool = True,
    use_emhx: bool = True,
    use_basic_pitch: bool = True,
    use_yourmt3: bool = True,
    use_mel_guitar: bool = True,
    use_structure: bool = True,
    use_vocal_preclean: bool = True,
    studio_mode: bool = False,
    fast_mode: bool = False,
    ai_engine: str = "ch_local",
    on_progress: Callable[[str, int, str], None] | None = None,
) -> tuple[bytes, dict]:
    """Full pipeline supporting 'fusion' (Fretformer 3 + CH AI), 'fretformer3' (Autochart), and 'ch_local' (CH AI native)."""
    from device_utils import supports_complex_gpu

    say = on_progress or (lambda stage, pct, msg: None)

    req_engine = str(ai_engine or "ch_local").strip().lower()
    if req_engine not in ("fusion", "fretformer3", "ch_local"):
        req_engine = "ch_local"
    f3_available = False
    if req_engine in ("fusion", "fretformer3"):
        try:
            from fretformer_v3 import is_fretformer_v3_available

            f3_available = bool(is_fretformer_v3_available())
        except Exception:
            f3_available = False
        if not f3_available:
            log.warning("Fretformer 3 requested (%s) but unavailable; falling back to ch_local", req_engine)
            req_engine = "ch_local"
    use_f3_only = req_engine == "fretformer3"
    use_f3_fusion = req_engine == "fusion"

    say("decoding", 6, "Decodificando y normalizando audio (LUFS)...")
    stereo_raw = decode_audio_ffmpeg(audio_path, target_sr=SAMPLE_RATE)
    duration = stereo_raw.shape[1] / SAMPLE_RATE
    if duration < 5.0:
        raise RuntimeError("El audio es demasiado corto (mínimo 5 segundos).")
    stereo = normalize_loudness_stereo(stereo_raw, sr=SAMPLE_RATE, target_lufs=-13.5, max_peak=0.94)
    full_mix_mono = stereo.mean(axis=0).astype(np.float32)

    stems = None
    vocal_precleaned = False
    used_roformer = False
    used_mel_guitar = False
    need_audio_stems = (not use_f3_only) or bool(include_stems)
    want_roformer = bool(need_audio_stems and (studio_mode or supports_complex_gpu()))
    if want_roformer:
        try:
            from pro_separator import separate_roformer_6s, unload_separator_models

            say("separating", 15, "Separando 6 pistas en GPU con BS-Roformer-SW...")
            stems = separate_roformer_6s(stereo, sr=SAMPLE_RATE, fast_mode=fast_mode)
            unload_separator_models()
            if stems is not None:
                used_roformer = True
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "stems =".strip(), exc)
            stems = None

    has_6s = ("guitar" in getattr(demucs_model, "sources", [])) or used_roformer
    if need_audio_stems and stems is None:
        sep_input = stereo
        vocals_mdx = None
        if use_vocal_preclean:
            try:
                from pro_separator import separate_vocals_mdx_gpu, unload_separator_models

                say("separating", 14, "Pre-limpiando voz en GPU (UVR-MDX Inst_HQ_3)...")
                vox_res = separate_vocals_mdx_gpu(stereo, sr=SAMPLE_RATE)
                unload_separator_models()
                if vox_res is not None:
                    sep_input = vox_res["instrumental"]
                    vocals_mdx = vox_res["vocals"]
                    vocal_precleaned = True
            except Exception as exc:
                log.warning("Chart pipeline fallback triggered (%s): %s", "sep_input =".strip(), exc)
                sep_input = stereo
                vocals_mdx = None

        say(
            "separating",
            26,
            "Separando banda instrumental en 6 pistas (HTDemucs 6s)..."
            if has_6s
            else "Separando banda instrumental con UVR HTDemucs...",
        )
        if demucs_model is None:
            from demucs.pretrained import get_model as _get_demucs_model

            log.info("Lazy-loading HTDemucs fallback separator")
            demucs_model = _get_demucs_model("htdemucs_6s")
            demucs_model.eval()
        stems = separate_with_htdemucs(sep_input, demucs_model, device=demucs_device)
        if vocals_mdx is not None:
            stems["vocals"] = (vocals_mdx + stems.get("vocals", np.zeros_like(vocals_mdx))).astype(np.float32)

    drums_stereo = stems["drums"] if stems is not None else stereo
    drums_mono = drums_stereo.mean(axis=0).astype(np.float32)
    bass_stereo = stems.get("bass") if stems is not None else None

    lead_stereo = None
    if want_guitar and use_mel_guitar and used_roformer and (not use_f3_only) and (not use_f3_fusion):
        try:
            from pro_separator import separate_guitar_mel_roformer, unload_separator_models

            say("separating", 38, "Aislando guitarra de alta definición (Mel-Band RoFormer Guitar)...")
            mel_res = separate_guitar_mel_roformer(stereo, sr=SAMPLE_RATE, fast_mode=fast_mode)
            unload_separator_models()
            if mel_res is not None and "guitar" in mel_res:
                g_arr = mel_res["guitar"].astype(np.float32)
                if float(np.sqrt(np.mean(g_arr * g_arr))) > 1e-4:
                    lead_stereo = g_arr
                    used_mel_guitar = True
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "lead_stereo =".strip(), exc)
            lead_stereo = None

    if lead_stereo is None and stems is not None:
        if "guitar" in stems:
            lead_stereo, _ = build_smart_lead_stem(stems, sr=SAMPLE_RATE)
        elif "other" in stems:
            lead_stereo = stems["other"].astype(np.float32)
        else:
            lead_stereo = None
    lead_mono = lead_stereo.mean(axis=0).astype(np.float32) if lead_stereo is not None else full_mix_mono

    drum_extras: dict = {}
    if want_drums and not use_f3_only:
        say("inferring", 46, "Analizando tempo neural (Beat This!) y Pro Drums IA...")
        probs, active_drum_thresholds, drumsep_used, active_drums_mode = infer_pro_drums_probs(
            drums_stereo,
            onnx_sess,
            meta,
            drums_v4_sess=drums_v4_sess,
            drums_v4_meta=drums_v4_meta,
            drums_v5_sess=drums_v5_sess,
            drums_v5_meta=drums_v5_meta,
            drums_v7_sess=drums_v7_sess,
            drums_v7_meta=drums_v7_meta,
            drums_v8_sess=drums_v8_sess,
            drums_v8_meta=drums_v8_meta,
            tom_cqt_sess=tom_cqt_sess,
            drum_refiner_v10_sess=drum_refiner_v10_sess,
            drum_refiner_v11_sess=drum_refiner_v11_sess,
            use_drumsep=use_drumsep,
            use_strum_drums=use_strum_drums,
            use_conformer_v11=use_conformer_v11,
            strum_device=demucs_device,
            drums_mode=drums_mode,
            extras_out=drum_extras,
            on_drumsep=lambda: say(
                "inferring",
                52,
                "Refinando batería por pieza con DrumSep + Pro Drums IA...",
            ),
        )
    elif use_f3_only:
        probs = np.zeros((max(1, int(round(duration * FPS))), NUM_CLASSES), dtype=np.float32)
        active_drum_thresholds = [0.5] * NUM_CLASSES
        drumsep_used = False
        active_drums_mode = "fretformer_v3"
    else:
        probs = predict_drums_onnx(drums_mono, onnx_sess)
        active_drum_thresholds = [float(x) for x in meta["thresholds"]]
        drumsep_used = False
        active_drums_mode = "v1"

    if use_f3_only and bpm_override is None:
        # Let Fretformer 3 run its native masked-diffusion beat tracker (md-beat-1) directly
        beats, bpm, is_click, time_sig, downbeat_p = [0.0, 0.5], 120.0, True, 4, 0
        sync_lines = ["0 = B 120000", "0 = TS 4"]
        beat_tracker_used = "md_beat_this_f3"
        downbeat_tick = 0
        to_tick = make_tick_converter(beats, res=RES)
        to_sec = make_sec_converter(beats, res=RES)
    else:
        beats_h, bpm_h, click_h = estimate_smart_beat_grid(
            probs,
            drums_mono,
            lead_mono,
            duration,
            bpm_override=bpm_override,
            full_mix_mono=full_mix_mono,
        )
        beat_tracker_used = "heuristic"
        neural_res = None
        if use_neural_beats:
            try:
                from beat_tracker import track_beats_neural

                neural_res = track_beats_neural(
                    full_mix_mono,
                    duration,
                    sr=SAMPLE_RATE,
                    bpm_override=bpm_override,
                    device="cpu" if used_roformer else demucs_device,
                )
            except Exception as exc:
                log.warning("Chart pipeline fallback triggered (%s): %s", "neural_res =".strip(), exc)
                neural_res = None

        def _project_downbeat(dst_beats: list[float], src_beats: list[float], src_db_p: int, ts: int) -> int:
            ts_safe = max(1, int(ts))
            if not dst_beats or not src_beats:
                return int(src_db_p) % ts_safe
            src_idx = int(src_db_p) % ts_safe
            if src_idx + ts_safe < len(src_beats):
                src_idx += ts_safe
            if src_idx >= len(src_beats):
                return int(src_db_p) % ts_safe
            t_db = float(src_beats[src_idx])
            return int(np.argmin(np.abs(np.asarray(dst_beats, dtype=np.float64) - t_db))) % ts_safe

        time_sig = 4
        if bpm_override is not None:
            beats, bpm, is_click = beats_h, round(float(bpm_h), 3), True
            downbeat_p = _align_downbeat(beats, probs, fps=FPS)
            if neural_res is not None:
                beats_bt, bpm_bt, db_bt, _, ts_bt = neural_res
                time_sig = int(ts_bt)
                if abs(bpm_bt - bpm) <= 0.05 * bpm or abs(bpm_bt * 0.5 - bpm) <= 0.05 * bpm:
                    beat_tracker_used = "smart+beat_this"
                    downbeat_p = _project_downbeat(beats, beats_bt, int(db_bt), time_sig)
        elif click_h and (neural_res is None or neural_res[3]):
            beats, bpm, is_click = beats_h, round(float(bpm_h), 3), True
            if abs(bpm - round(bpm)) <= 0.08:
                bpm = float(round(bpm))
                dt_clean = 60.0 / bpm
                phase_anchor = beats[1] if (len(beats) >= 2 and beats[0] <= 1e-6) else (beats[0] if beats else 0.0)
                beats = _build_steady_beats(phase_anchor, dt_clean, duration)
            downbeat_p = _align_downbeat(beats, probs, fps=FPS)
            if neural_res is not None:
                beats_bt, bpm_bt, db_bt, _, ts_bt = neural_res
                time_sig = int(ts_bt)
                if abs(bpm_bt - bpm) <= 0.05 * bpm or abs(bpm_bt * 0.5 - bpm) <= 0.05 * bpm:
                    beat_tracker_used = "smart+beat_this"
                    downbeat_p = _project_downbeat(beats, beats_bt, int(db_bt), time_sig)
        elif click_h and neural_res is not None and not neural_res[3] and (0.85 <= neural_res[1] / max(1e-3, bpm_h) <= 1.18):
            beats_bt, bpm_bt, db_bt, _, ts_bt = neural_res
            err_h = _beat_grid_alignment_err(beats_h, probs, fps=FPS)
            err_bt = _beat_grid_alignment_err(beats_bt, probs, fps=FPS)
            if err_bt <= err_h + 0.002:
                beats, bpm, downbeat_p, is_click, time_sig = beats_bt, bpm_bt, int(db_bt), False, int(ts_bt)
                beat_tracker_used = "beat_this_elastic"
            else:
                beats, bpm, is_click, time_sig = beats_h, round(float(bpm_h), 3), True, int(ts_bt)
                downbeat_p = _align_downbeat(beats, probs, fps=FPS)
                beat_tracker_used = "smart+beat_this"
        elif neural_res is not None and (0.85 <= neural_res[1] / max(1e-3, bpm_h) <= 1.18):
            beats, bpm, downbeat_p, is_click, time_sig = neural_res
            beat_tracker_used = "beat_this" if is_click else "beat_this_elastic"
        else:
            beats, bpm, is_click = beats_h, bpm_h, click_h
            downbeat_p = _align_downbeat(beats, probs, fps=FPS)
        beats, downbeat_p = ensure_beats_start_at_zero(beats, downbeat_p=downbeat_p, time_sig=time_sig)
        beats, sync_lines = canonicalize_sync_track(beats, res=RES, time_sig=time_sig, downbeat_p=downbeat_p)
        downbeat_tick = downbeat_p * RES
        to_tick = make_tick_converter(beats, res=RES)
        to_sec = make_sec_converter(beats, res=RES)

    sections_ev = None
    repeating_secs: list[tuple[int, int, int]] = []
    total_bars = max(0, (len(beats) - downbeat_p) // max(1, time_sig))
    if use_structure and not (use_f3_only and bpm_override is None):
        try:
            from structure_analyzer import analyze_song_structure

            sections_ev, repeating_secs, total_bars = analyze_song_structure(
                full_mix_mono, lead_mono, beats, downbeat_p=downbeat_p, res=RES, sr=SAMPLE_RATE, stems=stems
            )
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "sections_ev =".strip(), exc)
            sections_ev = None
            repeating_secs = []

    # Optional Fretformer 3 pass (locked to our exact canonical beat grid & SyncTrack)
    f3_result: dict | None = None
    used_fretformer_v3 = False
    if use_f3_only or use_f3_fusion:
        f3_insts: list[str] = []
        if want_guitar:
            f3_insts.append("guitar")
        if want_drums:
            f3_insts.append("drums")
        if want_bass:
            f3_insts.append("bass")
        if f3_insts:
            try:
                from fretformer_v3 import fuse_drums_v12_probs_with_f3, run_fretformer_v3

                def _f3_prog(st: str, pct: int, msg: str) -> None:
                    mapped = 30 + int(round(pct * 0.54)) if use_f3_only else 58 + int(round(pct * 0.24))
                    say(st, min(85, mapped), msg)

                f3_use_native_beats = bool(use_f3_only and bpm_override is None)
                f3_style = ({1: "safe", 2: "standard", 3: "wild"}.get(int(sensitivity), "standard") if use_f3_only else "standard")
                f3_result = run_fretformer_v3(
                    stereo,
                    sr=SAMPLE_RATE,
                    instruments=f3_insts,
                    beats=None if f3_use_native_beats else beats,
                    sync_lines=None if f3_use_native_beats else sync_lines,
                    bpm=None if f3_use_native_beats else bpm,
                    resolution=RES,
                    difficulty="expert",
                    style=f3_style,
                    device="auto",
                    title=name,
                    artist=artist,
                    on_progress=_f3_prog,
                )
                if f3_use_native_beats and f3_result and f3_result.get("beats"):
                    beats = [float(b) for b in f3_result["beats"]]
                    bpm = float(f3_result.get("bpm") or bpm)
                    raw_sl = list(f3_result.get("sync_lines") or [])
                    if raw_sl:
                        # Strictly sort SyncTrack by (tick, 0 for B else 1) for 0ms Clone Hero sync
                        parsed_sl = []
                        for ln in raw_sl:
                            s_ln = str(ln).strip()
                            if "=" in s_ln:
                                try:
                                    tk_i = int(s_ln.split("=")[0].strip())
                                    parsed_sl.append((tk_i, 0 if "= B " in s_ln else 1, s_ln))
                                except Exception:
                                    pass
                        parsed_sl.sort(key=lambda x: (x[0], x[1]))
                        sync_lines = [x[2] for x in parsed_sl]
                    else:
                        beats, sync_lines = canonicalize_sync_track(beats, res=RES, time_sig=time_sig, downbeat_p=0)
                    total_bars = max(1, len(beats) // max(1, time_sig))
                    to_tick = make_tick_converter(beats, res=RES)
                    to_sec = make_sec_converter(beats, res=RES)
                used_fretformer_v3 = True
            except Exception as exc:
                log.warning("Fretformer 3 execution failed; falling back to local CH models: %s", exc)
                f3_result = None
                used_fretformer_v3 = False
                if use_f3_only:
                    # Recover local Pro Drums if F3-only failed unexpectedly
                    if want_drums and stems is not None:
                        probs, active_drum_thresholds, drumsep_used, active_drums_mode = infer_pro_drums_probs(
                            drums_stereo,
                            onnx_sess,
                            meta,
                            drums_v4_sess=drums_v4_sess,
                            drums_v4_meta=drums_v4_meta,
                            drums_v5_sess=drums_v5_sess,
                            drums_v5_meta=drums_v5_meta,
                            drums_v7_sess=drums_v7_sess,
                            drums_v7_meta=drums_v7_meta,
                            drums_v8_sess=drums_v8_sess,
                            drums_v8_meta=drums_v8_meta,
                            tom_cqt_sess=tom_cqt_sess,
                            drum_refiner_v10_sess=drum_refiner_v10_sess,
                            drum_refiner_v11_sess=drum_refiner_v11_sess,
                            use_drumsep=use_drumsep,
                            use_strum_drums=use_strum_drums,
                            use_conformer_v11=use_conformer_v11,
                            strum_device=demucs_device,
                            drums_mode=drums_mode,
                            extras_out=drum_extras,
                        )
                    use_f3_only = False

    f3_drums_data = (f3_result or {}).get("drums")
    f3_guitar_data = (f3_result or {}).get("guitar")
    f3_bass_data = (f3_result or {}).get("bass")

    if want_drums and use_f3_only and f3_drums_data and f3_drums_data.get("drum_notes"):
        drum_notes = list(f3_drums_data["drum_notes"])
        active_drums_mode = "fretformer_v3"
    elif want_drums:
        if use_f3_fusion and f3_drums_data and f3_drums_data.get("class_times"):
            try:
                from fretformer_v3 import fuse_drums_v12_probs_with_f3

                probs = fuse_drums_v12_probs_with_f3(probs, f3_drums_data["class_times"], fps=FPS)
                active_drums_mode = "fusion_v12_f3"
            except Exception as exc:
                log.warning("Drums F3 fusion skipped: %s", exc)
        if sections_ev:
            probs = _apply_section_drum_dynamics(probs, sections_ev, beats, downbeat_p, fps=FPS)
        if active_drums_mode in ("v7_ens", "v8_ens", "v10_ens", "v11_ens", "v12_clean", "fusion_v12_f3"):
            d_cfg = get_drum_decoder_cfg("v12_clean" if active_drums_mode == "fusion_v12_f3" else active_drums_mode)
            d_cfg.setdefault("use_dynamic_gap", True)
            hits = probs_to_hits(
                probs,
                active_drum_thresholds,
                sensitivity=sensitivity,
                drumsep_envs=drum_extras.get("ds_envs"),
                bpm=bpm,
                **d_cfg,
            )
        else:
            hits = probs_to_hits(probs, active_drum_thresholds, sensitivity=sensitivity, bpm=bpm, use_dynamic_gap=True)
        drum_notes = quantize_drum_hits(hits, to_tick, res=RES, to_sec=to_sec)
    else:
        drum_notes = []

    bp_notes = None
    ymt3_notes = None
    used_yourmt3 = False
    active_guitar_mode = resolve_guitar_mode(
        guitar_ensemble_mode,
        guitar_v12_model is not None,
        conformer_v1_available=guitar_conformer_v1 is not None,
        ff2_available=fretformer_v2 is not None,
    )
    use_ff2_direct = active_guitar_mode == GUITAR_MODE_FF2_DIRECT
    use_conformer_v1 = active_guitar_mode == GUITAR_MODE_CONFORMER_V1
    use_v12_gen = active_guitar_mode == GUITAR_MODE_V12_GEN
    guitar_v12_info: dict = {}
    if want_guitar and lead_stereo is not None and not use_conformer_v1 and not use_ff2_direct:
        bp_raw = None
        if use_basic_pitch and not use_v12_gen:
            try:
                from pitch_transcriber import transcribe_lead_midi_onnx

                say("guitar", 70, "Transcribiendo notas MIDI polifónicas (Basic Pitch ONNX)...")
                bp_raw = transcribe_lead_midi_onnx(lead_mono, sr=SAMPLE_RATE)
            except Exception as exc:
                log.warning("Chart pipeline fallback triggered (%s): %s", "bp_raw =".strip(), exc)
                bp_raw = None
        if use_yourmt3 and supports_complex_gpu():
            try:
                from yourmt3_transcriber import (
                    fuse_ymt3_and_bp_notes,
                    is_yourmt3_available,
                    transcribe_guitar_yourmt3,
                    unload_yourmt3,
                )

                if is_yourmt3_available():
                    say("guitar", 72, "Transcribiendo guitarra polifónica con YourMT3+ (MoE GPU)...")
                    ymt3_notes = transcribe_guitar_yourmt3(
                        lead_mono, sr=SAMPLE_RATE, device=demucs_device, isolated_guitar_stem=True
                    )
                    unload_yourmt3()
                    if ymt3_notes:
                        used_yourmt3 = True
                        if bp_raw:
                            bp_notes = fuse_ymt3_and_bp_notes(
                                ymt3_notes, bp_raw, *V8_YOURMT3_FUSE_WEIGHTS
                            )
                        else:
                            bp_notes = ymt3_notes
            except Exception as exc:
                log.warning("Chart pipeline fallback triggered (%s): %s", "ymt3_notes =".strip(), exc)
                ymt3_notes = None
                used_yourmt3 = False
        if bp_notes is None:
            bp_notes = bp_raw

    guitar_notes = []
    used_guitar_ai = False
    used_fretformer_v2 = False
    ff2_solos_raw: list[tuple[int, int | None]] = []
    ff2_sections_raw: list[tuple[int, str]] = []
    ff2_hopo_ticks: set[int] = set()
    ff2_tap_ticks: set[int] = set()
    f3_solos_ticks: list[tuple[int, int]] = []
    f3_sp_guitar: list[tuple[int, int]] = []
    f3_sp_drums: list[tuple[int, int]] = list((f3_drums_data or {}).get("star_power") or [])
    f3_sp_bass: list[tuple[int, int]] = []
    guitar_mode = ""
    g_hopo_probs = None
    g_tap_probs = None
    g_probs_27 = None
    if want_guitar and (use_f3_only or use_f3_fusion) and f3_guitar_data and f3_guitar_data.get("notes"):
        guitar_notes = list(f3_guitar_data["notes"])
        f3_solos_ticks = list(f3_guitar_data.get("solos") or [])
        f3_sp_guitar = list(f3_guitar_data.get("star_power") or [])
        f3_secs = list(f3_guitar_data.get("sections") or [])
        if len(f3_secs) >= 2:
            ts_div = max(1, int(time_sig))
            sections_ev = [
                {
                    "tick": int(s["tick"]),
                    "tick_end": int(f3_secs[i + 1]["tick"]) if i + 1 < len(f3_secs) else max(int(s["tick"]) + RES, len(beats) * RES),
                    "bar": int(s["tick"]) // max(1, RES * ts_div),
                    "bar_end": (int(f3_secs[i + 1]["tick"]) if i + 1 < len(f3_secs) else len(beats) * RES) // max(1, RES * ts_div),
                    "label": str(s["label"]),
                    "kind": "solo" if "solo" in str(s["label"]).lower() else "other",
                }
                for i, s in enumerate(f3_secs)
            ]
        guitar_mode = "fretformer_v3"
        used_guitar_ai = True
    elif want_guitar and stems is not None and use_ff2_direct:
        say("guitar", 74, "Generando Guitarra IA con Fretformer 2 sobre 6 stems reales...")
        try:
            guitar_notes, ff2_solos_raw, ff2_sections_raw, guitar_v12_info = run_guitar_ff2_direct(
                fretformer_v2,
                stems,
                stereo,
                beats,
                duration,
                res=RES,
            )
            if guitar_notes:
                for n in guitar_notes:
                    if n.get("tap"):
                        ff2_tap_ticks.add(int(n["tick"]))
                    elif n.get("hopo"):
                        ff2_hopo_ticks.add(int(n["tick"]))
                used_fretformer_v2 = True
                guitar_mode = GUITAR_MODE_FF2_DIRECT
                used_guitar_ai = True
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "guitar_ff2_direct", exc)
            guitar_notes = []
        if not guitar_notes and guitar_conformer_v1 is not None and lead_stereo is not None:
            say("guitar", 76, "Fallback Guitarra Conformer sobre stem aislado...")
            try:
                guitar_notes, g_hopo_probs, g_tap_probs, guitar_v12_info = run_guitar_conformer_v1(
                    guitar_conformer_v1,
                    lead_mono,
                    to_tick=to_tick,
                    to_sec=to_sec,
                    beats=beats,
                    downbeat_tick=downbeat_tick,
                    duration=duration,
                    sensitivity=sensitivity,
                    res=RES,
                    repeating_sections=repeating_secs,
                )
                guitar_mode = GUITAR_MODE_CONFORMER_V1
                used_guitar_ai = bool(guitar_notes)
            except Exception:
                guitar_notes = []
        if not guitar_notes and lead_stereo is not None:
            say("guitar", 76, "Analizando pista aislada de guitarra/otros...")
            guitar_notes = build_guitar_from_other_stem(lead_mono, to_tick, duration, sensitivity=sensitivity, res=RES)
            guitar_mode = "heuristic_fallback"
    elif want_guitar and lead_stereo is not None and use_conformer_v1:
        say("guitar", 74, "Generando Guitarra Neuronal Conformer sobre stem aislado...")
        try:
            guitar_notes, g_hopo_probs, g_tap_probs, guitar_v12_info = run_guitar_conformer_v1(
                guitar_conformer_v1,
                lead_mono,
                to_tick=to_tick,
                to_sec=to_sec,
                beats=beats,
                downbeat_tick=downbeat_tick,
                duration=duration,
                sensitivity=sensitivity,
                res=RES,
                repeating_sections=repeating_secs,
            )
            guitar_mode = GUITAR_MODE_CONFORMER_V1
            used_guitar_ai = bool(guitar_notes)
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "guitar_conformer_v1", exc)
            guitar_notes = []
        if not guitar_notes:
            say("guitar", 76, "Analizando pista aislada de guitarra/otros...")
            guitar_notes = build_guitar_from_other_stem(lead_mono, to_tick, duration, sensitivity=sensitivity, res=RES)
            guitar_mode = "heuristic_fallback"
    elif want_guitar and lead_stereo is not None and use_v12_gen:
        # FASE 4 clean flow: Transformer over the Beat This! grid + Best-of-N verifier. No guitar_v1..v7 / CQT / riff-lock.
        say("guitar", 74, "Generando Guitarra V12 (Transformer sobre grilla + Best-of-N=8 con verificador)...")
        try:
            v12_dev = str(next(guitar_v12_model.parameters()).device)
            guitar_notes, guitar_v12_info = run_guitar_v12_gen(
                guitar_v12_model,
                lead_mono,
                beats,
                int(downbeat_p),
                int(time_sig),
                float(bpm),
                ymt3_notes,
                device=v12_dev,
                res=RES,
                on_progress=lambda i, n: say("guitar", 74 + int(8 * i / max(1, n)), f"Guitarra V12: bloque {i}/{n} (Best-of-8)..."),
            )
            guitar_mode = GUITAR_MODE_V12_GEN
            used_guitar_ai = bool(guitar_notes)
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "guitar_v12_gen", exc)
            guitar_notes = []
        if not guitar_notes:
            say("guitar", 76, "Analizando pista aislada de guitarra/otros...")
            guitar_notes = build_guitar_from_other_stem(lead_mono, to_tick, duration, sensitivity=sensitivity, res=RES)
            guitar_mode = "heuristic_fallback"
    elif want_guitar and lead_stereo is not None:
        gtr_mono = lead_mono
        if guitar_sess is not None and guitar_meta is not None:
            is_v2 = int(guitar_meta.get("version", 1)) >= 2
            if is_v2 and guitar_v1_sess is not None:
                use_v123 = guitar_v2_sess is not None and int(guitar_meta.get("version", 1)) >= 3
                say(
                    "guitar",
                    74,
                    "Transcribiendo Guitarra IA v1+v2+v3 (por secciones) en tu RX 6600..."
                    if use_v123
                    else "Transcribiendo Guitarra IA v1+v2 (ensemble inteligente) en tu RX 6600...",
                )
                g_probs_v1 = predict_guitar_onnx(gtr_mono, guitar_v1_sess)
                g_probs_main = predict_guitar_v2_onnx(gtr_mono, guitar_sess)
                if use_v123:
                    g_probs_aux = predict_guitar_v2_onnx(gtr_mono, guitar_v2_sess)
                    n_g = min(len(g_probs_main), len(g_probs_aux))
                    g_probs_27 = 0.40 * g_probs_aux[:n_g] + 0.60 * g_probs_main[:n_g]
                    guitar_mode = "ensemble_v123"
                else:
                    g_probs_27 = g_probs_main
                    guitar_mode = "ensemble"
                if (
                    (guitar_v4_sess is not None or guitar_v6_sess is not None or guitar_v7_sess is not None)
                    and guitar_ensemble_mode in ("v1234", "v1_v4", "v12346", "v146", "v12346_v5on", "v7_ens", "v8_ens", "v10_ens")
                ):
                    try:
                        from guitar_v4_features import compute_guitar_v4_features

                        say(
                            "guitar",
                            76,
                            "Refinando Guitarra V10 (Split-Heads + YourMT3+ + V5 Onset)..."
                            if guitar_v7_sess is not None and guitar_ensemble_mode == "v10_ens"
                            else (
                                "Refinando Guitarra V8 (Split-Heads + YourMT3+ + V5 Onset)..."
                                if guitar_v7_sess is not None and guitar_ensemble_mode == "v8_ens"
                                else (
                                    "Refinando Guitarra V7 (Split-Heads + PitchContour + V5 Onset)..."
                                    if guitar_v7_sess is not None and guitar_ensemble_mode == "v7_ens"
                                    else (
                                        "Refinando Guitarra V6 Conformer + V5 Onset (v1+v2+v3+v4+v6+v5on)..."
                                        if guitar_v6_sess is not None and guitar_ensemble_mode in ("v12346", "v146", "v12346_v5on", "v7_ens", "v8_ens", "v10_ens")
                                        else "Refinando Guitarra Multimodal v1+v2+v3+v4 (Basic Pitch + HOPO/Tap)..."
                                    )
                                )
                            ),
                        )
                        f5 = compute_guitar_v4_features(gtr_mono, sr=SAMPLE_RATE)
                        p4_27 = None
                        if guitar_v4_sess is not None:
                            p4_full = predict_multichannel_onnx(f5, guitar_v4_sess, 29)
                            if len(p4_full):
                                p4_27 = p4_full[:, :27]
                                g_hopo_probs = p4_full[:, 27]
                                g_tap_probs = p4_full[:, 28]

                        p6_27 = None
                        if guitar_v6_sess is not None and guitar_ensemble_mode in ("v12346", "v146", "v12346_v5on", "v7_ens", "v8_ens", "v10_ens"):
                            p6_full = predict_multichannel_onnx(f5, guitar_v6_sess, 29)
                            if len(p6_full):
                                p6_27 = p6_full[:, :27]
                                if g_hopo_probs is None:
                                    g_hopo_probs = p6_full[:, 27]
                                    g_tap_probs = p6_full[:, 28]

                        p7_27 = None
                        if guitar_v7_sess is not None and guitar_ensemble_mode in ("v7_ens", "v8_ens", "v10_ens"):
                            p7_full = predict_multichannel_onnx(f5, guitar_v7_sess, 29)
                            if len(p7_full):
                                p7_27 = p7_full[:, :27]
                                if g_hopo_probs is None:
                                    g_hopo_probs = p7_full[:, 27]
                                    g_tap_probs = p7_full[:, 28]

                        if guitar_ensemble_mode in ("v7_ens", "v8_ens", "v10_ens") and p6_27 is not None and p4_27 is not None:
                            g_probs_27 = blend_guitar_v7_split_heads(g_probs_27, p4_27, p6_27, p7=p7_27)
                            guitar_mode = "ensemble_v8" if (guitar_ensemble_mode in ("v8_ens", "v10_ens") and (used_yourmt3 or used_mel_guitar)) else "ensemble_v7"
                        elif p6_27 is not None and guitar_ensemble_mode in ("v12346", "v12346_v5on", "v7_ens", "v8_ens", "v10_ens"):
                            if p4_27 is not None:
                                n_all = min(len(g_probs_27), len(p4_27), len(p6_27))
                                g_probs_27 = (0.25 * g_probs_27[:n_all] + 0.25 * p4_27[:n_all] + 0.50 * p6_27[:n_all]).astype(
                                    np.float32, copy=False
                                )
                            else:
                                n_all = min(len(g_probs_27), len(p6_27))
                                g_probs_27 = (0.40 * g_probs_27[:n_all] + 0.60 * p6_27[:n_all]).astype(
                                    np.float32, copy=False
                                )
                            guitar_mode = "ensemble_v12346"
                        elif p6_27 is not None and p4_27 is not None and guitar_ensemble_mode == "v146":
                            n_46 = min(len(p4_27), len(p6_27))
                            g_probs_27 = (0.35 * p4_27[:n_46] + 0.65 * p6_27[:n_46]).astype(np.float32, copy=False)
                            guitar_mode = "ensemble_v146"
                        elif p4_27 is not None:
                            if guitar_ensemble_mode == "v1_v4":
                                g_probs_27 = p4_27
                                guitar_mode = "ensemble_v14"
                            else:
                                n_g4 = min(len(g_probs_27), len(p4_27))
                                g_probs_27 = (0.45 * g_probs_27[:n_g4] + 0.55 * p4_27[:n_g4]).astype(np.float32, copy=False)
                                guitar_mode = "ensemble_v1234"

                        if (
                            guitar_ensemble_mode in ("v12346_v5on", "v7_ens", "v8_ens", "v10_ens")
                            and guitar_v5_enc_sess is not None
                            and guitar_v5_dec_sess is not None
                            and len(beats) >= 2
                        ):
                            try:
                                from beat_grid_utils import STYLE_TO_ID, beats_list_to_16th_grid, pool_features_to_16th
                                from guitar_v5_decoder import project_v5_onsets_to_100fps, rollout_guitar_v5_tokens_onnx

                                grid_t, bpms_g, pib_g, bar_idx_g = beats_list_to_16th_grid(
                                    beats, time_sig=time_sig, downbeat_p=downbeat_p
                                )
                                feat_16, keep = pool_features_to_16th(f5, grid_t, t_start_sec=0.0, fps=FPS)
                                if len(keep) > 0:
                                    sub_t = grid_t[keep]
                                    bpm_n = ((bpms_g[keep] - 120.0) / 40.0).astype(np.float32)
                                    _, p17_5, _, _ = rollout_guitar_v5_tokens_onnx(
                                        feat_16,
                                        pib_g[keep],
                                        (bar_idx_g[keep] % 4),
                                        bpm_n,
                                        guitar_v5_enc_sess,
                                        guitar_v5_dec_sess,
                                        style_id=STYLE_TO_ID["rb"],
                                        win_len=256,
                                        overlap=64,
                                    )
                                    n_s = min(len(g_probs_v1), len(g_probs_27))
                                    v5_on = project_v5_onsets_to_100fps(p17_5, sub_t, n_s, fps=FPS)
                                    if len(v5_on) == n_s:
                                        g_probs_v1 = g_probs_v1[:n_s].copy()
                                        g_probs_27 = g_probs_27[:n_s].copy()
                                        g_probs_v1[:, 0] = 0.85 * g_probs_v1[:, 0] + 0.15 * v5_on
                                        g_probs_27[:, 0] = 0.85 * g_probs_27[:, 0] + 0.15 * v5_on
                                        if guitar_mode not in ("ensemble_v7", "ensemble_v8"):
                                            guitar_mode = "ensemble_v12346_v5on"
                            except Exception as exc:
                                log.warning("Chart pipeline non-fatal stage error: %s", exc)
                    except Exception as exc:
                        log.warning("Chart pipeline fallback triggered (%s): %s", "g_hopo_probs =".strip(), exc)
                        g_hopo_probs = None
                        g_tap_probs = None
                if guitar_mode in ("ensemble_v7", "ensemble_v8"):
                    guitar_notes = decode_guitar_ensemble_probs(
                        g_probs_v1,
                        g_probs_27,
                        to_tick=to_tick,
                        to_sec=to_sec,
                        guitar_mono=gtr_mono,
                        beats=beats,
                        downbeat_tick=downbeat_tick,
                        duration=duration,
                        sensitivity=sensitivity,
                        res=RES,
                        is_click_grid=is_click,
                        bp_notes=bp_notes,
                        repeating_sections=repeating_secs,
                        sections=sections_ev,
                        **V7_GUITAR_DECODER_CFG,
                    )
                else:
                    guitar_notes = decode_guitar_ensemble_probs(
                        g_probs_v1,
                        g_probs_27,
                        to_tick=to_tick,
                        to_sec=to_sec,
                        guitar_mono=gtr_mono,
                        beats=beats,
                        downbeat_tick=downbeat_tick,
                        duration=duration,
                        sensitivity=sensitivity,
                        res=RES,
                        onset_th=0.35,
                        is_click_grid=is_click,
                        bp_notes=bp_notes,
                        repeating_sections=repeating_secs,
                        sections=sections_ev,
                    )
                if (
                    guitar_ensemble_mode == "v10_ens"
                    and use_fretformer_v2
                    and guitar_notes
                    and g_probs_27 is not None
                    and len(beats) >= 2
                ):
                    try:
                        from fretformer_v2 import FretformerV2, is_fretformer_available
                        from guitar_v10_hybrid import apply_surgical_ff2_chord_rescue, enforce_guitar_ergonomics_and_memory

                        if is_fretformer_available():
                            say("guitar", 79, "Rescatando acordes, HOPOs y Solos humanos con Fretformer 2 (V10)...")
                            ff_runner = fretformer_v2 if fretformer_v2 is not None else FretformerV2()
                            if used_roformer:
                                ff_stems = build_4stem_view_from_roformer(stems, stereo)
                            else:
                                ff_stems = stems
                            ff_out = ff_runner.transcribe_stems(
                                ff_stems,
                                stereo,
                                beats,
                                audio_duration=duration,
                                difficulties=("expert",),
                                temperature=V10_FF2_TEMPERATURE,
                                top_p=V10_FF2_TOP_P,
                                sr=SAMPLE_RATE,
                                res=RES,
                            )
                            ff_exp = ff_out.get("expert") or {}
                            ff_notes = ff_exp.get("notes") or []
                            if ff_notes:
                                guitar_notes = apply_surgical_ff2_chord_rescue(
                                    guitar_notes,
                                    g_probs_27,
                                    ff_notes,
                                    add_v8_min=V10_FF2_ADD_V8_MIN,
                                )
                                guitar_notes = enforce_guitar_ergonomics_and_memory(
                                    guitar_notes,
                                    res=RES,
                                    downbeat_tick=downbeat_tick,
                                    repeating_sections=repeating_secs,
                                )
                                for n in guitar_notes:
                                    if n.get("tap"):
                                        ff2_tap_ticks.add(int(n["tick"]))
                                    elif n.get("hopo"):
                                        ff2_hopo_ticks.add(int(n["tick"]))
                                ff2_solos_raw = list(ff_exp.get("solos") or [])
                                ff2_sections_raw = list(ff_exp.get("sections") or [])
                                used_fretformer_v2 = True
                                guitar_mode = "ensemble_v10"
                    except Exception as exc:
                        log.warning("Chart pipeline fallback triggered (%s): %s", "used_fretformer_v2 =".strip(), exc)
                        used_fretformer_v2 = False
                if guitar_notes and not used_fretformer_v2:
                    try:
                        from guitar_v10_hybrid import enforce_guitar_ergonomics_and_memory

                        guitar_notes = enforce_guitar_ergonomics_and_memory(
                            guitar_notes,
                            res=RES,
                            downbeat_tick=downbeat_tick,
                            repeating_sections=repeating_secs,
                        )
                    except Exception as exc:
                        log.warning("Chart pipeline non-fatal stage error: %s", exc)
            elif is_v2:
                say("guitar", 76, "Transcribiendo Guitarra IA v2 (trastes, acordes y riffs) en tu RX 6600...")
                g_probs = predict_guitar_v2_onnx(gtr_mono, guitar_sess)
                guitar_notes = decode_guitar_v2_probs(
                    g_probs,
                    to_tick=to_tick,
                    to_sec=to_sec,
                    guitar_mono=gtr_mono,
                    beats=beats,
                    downbeat_tick=downbeat_tick,
                    duration=duration,
                    sensitivity=sensitivity,
                    res=RES,
                    onset_th=float(guitar_meta.get("onset_th", 0.45)),
                )
                guitar_mode = "v2"
            else:
                say("guitar", 76, "Transcribiendo Guitarra IA (trastes, acordes y sustains) en tu RX 6600...")
                g_probs = predict_guitar_onnx(gtr_mono, guitar_sess)
                guitar_notes = decode_guitar_probs(
                    g_probs,
                    to_tick=to_tick,
                    to_sec=to_sec,
                    guitar_mono=gtr_mono,
                    duration=duration,
                    sensitivity=sensitivity,
                    res=RES,
                    onset_th=float(guitar_meta.get("onset_th", 0.35)),
                )
                guitar_mode = "v1"
            used_guitar_ai = True
        else:
            say("guitar", 76, "Analizando pista aislada de guitarra/otros...")
            guitar_notes = build_guitar_from_other_stem(gtr_mono, to_tick, duration, sensitivity=sensitivity, res=RES)

    bass_notes: list[dict] = []
    bass_mode = "none"
    if want_bass and (use_f3_only or use_f3_fusion) and f3_bass_data and f3_bass_data.get("notes"):
        bass_notes = list(f3_bass_data["notes"])
        f3_sp_bass = list(f3_bass_data.get("star_power") or [])
        bass_mode = "fretformer_v3"
    elif want_bass and bass_stereo is not None:
        if bass_v1_sess is not None:
            try:
                from bass_v1_model import BASS_NUM_OUTPUTS, compute_bass_v1_features
                from guitar_decoder import decode_guitar_v2_probs

                say("bass", 82, "Transcribiendo Bajo IA Neuronal V9 (BassConformerV1)...")
                bass_mono = bass_stereo.mean(axis=0).astype(np.float32)
                b_peak = float(np.max(np.abs(bass_mono))) if len(bass_mono) else 0.0
                if b_peak > 1e-6:
                    bass_mono = (bass_mono * (0.95 / b_peak)).astype(np.float32, copy=False)
                f3_bass = compute_bass_v1_features(bass_mono, sr=SAMPLE_RATE)
                p_bass = predict_multichannel_onnx(f3_bass, bass_v1_sess, BASS_NUM_OUTPUTS)
                bass_notes = decode_guitar_v2_probs(
                    p_bass,
                    to_tick=to_tick,
                    to_sec=to_sec,
                    guitar_mono=bass_mono,
                    beats=beats,
                    downbeat_tick=downbeat_tick,
                    duration=duration,
                    sensitivity=sensitivity,
                    res=RES,
                    onset_th=V9_BASS_ONSET_TH,
                )
                bass_mode = "bass_v1_neural"
            except Exception as exc:
                log.warning("Chart pipeline fallback triggered (%s): %s", "bass_notes =".strip(), exc)
                bass_notes = []
                bass_mode = "none"
        if not bass_notes and bass_mode != "bass_v1_neural":
            try:
                from bass_transcriber import transcribe_bass_expert

                say("bass", 82, "Transcribiendo Bajo IA (ExpertDoubleBass DSP)...")
                bass_notes = transcribe_bass_expert(
                    bass_stereo=bass_stereo,
                    beats=beats,
                    to_tick=to_tick,
                    to_sec=to_sec,
                    duration=duration,
                    downbeat_tick=downbeat_tick,
                    drum_probs=probs,
                    repeating_sections=repeating_secs,
                    sensitivity=sensitivity,
                    res=RES,
                    sr=SAMPLE_RATE,
                )
                if bass_notes:
                    bass_mode = "bass_dsp"
            except Exception as exc:
                log.warning("Chart pipeline fallback triggered (%s): %s", "bass_notes =".strip(), exc)
                bass_notes = []
                bass_mode = "none"

    if not drum_notes and not guitar_notes and not bass_notes:
        raise RuntimeError("No se detectaron notas suficientes en el audio.")

    audio_files: list[dict] = []
    if include_stems:
        say("encoding", 87, "Codificando pistas con sonorización de fase exacta...")
        drums_out = _soft_limit_stereo(drums_stereo)
        guitar_out = _soft_limit_stereo(lead_stereo) if (lead_stereo is not None and want_guitar) else None
        bass_out = _soft_limit_stereo(bass_stereo) if (bass_stereo is not None and bass_notes) else None
        backing_raw = stereo.copy()
        if want_drums and drum_notes:
            backing_raw = backing_raw - drums_out
        if guitar_out is not None:
            backing_raw = backing_raw - guitar_out
        if bass_out is not None:
            backing_raw = backing_raw - bass_out
        backing_out = _soft_limit_stereo(backing_raw)

        if want_drums and drum_notes:
            audio_files.append({"name": "drums.ogg", "data": encode_ogg_ffmpeg(drums_out, sr=SAMPLE_RATE, quality=6)})
        if guitar_out is not None:
            audio_files.append({"name": "guitar.ogg", "data": encode_ogg_ffmpeg(guitar_out, sr=SAMPLE_RATE, quality=6)})
        if bass_out is not None:
            audio_files.append({"name": "bass.ogg", "data": encode_ogg_ffmpeg(bass_out, sr=SAMPLE_RATE, quality=6)})
        audio_files.append({"name": "song.ogg", "data": encode_ogg_ffmpeg(backing_out, sr=SAMPLE_RATE, quality=6)})
    else:
        ext = (Path(orig_filename).suffix or "").lower()
        if ext in (".ogg", ".opus", ".mp3", ".wav"):
            audio_files.append({"name": f"song{ext}", "data": orig_bytes})
        else:
            audio_files.append({"name": "song.ogg", "data": encode_ogg_ffmpeg(stereo, sr=SAMPLE_RATE, quality=6)})

    sp_guitar = []
    sp_drums = []
    sp_bass = []
    solo_ranges = []
    hopo_count = 0
    tap_count = 0
    # Prefer Fretformer 2 human-authored sections when it predicted >= 3 structured sections
    if used_fretformer_v2 and len(ff2_sections_raw) >= 3:
        _FF_LABELS = {
            "intro": "Intro",
            "verse": "Verso",
            "build": "Pre-Coro",
            "chorus": "Estribillo",
            "bridge": "Puente",
            "solo": "Solo",
            "breakdown": "Breakdown",
            "drop": "Drop",
            "instrumental": "Instrumental",
            "outro": "Outro",
            "other": "Parte",
        }
        ff_counts: dict[str, int] = {}
        ff_secs_built: list[dict] = []
        ts_div = max(1, int(time_sig))
        for idx_s, (b_idx, s_type) in enumerate(ff2_sections_raw):
            tk_s = int(b_idx) * RES
            nxt_b = int(ff2_sections_raw[idx_s + 1][0]) if idx_s + 1 < len(ff2_sections_raw) else len(beats)
            if ff_secs_built and tk_s <= ff_secs_built[-1]["tick"]:
                continue
            ff_counts[s_type] = ff_counts.get(s_type, 0) + 1
            base_lbl = _FF_LABELS.get(s_type, s_type.title())
            lbl = base_lbl if s_type in ("intro", "outro") or ff_counts[s_type] == 1 else f"{base_lbl} {ff_counts[s_type]}"
            ff_secs_built.append({
                "tick": tk_s,
                "tick_end": int(nxt_b) * RES,
                "bar": int(b_idx) // ts_div,
                "bar_end": max(int(b_idx) // ts_div + 1, int(nxt_b) // ts_div),
                "label": lbl,
                "kind": "prechorus" if s_type == "build" else s_type,
            })
        if len(ff_secs_built) >= 3:
            sections_ev = ff_secs_built

    if use_structure:
        try:
            from guitar_config import GUITAR_FPS
            from structure_analyzer import annotate_guitar_hopos, extract_solo_ranges, generate_star_power_phrases

            if guitar_notes:
                if guitar_mode not in (GUITAR_MODE_V12_GEN, GUITAR_MODE_FF2_DIRECT, "fretformer_v3"):  # V12 / FF2 / F3 predict HOPO/TAP natively
                    annotate_guitar_hopos(
                        guitar_notes,
                        res=RES,
                        sections=sections_ev,
                        hopo_probs=g_hopo_probs,
                        tap_probs=g_tap_probs,
                        fps=GUITAR_FPS,
                    )
                # Preserve Fretformer 2 human-authored HOPO & Tap annotations safely (respecting C3 single-note rules)
                if ff2_hopo_ticks or ff2_tap_ticks:
                    for idx_n, n in enumerate(guitar_notes):
                        tk_n = int(n["tick"])
                        if tk_n in ff2_tap_ticks and len(n["lanes"]) == 1:
                            n["tap"] = True
                            n["hopo"] = False
                        elif tk_n in ff2_hopo_ticks and len(n["lanes"]) == 1 and idx_n > 0:
                            prev_l = guitar_notes[idx_n - 1]["lanes"]
                            if len(prev_l) == 1 and prev_l[0] != n["lanes"][0] and not n.get("tap"):
                                n["hopo"] = True
                hopo_count = sum(1 for n in guitar_notes if n.get("hopo"))
                tap_count = sum(1 for n in guitar_notes if n.get("tap"))
                if f3_solos_ticks:
                    solo_ranges = list(f3_solos_ticks)
                elif used_fretformer_v2 and ff2_solos_raw:
                    ff_ranges: list[tuple[int, int]] = []
                    last_g_tk = int(guitar_notes[-1]["tick"])
                    for sb, eb in ff2_solos_raw:
                        s_tk = int(sb) * RES
                        e_tk = int(eb) * RES if eb is not None else last_g_tk
                        in_s = [int(n["tick"]) for n in guitar_notes if s_tk <= int(n["tick"]) <= e_tk]
                        if len(in_s) >= 8 and in_s[-1] > in_s[0]:
                            ff_ranges.append((in_s[0], in_s[-1]))
                    solo_ranges = ff_ranges or extract_solo_ranges(sections_ev, guitar_notes, min_notes=12)
                else:
                    solo_ranges = extract_solo_ranges(sections_ev, guitar_notes, min_notes=12)
                sp_guitar = f3_sp_guitar or generate_star_power_phrases(
                    [n["tick"] for n in guitar_notes], total_bars, downbeat_tick, res=RES, sections=sections_ev
                )
            if drum_notes:
                sp_drums = (f3_sp_drums if use_f3_only else []) or generate_star_power_phrases(
                    [tk for tk, _, _ in drum_notes], total_bars, downbeat_tick, res=RES, sections=sections_ev
                )
            if bass_notes:
                sp_bass = f3_sp_bass or generate_star_power_phrases(
                    [n["tick"] for n in bass_notes], total_bars, downbeat_tick, res=RES, sections=sections_ev
                )
        except Exception as exc:
            log.warning("Chart pipeline non-fatal stage error: %s", exc)

    guitar_diffs: dict[str, list[dict]] | None = None
    bass_diffs: dict[str, list[dict]] | None = None
    drum_diffs: dict[str, list[tuple[int, int, bool]]] | None = None
    emhx_used = False
    if use_emhx:
        try:
            from emhx_downcharter import downchart_guitar_or_bass, downchart_pro_drums

            say("packaging", 93, "Generando dificultades EMHX (Expert / Hard / Medium / Easy)...")
            if guitar_notes:
                guitar_diffs = downchart_guitar_or_bass(
                    guitar_notes, bpm=bpm, downbeat_tick=downbeat_tick, res=RES, is_bass=False
                )
                guitar_notes = guitar_diffs["expert"]
            if bass_notes:
                bass_diffs = downchart_guitar_or_bass(
                    bass_notes, bpm=bpm, downbeat_tick=downbeat_tick, res=RES, is_bass=True
                )
                bass_notes = bass_diffs["expert"]
            if drum_notes:
                drum_diffs = downchart_pro_drums(
                    drum_notes, bpm=bpm, downbeat_tick=downbeat_tick, res=RES
                )
                drum_notes = drum_diffs["expert"]
            emhx_used = True
        except Exception as exc:
            log.warning("Chart pipeline fallback triggered (%s): %s", "guitar_diffs =".strip(), exc)
            guitar_diffs = None
            bass_diffs = None
            drum_diffs = None
            emhx_used = False

    tom_cqt_used = bool(drum_extras.get("tom_cqt_used", False))
    strum_used = bool(drum_extras.get("strum_used", False))
    refiner_v10_used = bool(drum_extras.get("refiner_v10_used", False))
    refiner_v11_used = bool(drum_extras.get("refiner_v11_used", False))
    conformer_v11_used = bool(drum_extras.get("conformer_v11_used", False))
    _d_tags = {
        "fretformer_v3": "Pro Drums (Fretformer 3)",
        "fusion_v12_f3": "Pro Drums Fusion (CH AI + Fretformer 3)",
        "v12_clean": (
            "Pro Drums V12 Clean (ConformerV12+RefinerV11 2-Pass) + DrumSep"
            if refiner_v11_used
            else "Pro Drums V12 Clean (ConformerV12) + DrumSep"
        ),
        "v11_ens": "Pro Drums V11 (Conformer46M+STRUM+V8+TomCQT+RefinerV10/V11) + DrumSep",
        "v10_ens": (
            "Pro Drums V10 (V8+STRUM+TomCQT+RefinerV10) + DrumSep"
            if (strum_used and refiner_v10_used)
            else ("Pro Drums V10 (V8+STRUM+TomCQT) + DrumSep" if strum_used else "Pro Drums V10 (V8+RefinerV10) + DrumSep")
        ),
        "v8_ens": "Pro Drums V8 (v1+v4+v5+v7+v8+TomCQT) + DrumSep" if tom_cqt_used else "Pro Drums V8 (v1+v4+v5+v7+v8) + DrumSep",
        "v7_ens": "Pro Drums V7 (v1+v4+v5+v7) + DrumSep" if drumsep_used else "Pro Drums V7 (v1+v4+v5+v7)",
        "v1_v4_v5_surg": "Pro Drums v1+v4+v5(surg) + DrumSep" if drumsep_used else "Pro Drums v1+v4+v5(surg)",
        "v1_v4_ens": "Pro Drums v1+v4 + DrumSep" if drumsep_used else "Pro Drums v1+v4",
        "v4_7ch": "Pro Drums v4 + DrumSep" if drumsep_used else "Pro Drums v4",
    }
    d_tag = _d_tags.get(active_drums_mode, "Pro Drums + DrumSep" if drumsep_used else "Pro Drums")
    _g_tags = {
        "fretformer_v3": "Guitar (Fretformer 3)",
        "ff2_direct": "Guitar IA (Fretformer 2)",
        "conformer_v1": "Guitar IA Conformer (Isolated Stem)",
        "v12_gen": "Guitar IA V12 (Transformer + YourMT3+)" if used_yourmt3 else "Guitar IA V12 (Transformer)",
        "ensemble_v10": "Guitar IA V10 (Split-Heads + YourMT3+ + Fretformer 2)",
        "ensemble_v8": "Guitar IA V8 (Split-Heads + YourMT3+)" if used_yourmt3 else "Guitar IA V8 (Split-Heads)",
        "ensemble_v7": "Guitar IA V7 (v1+v2+v3+v4+v6+v7+v5on)",
        "ensemble_v12346_v5on": "Guitar IA v1+v2+v3+v4+v6+v5on",
        "ensemble_v12346": "Guitar IA v1+v2+v3+v4+v6",
        "ensemble_v146": "Guitar IA v1+v4+v6",
        "ensemble_v1234": "Guitar IA v1+v2+v3+v4",
        "ensemble_v14": "Guitar IA v1+v4",
        "ensemble_v123": "Guitar IA v1+v2+v3",
        "ensemble": "Guitar IA v1+v2",
        "v2": "Guitar IA v2",
    }
    g_tag = _g_tags.get(guitar_mode, "Guitar IA" if used_guitar_ai else "")
    sep_tag = (
        "BS-Roformer-SW + Mel-Band Guitar"
        if (used_roformer and used_mel_guitar)
        else ("BS-Roformer 6s" if used_roformer else ("MDX+HTDemucs 6s" if (vocal_precleaned and has_6s) else ("HTDemucs 6s" if has_6s else "HTDemucs")))
    )
    b_tag = (
        "Bass (Fretformer 3)"
        if bass_mode == "fretformer_v3"
        else ("Bass IA V9 (Neural)" if bass_mode == "bass_v1_neural" else "Bass IA")
    ) if bass_notes else ""
    emhx_tag = "EMHX" if emhx_used else ""
    attr_tag = "Built with Autochart" if used_fretformer_v3 else ""
    tags = [t for t in (sep_tag if stems is not None else "Melsplit", d_tag, g_tag, b_tag, emhx_tag, attr_tag) if t]
    charter_label = f"CH AI Studio ({' + '.join(tags)})"

    say("packaging", 96, "Generando notes.chart EMHX (12 pistas) y empaquetando .sng...")
    chart_text = render_chart_text(
        name,
        artist,
        beats,
        drum_notes,
        guitar_notes,
        res=RES,
        charter_label=charter_label,
        sections=sections_ev,
        star_power_guitar=sp_guitar or None,
        star_power_drums=sp_drums or None,
        solo_ranges=solo_ranges or None,
        bass_notes=bass_notes or None,
        star_power_bass=sp_bass or None,
        time_sig=time_sig,
        downbeat_p=downbeat_p,
        sync_lines=sync_lines,
        guitar_diffs=guitar_diffs,
        bass_diffs=bass_diffs,
        drum_diffs=drum_diffs,
    )
    sng_bytes = build_sng_package(
        name=name,
        artist=artist,
        duration=duration,
        chart_text=chart_text,
        audio_files=audio_files,
        has_drums=len(drum_notes) > 0,
        has_guitar=len(guitar_notes) > 0,
        has_bass=len(bass_notes) > 0,
        charter_label=charter_label,
    )

    cymbals = sum(1 for _, l, c in drum_notes if c and l in (2, 3, 4))
    toms = sum(1 for _, l, c in drum_notes if not c and l in (2, 3, 4))
    emhx_counts = {
        "guitar": {k: len(v) for k, v in (guitar_diffs or {}).items()},
        "bass": {k: len(v) for k, v in (bass_diffs or {}).items()},
        "drums": {k: len(v) for k, v in (drum_diffs or {}).items()},
    }
    summary = {
        "version": "V11",
        "aiEngine": req_engine,
        "fretformerV3": used_fretformer_v3,
        "bpm": round(bpm, 1),
        "duration": round(duration, 2),
        "guitarNotes": len(guitar_notes),
        "bassNotes": len(bass_notes),
        "bassMode": bass_mode,
        "bassNeural": bool(bass_mode == "bass_v1_neural"),
        "drumHits": len(drum_notes),
        "cymbals": cymbals,
        "toms": toms,
        "stemsIncluded": include_stems,
        "guitarAi": used_guitar_ai,
        "guitarV12": guitar_v12_info,
        "fretformerV2": used_fretformer_v2,
        "drumsConformerV11": conformer_v11_used,
        "strumDrums": strum_used,
        "drumRefinerV10": refiner_v10_used,
        "drumRefinerV11": refiner_v11_used,
        "emhx": emhx_used,
        "emhxCounts": emhx_counts,
        "separator": (
            "bs_roformer_sw+mel_guitar"
            if (used_roformer and used_mel_guitar)
            else ("bs_roformer_6s" if used_roformer else ("mdx+htdemucs_6s" if (vocal_precleaned and has_6s) else ("htdemucs_6s" if has_6s else "htdemucs")))
        ),
        "melGuitar": used_mel_guitar,
        "tomCqt": tom_cqt_used,
        "yourmt3": used_yourmt3,
        "yourmt3Notes": len(ymt3_notes) if ymt3_notes else 0,
        "vocalPreclean": vocal_precleaned,
        "drumsep": drumsep_used,
        "drumsMode": active_drums_mode,
        "guitarMode": guitar_mode or ("heuristic" if guitar_notes else "none"),
        "beatTracker": beat_tracker_used,
        "timeSig": time_sig,
        "isClickGrid": bool(is_click),
        "basicPitchNotes": len(bp_notes) if bp_notes else 0,
        "sections": len(sections_ev) if sections_ev else 0,
        "solos": len(solo_ranges),
        "hopos": hopo_count,
        "taps": tap_count,
        "starPower": len(sp_guitar),
    }
    say("done", 100, "¡Chart IA V11 EMHX generado!")
    return sng_bytes, summary
