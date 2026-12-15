"""Phase 1 (V10): Full Dev calibration + Frozen 4-Slice Blind Benchmark for Fretformer 2 Guitar vs V8 Prod."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from chart_builder import normalize_loudness_stereo, separate_with_htdemucs
from config import CHECKPOINTS_DIR, ML_ROOT, SAMPLE_RATE
from demucs.pretrained import get_model
from device_utils import get_torch_device_str
from eval_v4_benchmark import _score_g
from eval_v5_benchmark import _with_sustain_flag
from eval_v8_phase1 import BLIND_SLICES, DEFAULT_V8_BENCH_DIR
from fretformer_v2 import (
    FretformerV2,
    _to_mono_22k,
    decode_fretformer_structure,
    decode_fretformer_tokens,
    events_to_ch_notes,
)
from guitar_decoder import _score_matched_guitar_pairs
from pro_separator import separate_guitar_mel_roformer, separate_roformer_6s, unload_separator_models
from v8_limits import apply_resource_limits, gpu_cooldown
from v8_utils import load_song_mix_linux
import v10_progress as vp

V10_CACHE_DIR = ML_ROOT / "data_v8_ext4" / "v10_bench_cache"
REPORT_OUT = CHECKPOINTS_DIR / "v10_phase1_fretformer_report.json"


def _extract_htdemucs_beat_mel(
    ff: FretformerV2,
    demucs_model,
    s: dict,
    meta: dict,
    device: str,
) -> tuple[np.ndarray, int]:
    stereo = normalize_loudness_stereo(load_song_mix_linux(s, target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)
    stems = separate_with_htdemucs(stereo, demucs_model, device=device)
    other_folded = stems["other"] + stems["piano"]
    stems_22k = {
        "full": _to_mono_22k(stereo, sr=SAMPLE_RATE),
        "drums": _to_mono_22k(stems["drums"], sr=SAMPLE_RATE),
        "bass": _to_mono_22k(stems["bass"], sr=SAMPLE_RATE),
        "vocals": _to_mono_22k(stems["vocals"], sr=SAMPLE_RATE),
        "guitar": _to_mono_22k(stems["guitar"], sr=SAMPLE_RATE),
        "other": _to_mono_22k(other_folded, sr=SAMPLE_RATE),
    }
    bt = np.asarray(meta["beats"], dtype=np.float64)
    bmel, _, nb = ff.build_beat_mel(stems_22k, bt, audio_duration=meta["duration"])
    del stereo, stems, stems_22k
    return bmel, nb


def _extract_roformer_beat_mel(
    ff: FretformerV2,
    s: dict,
    meta: dict,
) -> tuple[np.ndarray, int]:
    stereo = normalize_loudness_stereo(load_song_mix_linux(s, target_sr=SAMPLE_RATE), sr=SAMPLE_RATE)
    ro = separate_roformer_6s(stereo, sr=SAMPLE_RATE)
    unload_separator_models()
    mel_g = separate_guitar_mel_roformer(stereo, sr=SAMPLE_RATE)
    unload_separator_models()
    if isinstance(mel_g, dict):
        gtr_use = mel_g.get("guitar") if mel_g.get("guitar") is not None else ro["guitar"]
    else:
        gtr_use = mel_g if mel_g is not None else ro["guitar"]
    other_w = ro.get("other")
    piano_w = ro.get("piano")
    if other_w is not None and piano_w is not None:
        n_m = min(other_w.shape[-1], piano_w.shape[-1])
        other_folded = other_w[:, :n_m] + piano_w[:, :n_m]
    else:
        other_folded = other_w if other_w is not None else np.zeros_like(stereo)
    stems_22k = {
        "full": _to_mono_22k(stereo, sr=SAMPLE_RATE),
        "drums": _to_mono_22k(ro["drums"], sr=SAMPLE_RATE),
        "bass": _to_mono_22k(ro["bass"], sr=SAMPLE_RATE),
        "vocals": _to_mono_22k(ro["vocals"], sr=SAMPLE_RATE),
        "guitar": _to_mono_22k(gtr_use, sr=SAMPLE_RATE),
        "other": _to_mono_22k(other_folded, sr=SAMPLE_RATE),
    }
    bt = np.asarray(meta["beats"], dtype=np.float64)
    bmel, _, nb = ff.build_beat_mel(stems_22k, bt, audio_duration=meta["duration"])
    del stereo, ro, mel_g, stems_22k
    return bmel, nb


def _decode_from_cached_mel(
    ff: FretformerV2,
    mel_path: Path,
    meta: dict,
    *,
    temperature: float,
    top_p: float,
    seed: int = 20260609,
    knob_bins: list[int] | None = None,
    guidance_scale: float = 1.0,
) -> dict:
    with np.load(mel_path) as z:
        bmel = z["beat_mel"].astype(np.float32)
        nb = int(z["n_beats"])
    bmask = np.ones((1, nb), dtype=bool)
    enc = ff.encode(bmel, bmask)
    bt = np.asarray(meta["beats"], dtype=np.float64)
    toks = ff.generate_tokens(
        enc,
        n_beats=nb,
        difficulty="expert",
        knob_bins=knob_bins,
        solos=True,
        guidance_scale=guidance_scale,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    evs = decode_fretformer_tokens(toks)
    solos, sections = decode_fretformer_structure(toks)
    notes = events_to_ch_notes(evs, bt[: nb + 1])
    return {
        "notes": notes,
        "solos": solos,
        "sections": sections,
        "hopos": int(sum(1 for n in notes if n.get("hopo"))),
        "taps": int(sum(1 for n in notes if n.get("tap"))),
    }


def _eval_slice_ff2(
    ff: FretformerV2,
    sids: list[str],
    metas: dict[str, dict],
    suffix: str,
    cfg: dict,
) -> dict:
    preds, refs = [], []
    tot_hopos = tot_taps = tot_solos = tot_secs = 0
    for sid in sids:
        mp = V10_CACHE_DIR / f"{sid}_{suffix}.npz"
        out = _decode_from_cached_mel(ff, mp, metas[sid], **cfg)
        preds.append(out["notes"])
        refs.append(metas[sid]["guitar_refs"])
        tot_hopos += out["hopos"]
        tot_taps += out["taps"]
        tot_solos += len(out["solos"])
        tot_secs += len(out["sections"])
    m = _score_matched_guitar_pairs(_with_sustain_flag(preds), refs)
    m["score"] = _score_g(m)
    m["hopos"] = tot_hopos
    m["taps"] = tot_taps
    m["solos"] = tot_solos
    m["sections"] = tot_secs
    return m


def main() -> None:
    apply_resource_limits(cpu_threads=4, vram_fraction=0.84, nice_delta=15)
    V10_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    index = json.loads((DEFAULT_V8_BENCH_DIR / "index.json").read_text(encoding="utf-8"))
    manifest = json.loads((ML_ROOT / "data" / "manifest_v5.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    all_sids = []
    seen = set()
    for sk in ("dev_rb", "dev_comm", *BLIND_SLICES):
        for sid in index.get(sk, []):
            if sid not in seen:
                seen.add(sid)
                all_sids.append(sid)

    metas = {sid: json.loads((DEFAULT_V8_BENCH_DIR / f"{sid}.json").read_text(encoding="utf-8")) for sid in all_sids}
    ff = FretformerV2()
    dev = get_torch_device_str()

    # Step 1A: Cache HTDemucs 6s beat_mel for all 28 songs (Fretformer 2 native domain)
    todo_ht = [sid for sid in all_sids if not (V10_CACHE_DIR / f"{sid}_ff2_ht.npz").is_file()]
    if todo_ht:
        vp.update_phase(
            1,
            status="running",
            pct=22.0,
            detail=f"Extrayendo beat_mel HTDemucs 6s para Fretformer 2 ({len(all_sids)-len(todo_ht)}/{len(all_sids)})",
            substep="Preparando espectrogramas 6-stem alineados al beat (HTDemucs 6s)...",
            item_cur=len(all_sids) - len(todo_ht),
            item_total=len(all_sids),
        )
        demucs_model = get_model("htdemucs_6s").eval()
        t0 = time.perf_counter()
        for i, sid in enumerate(todo_ht, 1):
            bmel, nb = _extract_htdemucs_beat_mel(ff, demucs_model, by_id[sid], metas[sid], device=dev)
            np.savez_compressed(V10_CACHE_DIR / f"{sid}_ff2_ht.npz", beat_mel=bmel.astype(np.float16), n_beats=np.int32(nb))
            done = len(all_sids) - len(todo_ht) + i
            el = time.perf_counter() - t0
            vp.update_phase(
                1,
                pct=22.0 + 28.0 * (done / len(all_sids)),
                detail=f"beat_mel HTDemucs 6s ({done}/{len(all_sids)})",
                substep=f"Separando 6 stems HTDemucs: {by_id[sid]['artist']} - {by_id[sid]['name']}",
                item_cur=done,
                item_total=len(all_sids),
                eta_sec=(el / i) * (len(todo_ht) - i),
                write_md=(i % 5 == 0 or i == len(todo_ht)),
            )
            gpu_cooldown(0.3)
        del demucs_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step 1B: Skip slow RoFormer extraction if not cached (Fretformer 2 was natively trained on HTDemucs 6s!)
    # Any already-cached ff2_ro files are still compared as a diagnostic on Dev.
    dev_sids = list(index["dev_rb"]) + list(index["dev_comm"])
    dev_ro_cached = [sid for sid in dev_sids if (V10_CACHE_DIR / f"{sid}_ff2_ro.npz").is_file()]
    print(f"[Phase 1] All {len(all_sids)} HTDemucs 6s beat_mels ready! (Cached RoFormer Dev songs: {len(dev_ro_cached)})", flush=True)

    # Step 2: Strictly DEV-ONLY calibration of sampling params (on native HTDemucs 6s stems)
    vp.update_phase(
        1,
        pct=52.0,
        detail="Calibrando Fretformer 2 estrictamente en Dev (8 temas · HTDemucs 6s)",
        substep="Comparando temperaturas y top_p oficiales en Dev (sin re-separar audio)...",
        item_cur=0,
        item_total=3,
    )
    dev_cands = [
        ("ht_T095_p098_official", "ff2_ht", {"temperature": 0.95, "top_p": 0.98, "seed": 20260609}),
        ("ht_T085_p095",          "ff2_ht", {"temperature": 0.85, "top_p": 0.95, "seed": 20260609}),
        ("ht_T100_p098",          "ff2_ht", {"temperature": 1.00, "top_p": 0.98, "seed": 20260609}),
    ]
    dev_log = {}
    best_name, best_suffix, best_cfg, best_sc = None, None, None, -1.0
    for ci, (name, suf, cfg) in enumerate(dev_cands, 1):
        r_rb = _eval_slice_ff2(ff, index["dev_rb"], metas, suf, cfg)
        r_cm = _eval_slice_ff2(ff, index["dev_comm"], metas, suf, cfg)
        mean_sc = round(0.5 * (r_rb["score"] + r_cm["score"]), 4)
        dev_log[name] = {"mean_score": mean_sc, "dev_rb": r_rb, "dev_comm": r_cm, "suffix": suf, "cfg": cfg}
        print(
            f"  [DEV FF2 {name:22s}] mean={mean_sc:.4f} (rb={r_rb['score']:.4f}, cm={r_cm['score']:.4f}) | "
            f"On={0.5*(r_rb['onset_f1']+r_cm['onset_f1']):.4f} Ch={0.5*(r_rb['chord_f1']+r_cm['chord_f1']):.4f} "
            f"Su={0.5*(r_rb['sustain_f1']+r_cm['sustain_f1']):.4f} Dir={0.5*(r_rb['dir_acc']+r_cm['dir_acc']):.4f} "
            f"Jacc={0.5*(r_rb['fret_jaccard']+r_cm['fret_jaccard']):.4f}",
            flush=True,
        )
        if mean_sc > best_sc:
            best_sc, best_name, best_suffix, best_cfg = mean_sc, name, suf, cfg
        vp.update_phase(1, pct=52.0 + 26.0 * (ci / len(dev_cands)), detail=f"Dev FF2: {name} = {mean_sc*100:.2f}%", item_cur=ci, item_total=len(dev_cands))

    if len(dev_ro_cached) >= 4:
        r_ro4 = _eval_slice_ff2(ff, dev_ro_cached, metas, "ff2_ro", best_cfg)
        r_ht4 = _eval_slice_ff2(ff, dev_ro_cached, metas, "ff2_ht", best_cfg)
        print(f"  [DEV 4-song Stem Check] HTDemucs={r_ht4['score']:.4f} vs BS-Roformer+MelBand={r_ro4['score']:.4f}", flush=True)
        dev_log["stem_check_4songs"] = {"htdemucs": r_ht4, "roformer_mel": r_ro4}

    # Step 3: SINGLE Frozen 4-Slice Blind Evaluation on Dev Winner!
    vp.update_phase(
        1,
        pct=80.0,
        detail=f"Evaluando ganador Dev ({best_name}) en Test Ciego congelado (4 slices)",
        substep=f"Blind 4-Slices Fretformer 2 ({best_name})...",
    )
    blind_res = {}
    for bi, sk in enumerate(BLIND_SLICES, 1):
        res = _eval_slice_ff2(ff, index[sk], metas, best_suffix, best_cfg)
        blind_res[sk] = res
        print(
            f"\n[BLIND FF2 {sk:18s}] score={res['score']:.4f} | On={res['onset_f1']:.4f} Ch={res['chord_f1']:.4f} "
            f"Su={res['sustain_f1']:.4f} Dir={res['dir_acc']:.4f} Jacc={res['fret_jaccard']:.4f} Exact={res['fret_exact']:.4f} | "
            f"hopos={res['hopos']} solos={res['solos']} secs={res['sections']}",
            flush=True,
        )
        vp.update_phase(1, pct=80.0 + 18.0 * (bi / len(BLIND_SLICES)), detail=f"Blind FF2 {sk}: {res['score']*100:.2f}%")

    g_leg = round(0.5 * (blind_res["test_rb_legacy"]["score"] + blind_res["test_comm_legacy"]["score"]), 4)
    g_div = round(0.5 * (blind_res["test_rb_diverse"]["score"] + blind_res["test_comm_diverse"]["score"]), 4)
    g_div_on = round(0.5 * (blind_res["test_rb_diverse"]["onset_f1"] + blind_res["test_comm_diverse"]["onset_f1"]), 4)
    g_div_ch = round(0.5 * (blind_res["test_rb_diverse"]["chord_f1"] + blind_res["test_comm_diverse"]["chord_f1"]), 4)
    g_div_su = round(0.5 * (blind_res["test_rb_diverse"]["sustain_f1"] + blind_res["test_comm_diverse"]["sustain_f1"]), 4)
    g_div_dir = round(0.5 * (blind_res["test_rb_diverse"]["dir_acc"] + blind_res["test_comm_diverse"]["dir_acc"]), 4)
    g_div_jacc = round(0.5 * (blind_res["test_rb_diverse"]["fret_jaccard"] + blind_res["test_comm_diverse"]["fret_jaccard"]), 4)

    summary = {
        "best_dev_name": best_name,
        "best_dev_score": best_sc,
        "best_suffix": best_suffix,
        "best_cfg": best_cfg,
        "guitar_legacy_score": g_leg,
        "guitar_diverse_score": g_div,
        "guitar_diverse_onset_f1": g_div_on,
        "guitar_diverse_chord_f1": g_div_ch,
        "guitar_diverse_sustain_f1": g_div_su,
        "guitar_diverse_dir_acc": g_div_dir,
        "guitar_diverse_fret_jaccard": g_div_jacc,
        "v8_prod_diverse": 0.7018,
        "v8_prod_legacy": 0.6812,
        "v7_prod_diverse": 0.7165,
        "beats_v8_and_v7": bool(g_div > 0.7165 and g_leg > 0.6812),
        "beats_v8": bool(g_div > 0.7018),
    }
    REPORT_OUT.write_text(json.dumps({"dev": dev_log, "blind_slices": blind_res, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 1 FRETFORMER 2 SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)

    vp.update_phase(
        1,
        status="done",
        pct=100.0,
        detail=f"Completa · Fretformer 2 Blind Div={g_div*100:.2f}% (vs V8 70.18%) | Leg={g_leg*100:.2f}% (On={g_div_on*100:.1f}% Dir={g_div_dir*100:.1f}%)",
        substep="Fase 1 completa · pasando a Fase 2 (Batería YourMT3+ y STRUM)",
        log_msg=f"Fase 1 COMPLETA (Fretformer 2 · {best_name}): Blind Div={g_div*100:.2f}% (vs V8 70.18%, V7 71.65%) | Leg={g_leg*100:.2f}% | On={g_div_on*100:.2f}% Ch={g_div_ch*100:.2f}% Su={g_div_su*100:.2f}% Dir={g_div_dir*100:.2f}%",
        write_md=True,
    )


if __name__ == "__main__":
    main()
