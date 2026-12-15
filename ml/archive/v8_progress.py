"""Live progress tracker for CH Buscador IA V8 (JSON for web dashboard + Markdown artifact)."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import time
from typing import Any

ML_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = ML_ROOT / "checkpoints"
STATUS_PATH = CHECKPOINTS_DIR / "v8_status.json"
ARTIFACT_PATH = Path(
    os.environ.get(
        "CHB_V8_ARTIFACT",
        "/home/santi/.gemini/antigravity/brain/38fcbfa1-f474-4e56-91d1-ef87437c5143/v8_progress.md",
    )
)

DEFAULT_PHASES = [
    {"id": 1, "name": "Fase 1 · Separadores GPU (BS-Roformer-SW + Mel-Band Guitar)", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 2, "name": "Fase 2 · Transcripción Guitarra (YourMT3+)", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 3, "name": "Fase 3 · Caché Mezclas Reales + CQT Toms + Reentrenamiento V8", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 4, "name": "Fase 4 · Calibración Dev, Blind Test, Producción y E2E .sng", "status": "pending", "pct": 0.0, "detail": "En espera"},
]

PHASE_WEIGHTS = {1: 0.15, 2: 0.15, 3: 0.55, 4: 0.15}


def read_gpu_stats() -> dict[str, Any]:
    busy = None
    vram_used_mb = None
    vram_total_mb = None
    for p in sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")):
        try:
            busy = int(Path(p).read_text().strip())
            dev_dir = Path(p).parent
            used_p = dev_dir / "mem_info_vram_used"
            tot_p = dev_dir / "mem_info_vram_total"
            if used_p.is_file():
                vram_used_mb = round(int(used_p.read_text().strip()) / (1024 * 1024), 1)
            if tot_p.is_file():
                vram_total_mb = round(int(tot_p.read_text().strip()) / (1024 * 1024), 1)
            break
        except Exception:
            continue
    return {"gpu_busy_pct": busy, "vram_used_mb": vram_used_mb, "vram_total_mb": vram_total_mb}


def load_status() -> dict[str, Any]:
    if STATUS_PATH.is_file():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    now = time.time()
    return {
        "version": "V8",
        "device": "AMD Radeon RX 6600 (ROCm)",
        "started_at": now,
        "updated_at": time.strftime("%H:%M:%S"),
        "overall_pct": 0.0,
        "current_phase": 0,
        "state": "running",
        "substep": "Inicializando pipeline V8...",
        "item_cur": 0,
        "item_total": 0,
        "eta_sec": None,
        "elapsed_sec": 0.0,
        "gpu": read_gpu_stats(),
        "phases": [dict(p) for p in DEFAULT_PHASES],
        "metrics": {
            "v7_baseline": {
                "drums_diverse_total": 0.7596,
                "drums_diverse_macro": 0.6700,
                "drums_diverse_micro": 0.8493,
                "drums_diverse_ft": 0.0488,
                "drums_legacy_total": 0.7541,
                "pleymo_toms": 66,
                "guitar_diverse_score": 0.7165,
                "guitar_legacy_score": 0.6766,
            }
        },
        "logs": [],
    }


def _compute_overall_pct(phases: list[dict[str, Any]]) -> float:
    tot = 0.0
    for p in phases:
        w = PHASE_WEIGHTS.get(int(p["id"]), 0.25)
        pct = 100.0 if p["status"] == "done" else float(p.get("pct", 0.0))
        tot += w * max(0.0, min(100.0, pct))
    return round(tot, 1)


def _fmt_dur(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "--:--"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h > 0 else f"{m:02d}:{s:02d}"


def _write_markdown(state: dict[str, Any]) -> None:
    try:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        gpu = state.get("gpu") or {}
        gpu_str = (
            f"GPU `{gpu.get('gpu_busy_pct', '?')}%` · VRAM `{gpu.get('vram_used_mb', '?')} / {gpu.get('vram_total_mb', 8192)} MB`"
        )
        lines = [
            "# Progreso en vivo — CH Buscador IA V8 (Linux + RX 6600 ROCm)",
            "",
            f"> **Dashboard interactivo en vivo (auto-refresco cada 2 s):** http://127.0.0.1:8787/ml/v8_monitor.html",
            "",
            f"- **Progreso total:** **{state['overall_pct']:.1f}%** · **Fase actual:** {state.get('current_phase', 0)}/4 · **Estado:** `{state.get('state', 'running')}`",
            f"- **Sub-etapa actual:** {state.get('substep', '-')}",
            f"- **Ítem:** `{state.get('item_cur', 0)} / {state.get('item_total', 0)}` · **Transcurrido:** `{_fmt_dur(state.get('elapsed_sec'))}` · **ETA fase:** `{_fmt_dur(state.get('eta_sec'))}`",
            f"- **Hardware:** {gpu_str} · **Última actualización:** `{state.get('updated_at', '')}`",
            "",
            "## Estado por fase",
            "",
            "| Fase | Estado | Avance | Detalle |",
            "| :--- | :--- | ---: | :--- |",
        ]
        icons = {"pending": "⏳ Pendiente", "running": "🔄 En curso", "done": "✅ Completa", "error": "❌ Error"}
        for p in state.get("phases", []):
            lines.append(
                f"| {p['name']} | {icons.get(p['status'], p['status'])} | {float(p.get('pct', 0.0)):.1f}% | {p.get('detail', '')} |"
            )

        metrics = state.get("metrics") or {}
        lines.extend([
            "",
            "## Comparativa de Métricas (Benchmark Ciego 4-Slices)",
            "",
            "| Etapa | Drums Diverse Total | Drums Macro | Drums Micro | Floor Tom F1 | Pleymo Toms (<=80) | Guitar Diverse | Guitar Legacy |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for label, key in [
            ("V7 Producción (HTDemucs 6s)", "v7_baseline"),
            ("V8 Fase 1 (BS-Roformer + MelGuitar)", "v8_phase1"),
            ("V8 Fase 2 (+ YourMT3+)", "v8_phase2"),
            ("V8 Fase 3/4 (Full + CQT Toms + Real-Mix)", "v8_final"),
        ]:
            m = metrics.get(key)
            if not m:
                continue
            def _f(k):
                v = m.get(k)
                return f"{v:.4f}" if isinstance(v, (int, float)) else "-"
            pt = m.get("pleymo_toms", "-")
            lines.append(
                f"| {label} | {_f('drums_diverse_total')} | {_f('drums_diverse_macro')} | {_f('drums_diverse_micro')} | {_f('drums_diverse_ft')} | {pt} | {_f('guitar_diverse_score')} | {_f('guitar_legacy_score')} |"
            )

        logs = state.get("logs") or []
        if logs:
            lines.extend(["", "## Últimos hitos", ""])
            for entry in logs[-18:][::-1]:
                lines.append(f"- `{entry['t']}` — {entry['msg']}")

        tmp = ARTIFACT_PATH.with_suffix(".md.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(ARTIFACT_PATH)
    except Exception:
        pass


def save_status(state: dict[str, Any], write_md: bool = True) -> dict[str, Any]:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    state["updated_at"] = time.strftime("%H:%M:%S")
    state["elapsed_sec"] = round(now - float(state.get("started_at", now)), 1)
    state["gpu"] = read_gpu_stats()
    state["overall_pct"] = _compute_overall_pct(state.get("phases", []))
    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)
    if write_md:
        _write_markdown(state)
    return state


def update_phase(
    phase_id: int,
    *,
    status: str | None = None,
    pct: float | None = None,
    detail: str | None = None,
    substep: str | None = None,
    item_cur: int | None = None,
    item_total: int | None = None,
    eta_sec: float | None = None,
    log_msg: str | None = None,
    metrics_key: str | None = None,
    metrics_val: dict[str, Any] | None = None,
    global_state: str | None = None,
    write_md: bool = True,
) -> dict[str, Any]:
    st = load_status()
    st["current_phase"] = int(phase_id)
    if global_state is not None:
        st["state"] = global_state
    for p in st["phases"]:
        if int(p["id"]) == int(phase_id):
            if status is not None:
                p["status"] = status
                if status == "running" and not p.get("started_at"):
                    p["started_at"] = time.strftime("%H:%M:%S")
                if status == "done":
                    p["pct"] = 100.0
                    p["finished_at"] = time.strftime("%H:%M:%S")
            if pct is not None:
                p["pct"] = round(max(0.0, min(100.0, float(pct))), 1)
            if detail is not None:
                p["detail"] = detail
    if substep is not None:
        st["substep"] = substep
    if item_cur is not None:
        st["item_cur"] = int(item_cur)
    if item_total is not None:
        st["item_total"] = int(item_total)
    st["eta_sec"] = None if eta_sec is None else round(float(eta_sec), 1)
    if metrics_key and metrics_val is not None:
        st.setdefault("metrics", {})[metrics_key] = metrics_val
    if log_msg:
        logs = st.setdefault("logs", [])
        logs.append({"t": time.strftime("%H:%M:%S"), "msg": log_msg})
        if len(logs) > 60:
            del logs[:-60]
    return save_status(st, write_md=write_md)
