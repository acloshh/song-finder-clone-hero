"""Live progress tracker for CH Buscador IA V10 (Fretformer 2 + STRUM/YourMT3+ + Two-Stage Drums + EMHX)."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import time
from typing import Any

ML_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = ML_ROOT / "checkpoints"
STATUS_PATH = CHECKPOINTS_DIR / "v10_status.json"
ARTIFACT_PATH = Path(
    os.environ.get(
        "CHB_V10_ARTIFACT",
        "/home/santi/.gemini/antigravity/brain/38fcbfa1-f474-4e56-91d1-ef87437c5143/v10_progress.md",
    )
)

DEFAULT_PHASES = [
    {"id": 1, "name": "Fase 1 · Guitarra Autoregresiva SOTA (Fretformer 2 ONNX · Dev + Blind 4-Slices)", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 2, "name": "Fase 2 · Batería Multi-Arquitectura (YourMT3+ Drums + STRUM MIT · Dev + Blind)", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 3, "name": "Fase 3 · Entrenamiento DrumOnsetRefinerV10 (Two-Stage 8-Clases sobre 450 reales + 1.612 studio)", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 4, "name": "Fase 4 · Multi-Dificultad EMHX (Expert/Hard/Medium/Easy) + Reglas Humanas C3", "status": "pending", "pct": 0.0, "detail": "En espera"},
    {"id": 5, "name": "Fase 5 · Calibración Final Dev, Blind 4-Slices, Producción V10 y E2E .sng", "status": "pending", "pct": 0.0, "detail": "En espera"},
]

PHASE_WEIGHTS = {1: 0.22, 2: 0.20, 3: 0.34, 4: 0.12, 5: 0.12}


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
    ram_used_gb = None
    ram_total_gb = None
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
        if "MemTotal" in info and "MemAvailable" in info:
            ram_total_gb = round(info["MemTotal"] / (1024 * 1024), 1)
            ram_used_gb = round((info["MemTotal"] - info["MemAvailable"]) / (1024 * 1024), 1)
    except Exception:
        pass
    return {
        "gpu_busy_pct": busy,
        "vram_used_mb": vram_used_mb,
        "vram_total_mb": vram_total_mb,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
    }


def load_status() -> dict[str, Any]:
    if STATUS_PATH.is_file():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    now = time.time()
    return {
        "version": "V10",
        "device": "AMD Radeon RX 6600 (ROCm)",
        "started_at": now,
        "last_tick_at": now,
        "active_elapsed_sec": 0.0,
        "updated_at": time.strftime("%H:%M:%S"),
        "overall_pct": 0.0,
        "current_phase": 1,
        "state": "running",
        "substep": "Inicializando pipeline V10 (Fretformer 2 + STRUM/YourMT3+ + Two-Stage Drums + EMHX)...",
        "item_cur": 0,
        "item_total": 28,
        "eta_sec": None,
        "elapsed_sec": 0.0,
        "gpu": read_gpu_stats(),
        "phases": [dict(p) for p in DEFAULT_PHASES],
        "metrics": {
            "v7_baseline": {
                "drums_diverse_total": 0.7596,
                "drums_diverse_macro": 0.6700,
                "drums_diverse_micro": 0.8493,
                "drums_legacy_total": 0.7541,
                "pleymo_toms": 66,
                "guitar_diverse_score": 0.7165,
                "guitar_legacy_score": 0.6766,
                "bass_v1_score": 0.4627,
            },
            "v9_prod": {
                "drums_diverse_total": 0.7774,
                "drums_diverse_macro": 0.6895,
                "drums_diverse_micro": 0.8654,
                "drums_legacy_total": 0.7679,
                "pleymo_toms": 21,
                "guitar_diverse_score": 0.7018,
                "guitar_legacy_score": 0.6812,
                "bass_v1_score": 0.7574,
            },
        },
        "logs": [],
    }


def _compute_overall_pct(phases: list[dict[str, Any]]) -> float:
    tot = 0.0
    for p in phases:
        w = PHASE_WEIGHTS.get(int(p["id"]), 0.20)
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
        hw_str = (
            f"GPU `{gpu.get('gpu_busy_pct', '?')}%` · VRAM `{gpu.get('vram_used_mb', '?')} / {gpu.get('vram_total_mb', 8176)} MB` · "
            f"RAM `{gpu.get('ram_used_gb', '?')} / {gpu.get('ram_total_gb', 14.8)} GB`"
        )
        lines = [
            "# Progreso en vivo — CH Buscador IA V10 (Nivel Humano: Fretformer 2 + STRUM/YourMT3+ + Two-Stage Drums + EMHX)",
            "",
            "> **Monitor web en tiempo real (auto-refresco cada 2 s):** http://127.0.0.1:8787/ml/v10_monitor.html",
            "",
            f"- **Progreso global:** **{state['overall_pct']:.1f}%** · **Fase actual:** {state.get('current_phase', 1)}/5 · **Estado:** `{state.get('state', 'running')}`",
            f"- **Sub-etapa:** {state.get('substep', '-')}",
            f"- **Avance etapa:** `{state.get('item_cur', 0)} / {state.get('item_total', 0)}` · **ETA etapa:** `{_fmt_dur(state.get('eta_sec'))}` · **Tiempo activo:** `{_fmt_dur(state.get('elapsed_sec'))}`",
            f"- **Recursos:** {hw_str} *(actualizado {state.get('updated_at', '-')})*",
            "",
            "## Estado de las 5 Fases de V10",
            "",
            "| Fase | Estado | Avance | Detalle |",
            "| :--- | :---: | :---: | :--- |",
        ]
        icons = {"done": "✅ Completa", "running": "🔄 En curso", "pending": "⏳ Pendiente", "error": "❌ Error"}
        for p in state.get("phases", []):
            lines.append(f"| {p['name']} | {icons.get(p['status'], p['status'])} | `{p.get('pct', 0.0):.1f}%` | {p.get('detail', '')} |")

        m = state.get("metrics", {})
        lines += [
            "",
            "## Comparativa Blind Test Congelado (4 Slices) — V7 vs V9 vs V10",
            "",
            "| Versión | Drums Div Total | Drums Div Micro | Drums Leg Total | Pleymo Toms | Guitar Div | Guitar Leg | Bass Score |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, key in [
            ("V7 Prod", "v7_baseline"),
            ("V9 Prod (Actual)", "v9_prod"),
            ("V10 Candidato / Final", "v10_final"),
        ]:
            v = m.get(key)
            if not v:
                continue

            def _f(k):
                val = v.get(k)
                return f"`{val*100:.2f}%`" if isinstance(val, (int, float)) else "-"

            pl = f"`{v['pleymo_toms']}`" if v.get("pleymo_toms") is not None else "-"
            bs = f"`{v['bass_v1_score']*100:.2f}%`" if isinstance(v.get("bass_v1_score"), (int, float)) else "-"
            lines.append(
                f"| **{label}** | {_f('drums_diverse_total')} | {_f('drums_diverse_micro')} | {_f('drums_legacy_total')} | {pl} | {_f('guitar_diverse_score')} | {_f('guitar_legacy_score')} | {bs} |"
            )

        logs = state.get("logs", [])[-15:]
        if logs:
            lines += ["", "## Últimos eventos", ""]
            for row in reversed(logs):
                lines.append(f"- `{row['t']}` — {row['msg']}")

        tmp = ARTIFACT_PATH.with_suffix(".md.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(ARTIFACT_PATH)
    except Exception:
        pass


def save_status(state: dict[str, Any], write_md: bool = True) -> dict[str, Any]:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    last_t = float(state.get("last_tick_at", now))
    dt = max(0.0, now - last_t)
    # Count only active runtime (cap single gap to 30 min so pauses never inflate clock!)
    if dt <= 1800.0:
        state["active_elapsed_sec"] = round(float(state.get("active_elapsed_sec", 0.0)) + dt, 1)
    state["last_tick_at"] = now
    state["updated_at"] = time.strftime("%H:%M:%S")
    state["elapsed_sec"] = state["active_elapsed_sec"]
    state["overall_pct"] = _compute_overall_pct(state.get("phases", []))
    state["gpu"] = read_gpu_stats()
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
    state = load_status()
    state["current_phase"] = phase_id
    if global_state is not None:
        state["state"] = global_state
    for p in state["phases"]:
        if int(p["id"]) == int(phase_id):
            if status is not None:
                p["status"] = status
                if status == "running" and "started_at" not in p:
                    p["started_at"] = time.strftime("%H:%M:%S")
                if status == "done":
                    p["pct"] = 100.0
                    p["finished_at"] = time.strftime("%H:%M:%S")
            if pct is not None and p["status"] != "done":
                p["pct"] = round(max(0.0, min(100.0, float(pct))), 1)
            if detail is not None:
                p["detail"] = detail
            break
    if substep is not None:
        state["substep"] = substep
    if item_cur is not None:
        state["item_cur"] = int(item_cur)
    if item_total is not None:
        state["item_total"] = int(item_total)
    if eta_sec is not None:
        state["eta_sec"] = round(float(eta_sec), 1)
    if metrics_key is not None and metrics_val is not None:
        state.setdefault("metrics", {})[metrics_key] = metrics_val
    if log_msg:
        logs = state.setdefault("logs", [])
        logs.append({"t": time.strftime("%H:%M:%S"), "msg": log_msg})
        if len(logs) > 80:
            state["logs"] = logs[-80:]
    return save_status(state, write_md=write_md)
