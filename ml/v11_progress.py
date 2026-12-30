"""Live progress tracker for Plan V11 (Human-Level Pro Drums)."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time

from config import CHECKPOINTS_DIR, ML_ROOT

STATUS_JSON = CHECKPOINTS_DIR / "v11_status.json"
ARTIFACT_MD = Path(
    "/home/santi/.gemini/antigravity/brain/38fcbfa1-f474-4e56-91d1-ef87437c5143/v11_progress.md"
)

V11_PHASES_DEFAULT = [
    {"id": 0, "name": "Fase 0 · Monitor V11 + Índice Cero-Fuga (3,532 canciones)", "weight": 3.0, "est_sec": 420, "status": "running", "pct": 10.0, "detail": "Iniciando auditoría de 1TB 2..."},
    {"id": 1, "name": "Fase 1 · Cache 800 canciones 100% reales (BS-Roformer + DrumSep)", "weight": 32.0, "est_sec": 36750, "status": "pending", "pct": 0.0, "detail": "Pendiente"},
    {"id": 2, "name": "Fase 2 · DrumsConformerV11 (23M 10-ch DrumSep+TomCQT Conformer)", "weight": 35.0, "est_sec": 10800, "status": "pending", "pct": 0.0, "detail": "Pendiente"},
    {"id": 3, "name": "Fase 3 · DrumOnsetRefinerV11 (Song-Level Tom-Kit Norm + 2-Pass)", "weight": 15.0, "est_sec": 9000, "status": "pending", "pct": 0.0, "detail": "Pendiente"},
    {"id": 4, "name": "Fase 4 · Decoder Musical V11 + Calibración Dev + Blind 4-Slice", "weight": 10.0, "est_sec": 1500, "status": "pending", "pct": 0.0, "detail": "Pendiente"},
    {"id": 5, "name": "Fase 5 · Promoción Producción V11 + Verificación E2E .sng", "weight": 5.0, "est_sec": 900, "status": "pending", "pct": 0.0, "detail": "Pendiente"},
]

PHASE_EST_SEC = {p["id"]: int(p["est_sec"]) for p in V11_PHASES_DEFAULT}


def read_gpu_stats() -> dict:
    out = {"gpu_busy_pct": None, "vram_used_mb": None, "vram_total_mb": None, "temp_c": None}
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        vb = card / "mem_info_vram_used"
        vt = card / "mem_info_vram_total"
        gb = card / "gpu_busy_percent"
        if vb.is_file() and vt.is_file():
            try:
                out["vram_used_mb"] = round(int(vb.read_text().strip()) / (1024 * 1024), 1)
                out["vram_total_mb"] = round(int(vt.read_text().strip()) / (1024 * 1024), 1)
            except Exception:
                pass
            if gb.is_file():
                try:
                    out["gpu_busy_pct"] = int(gb.read_text().strip())
                except Exception:
                    pass
            for hm in (card / "hwmon").glob("hwmon*/temp1_input"):
                try:
                    out["temp_c"] = round(int(hm.read_text().strip()) / 1000.0, 1)
                    break
                except Exception:
                    pass
            break
    return out


def read_ram_stats() -> dict:
    out = {"ram_used_gb": None, "ram_total_gb": None}
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k.strip()] = int(v.strip().split()[0])
        tot = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", 0)
        if tot > 0:
            out["ram_total_gb"] = round(tot / (1024 * 1024), 2)
            out["ram_used_gb"] = round((tot - avail) / (1024 * 1024), 2)
    except Exception:
        pass
    return out


def _fresh_status() -> dict:
    now = time.time()
    return {
        "plan": "Plan V11 — Human-Level Pro Drums (100% Batería)",
        "global_state": "running",
        "started_at": now,
        "updated_at": now,
        "last_tick_at": now,
        "active_elapsed_sec": 0.0,
        "overall_pct": 0.0,
        "current_phase": 0,
        "substep": "Inicializando Plan V11...",
        "phases": [dict(p) for p in V11_PHASES_DEFAULT],
        "metrics": {
            "v7_prod": {"drums_diverse_total": 0.7596, "drums_diverse_macro": 0.6700, "drums_diverse_micro": 0.8493, "drums_legacy_total": 0.7541, "pleymo_toms": 66},
            "v9_prod": {"drums_diverse_total": 0.7774, "drums_diverse_macro": 0.6895, "drums_diverse_micro": 0.8654, "drums_legacy_total": 0.7679, "pleymo_toms": 21},
            "v10_prod": {"drums_diverse_total": 0.7846, "drums_diverse_macro": 0.6946, "drums_diverse_micro": 0.8745, "drums_legacy_total": 0.7801, "pleymo_toms": 21},
            "v11_final": {},
        },
        "gpu": read_gpu_stats(),
        "ram": read_ram_stats(),
        "logs": [],
    }


def load_status() -> dict:
    if STATUS_JSON.is_file():
        try:
            return json.loads(STATUS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return _fresh_status()


def _recompute_overall(st: dict) -> float:
    tot_w = sum(float(p.get("weight", 1.0)) for p in st["phases"]) or 1.0
    acc = sum(float(p.get("weight", 1.0)) * max(0.0, min(100.0, float(p.get("pct", 0.0)))) for p in st["phases"])
    return round(acc / tot_w, 2)


def _refresh_etas(st: dict) -> None:
    total_rem = 0.0
    for p in st.get("phases", []):
        pid = int(p.get("id", 0))
        est = float(p.get("est_sec") or PHASE_EST_SEC.get(pid, 1800))
        p["est_sec"] = int(est)
        status = p.get("status", "pending")
        pct = max(0.0, min(100.0, float(p.get("pct", 0.0))))
        if status == "done" or pct >= 100.0:
            p["eta_sec"] = 0
        elif status == "running":
            # Blend live measured pace (if active_sec >= 120 and pct >= 2%) with baseline estimate
            p_act = float(p.get("active_sec", 0.0))
            if p_act >= 120.0 and pct >= 2.0:
                rem = p_act * (100.0 - pct) / pct
            else:
                rem = est * (100.0 - pct) / 100.0
            p["eta_sec"] = int(round(max(0.0, rem)))
            total_rem += p["eta_sec"]
        else:
            p["eta_sec"] = int(round(est))
            total_rem += p["eta_sec"]
    st["total_eta_sec"] = int(round(total_rem))


def _fmt_dur(sec: float) -> str:
    s = max(0, int(sec))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def _write_markdown(st: dict) -> None:
    try:
        ARTIFACT_MD.parent.mkdir(parents=True, exist_ok=True)
        now_s = datetime.fromtimestamp(st.get("updated_at", time.time())).strftime("%Y-%m-%d %H:%M:%S")
        gpu = st.get("gpu") or {}
        ram = st.get("ram") or {}
        lines = [
            f"# Plan V11 — Pro Drums Nivel Humano (100% Batería)",
            "",
            f"- **Estado:** `{st.get('global_state', 'running').upper()}` · **Progreso global:** **{st.get('overall_pct', 0.0):.1f}%** · **Tiempo activo:** `{_fmt_dur(st.get('active_elapsed_sec', 0.0))}`",
            f"- **Última actualización:** `{now_s}` · **Paso actual:** {st.get('substep', '')}",
            f"- **Hardware:** VRAM `{gpu.get('vram_used_mb')} / {gpu.get('vram_total_mb')} MB` · GPU `{gpu.get('gpu_busy_pct')}%` · Temp `{gpu.get('temp_c')}°C` · RAM `{ram.get('ram_used_gb')} / {ram.get('ram_total_gb')} GB`",
            "",
            "## Fases V11",
            "",
            "| Fase | Estado | Avance | Duración / ETA | Detalle |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
        for p in st.get("phases", []):
            if p["status"] == "done":
                eta_txt = "Completada"
            elif p["status"] == "running":
                eta_txt = f"Resta ~{_fmt_dur(p.get('eta_sec', p.get('est_sec', 0)))}"
            else:
                eta_txt = f"~{_fmt_dur(p.get('est_sec', 0))}"
            lines.append(f"| {p['name']} | `{p['status']}` | **{p['pct']:.1f}%** | {eta_txt} | {p.get('detail', '')} |")

        v10 = st.get("metrics", {}).get("v10_prod", {})
        v11 = st.get("metrics", {}).get("v11_final", {})
        lines.extend([
            "",
            "## Comparativa Pro Drums (Frozen 4-Slice Blind)",
            "",
            "| Versión | Diverse Total | Micro F1 | Macro F1 | Legacy Total | Pleymo Toms |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| V7 Prod | 75.96% | 84.93% | 67.00% | 75.41% | 66 |",
            f"| V9 Prod | 77.74% | 86.54% | 68.95% | 76.79% | 21 |",
            f"| V10 Prod | {v10.get('drums_diverse_total', 0.7846)*100:.2f}% | {v10.get('drums_diverse_micro', 0.8745)*100:.2f}% | {v10.get('drums_diverse_macro', 0.6946)*100:.2f}% | {v10.get('drums_legacy_total', 0.7801)*100:.2f}% | {v10.get('pleymo_toms', 21)} |",
        ])
        if v11.get("drums_diverse_total"):
            lines.append(
                f"| **V11 Prod** | **{v11['drums_diverse_total']*100:.2f}%** | **{v11.get('drums_diverse_micro', 0)*100:.2f}%** | **{v11.get('drums_diverse_macro', 0)*100:.2f}%** | **{v11.get('drums_legacy_total', 0)*100:.2f}%** | **{v11.get('pleymo_toms', '-')}** |"
            )

        lines.extend(["", "## Últimos eventos", ""])
        for entry in st.get("logs", [])[-20:]:
            lines.append(f"- `{entry['ts']}` {entry['msg']}")
        ARTIFACT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def save_status(st: dict) -> None:
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_JSON)


def init_v11() -> dict:
    st = _fresh_status()
    st["logs"].append({"ts": datetime.now().strftime("%H:%M:%S"), "msg": "Plan V11 iniciado (100% Pro Drums Nivel Humano)"})
    save_status(st)
    _write_markdown(st)
    return st


def update_phase(
    phase_id: int,
    *,
    status: str | None = None,
    pct: float | None = None,
    detail: str | None = None,
    substep: str | None = None,
    metrics_key: str | None = None,
    metrics_val: dict | None = None,
    log_msg: str | None = None,
    write_md: bool = True,
) -> dict:
    st = load_status()
    now = time.time()
    dt = max(0.0, now - float(st.get("last_tick_at", now)))
    # Cap idle gap to 300s so paused periods never inflate active runtime
    st["active_elapsed_sec"] = round(float(st.get("active_elapsed_sec", 0.0)) + min(dt, 300.0), 1)
    st["last_tick_at"] = now
    st["updated_at"] = now
    st["current_phase"] = int(phase_id)
    if substep is not None:
        st["substep"] = substep
    for p in st["phases"]:
        if int(p["id"]) == int(phase_id):
            p["active_sec"] = round(float(p.get("active_sec", 0.0)) + min(dt, 300.0), 1)
            if status is not None:
                p["status"] = status
            if pct is not None:
                p["pct"] = round(max(0.0, min(100.0, float(pct))), 2)
            if detail is not None:
                p["detail"] = detail
            break
    if metrics_key and metrics_val is not None:
        st.setdefault("metrics", {})[metrics_key] = metrics_val
    if log_msg:
        st.setdefault("logs", []).append({"ts": datetime.now().strftime("%H:%M:%S"), "msg": log_msg})
        st["logs"] = st["logs"][-120:]
    st["gpu"] = read_gpu_stats()
    st["ram"] = read_ram_stats()
    st["overall_pct"] = _recompute_overall(st)
    _refresh_etas(st)
    save_status(st)
    if write_md:
        _write_markdown(st)
    return st

