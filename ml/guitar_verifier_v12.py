"""Guitar V12 inference "1-Click" Best-of-N: parallel candidate generation + deterministic verifier.

For every 4-8 bar block the Transformer (``guitar_transformer_v12``) produces N=8 candidates in a single
batched, KV-cached decode (top-p sampling, candidate 0 greedy). A deterministic, training-free verifier
scores each candidate on:

1. **Onset alignment** with the real energy of the isolated guitar stem (precision/recall F1 on the grid).
2. **Melodic contour fidelity** against YourMT3+ (direction of pitch vs. direction of fret centroid);
   skipped (weight renormalized) when YourMT3+ is unavailable.
3. **Ergonomics**: C3 / Harmonix style playability rules, counted as hard violations.
4. **Riff consistency** with previously winning blocks (``RiffMemory``): the best acoustically-matching earlier
   winner (or the immediately previous one) is fed to the model as reference tokens, and candidates are scored
   against it in proportion to how repetitive the audio actually is.

Selection: candidates with zero ergonomic violations are always preferred; ties broken by the weighted score.
No legacy ``guitar_decoder`` / ``guitar_v1..v7`` code is used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from guitar_transformer_v12 import (
    BlockGrid,
    FRET_STATES,
    GuitarTransformerV12,
    SLOTS_PER_BEAT,
    SlotNote,
    StemFeatures,
    collate_features,
    generate_candidates,
    make_feature_dict,
    slot_acoustic_features,
    slot_notes_to_tokens,
    slot_ymt3_features,
    tokens_to_slot_notes,
)

N_CANDIDATES = 8
LEGAL_FAST_CHORDS = {(0, 2), (1, 3), (2, 4)}
STANDARD_TRIADS = {
    (0, 1, 2), (1, 2, 3), (2, 3, 4), (0, 2, 4),
    (0, 2, 3), (1, 2, 4), (0, 1, 3), (1, 3, 4),
}
DEFAULT_WEIGHTS = {"onset": 0.35, "contour": 0.20, "ergo": 0.25, "riff": 0.20}


# =================================================================================================
# Block context
# =================================================================================================
@dataclass
class BlockContext:
    grid: BlockGrid
    onset_slot: np.ndarray  # (S,) stem onset energy per slot, normalized [0, 1]
    peaks: np.ndarray  # (S,) bool: real onset peaks of the stem
    pitch_slot: np.ndarray  # (S,) mean YourMT3+ onset pitch per slot (NaN if none)
    has_ymt3: bool
    signature: dict[str, np.ndarray | None] = field(default_factory=dict)

    @property
    def n_slots(self) -> int:
        return self.grid.n_slots


def _pick_peaks(env: np.ndarray, th: float = 0.35) -> np.ndarray:
    if env.size == 0:
        return np.zeros(0, dtype=bool)
    pad = np.pad(env, 1, mode="edge")
    is_max = (env >= pad[:-2]) & (env > pad[2:])
    return is_max & (env >= th)


def _block_signature(audio: np.ndarray, onset: np.ndarray, ymt3_roll: np.ndarray | None, n_beats: int) -> dict[str, np.ndarray | None]:
    S = n_beats * SLOTS_PER_BEAT
    mel = audio[:S, :64].reshape(n_beats, SLOTS_PER_BEAT, 8, 8).mean(axis=(1, 3))  # (beats, 8 coarse bands)
    chroma = None
    if ymt3_roll is not None and ymt3_roll.any():
        from guitar_transformer_v12 import YMT3_MIN_MIDI, YMT3_PITCHES

        act = ymt3_roll[:S, YMT3_PITCHES:]
        pcs = (np.arange(YMT3_PITCHES) + YMT3_MIN_MIDI) % 12
        ch = np.zeros((S, 12), dtype=np.float32)
        for pc in range(12):
            ch[:, pc] = act[:, pcs == pc].sum(axis=1)
        chroma = ch.reshape(n_beats, SLOTS_PER_BEAT, 12).mean(axis=1)
    return {"onset": onset[:S].astype(np.float32), "mel": mel.astype(np.float32), "chroma": chroma}


def prepare_block(
    stem: StemFeatures,
    ymt3_notes: Sequence[dict] | None,
    grid: BlockGrid,
) -> tuple[dict[str, Any], BlockContext]:
    """Build encoder features and the verifier context for one block (shared slot features)."""
    audio, onset_slot = slot_acoustic_features(stem, grid)
    roll, present, pitch_slot = slot_ymt3_features(ymt3_notes, grid)
    p95 = float(np.percentile(onset_slot, 95)) if onset_slot.size else 0.0
    env = np.clip(onset_slot / max(p95, 0.25), 0.0, 1.0)  # absolute floor: silent blocks stay near 0
    ctx = BlockContext(
        grid=grid,
        onset_slot=env.astype(np.float32),
        peaks=_pick_peaks(env),
        pitch_slot=pitch_slot,
        has_ymt3=present,
        signature=_block_signature(audio, env, roll if present else None, grid.n_beats),
    )
    feats = make_feature_dict(grid, audio, roll, present)
    return feats, ctx


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def signature_similarity(a: dict, b: dict) -> float:
    """Acoustic repetition similarity in [0, 1] between two block signatures."""
    nb_a, nb_b = len(a["mel"]), len(b["mel"])
    if min(nb_a, nb_b) == 0 or min(nb_a, nb_b) / max(nb_a, nb_b) < 0.5:
        return 0.0
    n = min(nb_a, nb_b)
    parts = [
        _cos(a["onset"][: n * SLOTS_PER_BEAT], b["onset"][: n * SLOTS_PER_BEAT]),
        _cos(a["mel"][:n] - a["mel"][:n].mean(0), b["mel"][:n] - b["mel"][:n].mean(0)) * 0.5 + 0.5 * _cos(a["mel"][:n], b["mel"][:n]),
    ]
    if a.get("chroma") is not None and b.get("chroma") is not None:
        parts.append(_cos(a["chroma"][:n], b["chroma"][:n]))
    return float(np.clip(np.mean(parts), 0.0, 1.0))


def repetition_confidence(sim: float) -> float:
    return float(np.clip((sim - 0.55) / 0.35, 0.0, 1.0))


# =================================================================================================
# Riff memory
# =================================================================================================
@dataclass
class RiffRef:
    tokens: list[int]
    notes: list[SlotNote]
    sim: float
    rho: float  # repetition confidence in [0, 1]


class RiffMemory:
    """Winning blocks seen so far, used as reference context and as riff-consistency target."""

    def __init__(self, max_entries: int = 64):
        self.entries: list[dict[str, Any]] = []
        self.max_entries = max_entries

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, signature: dict, notes: Sequence[SlotNote], tokens: Sequence[int]) -> None:
        self.entries.append({"sig": signature, "notes": list(notes), "tokens": list(tokens)})
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)

    def query(self, signature: dict) -> RiffRef | None:
        if not self.entries:
            return None
        sims = [signature_similarity(signature, e["sig"]) for e in self.entries]
        best = int(np.argmax(sims))
        use = best if sims[best] >= 0.3 else len(self.entries) - 1  # fall back to the immediately previous winner
        e = self.entries[use]
        return RiffRef(tokens=e["tokens"], notes=e["notes"], sim=float(sims[use]), rho=repetition_confidence(float(sims[use])))


# =================================================================================================
# Deterministic scorers
# =================================================================================================
def ergonomic_violations(notes: Sequence[SlotNote], slot_times: np.ndarray) -> list[tuple[int, str]]:
    """Official Harmonix / C3 Expert playability rules (matches `eval_v12_suite.compute_guitar_ergonomic_violations`).

    Allows standard Rock Band 2-note chords (`GR/RY/YB/BO/GY/RB/YO`) and realistic rock/punk chord strums
    while strictly rejecting genuinely unplayable stretches (`GO`, fast `GB/RO`, non-standard triads,
    impossible jumps, and `<25ms` duplicates).
    """
    ordered = sorted(notes, key=lambda n: n.slot)
    out: list[tuple[int, str]] = []
    n_tot = len(ordered)
    for i, n in enumerate(ordered):
        t = float(slot_times[min(n.slot, len(slot_times) - 1)])
        fr = FRET_STATES[n.state]
        prev = ordered[i - 1] if i > 0 else None
        nxt = ordered[i + 1] if i + 1 < n_tot else None
        dt_prev = t - float(slot_times[min(prev.slot, len(slot_times) - 1)]) if prev else 10.0
        dt_next = float(slot_times[min(nxt.slot, len(slot_times) - 1)]) - t if nxt else 10.0
        pf = FRET_STATES[prev.state] if prev else ()
        nf = FRET_STATES[nxt.state] if nxt else ()
        changed = fr != pf
        if i > 0 and dt_prev < 0.025:
            out.append((i, "impossible_speed"))
        if (n.hopo or n.tap) and len(fr) != 1:
            out.append((i, "flag_on_chord"))
        if len(fr) >= 2:
            if len(fr) >= 3:
                if fr not in STANDARD_TRIADS:
                    out.append((i, "awkward_chord"))
                if prev is not None and nxt is not None and fr != pf and fr != nf and dt_prev < 0.145 and dt_next < 0.145:
                    out.append((i, "fast_triad"))
            elif len(fr) == 2:
                if fr == (0, 4):
                    out.append((i, "awkward_chord"))
                elif fr in ((0, 3), (1, 4)):
                    fast_p = prev is not None and len(pf) >= 2 and fr != pf and dt_prev < 0.14
                    fast_n = nxt is not None and len(nf) >= 2 and fr != nf and dt_next < 0.14
                    if fast_p or fast_n:
                        out.append((i, "awkward_chord"))
            if prev is not None and len(pf) >= 2 and changed:
                c_p = sum(pf) / len(pf)
                c_c = sum(fr) / len(fr)
                if (dt_prev < 0.135 and abs(c_c - c_p) >= 2.0) or dt_prev < 0.080:
                    out.append((i, "fast_chord_change"))
        else:
            if prev is not None and len(pf) == 1 and abs(fr[0] - pf[0]) >= 4 and dt_prev < 0.075 and not n.hopo and not n.tap:
                out.append((i, "extreme_leap"))
    return out


def onset_alignment_score(notes: Sequence[SlotNote], ctx: BlockContext, tol: int = 1) -> float:
    """F1 between candidate onsets and real stem energy peaks (tolerance +-tol slots)."""
    env = ctx.onset_slot
    S = len(env)
    peaks = np.flatnonzero(ctx.peaks)
    slots = np.array(sorted({min(n.slot, S - 1) for n in notes}), dtype=np.int64)
    if len(slots) == 0:
        return 1.0 if len(peaks) == 0 else 0.0
    prec = float(np.mean([env[max(0, s - tol) : s + tol + 1].max() for s in slots]))
    if len(peaks) == 0:
        return float(np.clip(prec * 0.5, 0.0, 1.0))  # notes without any energy peak: only weak credit
    rec = float(np.mean([np.any(np.abs(slots - p) <= tol) for p in peaks]))
    return 0.0 if (prec + rec) < 1e-9 else float(2 * prec * rec / (prec + rec))


def contour_fidelity_score(notes: Sequence[SlotNote], ctx: BlockContext, max_dist: int = 2) -> float | None:
    """Agreement between pitch motion in YourMT3+ and fret-centroid motion. ``None`` if not measurable."""
    if not ctx.has_ymt3:
        return None
    have = np.flatnonzero(~np.isnan(ctx.pitch_slot))
    if len(have) == 0:
        return None
    seq: list[tuple[float, float]] = []
    for n in sorted(notes, key=lambda x: x.slot):
        j = int(have[np.argmin(np.abs(have - n.slot))])
        if abs(j - n.slot) > max_dist:
            continue
        fr = FRET_STATES[n.state]
        seq.append((float(ctx.pitch_slot[j]), sum(fr) / len(fr)))
    if len(seq) < 3:
        return None
    pair_scores = []
    for (p0, c0), (p1, c1) in zip(seq[:-1], seq[1:]):
        dp, dc = p1 - p0, c1 - c0
        sp = 0 if abs(dp) < 0.9 else (1 if dp > 0 else -1)
        sc = 0 if abs(dc) < 0.4 else (1 if dc > 0 else -1)
        pair_scores.append(1.0 if sp == sc else (0.3 if (sp == 0 or sc == 0) else 0.0))
    return float(np.mean(pair_scores))


def riff_consistency_score(notes: Sequence[SlotNote], ref_notes: Sequence[SlotNote]) -> float:
    """0.5 * onset-pattern Jaccard + 0.5 * fret-state agreement on shared onsets."""
    a = {n.slot: n.state for n in notes}
    b = {n.slot: n.state for n in ref_notes}
    if not a and not b:
        return 1.0
    inter = set(a) & set(b)
    union = set(a) | set(b)
    jac = len(inter) / max(1, len(union))
    state = (sum(1 for s in inter if a[s] == b[s]) / len(inter)) if inter else 0.0
    return 0.5 * jac + 0.5 * state


@dataclass
class CandidateScore:
    index: int
    total: float
    onset: float
    contour: float | None
    ergo: float
    riff: float | None
    violations: int
    n_notes: int
    rules: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def score_candidate(
    index: int,
    notes: Sequence[SlotNote],
    ctx: BlockContext,
    ref: RiffRef | None = None,
    weights: dict[str, float] | None = None,
) -> CandidateScore:
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    viol = ergonomic_violations(notes, ctx.grid.slot_times)
    rules: dict[str, int] = {}
    for _, r in viol:
        rules[r] = rules.get(r, 0) + 1
    n = len(notes)
    ergo = float(np.exp(-4.0 * len(viol) / max(1, n)))
    onset = onset_alignment_score(notes, ctx)
    contour = contour_fidelity_score(notes, ctx)
    riff = riff_consistency_score(notes, ref.notes) if ref is not None else None
    terms = {"onset": (w["onset"], onset), "ergo": (w["ergo"], ergo)}
    if contour is not None:
        terms["contour"] = (w["contour"], contour)
    if riff is not None and ref is not None and ref.rho > 0:
        terms["riff"] = (w["riff"] * ref.rho, riff)
    den = sum(wt for wt, _ in terms.values())
    total = float(sum(wt * s for wt, s in terms.values()) / max(den, 1e-9))
    return CandidateScore(index, total, onset, contour, ergo, riff, len(viol), n, rules)


def select_winner(scores: Sequence[CandidateScore]) -> int:
    """Zero-violation candidates first, then highest score, then fewest violations, then lowest index."""
    best = min(scores, key=lambda s: (s.violations > 0, -s.total, s.violations, s.index))
    return best.index


# =================================================================================================
# Block-level Best-of-N
# =================================================================================================
@dataclass
class BlockResult:
    notes: list[SlotNote]
    tokens: list[int]
    winner: int
    scores: list[CandidateScore]
    ref_rho: float = 0.0


def best_of_n_block(
    model: GuitarTransformerV12,
    stem: StemFeatures,
    ymt3_notes: Sequence[dict] | None,
    grid: BlockGrid,
    memory: RiffMemory,
    *,
    n: int = N_CANDIDATES,
    top_p: float = 0.92,
    temperature: float = 0.9,
    weights: dict[str, float] | None = None,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    update_memory: bool = True,
) -> BlockResult:
    feats, ctx = prepare_block(stem, ymt3_notes, grid)
    ref = memory.query(ctx.signature)
    if ref is not None:
        feats["ref_tokens"] = ref.tokens[: model.cfg.max_ref_tokens]
    batch = collate_features([feats], max_ref=model.cfg.max_ref_tokens, device=device)
    cand_tokens = generate_candidates(model, batch, n, top_p=top_p, temperature=temperature, generator=generator)
    cands = [tokens_to_slot_notes(t, grid.n_slots) for t in cand_tokens]
    scores = [score_candidate(i, c, ctx, ref, weights) for i, c in enumerate(cands)]
    win = select_winner(scores)
    win_notes = cands[win]
    win_tokens = slot_notes_to_tokens(win_notes, grid.n_slots)  # canonical re-serialization as reference context
    if update_memory:
        memory.add(ctx.signature, win_notes, win_tokens)
    return BlockResult(win_notes, win_tokens, win, scores, ref.rho if ref else 0.0)
