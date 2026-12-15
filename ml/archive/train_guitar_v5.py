"""Train GuitarTransformerV5 (Beat-Synced 1/16 Autoregressive Transformer with Style Conditioning)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
try:
    import torch_directml
except ImportError:
    torch_directml = None
from tqdm import tqdm

from beat_grid_utils import NUM_STYLES, SUSTAIN_TOKEN, VOCAB_SIZE
from config import CHECKPOINTS_DIR
from dataset import WindowedSongBatchSampler
from guitar_config import GUITAR_N_MELS, GUITAR_V5_BEAT_CACHE_DIR, GUITAR_V5_NORM_STATS_PATH, MANIFEST_V5_PATH
from guitar_decoder import GUITAR_STATES, _score_matched_guitar_pairs
from guitar_midi_parser import parse_guitar_chart_any, parse_guitar_from_sng_bytes
from guitar_v4_features import V4_IN_CH
from guitar_v5_model import GuitarTransformerV5
from beat_grid_utils import extract_chart_beat_grid
from sng_format import read_sng
from train import DEFAULT_STATUS_PATH, write_status


def compute_guitar_v5_norm_stats(paths: list[Path], sample_songs: int = 240, seed: int = 505) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    sel = rng.sample(paths, min(sample_songs, len(paths)))
    tot = 0
    s1 = np.zeros((V4_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    s2 = np.zeros((V4_IN_CH, GUITAR_N_MELS), dtype=np.float64)
    for p in sel:
        with np.load(p) as d:
            f = d["feat_16th"].astype(np.float64)
        tot += f.shape[1]
        s1 += f.sum(axis=1)
        s2 += (f * f).sum(axis=1)
    mean = (s1 / max(1, tot)).astype(np.float32)
    var = np.maximum(s2 / max(1, tot) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    GUITAR_V5_NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GUITAR_V5_NORM_STATS_PATH, mean=mean, std=std)
    return mean, std


def compute_v5_token_weights(paths: list[Path]) -> np.ndarray:
    counts = np.zeros(VOCAB_SIZE, dtype=np.float64)
    for p in paths:
        with np.load(p) as d:
            counts += np.bincount(d["tokens"], minlength=VOCAB_SIZE)
    counts = np.maximum(counts, 1.0)
    w = np.ones(VOCAB_SIZE, dtype=np.float32)
    w[0] = 0.65  # slightly downweight REST while keeping precision crisp
    onset_med = float(np.median(counts[1:16]))
    for c in range(1, 16):
        w[c] = float(np.clip((onset_med / counts[c]) ** 0.30, 1.0, 2.2))
    w[SUSTAIN_TOKEN] = 0.90
    return w


def _build_causal_history(tokens: np.ndarray, noisy_prob: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct (prev_tok, prev_fret, gap_idx) with optional scheduled token corruption."""
    s_len = len(tokens)
    shifted = np.zeros(s_len, dtype=np.int64)
    shifted[1:] = tokens[:-1].astype(np.int64)
    if noisy_prob > 0.0:
        corrupt = rng.random(s_len) < noisy_prob
        corrupt[0] = False
        for k in np.where(corrupt)[0]:
            cur = int(shifted[k])
            if 1 <= cur <= 15 and rng.random() < 0.6:
                shifted[k] = max(1, min(15, cur + int(rng.choice([-1, 1]))))
            else:
                shifted[k] = int(rng.integers(0, VOCAB_SIZE))

    prev_fret = np.zeros(s_len, dtype=np.int64)
    gap_idx = np.zeros(s_len, dtype=np.int64)
    pf = 0
    gap = 16
    for k in range(s_len):
        if k > 0:
            tk = int(shifted[k])
            if 1 <= tk <= 15:
                pf = tk
                gap = 1
            else:
                gap = min(31, gap + 1)
        prev_fret[k] = pf
        gap_idx[k] = gap
    return shifted, prev_fret, gap_idx


class GuitarV5BeatDataset(Dataset):
    """32-bar (512-step 1/16) beat-synchronous Guitar Transformer dataset."""

    def __init__(
        self,
        entries: list[tuple[Path, bool]],
        mean: np.ndarray,
        std: np.ndarray,
        seq_len: int = 512,
        chunks_per_song: int = 4,
        noisy_tok_prob: float = 0.15,
        max_ram_cache: int = 80,
    ):
        self.entries = list(entries)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.seq_len = int(seq_len)
        self.chunks_per_song = int(chunks_per_song)
        self.noisy_tok_prob = float(noisy_tok_prob)
        self.max_ram_cache = int(max_ram_cache)
        self._ram: OrderedDict[Path, dict] = OrderedDict()
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(5052)
        return self._rng

    def _load(self, path: Path) -> dict:
        if path in self._ram:
            self._ram.move_to_end(path)
            return self._ram[path]
        try:
            with np.load(path) as d:
                item = {
                    "feat": d["feat_16th"].astype(np.float16),
                    "tokens": d["tokens"].astype(np.uint8),
                    "hopo": d["hopo"].astype(np.uint8),
                    "tap": d["tap"].astype(np.uint8),
                    "pib": d["pos_in_bar"].astype(np.uint8),
                    "bm4": d["bar_mod4"].astype(np.uint8),
                    "bpm": d["bpm_norm"].astype(np.float16),
                    "style": int(d["style_id"]),
                }
        except Exception as exc:
            print(f"[GuitarV5 WARN] Skipping corrupt cache {path.name}: {exc}", flush=True)
            item = {
                "feat": np.zeros((V4_IN_CH, self.seq_len, GUITAR_N_MELS), dtype=np.float16),
                "tokens": np.zeros(self.seq_len, dtype=np.uint8),
                "hopo": np.zeros(self.seq_len, dtype=np.uint8),
                "tap": np.zeros(self.seq_len, dtype=np.uint8),
                "pib": np.zeros(self.seq_len, dtype=np.uint8),
                "bm4": np.zeros(self.seq_len, dtype=np.uint8),
                "bpm": np.zeros(self.seq_len, dtype=np.float16),
                "style": 0,
            }
        if self.max_ram_cache > 0:
            self._ram[path] = item
            if len(self._ram) > self.max_ram_cache:
                self._ram.popitem(last=False)
        return item

    def __len__(self) -> int:
        return len(self.entries) * self.chunks_per_song

    def _augment(self, feat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.70:
            axis = np.linspace(-1.0, 1.0, GUITAR_N_MELS, dtype=np.float32)
            feat[:3] = feat[:3] + (float(rng.uniform(-0.6, 0.6)) * axis)[None, None, :]
        if rng.random() < 0.75:
            feat[:3] = feat[:3] + float(rng.uniform(-0.85, 0.85))
        if rng.random() < 0.08:
            feat[3:] = 0.0
        elif rng.random() < 0.50:
            feat[3:] = np.clip(feat[3:] * float(rng.uniform(0.75, 1.25)), 0.0, 1.0)
        return feat

    def __getitem__(self, idx: int):
        path, _ = self.entries[idx // self.chunks_per_song]
        item = self._load(path)
        s_full = item["feat"].shape[1]
        rng = self._get_rng()
        L = self.seq_len

        if s_full <= L:
            s0 = 0
            pad = L - s_full
            feat = np.pad(item["feat"].astype(np.float32), ((0, 0), (0, pad), (0, 0)), mode="edge")
            tok = np.pad(item["tokens"], (0, pad), constant_values=0)
            hopo = np.pad(item["hopo"], (0, pad), constant_values=0)
            tap = np.pad(item["tap"], (0, pad), constant_values=0)
            pib = np.pad(item["pib"], (0, pad), constant_values=0)
            bm4 = np.pad(item["bm4"], (0, pad), constant_values=0)
            bpm = np.pad(item["bpm"].astype(np.float32), (0, pad), mode="edge")
        else:
            active = np.where((item["tokens"] >= 1) & (item["tokens"] <= 15))[0]
            if len(active) and rng.random() < 0.85:
                anc = int(active[int(rng.integers(0, len(active)))])
                s0 = max(0, min(s_full - L, anc - int(rng.integers(16, L - 16))))
            else:
                s0 = int(rng.integers(0, s_full - L + 1))
            s1 = s0 + L
            feat = item["feat"][:, s0:s1, :].astype(np.float32)
            tok = item["tokens"][s0:s1]
            hopo = item["hopo"][s0:s1]
            tap = item["tap"][s0:s1]
            pib = item["pib"][s0:s1]
            bm4 = item["bm4"][s0:s1]
            bpm = item["bpm"][s0:s1].astype(np.float32)

        feat = self._augment(feat, rng)
        feat = (feat - self.mean[:, None, :]) / (self.std[:, None, :] + 1e-5)
        prev_tok, prev_fret, gap_idx = _build_causal_history(tok, self.noisy_tok_prob, rng)

        return (
            torch.from_numpy(feat.astype(np.float32, copy=False)),
            torch.from_numpy(pib.astype(np.int64)),
            torch.from_numpy(bm4.astype(np.int64)),
            torch.from_numpy(bpm.astype(np.float32)),
            torch.tensor(item["style"], dtype=torch.long),
            torch.from_numpy(prev_tok),
            torch.from_numpy(prev_fret),
            torch.from_numpy(gap_idx),
            torch.from_numpy(tok.astype(np.int64)),
            torch.from_numpy(hopo.astype(np.float32)),
            torch.from_numpy(tap.astype(np.float32)),
        )


@torch.no_grad()
def evaluate_val_rollout(
    model: GuitarTransformerV5,
    val_items: list[tuple[Path, dict]],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    win_len: int = 256,
    batch_size: int = 18,
) -> dict:
    """Evaluate genuine fixed-shape batched greedy autoregressive rollout on active val windows."""
    model.eval()
    samples = []
    for p, _ in val_items:
        with np.load(p) as d:
            feat = ((d["feat_16th"].astype(np.float32) - mean[:, None, :]) / (std[:, None, :] + 1e-5))
            pib = d["pos_in_bar"].astype(np.int64)
            bm4 = d["bar_mod4"].astype(np.int64)
            bpm = d["bpm_norm"].astype(np.float32)
            gt_tok = d["tokens"].astype(np.uint8)
            style_id = int(d["style_id"])

        s_full = feat.shape[1]
        if s_full < 32:
            continue
        # Center window on middle active onset (avoids evaluating mostly silent intros)
        active = np.where((gt_tok >= 1) & (gt_tok <= 15))[0]
        if s_full <= win_len:
            pad = win_len - s_full
            feat_w = np.pad(feat, ((0, 0), (0, pad), (0, 0)), mode="edge")
            pib_w = np.pad(pib, (0, pad), constant_values=0)
            bm4_w = np.pad(bm4, (0, pad), constant_values=0)
            bpm_w = np.pad(bpm, (0, pad), mode="edge")
            gt_w = np.pad(gt_tok, (0, pad), constant_values=0)
            valid_len = s_full
        else:
            anchor = int(active[len(active) // 3]) if len(active) else 0
            s0 = max(0, min(s_full - win_len, anchor - 32))
            s1 = s0 + win_len
            feat_w, pib_w, bm4_w, bpm_w, gt_w = feat[:, s0:s1, :], pib[s0:s1], bm4[s0:s1], bpm[s0:s1], gt_tok[s0:s1]
            valid_len = win_len
        samples.append((feat_w, pib_w, bm4_w, bpm_w, style_id, gt_w, valid_len))

    pred_lists, ref_lists = [], []
    on_hits = on_tot = 0

    def _toks_to_notes(seq):
        dt = 0.125
        out = []
        idx = 0
        while idx < len(seq):
            tv = int(seq[idx])
            if 1 <= tv <= 15:
                j = idx + 1
                while j < len(seq) and int(seq[j]) == SUSTAIN_TOKEN:
                    j += 1
                lanes = list(GUITAR_STATES[tv - 1])
                out.append({
                    "t": idx * dt,
                    "dur": max(0.0, (j - idx - 1) * dt) if j - idx > 2 else 0.0,
                    "frets": lanes,
                    "lanes": lanes,
                    "is_chord": len(lanes) >= 2,
                    "is_sustain": (j - idx > 2),
                })
                idx = j
            else:
                idx += 1
        return out

    for b0 in range(0, len(samples), batch_size):
        chunk = samples[b0 : b0 + batch_size]
        bsz = len(chunk)
        f_t = torch.from_numpy(np.stack([c[0] for c in chunk], axis=0)).to(device)
        pib_t = torch.from_numpy(np.stack([c[1] for c in chunk], axis=0)).to(device)
        bm4_t = torch.from_numpy(np.stack([c[2] for c in chunk], axis=0)).to(device)
        bpm_t = torch.from_numpy(np.stack([c[3] for c in chunk], axis=0)).to(device)
        sid_t = torch.tensor([c[4] for c in chunk], dtype=torch.long, device=device)

        audio_enc = model.encoder(f_t, pib_t, bm4_t, bpm_t, sid_t)
        prev_tok = torch.zeros((bsz, win_len), dtype=torch.long, device=device)
        prev_fret = torch.zeros((bsz, win_len), dtype=torch.long, device=device)
        gap_idx = torch.zeros((bsz, win_len), dtype=torch.long, device=device)

        rollouts = np.zeros((bsz, win_len), dtype=np.uint8)
        pf = np.zeros(bsz, dtype=np.int64)
        gap = np.full(bsz, 16, dtype=np.int64)
        last_t = np.zeros(bsz, dtype=np.int64)

        for k in range(win_len):
            prev_tok[:, k] = torch.from_numpy(last_t).to(device)
            prev_fret[:, k] = torch.from_numpy(pf).to(device)
            gap_idx[:, k] = torch.from_numpy(gap).to(device)
            logits, _, _ = model.decoder(audio_enc, prev_tok, prev_fret, gap_idx)
            rows = logits[:, k, :].detach().cpu().numpy()
            rows[last_t == 0, SUSTAIN_TOKEN] = -1e9
            chosen = np.argmax(rows, axis=1)
            rollouts[:, k] = chosen
            last_t = chosen
            is_on = (chosen >= 1) & (chosen <= 15)
            pf = np.where(is_on, chosen, pf)
            gap = np.where(is_on, 1, np.minimum(31, gap + 1))

        for bi, (_, _, _, _, _, gt_w, vlen) in enumerate(chunk):
            pr = rollouts[bi, :vlen]
            gt = gt_w[:vlen]
            gt_on = (gt >= 1) & (gt <= 15)
            pr_on = (pr >= 1) & (pr <= 15)
            on_hits += int(np.sum(gt_on & pr_on))
            on_tot += int(np.sum(gt_on))
            rn = _toks_to_notes(gt)
            if rn:
                pred_lists.append(_toks_to_notes(pr))
                ref_lists.append(rn)

    res = _score_matched_guitar_pairs(pred_lists, ref_lists)
    res["score"] = round(0.30 * res["onset_f1"] + 0.25 * res["chord_f1"] + 0.20 * res["dir_acc"] + 0.15 * res["fret_jaccard"] + 0.10 * res["sustain_f1"], 4)
    res["exact_step_recall"] = round(on_hits / max(1, on_tot), 4)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GuitarTransformerV5 (1/16 Autoregressive + Style)")
    parser.add_argument("--cache-dir", type=Path, default=GUITAR_V5_BEAT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_V5_PATH)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--chunks-per-song", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-name", type=str, default="guitar_v5")
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["songs"]}

    all_npz = sorted(args.cache_dir.glob("*.npz"))
    train_stu, train_sep, val_items = [], [], []
    for p in all_npz:
        sid = p.stem.replace("_demucs", "")
        meta = by_id.get(sid)
        if not meta or meta["split"] == "test":
            continue
        with np.load(p) as d:
            is_d = bool(d["is_demucs"])
            sp = meta["split"]
        is_comm_style = meta.get("style") in ("csc", "comm")
        if sp == "val":
            val_items.append((p, meta))
        elif sp == "train":
            if is_d or is_comm_style:
                train_sep.append((p, is_d))
            else:
                train_stu.append((p, False))

    train_entries = list(train_stu) + list(train_sep) * 2
    random.Random(505).shuffle(train_entries)
    all_tr_paths = [p for p, _ in train_stu + train_sep]
    random.Random(505).shuffle(val_items)
    val_eval = val_items[:36]
    print(f"[Train Guitar v5] Studio={len(train_stu)} | Sep/CSC/Comm={len(train_sep)} (x2) | Val_rollout={len(val_eval)}/{len(val_items)}", flush=True)

    mean, std = compute_guitar_v5_norm_stats(all_tr_paths)
    tok_w_np = compute_v5_token_weights(all_tr_paths)
    print("Token weights:", [round(float(x), 2) for x in tok_w_np], flush=True)

    train_ds = GuitarV5BeatDataset(train_entries, mean, std, seq_len=args.seq_len, chunks_per_song=args.chunks_per_song)
    sampler = WindowedSongBatchSampler(len(train_entries), args.chunks_per_song, args.batch_size, seed=505)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)

    device = torch_directml.device()
    model = GuitarTransformerV5().to(device)
    print(f"GuitarTransformerV5 params={sum(p.numel() for p in model.parameters()):,} | device=DirectML RX 6600 | seq_len={args.seq_len}", flush=True)

    tok_w = torch.from_numpy(tok_w_np).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=tok_w, label_smoothing=0.03)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss = 0.0
        n_b = 0
        for feat, pib, bm4, bpm, sid, ptok, pfret, gap, ytok, yhopo, ytap in tqdm(train_loader, desc=f"Guitar v5 Ep {ep}/{args.epochs}", leave=False):
            feat, pib, bm4, bpm, sid = feat.to(device), pib.to(device), bm4.to(device), bpm.to(device), sid.to(device)
            ptok, pfret, gap = ptok.to(device), pfret.to(device), gap.to(device)
            ytok, yhopo, ytap = ytok.to(device), yhopo.to(device), ytap.to(device)

            opt.zero_grad(set_to_none=True)
            l17, hl, tl = model(feat, pib, bm4, bpm, sid, ptok, pfret, gap)
            loss_ce = ce_fn(l17.reshape(-1, VOCAB_SIZE), ytok.reshape(-1))
            onset_m = ((ytok >= 1) & (ytok <= 15)).to(hl.dtype)
            denom = onset_m.sum().clamp_min(1.0)
            loss_h = (F.binary_cross_entropy_with_logits(hl, yhopo, reduction="none") * onset_m).sum() / denom
            loss_t = (F.binary_cross_entropy_with_logits(tl, ytap, reduction="none") * onset_m).sum() / denom
            loss = loss_ce + 0.35 * loss_h + 0.25 * loss_t
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tot_loss += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)

        val_res = evaluate_val_rollout(model, val_eval, mean, std, device, win_len=256)
        ep_sec = time.perf_counter() - ep_t0
        print(
            f"Ep {ep:02d}/{args.epochs} ({ep_sec:.1f}s) loss={avg_loss:.4f} rollout={val_res['score']:.4f} | "
            f"OnsetF1={val_res['onset_f1']:.4f} (P={val_res['onset_precision']:.3f}/R={val_res['onset_recall']:.3f}) "
            f"Chord={val_res['chord_f1']:.4f} Sust={val_res['sustain_f1']:.4f} "
            f"Dir={val_res['dir_acc']:.4f} FretExact={val_res['fret_exact']:.4f} Jacc={val_res['fret_jaccard']:.4f}",
            flush=True,
        )

        history.append({"epoch": ep, "loss": round(avg_loss, 4), "score": val_res["score"], "onset_f1": val_res["onset_f1"], "dir_acc": val_res["dir_acc"], "fret_exact": val_res["fret_exact"]})
        if val_res["score"] > best_score:
            best_score = val_res["score"]
            torch.save({"epoch": ep, "model_state": model.state_dict(), "val_metrics": val_res, "best_score": best_score}, CHECKPOINTS_DIR / f"{args.save_name}_best.pt")

        elapsed = time.perf_counter() - t_start
        eta = (elapsed / ep) * (args.epochs - ep)
        write_status(args.status_file, {
            "mode": "guitar_v5_train",
            "run_name": args.save_name,
            "device": "RX 6600 DirectML",
            "phase": "training_guitar_v5",
            "phase_badge": f"Guitar Transformer v5 (Ep {ep}/{args.epochs})",
            "overall_pct": 100.0 * ep / args.epochs,
            "overall_label": f"Best Rollout={best_score:.4f} | OnsetF1={val_res['onset_f1']:.4f} Dir={val_res['dir_acc']:.4f}",
            "phase_pct": 100.0 * ep / args.epochs,
            "phase_label": f"Chord={val_res['chord_f1']:.3f} | FretExact={val_res['fret_exact']:.3f} | Jacc={val_res['fret_jaccard']:.3f}",
            "elapsed_sec": elapsed,
            "eta_sec": eta,
            "history": history,
        })
        gc.collect()

    print(f"[Train Guitar v5] Done! Best Rollout score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
