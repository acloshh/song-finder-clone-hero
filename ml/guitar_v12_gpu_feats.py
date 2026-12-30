"""GPU-accelerated bit-exact audio bleed EQ + Mel(64)/onset/RMS + slot pooling for Guitar V12 training.

Moves the two heavy CPU FFT bottlenecks (`apply_random_eq_waveform` + `compute_stem_features`, ~91% of
warm DataLoader CPU time) onto CUDA while keeping 100% mathematical parity with the CPU reference
implementation (`max_abs_diff < 1e-4`). Works on both CUDA and CPU tensors for deterministic testing.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from guitar_transformer_v12 import AUDIO_DIM

PCM_I16_SCALE = 16384.0
PCM_I16_INV = 1.0 / PCM_I16_SCALE
EQ_PARAM_DIM = 11  # [apply, ratio, tilt, c1, w1, g1, c2, w2, g2, hp, lp]


def sample_bleed_eq_params(
    rng: np.random.Generator,
    *,
    apply: bool,
    ratio_range: tuple[float, float] = (0.05, 0.18),
) -> np.ndarray:
    """Draw the exact random EQ + bleed-ratio parameters used by `inject_synthetic_bleed_waveform`."""
    p = np.zeros(EQ_PARAM_DIM, dtype=np.float32)
    if not apply:
        return p
    p[0] = 1.0
    p[1] = float(rng.uniform(ratio_range[0], ratio_range[1]))
    p[2] = float(rng.uniform(-5.0, 5.0))  # tilt_db
    p[3] = float(rng.uniform(math.log2(140.0), math.log2(6500.0)))  # band1 center_log
    p[4] = float(rng.uniform(0.45, 1.4))  # band1 width_oct
    p[5] = float(rng.uniform(-9.0, 7.0))  # band1 gain_db
    p[6] = float(rng.uniform(math.log2(140.0), math.log2(6500.0)))  # band2 center_log
    p[7] = float(rng.uniform(0.45, 1.4))  # band2 width_oct
    p[8] = float(rng.uniform(-9.0, 7.0))  # band2 gain_db
    p[9] = float(rng.uniform(60.0, 320.0))  # hp_hz
    p[10] = float(rng.uniform(4500.0, 14000.0))  # lp_hz
    return p


def _next_pow2_or_5smooth(n: int) -> int:
    """Fast FFT size >= n with only factors 2, 3, 5 (cuFFT optimal)."""
    from scipy.fft import next_fast_len

    return int(next_fast_len(max(16, int(n)), real=True))


class GuitarAudioFeatureExtractorGPU(nn.Module):
    """Batched GPU bleed EQ + Mel(64)/onset/RMS + slot-pooling matching `guitar_transformer_v12.py`."""

    def __init__(
        self,
        sr: int = 44100,
        n_fft: int = 2048,
        hop: int = 441,
        n_mels: int = 64,
        fmin: float = 65.0,
        fmax: float = 8000.0,
        eq_knots: int = 512,
    ) -> None:
        super().__init__()
        import librosa
        from scipy.signal.windows import hann

        self.sr = int(sr)
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.fps = float(sr) / float(hop)
        self.pad_l = 1 + (self.n_fft // (2 * max(1, self.hop)))
        self.eq_knots = int(eq_knots)

        mel_fb = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        ).astype(np.float32)
        win = hann(n_fft, sym=False).astype(np.float32)
        k_freqs = np.linspace(0.0, float(sr) * 0.5, eq_knots, dtype=np.float32)
        k_log_f = np.log2(np.maximum(k_freqs, 20.0)).astype(np.float32)

        self.register_buffer("mel_fb", torch.from_numpy(mel_fb), persistent=False)
        self.register_buffer("hann_win", torch.from_numpy(win), persistent=False)
        self.register_buffer("k_freqs", torch.from_numpy(k_freqs), persistent=False)
        self.register_buffer("k_log_f", torch.from_numpy(k_log_f), persistent=False)

    @torch.no_grad()
    def _apply_bleed_batch(
        self,
        audio: torch.Tensor,
        bleed: torch.Tensor,
        audio_len: torch.Tensor,
        eq_params: torch.Tensor,
    ) -> torch.Tensor:
        """Apply exact per-item random-EQ synthetic bleed in one batched GPU FFT."""
        B, L_max = audio.shape
        apply_mask = (eq_params[:, 0] > 0.5) & (audio_len >= 16)
        if not bool(apply_mask.any()):
            return audio

        idx = torch.nonzero(apply_mask, as_tuple=False).squeeze(-1)
        a_act = audio[idx]  # (Ba, L_max)
        b_act = bleed[idx]  # (Ba, L_max)
        len_act = audio_len[idx]  # (Ba,)
        p = eq_params[idx]  # (Ba, 11)

        # Build smooth 512-knot EQ curves on GPU: (Ba, K)
        kf = self.k_freqs[None, :]  # (1, K)
        lf = self.k_log_f[None, :]  # (1, K)
        tilt_pivot = math.log2(1000.0)
        eq_db = p[:, 2:3] * (lf - tilt_pivot) * 0.25
        eq_db = eq_db + p[:, 5:6] * torch.exp(-0.5 * ((lf - p[:, 3:4]) / p[:, 4:5]).square())
        eq_db = eq_db + p[:, 8:9] * torch.exp(-0.5 * ((lf - p[:, 6:7]) / p[:, 7:8]).square())

        hp = p[:, 9:10].clamp(min=1.0)
        lp = p[:, 10:11]
        nyq = float(self.sr) * 0.5
        hp_atten = torch.where(kf < hp, -12.0 * ((hp - kf) / hp).clamp(0.0, 1.0), torch.zeros_like(kf))
        lp_denom = (nyq - lp).clamp(min=1.0)
        lp_atten = torch.where(kf > lp, -10.0 * ((kf - lp) / lp_denom).clamp(0.0, 1.0), torch.zeros_like(kf))
        eq_db = (eq_db + hp_atten + lp_atten).clamp(-18.0, 12.0)
        gain_k = torch.pow(10.0, eq_db * 0.05)  # (Ba, K)

        max_act_len = int(len_act.max().item())
        n_fft = _next_pow2_or_5smooth(max_act_len)
        n_bins = n_fft // 2 + 1
        # Linear interpolation of 512-knot gain curve to n_bins directly on GPU
        gain_lin = F.interpolate(
            gain_k[:, None, :], size=n_bins, mode="linear", align_corners=True
        ).squeeze(1)  # (Ba, n_bins)

        spec = torch.fft.rfft(b_act[:, :max_act_len], n=n_fft, dim=-1)
        b_eq = torch.fft.irfft(spec * gain_lin, n=n_fft, dim=-1)[..., :max_act_len]

        # Strict per-item length mask so zero-padding never skews RMS or peak!
        pos = torch.arange(max_act_len, device=audio.device)[None, :]
        valid = pos < len_act[:, None]
        vf = valid.float()
        a_slice = a_act[:, :max_act_len] * vf
        b_eq = b_eq * vf

        denom = len_act.float().clamp(min=1.0)
        a_rms = torch.sqrt((a_slice.square()).sum(dim=-1) / denom) + 1e-6
        b_rms = torch.sqrt((b_eq.square()).sum(dim=-1) / denom) + 1e-6
        ratio = p[:, 1]
        mixed = a_slice + b_eq * (a_rms / b_rms * ratio)[:, None]
        mixed = mixed * vf

        pk = mixed.abs().amax(dim=-1)
        scale = torch.where(pk > 0.99, 0.99 / pk.clamp(min=1e-6), torch.ones_like(pk))
        mixed = mixed * scale[:, None]

        out = audio.clone()
        out[idx, :max_act_len] = mixed
        return out

    @torch.no_grad()
    def forward(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Populate `feats['audio']` on GPU from raw int16 audio tensors and remove raw keys."""
        if "raw_audio_i16" not in feats:
            return feats

        dev = self.mel_fb.device
        audio_i16 = feats.pop("raw_audio_i16")
        bleed_i16 = feats.pop("raw_bleed_i16")
        audio_len = feats.pop("raw_audio_len")
        eq_params = feats.pop("raw_bleed_eq")
        slot_edges = feats.pop("raw_slot_edges")

        B, L_max = audio_i16.shape
        S_max = int(feats["enc_mask"].shape[1])
        n_slots_t = feats["n_slots"]

        audio = audio_i16.float() * PCM_I16_INV
        bleed = bleed_i16.float() * PCM_I16_INV

        # 1. Batched GPU random-EQ bleed mixing
        audio = self._apply_bleed_batch(audio, bleed, audio_len, eq_params)

        # Ensure minimum length >= n_fft for STFT
        eff_len = audio_len.clamp(min=self.n_fft)
        if L_max < self.n_fft:
            audio = F.pad(audio, (0, self.n_fft - L_max))
            L_max = self.n_fft

        # Zero out padding beyond true audio_len & peak-normalize each sample to 0.95
        pos = torch.arange(L_max, device=dev)[None, :]
        valid = pos < audio_len[:, None]
        audio = audio * valid.float()
        pk = audio.abs().amax(dim=-1)
        norm_s = torch.where(pk > 1e-6, 0.95 / pk.clamp(min=1e-6), torch.ones_like(pk))
        audio = audio * norm_s[:, None]

        # 2. Exact batched STFT -> Mel(64) -> log-Mel, plus exact strided RMS via avg_pool1d
        stft_c = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.hann_win,
            center=True,
            pad_mode="constant",
            normalized=False,
            onesided=True,
            return_complex=True,
        )  # (B, 1025, T_max)
        power = stft_c.real.square() + stft_c.imag.square()
        mel = torch.einsum("bft,mf->btm", power, self.mel_fb)  # (B, T_max, 64)
        logm = torch.log(mel + 1e-6)

        half_fft = self.n_fft // 2
        a_pad = F.pad(audio, (half_fft, half_fft), mode="constant")
        rms_all = F.avg_pool1d(
            a_pad.square().unsqueeze(1), kernel_size=self.n_fft, stride=self.hop
        ).squeeze(1).clamp(min=0.0).sqrt()  # (B, T_max)

        # 3. Exact per-item normalization (no padding bleed!) + vectorized slot pooling
        out_audio = torch.zeros((B, S_max, AUDIO_DIM), dtype=torch.float32, device=dev)
        T_avail = logm.shape[1]
        T_per_item = (1 + (eff_len // self.hop)).clamp(max=T_avail)

        for i in range(B):
            T_i = int(T_per_item[i].item())
            S_i = int(n_slots_t[i].item())
            if T_i <= 0 or S_i <= 0:
                continue

            lm = logm[i, :T_i]  # (T_i, 64)
            mu = lm.mean()
            sd = lm.std(correction=0) + 1e-6
            lm_n = ((lm - mu) / sd).clamp(-5.0, 5.0)

            onset = torch.zeros(T_i, dtype=torch.float32, device=dev)
            if T_i > self.pad_l:
                diff = (lm[1:] - lm[:-1]).clamp(min=0.0).mean(dim=1)
                n_copy = min(diff.shape[0], T_i - self.pad_l)
                onset[self.pad_l : self.pad_l + n_copy] = diff[:n_copy]
            onset_p99 = torch.quantile(onset, 0.99)
            onset = (onset / (onset_p99 + 1e-6)).clamp(0.0, 2.0)

            rms = rms_all[i, :T_i]
            rms_p99 = torch.quantile(rms, 0.99)
            rms = (rms / (rms_p99 + 1e-6)).clamp(0.0, 2.0)

            # Exact _slot_frame_ranges + vectorized slot pooling
            edges = slot_edges[i, : S_i + 1]
            lo = torch.floor(edges[:-1] * self.fps - 0.5).long().clamp(0, max(0, T_i - 1))
            hi = torch.ceil(edges[1:] * self.fps + 0.5).long()
            hi = torch.maximum(hi, lo + 1).clamp(1, max(1, T_i))
            cnt = (hi - lo).float().clamp(min=1.0)

            # Mel mean via prefix sum
            csum = torch.zeros((T_i + 1, 64), dtype=torch.float32, device=dev)
            csum[1:] = torch.cumsum(lm_n, dim=0)
            out_audio[i, :S_i, :64] = (csum[hi] - csum[lo]) / cnt[:, None]

            # RMS mean via prefix sum
            rcsum = torch.zeros(T_i + 1, dtype=torch.float32, device=dev)
            rcsum[1:] = torch.cumsum(rms, dim=0)
            out_audio[i, :S_i, 65] = (rcsum[hi] - rcsum[lo]) / cnt

            # Onset max via vectorized bounded-width gather (zero Python inner loop!)
            max_w = int((hi - lo).max().item())
            offs = torch.arange(max_w, device=dev)[None, :]
            g_idx = torch.minimum(lo[:, None] + offs, (hi - 1)[:, None])
            out_audio[i, :S_i, 64] = onset[g_idx].amax(dim=1)

        feats["audio"] = out_audio
        return feats
