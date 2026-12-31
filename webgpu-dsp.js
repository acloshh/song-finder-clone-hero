/* CH AI Studio — Browser WebGPU DSP, Decoders, Quantizers, EMHX Down-Charter & Chart/MIDI Injector.
   Universal module: works in Browser main thread, Web Workers (importScripts), and Node.js (require).
   Zero external dependencies; numerically verified against Python torchaudio / librosa / beat_this / drums_pipeline. */
(function (root) {
  'use strict';

  const FPS = 100.0;
  const SAMPLE_RATE = 44100;
  const HOP_LENGTH = 441;
  const RES = 192;
  const NUM_CLASSES = 8;

  const DRUM_CLASSES = ['kick', 'snare', 'hihat', 'tom1', 'ride', 'tom2', 'crash', 'floor_tom'];
  const CLASS_TO_CH = [
    [0, false], // kick
    [1, false], // snare
    [2, true],  // hihat
    [2, false], // tom1
    [3, true],  // ride
    [3, false], // tom2
    [4, true],  // crash
    [4, false], // floor_tom
  ];
  const MIN_GAP_FRAMES = [2, 2, 2, 3, 3, 3, 4, 3];

  const GUITAR_STATES = [
    [0], [1], [2], [3], [4],
    [0, 2], [1, 3], [2, 4], [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 2, 4], [0, 1, 2], [2, 3, 4],
  ];
  const STATE_CENTROIDS = GUITAR_STATES.map(s => s.reduce((a, b) => a + b, 0) / s.length);
  const STATE_IS_SINGLE = GUITAR_STATES.map(s => s.length === 1);
  const STATE_IS_TWO = GUITAR_STATES.map(s => s.length === 2);
  const STATE_POWER_BONUS = GUITAR_STATES.map(s => {
    const k = s.join(',');
    if (k === '0,2' || k === '1,3' || k === '2,4') return 1.15;
    if (k === '1,2' || k === '2,3') return -0.35;
    return 0.0;
  });
  const STATE_TRIAD_BONUS = GUITAR_STATES.map(s => (s.join(',') === '0,2,4' ? 0.40 : 0.0));

  /* =========================================================================
     1. Fast Half-Size Real-to-Complex Radix-2 FFT + Sparse Exact Mel/CQ Banks
     ========================================================================= */
  const _fftCache = new Map();

  function _getFftPlan(n) {
    let plan = _fftCache.get(n);
    if (plan) return plan;
    const m = n >> 1;
    const bits = Math.round(Math.log2(m));
    const rev = new Uint32Array(m);
    for (let i = 0; i < m; i++) {
      let x = i, r = 0;
      for (let b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>>= 1; }
      rev[i] = r;
    }
    const cosM = new Float32Array(m >> 1);
    const sinM = new Float32Array(m >> 1);
    for (let i = 0; i < (m >> 1); i++) {
      const a = (-2.0 * Math.PI * i) / m;
      cosM[i] = Math.cos(a);
      sinM[i] = Math.sin(a);
    }
    const cosN = new Float32Array(m);
    const sinN = new Float32Array(m);
    for (let k = 0; k < m; k++) {
      const a = (-2.0 * Math.PI * k) / n;
      cosN[k] = Math.cos(a);
      sinN[k] = Math.sin(a);
    }
    // Exact torch.hann_window(n, periodic=True) / librosa get_window('hann', n, fftbins=True)
    const hann = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      hann[i] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / n);
    }
    const re = new Float32Array(m);
    const im = new Float32Array(m);
    plan = { n, m, rev, cosM, sinM, cosN, sinN, hann, re, im };
    _fftCache.set(n, plan);
    return plan;
  }

  /**
   * Real-input FFT via half-size (N/2) complex radix-2 FFT: 2x faster, bit-accurate magnitude/power.
   */
  function rfftSpecInto(padded, off, plan, specOut, isPow1, invNorm) {
    const { m, rev, cosM, sinM, cosN, sinN, hann, re, im } = plan;
    for (let i = 0; i < m; i++) {
      const j = i << 1;
      re[i] = padded[off + j] * hann[j];
      im[i] = padded[off + j + 1] * hann[j + 1];
    }
    for (let i = 0; i < m; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let size = 2; size <= m; size <<= 1) {
      const half = size >> 1;
      const step = m / size;
      for (let i = 0; i < m; i += size) {
        let k = 0;
        for (let j = 0; j < half; j++) {
          const wr = cosM[k], wi = sinM[k];
          const a = i + j, b = a + half;
          const tr = wr * re[b] - wi * im[b];
          const ti = wr * im[b] + wi * re[b];
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
          k += step;
        }
      }
    }
    const z0r = re[0], z0i = im[0];
    if (isPow1) {
      specOut[0] = Math.abs(z0r + z0i) * invNorm;
      specOut[m] = Math.abs(z0r - z0i) * invNorm;
      for (let k = 1; k < m; k++) {
        const mk = m - k;
        const zkr = re[k], zki = im[k], zmr = re[mk], zmi = -im[mk];
        const er = 0.5 * (zkr + zmr), ei = 0.5 * (zki + zmi);
        const or_ = 0.5 * (zki - zmi), oi = -0.5 * (zkr - zmr);
        const wr = cosN[k], wi = sinN[k];
        const xr = er + (wr * or_ - wi * oi);
        const xi = ei + (wr * oi + wi * or_);
        specOut[k] = Math.hypot(xr, xi) * invNorm;
      }
    } else {
      const inv2 = invNorm * invNorm;
      const d0 = z0r + z0i, dm = z0r - z0i;
      specOut[0] = d0 * d0 * inv2;
      specOut[m] = dm * dm * inv2;
      for (let k = 1; k < m; k++) {
        const mk = m - k;
        const zkr = re[k], zki = im[k], zmr = re[mk], zmi = -im[mk];
        const er = 0.5 * (zkr + zmr), ei = 0.5 * (zki + zmi);
        const or_ = 0.5 * (zki - zmi), oi = -0.5 * (zkr - zmr);
        const wr = cosN[k], wi = sinN[k];
        const xr = er + (wr * or_ - wi * oi);
        const xi = ei + (wr * oi + wi * or_);
        specOut[k] = (xr * xr + xi * xi) * inv2;
      }
    }
  }

  function _padSignal(sig, pad, mode) {
    const N = sig.length;
    const out = new Float32Array(N + 2 * pad);
    out.set(sig, pad);
    if (mode === 'reflect' && N > 1) {
      for (let i = 0; i < pad; i++) {
        // Reflect around index 0 (no edge repetition: out[pad - 1 - i] = sig[1 + i])
        let li = 1 + i;
        while (li >= N) li = (N - 1) - (li - (N - 1));
        if (li < 0) li = 0;
        out[pad - 1 - i] = sig[li];
        let ri = N - 2 - i;
        while (ri < 0) ri = -ri;
        if (ri >= N) ri = N - 1;
        out[pad + N + i] = sig[ri];
      }
    }
    return out;
  }

  /**
   * Anti-aliased windowed-sinc mono resampler (handles 48k -> 44.1k and 44.1k -> 22.05k cleanly).
   */
  function resampleMono(src, srcSr, dstSr) {
    if (!src || src.length === 0) return new Float32Array(0);
    if (Math.abs(srcSr - dstSr) < 1) return src instanceof Float32Array ? src : new Float32Array(src);
    const ratio = dstSr / srcSr;
    const dstLen = Math.max(1, Math.round(src.length * ratio));
    const out = new Float32Array(dstLen);
    const cutoff = Math.min(1.0, ratio) * 0.96;
    const halfWin = 16;
    const invRatio = srcSr / dstSr;
    const N = src.length;
    for (let i = 0; i < dstLen; i++) {
      const center = i * invRatio;
      const i0 = Math.floor(center);
      const lo = Math.max(0, i0 - halfWin + 1);
      const hi = Math.min(N - 1, i0 + halfWin);
      let acc = 0.0, wSum = 0.0;
      for (let j = lo; j <= hi; j++) {
        const dx = j - center;
        const x = dx * cutoff;
        const sinc = Math.abs(x) < 1e-7 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
        // Blackman window over [-halfWin, +halfWin]
        const u = (dx + halfWin) / (2 * halfWin);
        const win = 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
        const w = sinc * win;
        acc += src[j] * w;
        wSum += w;
      }
      out[i] = wSum > 1e-9 ? acc / wSum : 0.0;
    }
    return out;
  }

  function peakNormalizeMono(mono, peakTarget = 0.95) {
    const out = new Float32Array(mono.length);
    let pk = 0.0;
    for (let i = 0; i < mono.length; i++) {
      const a = Math.abs(mono[i]);
      if (a > pk) pk = a;
    }
    const scale = pk > 1e-6 ? peakTarget / pk : 1.0;
    for (let i = 0; i < mono.length; i++) out[i] = mono[i] * scale;
    return out;
  }

  /**
   * Compute sparse Mel spectrogram directly matching torchaudio or librosa.
   * Returns { data: Float32Array(T * nMels) row-major [t, m], T, nMels }.
   */
  function computeMelFromBank(mono, bank) {
    const nFft = bank.n_fft;
    const hop = bank.hop;
    const nMels = bank.n_mels;
    const power = bank.power || 2.0;
    const padMode = bank.pad_mode || 'reflect';
    const center = bank.center !== false;
    const normDiv = bank.normalized === 'frame_length' ? Math.sqrt(nFft) : 1.0;
    const logMult = bank.log_multiplier || 0.0;
    const logEps = bank.log_eps || 1e-6;
    const useMaxEps = padMode === 'constant'; // bass_v1 uses log(max(mel, 1e-6)), drums uses log(mel + 1e-6)

    const pad = center ? (nFft >> 1) : 0;
    const padded = pad > 0 ? _padSignal(mono, pad, padMode) : mono;
    const T = padded.length >= nFft ? Math.floor((padded.length - nFft) / hop) + 1 : 0;
    const out = new Float32Array(T * nMels);
    if (T === 0) return { data: out, T: 0, nMels };

    const plan = _getFftPlan(nFft);
    const nBins = (nFft >> 1) + 1;
    const spec = new Float32Array(nBins);

    // Pre-unpack sparse filterbank bands into flat typed arrays for tight inner loop
    const starts = new Int32Array(nMels);
    const lens = new Int32Array(nMels);
    let totalW = 0;
    for (let m = 0; m < nMels; m++) {
      starts[m] = bank.bands[m][0];
      lens[m] = bank.bands[m][1].length;
      totalW += lens[m];
    }
    const flatW = new Float32Array(totalW);
    const offsets = new Int32Array(nMels);
    let wp = 0;
    for (let m = 0; m < nMels; m++) {
      offsets[m] = wp;
      const wArr = bank.bands[m][1];
      for (let k = 0; k < wArr.length; k++) flatW[wp++] = wArr[k];
    }

    const invNorm = 1.0 / normDiv;
    const isPow1 = Math.abs(power - 1.0) < 1e-4;

    for (let t = 0; t < T; t++) {
      rfftSpecInto(padded, t * hop, plan, spec, isPow1, invNorm);
      const rowOff = t * nMels;
      for (let m = 0; m < nMels; m++) {
        const s = starts[m], len = lens[m], wo = offsets[m];
        let acc = 0.0;
        for (let k = 0; k < len; k++) acc += spec[s + k] * flatW[wo + k];
        if (logMult > 0.0) {
          out[rowOff + m] = Math.log1p(logMult * acc);
        } else if (useMaxEps) {
          out[rowOff + m] = Math.log(acc > logEps ? acc : logEps);
        } else {
          out[rowOff + m] = Math.log(acc + logEps);
        }
      }
    }
    return { data: out, T, nMels };
  }

  /**
   * Compute Bass V1 (3, T, 96) features in NCHW-compatible flat Float32Array [c * T * 96 + t * 96 + m].
   */
  function computeBassV1Features(mono44k, bankWide, bankTight) {
    if (!mono44k || mono44k.length < HOP_LENGTH * 2) {
      return { data: new Float32Array(3 * 1 * 96), T: 1 };
    }
    const y = peakNormalizeMono(mono44k, 0.95);
    const mw = computeMelFromBank(y, bankWide);
    const mt = computeMelFromBank(y, bankTight);
    const T = Math.min(mw.T, mt.T);
    const M = 96;
    const out = new Float32Array(3 * T * M);
    const stride = T * M;
    // ch0: wide log-mel, ch1: tight log-mel, ch2: positive temporal diff of ch1
    out.set(mw.data.subarray(0, stride), 0);
    out.set(mt.data.subarray(0, stride), stride);
    for (let t = 1; t < T; t++) {
      const cur = stride + t * M;
      const prev = stride + (t - 1) * M;
      const dst = 2 * stride + t * M;
      for (let m = 0; m < M; m++) {
        const d = out[cur + m] - out[prev + m];
        out[dst + m] = d > 0.0 ? d : 0.0;
      }
    }
    return { data: out, T };
  }

  /**
   * Compute 3-channel Guitar WebGPU audio features matching `ml/guitar_v2_features.py`:
   *   ch0: Fast Log-Mel (1024-pt, 128 mels)
   *   ch1: 24-bin/oct Log-CQ (8192-pt, 128 bins)
   *   ch2: Positive Harmonic Flux max(0, diff(ch1))
   * Returns { ch0, ch1, ch2, T } each Float32Array(T * 128).
   */
  function computeGuitarAudioFeatures(mono44k, bankFastMel, bankCq) {
    if (!mono44k || mono44k.length < HOP_LENGTH * 2) {
      const z = new Float32Array(128);
      return { ch0: z, ch1: z.slice(), ch2: z.slice(), T: 1 };
    }
    const y = peakNormalizeMono(mono44k, 0.95);
    const mFast = computeMelFromBank(y, bankFastMel);
    const mCq = computeMelFromBank(y, bankCq);
    const T = Math.min(mFast.T, mCq.T);
    const stride = T * 128;
    const ch0 = mFast.data.length === stride ? mFast.data : mFast.data.subarray(0, stride);
    const ch1 = mCq.data.length === stride ? mCq.data : mCq.data.subarray(0, stride);
    const ch2 = new Float32Array(stride);
    for (let t = 1; t < T; t++) {
      const cur = t * 128, prev = (t - 1) * 128;
      for (let f = 0; f < 128; f++) {
        const d = ch1[cur + f] - ch1[prev + f];
        ch2[cur + f] = d > 0.0 ? d : 0.0;
      }
    }
    return { ch0, ch1, ch2, T };
  }

  /**
   * Prepare windowed 22.05 kHz mono chunks matching Spotify Basic Pitch `window_audio_file` bit-for-bit.
   */
  function prepareBasicPitchWindows(mono44k, mono22kIn = null) {
    const AUDIO_SR = 22050, WIN_LEN = 43844, FFT_HOP = 256, N_OLAP_FRAMES = 30;
    const olapLen = N_OLAP_FRAMES * FFT_HOP; // 7680
    const hopSize = WIN_LEN - olapLen;       // 36164
    const base22 = mono22kIn || resampleMono(peakNormalizeMono(mono44k, 0.95), SAMPLE_RATE, AUDIO_SR);
    const norm22 = peakNormalizeMono(base22, 0.95);
    const origLen = norm22.length;
    const frontPad = olapLen >> 1; // 3840
    const padded = new Float32Array(frontPad + origLen);
    padded.set(norm22, frontPad);
    const nWin = Math.max(1, Math.ceil(padded.length / hopSize));
    return { padded, origLen, nWin, winLen: WIN_LEN, hopSize, nOlapFrames: N_OLAP_FRAMES };
  }

  /**
   * Build fixed sparse (88, 128) BasicPitch -> Guitar Log-CQ projection matrix matching `pitch_transcriber.py`.
   */
  let _bpProjCache = null;
  function _getBpProjection() {
    if (_bpProjCache) return _bpProjCache;
    // Store sparse entries per target bin 0..127: [[mIdx, weight], ...]
    const cols = Array.from({ length: 128 }, () => []);
    const add = (mIdx, bin, w) => {
      if (bin < 0 || bin >= 128) return;
      const list = cols[bin];
      for (const pair of list) {
        if (pair[0] === mIdx) { pair[1] += w; return; }
      }
      list.push([mIdx, w]);
    };
    for (let mIdx = 0; mIdx < 88; mIdx++) {
      const midi = 21 + mIdx;
      if (midi >= 40 && midi <= 99) {
        const b0 = 2 * (midi - 40);
        add(mIdx, b0, 1.0);
        add(mIdx, b0 + 1, 0.85);
        if (b0 > 0) add(mIdx, b0 - 1, 0.25);
      } else if (midi < 40) {
        add(mIdx, 0, 0.35);
        const bOct = 2 * ((midi + 12) - 40);
        if (bOct >= 0 && bOct < 119) add(mIdx, bOct, 0.40);
      } else {
        const hb = Math.min(127, 120 + (midi - 100));
        add(mIdx, hb, 1.0);
      }
    }
    _bpProjCache = cols;
    return cols;
  }

  /**
   * Unwrap batched Basic Pitch ONNX outputs (`[nWin, 172, 88]` flat arrays) and project to `(T, 128)` note & onset maps.
   */
  function projectBasicPitchTo128(rawNoteFlat, rawOnsetFlat, nWin, origLen22k, targetFrames, nOlapFrames = 30) {
    const bpNote128 = new Float32Array(targetFrames * 128);
    const bpOnset128 = new Float32Array(targetFrames * 128);
    if (targetFrames <= 0 || nWin <= 0) return { bpNote128, bpOnset128 };

    const halfOlap = nOlapFrames >> 1; // 15
    const keepPerWin = 172 - 2 * halfOlap; // 142
    const maxFrames = nWin * keepPerWin;
    const tBp = Math.min(maxFrames, Math.floor(origLen22k * (86.0 / 22050.0)));
    if (tBp < 2) return { bpNote128, bpOnset128 };

    // Unwrap trimmed valid frames into contiguous (tBp, 88)
    const noteU = new Float32Array(tBp * 88);
    const onsetU = new Float32Array(tBp * 88);
    let dstF = 0;
    for (let w = 0; w < nWin && dstF < tBp; w++) {
      const srcBase = (w * 172 + halfOlap) * 88;
      const take = Math.min(keepPerWin, tBp - dstF);
      noteU.set(rawNoteFlat.subarray(srcBase, srcBase + take * 88), dstF * 88);
      onsetU.set(rawOnsetFlat.subarray(srcBase, srcBase + take * 88), dstF * 88);
      dstF += take;
    }

    const cols = _getBpProjection();
    const nRow = new Float32Array(88);
    const oRow = new Float32Array(88);
    const denom = Math.max(1, targetFrames - 1);

    for (let t = 0; t < targetFrames; t++) {
      const idxF = (t / denom) * (tBp - 1);
      const lo = Math.min(tBp - 1, Math.floor(idxF));
      const hi = Math.min(tBp - 1, lo + 1);
      const frac = idxF - lo;
      const w0 = 1.0 - frac;
      const loOff = lo * 88, hiOff = hi * 88;
      for (let m = 0; m < 88; m++) {
        nRow[m] = w0 * noteU[loOff + m] + frac * noteU[hiOff + m];
        oRow[m] = w0 * onsetU[loOff + m] + frac * onsetU[hiOff + m];
      }
      const rowOff = t * 128;
      for (let b = 0; b < 128; b++) {
        const pairs = cols[b];
        let accN = 0.0, accO = 0.0;
        for (let k = 0; k < pairs.length; k++) {
          const mi = pairs[k][0], wt = pairs[k][1];
          accN += nRow[mi] * wt;
          accO += oRow[mi] * wt;
        }
        bpNote128[rowOff + b] = accN > 1.0 ? 1.0 : accN < 0.0 ? 0.0 : accN;
        bpOnset128[rowOff + b] = accO > 1.0 ? 1.0 : accO < 0.0 ? 0.0 : accO;
      }
    }
    return { bpNote128, bpOnset128 };
  }

  /* =========================================================================
     2. Beat This! Minimal Postprocessor + Click-Track / Elastic Beat Grid
     ========================================================================= */
  function _median(arr) {
    if (!arr.length) return 0;
    const s = Float64Array.from(arr).sort();
    const mid = s.length >> 1;
    return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
  }

  function _percentile(arr, q) {
    if (!arr.length) return 0;
    const s = Float64Array.from(arr).sort();
    const pos = (q / 100.0) * (s.length - 1);
    const lo = Math.floor(pos), hi = Math.min(s.length - 1, lo + 1);
    const frac = pos - lo;
    return s[lo] * (1 - frac) + s[hi] * frac;
  }

  function _linReg(xs, ys, ws) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < xs.length; i++) {
      const w = ws ? ws[i] : 1.0;
      const x = xs[i], y = ys[i];
      sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
    }
    const denom = sw * sxx - sx * sx;
    if (Math.abs(denom) < 1e-12) return { slope: 0.5, intercept: ys[0] || 0 };
    const slope = (sw * sxy - sx * sy) / denom;
    const intercept = (sy - slope * sx) / sw;
    return { slope, intercept };
  }

  function _dedupPeaks(frames, width = 1) {
    if (!frames.length) return [];
    const out = [];
    let grpStart = frames[0], grpSum = frames[0], grpCnt = 1;
    for (let i = 1; i < frames.length; i++) {
      if (frames[i] - frames[i - 1] <= width) {
        grpSum += frames[i];
        grpCnt += 1;
      } else {
        out.push(grpSum / grpCnt);
        grpStart = frames[i];
        grpSum = frames[i];
        grpCnt = 1;
      }
    }
    out.push(grpSum / grpCnt);
    return out;
  }

  function _pickBeatThisPeaks(logits, fps = 50.0) {
    const T = logits.length;
    const raw = [];
    for (let t = 0; t < T; t++) {
      const v = logits[t];
      if (v <= 0.0) continue;
      let mx = -Infinity;
      const lo = Math.max(0, t - 3), hi = Math.min(T - 1, t + 3);
      for (let k = lo; k <= hi; k++) if (logits[k] > mx) mx = logits[k];
      if (v === mx) raw.push(t);
    }
    return _dedupPeaks(raw, 1).map(f => f / fps);
  }

  function _filterAdjacent(times, minGap, scores) {
    if (!times.length) return [];
    const kept = [];
    for (let i = 0; i < times.length; i++) {
      if (!kept.length || times[i] - times[kept[kept.length - 1]] >= minGap) {
        kept.push(i);
      } else if (scores && scores[i] > scores[kept[kept.length - 1]]) {
        kept[kept.length - 1] = i;
      }
    }
    return kept.map(i => times[i]);
  }

  function _foldBeatTimes(beats, downbeats, targetDt) {
    if (beats.length < 4) return { beats, beatDt: 0.5 };
    const valid = [];
    for (let i = 1; i < beats.length; i++) {
      const d = beats[i] - beats[i - 1];
      if (d >= 0.24 && d <= 1.6) valid.push(d);
    }
    if (!valid.length) return { beats, beatDt: 0.5 };
    const medDt = _median(valid);

    let dtBar = null;
    if (downbeats.length >= 4) {
      const cleanDb = _filterAdjacent(downbeats, Math.max(1.0, 2.2 * medDt), null);
      const dbValid = [];
      for (let i = 1; i < cleanDb.length; i++) {
        const d = cleanDb[i] - cleanDb[i - 1];
        if (d >= 1.1 && d <= 5.5) dbValid.push(d);
      }
      if (dbValid.length >= 2) {
        const candDt = _median(dbValid) / 4.0;
        if (candDt >= 0.30 && candDt <= 1.25) dtBar = candDt;
      }
    }

    let beatDt = medDt;
    if (dtBar !== null && Math.abs(2.0 * medDt - dtBar) <= 0.14 * dtBar) beatDt = dtBar;
    else if (beatDt < 0.36) beatDt *= 2.0;
    else if (beatDt > 1.08) beatDt *= 0.5;

    if (targetDt && targetDt > 0.25) {
      if (Math.abs(beatDt - 0.5 * targetDt) < 0.08 * targetDt) beatDt = targetDt;
      else if (Math.abs(beatDt - 2.0 * targetDt) < 0.08 * targetDt) beatDt = targetDt;
    }

    const thinned = [];
    for (const tf of beats) {
      if (!thinned.length || tf - thinned[thinned.length - 1] >= 0.68 * beatDt) thinned.push(tf);
    }
    if (thinned.length >= 4) {
      const v2 = [];
      for (let i = 1; i < thinned.length; i++) {
        const d = thinned[i] - thinned[i - 1];
        if (d >= 0.55 * beatDt && d <= 1.45 * beatDt) v2.push(d);
      }
      if (v2.length >= 3) beatDt = _median(v2);
    }
    return { beats: thinned, beatDt };
  }

  function buildClockFromBeats(beats, res = RES, timeSig = 4, downbeatIdx = 0) {
    const ts = Math.max(1, timeSig | 0);
    let db = ((downbeatIdx % ts) + ts) % ts;
    const clean = beats && beats.length >= 2 ? beats.slice() : [0.0, 0.5];
    if (clean[0] > 0.001) {
      clean.unshift(0.0);
      db = (db + 1) % ts;
    } else {
      clean[0] = 0.0;
    }
    // Absorb any lead-in < 0.172s (> 350 BPM) so [SyncTrack] never clamps away from real beats
    while (clean.length >= 3 && (clean[1] - clean[0]) < 0.172) {
      clean.splice(1, 1);
      db = ((db - 1) % ts + ts) % ts;
    }

    // Integrate segs DIRECTLY from exact emitted milli-BPM events -> 0.000 ms divergence vs Clone Hero!
    const syncBpm = [];
    const segs = [];
    let curSec = 0.0;
    let lastMbpm = -1;
    for (let i = 0; i < clean.length - 1; i++) {
      let dtTarget = clean[i + 1] - curSec;
      if (dtTarget < 0.1715) dtTarget = Math.max(0.1715, clean[i + 1] - clean[i]);
      else if (dtTarget > 2.0) dtTarget = 2.0;
      const mbpm = Math.max(30000, Math.min(350000, Math.round((60.0 / dtTarget) * 1000)));
      if (i === 0 || mbpm !== lastMbpm) {
        syncBpm.push({ tick: i * res, mbpm });
        lastMbpm = mbpm;
      }
      const dtActual = 60000.0 / mbpm;
      segs.push({ tick: i * res, sec: curSec, bpm: mbpm / 1000.0, dt: dtActual });
      curSec += dtActual;
    }
    const lastSeg = segs[segs.length - 1];
    segs.push({ tick: (clean.length - 1) * res, sec: curSec, bpm: lastSeg.bpm, dt: lastSeg.dt });

    const toTick = sec => {
      if (sec <= 0) return 0;
      let lo = 0, hi = segs.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (segs[mid].sec <= sec) lo = mid; else hi = mid - 1;
      }
      return Math.max(0, segs[lo].tick + ((sec - segs[lo].sec) / segs[lo].dt) * res);
    };
    const toSec = tick => {
      if (tick <= 0) return 0;
      const bi = Math.min(segs.length - 1, Math.floor(tick / res));
      return segs[bi].sec + ((tick - segs[bi].tick) / res) * segs[bi].dt;
    };
    return { res, timeSig: ts, downbeatIdx: db, downbeatTick: db * res, syncBpm, toTick, toSec };
  }

  /**
   * Exact JS port of `ml/beat_tracker.py` `track_beats_neural` postprocessing.
   */
  function decodeBeatThisLogits(beatLogits, downbeatLogits, duration, bpmOverride = null) {
    const fps = 50.0;
    const beatsRaw = _pickBeatThisPeaks(beatLogits, fps);
    let downbeatsRaw = _pickBeatThisPeaks(downbeatLogits, fps);
    if (beatsRaw.length > 0 && downbeatsRaw.length > 0) {
      // Snap each downbeat to nearest beat and deduplicate
      const snapped = new Set();
      for (const dt of downbeatsRaw) {
        let bestI = 0, bestD = Infinity;
        for (let i = 0; i < beatsRaw.length; i++) {
          const d = Math.abs(beatsRaw[i] - dt);
          if (d < bestD) { bestD = d; bestI = i; }
        }
        snapped.add(beatsRaw[bestI]);
      }
      downbeatsRaw = [...snapped].sort((a, b) => a - b);
    }

    if (beatsRaw.length < 4) {
      const bpm = bpmOverride && bpmOverride > 20 ? bpmOverride : 120.0;
      const dt = 60.0 / bpm;
      const grid = [];
      for (let t = 0; t <= duration + dt * 2; t += dt) grid.push(Number(t.toFixed(6)));
      return {
        beats: grid, bpm, downbeatIdx: 0, isClick: true, timeSig: 4,
        clock: buildClockFromBeats(grid, RES, 4, 0),
      };
    }

    const dbScores = downbeatsRaw.map(t => {
      const idx = Math.min(downbeatLogits.length - 1, Math.max(0, Math.round(t * fps)));
      return downbeatLogits[idx];
    });

    const targetDt = bpmOverride && bpmOverride > 20 ? 60.0 / bpmOverride : null;
    const folded = _foldBeatTimes(beatsRaw, downbeatsRaw, targetDt);
    const beatsClean = folded.beats;
    let beatDt = folded.beatDt;
    let bpmEst = 60.0 / Math.max(1e-4, beatDt);

    if (targetDt) {
      beatDt = targetDt;
      bpmEst = bpmOverride;
    } else {
      while (bpmEst < 65.0) { bpmEst *= 2.0; beatDt *= 0.5; }
      while (bpmEst > 188.0) { bpmEst *= 0.5; beatDt *= 2.0; }
    }

    let inBand = 0;
    for (let i = 1; i < beatsClean.length; i++) {
      const d = beatsClean[i] - beatsClean[i - 1];
      if (d >= 0.78 * beatDt && d <= 1.22 * beatDt) inBand++;
    }
    const inlierRatio = inBand / Math.max(1, beatsClean.length - 1);

    const cleanDb = _filterAdjacent(downbeatsRaw, Math.max(0.85, 2.1 * beatDt), dbScores);
    let timeSig = 4;
    if (cleanDb.length >= 5) {
      let c3 = 0, c4 = 0, nDb = cleanDb.length - 1;
      for (let i = 1; i < cleanDb.length; i++) {
        const dbB = (cleanDb[i] - cleanDb[i - 1]) / Math.max(1e-4, beatDt);
        if (dbB >= 2.65 && dbB <= 3.35) c3++;
        if (dbB >= 3.65 && dbB <= 4.35) c4++;
      }
      if (c3 / nDb >= 0.65 && c4 / nDb < 0.30) timeSig = 3;
    }

    const steps = new Float64Array(beatsClean.length);
    for (let i = 1; i < beatsClean.length; i++) {
      steps[i] = steps[i - 1] + Math.max(1, Math.round((beatsClean[i] - beatsClean[i - 1]) / beatDt));
    }

    let isClick = false;
    if (targetDt) {
      isClick = true;
    } else if (steps.length >= 8 && steps[steps.length - 1] >= 8) {
      const fit = _linReg(steps, beatsClean);
      const resid = beatsClean.map((b, i) => Math.abs(b - (fit.intercept + fit.slope * steps[i])));
      isClick = inlierRatio >= 0.72 && _percentile(resid, 85) <= 0.022 && _percentile(resid, 95) <= 0.036;
    }

    let beatsOut;
    if (isClick) {
      if (!targetDt) {
        const fit = _linReg(steps, beatsClean);
        let rawBpm = 60.0 / Math.max(1e-4, fit.slope);
        for (const step of [1.0, 0.5, 0.1]) {
          const snapped = Math.round(rawBpm / step) * step;
          const tol = step === 1.0 ? 0.28 : step === 0.5 ? 0.16 : 0.08;
          if (Math.abs(rawBpm - snapped) <= tol) { rawBpm = Number(snapped.toFixed(3)); break; }
        }
        bpmEst = Number(rawBpm.toFixed(3));
        beatDt = 60.0 / bpmEst;
      }
      let sSin = 0, sCos = 0;
      for (const b of beatsClean) {
        const ang = (2.0 * Math.PI * (b % beatDt)) / beatDt;
        sSin += Math.sin(ang);
        sCos += Math.cos(ang);
      }
      let phase = (Math.atan2(sSin / beatsClean.length, sCos / beatsClean.length) / (2.0 * Math.PI)) * beatDt;
      phase = ((phase % beatDt) + beatDt) % beatDt;

      const grid = [0.0];
      let tCur = phase < 0.015 ? beatDt : phase < Math.max(0.15, 0.25 * beatDt) ? phase + beatDt : phase;
      for (let k = 0; tCur + k * beatDt <= duration + beatDt * 2.0; k++) {
        grid.push(Number((tCur + k * beatDt).toFixed(6)));
      }
      beatsOut = grid.length >= 4 ? grid : beatsClean.slice();
    } else {
      // Bar-smoothed elastic tempo map
      const repaired = [];
      let firstT = beatsClean[0];
      while (firstT > beatDt * 1.1) firstT -= beatDt;
      if (firstT >= 0.0) repaired.push(Number(firstT.toFixed(6)));
      for (const bf of beatsClean) {
        if (!repaired.length) { repaired.push(bf); continue; }
        const gap = bf - repaired[repaired.length - 1];
        if (gap < 0.45 * beatDt) continue;
        if (gap > 1.55 * beatDt) {
          const nSteps = Math.max(2, Math.round(gap / beatDt));
          const sub = gap / nSteps;
          for (let j = 1; j < nSteps; j++) repaired.push(Number((repaired[repaired.length - 1] + sub).toFixed(6)));
        }
        repaired.push(Number(bf.toFixed(6)));
      }
      const m = repaired.length;
      const barB = timeSig, blk = 2 * barB;
      if (m >= blk + 2) {
        const anchorKs = [0];
        let curK = 0;
        while (curK < m - 1) {
          const nxt2 = Math.min(m - 1, curK + blk);
          if (nxt2 - curK >= blk && curK + barB < nxt2) {
            const dtA = (repaired[curK + barB] - repaired[curK]) / barB;
            const dtB = (repaired[nxt2] - repaired[curK + barB]) / (nxt2 - (curK + barB));
            if (Math.abs(dtB - dtA) / Math.max(1e-4, dtA) > 0.018) anchorKs.push(curK + barB);
          }
          anchorKs.push(nxt2);
          curK = nxt2;
        }
        const anchors = anchorKs.map(km => {
          const lo = Math.max(0, km - barB), hi = Math.min(m, km + barB + 1);
          const ksW = [], tsW = [], ws = [];
          for (let k = lo; k < hi; k++) {
            ksW.push(k); tsW.push(repaired[k]);
            ws.push(Math.max(0.25, 1.0 - 0.12 * Math.abs(k - km)));
          }
          if (ksW.length >= 3) {
            const fit = _linReg(ksW, tsW, ws);
            return [km, fit.slope * km + fit.intercept];
          }
          return [km, repaired[km]];
        });
        const dtLo = Math.max(0.25, 0.75 * beatDt), dtHi = Math.min(1.08, 1.32 * beatDt);
        const smoothed = [Math.max(0.0, anchors[0][1])];
        for (let a = 0; a < anchors.length - 1; a++) {
          const ka = anchors[a][0], kb = anchors[a + 1][0], tbRaw = anchors[a + 1][1];
          const dk = kb - ka;
          if (dk <= 0) continue;
          const ta = smoothed[smoothed.length - 1];
          const tb = Math.max(ta + dk * dtLo, Math.min(ta + dk * dtHi, tbRaw));
          const segDt = (tb - ta) / dk;
          for (let s = 1; s <= dk; s++) smoothed.push(Number((ta + s * segDt).toFixed(6)));
        }
        if (smoothed.length >= 2) {
          if (smoothed[0] < 0.03) smoothed[0] = 0.0;
          else {
            const dt0 = Math.max(dtLo, Math.min(dtHi, smoothed[1] - smoothed[0]));
            while (smoothed[0] - dt0 > 0.03) smoothed.unshift(Number((smoothed[0] - dt0).toFixed(6)));
            if (smoothed[0] < 0.12) smoothed[0] = 0.0;
            else smoothed.unshift(0.0);
          }
        }
        const tailDiffs = [];
        for (let i = Math.max(1, smoothed.length - 8); i < smoothed.length; i++) tailDiffs.push(smoothed[i] - smoothed[i - 1]);
        const tailDt = tailDiffs.length ? Math.max(dtLo, Math.min(dtHi, _median(tailDiffs))) : beatDt;
        while (smoothed[smoothed.length - 1] < duration + tailDt * 2.0) {
          smoothed.push(Number((smoothed[smoothed.length - 1] + tailDt).toFixed(6)));
        }
        beatsOut = smoothed;
        const repDiffs = [];
        for (let i = 1; i < repaired.length; i++) repDiffs.push(repaired[i] - repaired[i - 1]);
        bpmEst = 60.0 / Math.max(1e-4, _median(repDiffs));
      } else {
        while (repaired[repaired.length - 1] < duration + beatDt * 2.0) {
          repaired.push(Number((repaired[repaired.length - 1] + beatDt).toFixed(6)));
        }
        beatsOut = repaired;
      }
    }

    // Invariant: always start at 0.0
    if (beatsOut.length) {
      const dtLead = beatsOut.length >= 2 && beatsOut[1] - beatsOut[0] > 0.05 ? beatsOut[1] - beatsOut[0] : beatDt;
      while (beatsOut.length > 2 && beatsOut[0] < -1e-6) beatsOut.shift();
      while (beatsOut[0] - dtLead > 0.015) beatsOut.unshift(Number((beatsOut[0] - dtLead).toFixed(6)));
      if (beatsOut[0] <= 0.015 || beatsOut[0] < Math.max(0.15, 0.25 * dtLead)) beatsOut[0] = 0.0;
      else beatsOut.unshift(0.0);
    }

    let downbeatIdx = 0;
    if (cleanDb.length > 0 && beatsOut.length >= timeSig) {
      const votes = new Float64Array(timeSig);
      for (const dbT of cleanDb) {
        let bestI = 0, bestD = Infinity;
        for (let i = 0; i < beatsOut.length; i++) {
          const d = Math.abs(beatsOut[i] - dbT);
          if (d < bestD) { bestD = d; bestI = i; }
        }
        if (bestD <= 0.16) {
          const fi = Math.min(downbeatLogits.length - 1, Math.max(0, Math.round(dbT * fps)));
          votes[bestI % timeSig] += 1.0 + Math.max(0.0, downbeatLogits[fi]);
        }
      }
      let mxV = 0;
      for (let k = 0; k < timeSig; k++) if (votes[k] > mxV) { mxV = votes[k]; downbeatIdx = k; }
    }

    bpmEst = Number(bpmEst.toFixed(3));
    return {
      beats: beatsOut,
      bpm: bpmEst,
      downbeatIdx,
      isClick,
      timeSig,
      clock: buildClockFromBeats(beatsOut, RES, timeSig, downbeatIdx),
    };
  }

  /* =========================================================================
     3. DrumOnsetRefinerV11 Feature Builder & 2-Pass Splice
     ========================================================================= */
  function _findPeaksDist(arr, height, dist) {
    const n = arr.length;
    const cands = [];
    for (let i = 1; i < n - 1; i++) {
      if (arr[i] >= height && arr[i] >= arr[i - 1] && arr[i] >= arr[i + 1]) cands.push(i);
    }
    if (!cands.length) return [];
    cands.sort((a, b) => arr[b] - arr[a] || a - b);
    const sup = new Uint8Array(n);
    const kept = [];
    for (const idx of cands) {
      if (sup[idx]) continue;
      kept.push(idx);
      const lo = Math.max(0, idx - dist + 1), hi = Math.min(n - 1, idx + dist - 1);
      for (let k = lo; k <= hi; k++) sup[k] = 1;
    }
    kept.sort((a, b) => a - b);
    return kept;
  }

  /**
   * Prepare candidates, song-relative TomCQT patches, and centroids for DrumOnsetRefinerV11.
   * feat7: Float32Array(7 * T * 128) laid out [c, t, f] (same as Python!)
   * tomCqt3: Float32Array(3 * T * 96) laid out [c, t, f]
   * dsEnvs: Float32Array(6 * T) laid out [c, t]
   * probs: Float32Array(T * 8) laid out [t, c]
   */
  function prepareRefinerCandidates(probs, feat7, tomCqt3, dsEnvs, T, candMinProb = 0.20) {
    const candSet = new Set();
    const col = new Float32Array(T);
    for (let c = 0; c < NUM_CLASSES; c++) {
      for (let t = 0; t < T; t++) col[t] = probs[t * 8 + c];
      const pks = _findPeaksDist(col, candMinProb, Math.max(2, MIN_GAP_FRAMES[c]));
      for (const pk of pks) candSet.add(pk);
    }
    const raw = [...candSet].sort((a, b) => a - b);
    const cands = [];
    const maxAt = f => {
      let mx = 0;
      for (let c = 0; c < 8; c++) if (probs[f * 8 + c] > mx) mx = probs[f * 8 + c];
      return mx;
    };
    for (const f of raw) {
      if (cands.length && f - cands[cands.length - 1] <= 1) {
        if (maxAt(f) > maxAt(cands[cands.length - 1])) cands[cands.length - 1] = f;
      } else {
        cands.push(f);
      }
    }
    const N = cands.length;
    if (N === 0) return null;

    // Song-relative TomCQT baseline (3, 96) mean & std
    const tomEnv = dsEnvs.subarray(2 * T, 3 * T);
    const tomEnvP85 = _percentile(tomEnv, 85);
    const anchorF = [];
    for (const f of cands) {
      const pTom = Math.max(probs[f * 8 + 3], probs[f * 8 + 5], probs[f * 8 + 7]);
      if (pTom >= 0.18 || tomEnv[f] >= tomEnvP85) anchorF.push(f);
    }
    const useAnc = anchorF.length >= 6 ? anchorF.slice(0, 400) : cands.slice(0, 400);
    const K = useAnc.length;
    const sMean = new Float32Array(3 * 96);
    const sSq = new Float32Array(3 * 96);
    for (let a = 0; a < K; a++) {
      const f0 = useAnc[a], en = Math.min(T, f0 + 6), cnt = Math.max(1, en - f0);
      for (let c = 0; c < 3; c++) {
        const cOff = c * T * 96;
        for (let b = 0; b < 96; b++) {
          let sum = 0;
          for (let t = f0; t < en; t++) sum += tomCqt3[cOff + t * 96 + b];
          const v = sum / cnt;
          sMean[c * 96 + b] += v;
          sSq[c * 96 + b] += v * v;
        }
      }
    }
    const sStd = new Float32Array(3 * 96);
    for (let i = 0; i < 3 * 96; i++) {
      const mu = sMean[i] / K;
      sMean[i] = mu;
      const v = Math.max(0.0, sSq[i] / K - mu * mu);
      sStd[i] = Math.max(0.35, Math.sqrt(v));
    }

    // Per-candidate pitch centroids on low-mid CQT bins (0..72)
    const centroids = new Float32Array(N);
    const spec72 = new Float32Array(72);
    for (let i = 0; i < N; i++) {
      const f0 = cands[i], en = Math.min(T, f0 + 6), cnt = Math.max(1, en - f0);
      let mx = -1e9;
      for (let b = 0; b < 72; b++) {
        let sum = 0;
        for (let t = f0; t < en; t++) sum += tomCqt3[t * 96 + b];
        const v = sum / cnt;
        spec72[b] = v;
        if (v > mx) mx = v;
      }
      let num = 0, den = 0;
      for (let b = 0; b < 72; b++) {
        const pwr = Math.exp(Math.max(-8.0, Math.min(0.0, spec72[b] - mx)));
        num += pwr * (b / 71.0);
        den += pwr;
      }
      centroids[i] = num / Math.max(1e-6, den);
    }

    // Extract patches: melBatch (N, 7, 32, 64), cqtBatch (N, 6, 32, 96)
    const melBatch = new Float32Array(N * 7 * 32 * 64);
    const cqtBatch = new Float32Array(N * 6 * 32 * 96);
    for (let i = 0; i < N; i++) {
      const f0 = cands[i];
      const mBase = i * 7 * 32 * 64;
      const qBase = i * 6 * 32 * 96;
      for (let dt = 0; dt < 32; dt++) {
        const ti = Math.max(0, Math.min(T - 1, f0 - 8 + dt));
        for (let c = 0; c < 7; c++) {
          const src = c * T * 128 + ti * 128;
          const dst = mBase + (c * 32 + dt) * 64;
          for (let b = 0; b < 64; b++) melBatch[dst + b] = 0.5 * (feat7[src + 2 * b] + feat7[src + 2 * b + 1]);
        }
        for (let c = 0; c < 3; c++) {
          const src = c * T * 96 + ti * 96;
          const dstRaw = qBase + (c * 32 + dt) * 96;
          const dstRel = qBase + ((c + 3) * 32 + dt) * 96;
          for (let b = 0; b < 96; b++) {
            const v = tomCqt3[src + b];
            cqtBatch[dstRaw + b] = v;
            const z = (v - sMean[c * 96 + b]) / sStd[c * 96 + b];
            cqtBatch[dstRel + b] = z < -4.0 ? -4.0 : z > 4.0 ? 4.0 : z;
          }
        }
      }
    }

    return { cands, N, centroids, melBatch, cqtBatch };
  }

  function buildRefinerContext(cands, dsEnvs, probs, centroids, T, neighborProbs = null) {
    const N = cands.length;
    const ctx = new Float32Array(N * 108);
    if (N === 0) return ctx;

    const tomCents = [];
    for (let i = 0; i < N; i++) {
      const f = cands[i];
      if (Math.max(probs[f * 8 + 3], probs[f * 8 + 5], probs[f * 8 + 7]) >= 0.18) tomCents.push(centroids[i]);
    }
    const useCents = tomCents.length >= 6 ? tomCents : Array.from(centroids);
    const q25 = _percentile(useCents, 25), q50 = _percentile(useCents, 50), q75 = _percentile(useCents, 75);
    const iqr = Math.max(0.04, q75 - q25);

    const baseAt = new Float32Array(N * 8);
    for (let i = 0; i < N; i++) {
      const f = cands[i];
      const off = i * 108;
      const pk = new Float32Array(6), su = new Float32Array(6), pr = new Float32Array(6);
      const pk0 = Math.max(0, f - 2), pk1 = Math.min(T, f + 4);
      const su0 = Math.max(0, f + 4), su1 = Math.min(T, f + 18);
      const pr0 = Math.max(0, f - 8), pr1 = Math.max(1, f - 2);
      for (let c = 0; c < 6; c++) {
        const cOff = c * T;
        let mx = 0;
        for (let t = pk0; t < pk1; t++) if (dsEnvs[cOff + t] > mx) mx = dsEnvs[cOff + t];
        pk[c] = mx;
        let sSum = 0;
        if (su1 > su0) { for (let t = su0; t < su1; t++) sSum += dsEnvs[cOff + t]; su[c] = sSum / (su1 - su0); }
        let pSum = 0;
        if (pr1 > pr0) { for (let t = pr0; t < pr1; t++) pSum += dsEnvs[cOff + t]; pr[c] = pSum / (pr1 - pr0); }
        ctx[off + c] = Math.min(2.0, Math.max(0.0, pk[c]));
        ctx[off + 6 + c] = Math.min(2.0, Math.max(0.0, su[c]));
        ctx[off + 12 + c] = Math.min(2.0, Math.max(0.0, pr[c]));
        ctx[off + 18 + c] = Math.min(10.0, Math.max(0.0, (pk[c] + 1e-3) / (pr[c] + 1e-2))) / 10.0;
      }

      const cVal = centroids[i];
      let leCnt = 0;
      for (let u = 0; u < useCents.length; u++) if (useCents[u] <= cVal) leCnt++;
      const cRank = leCnt / useCents.length;
      const cZ = Math.max(-3.0, Math.min(3.0, (cVal - q50) / iqr)) / 3.0;
      const prevC = i > 0 && f - cands[i - 1] <= 60 ? centroids[i - 1] : cVal;
      const nextC = i + 1 < N && cands[i + 1] - f <= 60 ? centroids[i + 1] : cVal;
      const [ek, es, et, eh, er, ec] = pk;
      ctx[off + 24] = cVal;
      ctx[off + 25] = cRank;
      ctx[off + 26] = cZ;
      ctx[off + 27] = Math.max(-1.0, Math.min(1.0, (cVal - prevC) * 4.0));
      ctx[off + 28] = Math.max(-1.0, Math.min(1.0, (nextC - cVal) * 4.0));
      ctx[off + 29] = et / (et + ek + 0.05);
      ctx[off + 30] = et / (et + es + 0.05);
      ctx[off + 31] = er / (er + eh + 0.05);
      ctx[off + 32] = ec / (ec + er + eh + 0.05);
      ctx[off + 33] = su[2] / (pk[2] + 0.05);
      ctx[off + 34] = su[4] / (pk[4] + 0.05);
      ctx[off + 35] = su[5] / (pk[5] + 0.05);

      const a = Math.max(0, f - 2), b = Math.min(T, f + 3);
      for (let c = 0; c < 8; c++) {
        let mx = 0;
        for (let t = a; t < b; t++) if (probs[t * 8 + c] > mx) mx = probs[t * 8 + c];
        baseAt[i * 8 + c] = mx;
        ctx[off + 36 + c] = mx;
      }
    }

    const nbSrc = neighborProbs || baseAt;
    const shifts = [-4, -3, -2, -1, 1, 2, 3, 4];
    for (let i = 0; i < N; i++) {
      const fI = cands[i];
      let off = i * 108 + 44;
      for (const sh of shifts) {
        const j = i + sh;
        if (j >= 0 && j < N && Math.abs(cands[j] - fI) <= 150) {
          const decay = Math.exp(-Math.abs(cands[j] - fI) / 80.0);
          for (let c = 0; c < 8; c++) ctx[off + c] = nbSrc[j * 8 + c] * decay;
        }
        off += 8;
      }
    }
    return { ctx, baseAt };
  }

  function spliceRefinedProbs(probs, cands, pred, classWeights, T) {
    const out = new Float32Array(probs);
    const gauss = [[-2, 0.35], [-1, 0.75], [0, 1.0], [1, 0.75], [2, 0.35]];
    for (let i = 0; i < cands.length; i++) {
      const f = cands[i];
      for (let c = 0; c < 8; c++) {
        const w = classWeights[c];
        if (w <= 0) continue;
        const pRef = pred[i * 8 + c];
        for (const [df, g] of gauss) {
          const fi = f + df;
          if (fi >= 0 && fi < T) {
            const we = w * g;
            const idx = fi * 8 + c;
            out[idx] = (1.0 - we) * out[idx] + we * pRef;
          }
        }
      }
    }
    for (let i = 0; i < out.length; i++) out[i] = out[i] < 0 ? 0 : out[i] > 1 ? 1 : out[i];
    return out;
  }

  /* =========================================================================
     4. Pro Drums Peak Picking, Post-Processing & Quantization
     ========================================================================= */
  function _dynMinGap(baseGap, bpm, localDensHz) {
    let extra = 0;
    if ((bpm && bpm >= 165.0) || (localDensHz !== null && localDensHz >= 8.0)) {
      extra = 0;
    } else {
      const extraBpm = bpm && bpm > 0 ? (bpm < 95.0 ? 2 : bpm < 130.0 ? 1 : 0) : 0;
      if (localDensHz !== null) {
        if (localDensHz >= 6.0) extra = 0;
        else if (localDensHz >= 4.0) extra = Math.min(extraBpm, 1);
        else if (!bpm && localDensHz < 2.5) extra = 1;
        else extra = extraBpm;
      } else {
        extra = extraBpm;
      }
    }
    extra = Math.max(0, Math.min(2, extra));
    let val = Math.max(1, baseGap) + extra;
    if (bpm && bpm > 0) {
      const cap = Math.max(1, Math.floor(0.45 * (60.0 / (bpm * 4.0)) * FPS));
      val = Math.max(baseGap, Math.min(val, cap));
    }
    return val;
  }

  function pickPeaks(probs1d, threshold, minGapFrames, { bpm = null, dynamicSuppression = false, fps = FPS } = {}) {
    const n = probs1d.length;
    if (n < 3) return [];
    const cand = [];
    for (let i = 1; i < n - 1; i++) {
      if (probs1d[i] >= threshold && probs1d[i] >= probs1d[i - 1] && probs1d[i] >= probs1d[i + 1]) cand.push(i);
    }
    if (!cand.length) return [];

    let candGaps = null;
    if (dynamicSuppression && (!bpm || bpm < 165.0)) {
      const halfWin = Math.max(1, Math.round(0.5 * fps));
      candGaps = new Int32Array(cand.length);
      let l = 0, r = 0;
      for (let i = 0; i < cand.length; i++) {
        const cf = cand[i];
        while (l < cand.length && cand[l] < cf - halfWin) l++;
        while (r < cand.length && cand[r] <= cf + halfWin) r++;
        const dens = (r - l) / ((2.0 * halfWin) / fps);
        candGaps[i] = _dynMinGap(minGapFrames, bpm, dens);
      }
    }

    const order = cand.map((_, idx) => idx).sort((a, b) => probs1d[cand[b]] - probs1d[cand[a]] || a - b);
    const sup = new Uint8Array(n);
    const kept = [];
    for (const pos of order) {
      const idx = cand[pos];
      if (sup[idx]) continue;
      kept.push(idx);
      const gap = candGaps ? candGaps[pos] : minGapFrames;
      const lo = Math.max(0, idx - gap + 1), hi = Math.min(n - 1, idx + gap - 1);
      for (let k = lo; k <= hi; k++) sup[k] = 1;
    }
    kept.sort((a, b) => a - b);
    return kept.map(f => f / fps);
  }

  function probsToDrumHits(probs, T, thresholds, { sensitivity = 2, bpm = null, useDynamicGap = true, dsEnvs = null, tomSilenceGate = 0.0, tomKsBleedGate = 0.18 } = {}) {
    const sensOffset = [0.08, 0.04, 0.0, -0.05][Math.max(0, Math.min(3, sensitivity | 0))];
    const effTh = thresholds.map(th => Math.min(0.90, Math.max(0.25, th + sensOffset)));

    const getCol = c => {
      const a = new Float32Array(T);
      for (let t = 0; t < T; t++) a[t] = probs[t * 8 + c];
      return a;
    };

    // Song-relative tom bleed cap (dsEnvs order: 0=kick, 1=snare, 2=toms, 3=hh, 4=ride, 5=crash)
    const hasDs = !!(dsEnvs && dsEnvs.length >= 3 * T && T > 0);
    let tomRelCap = 0;
    if (hasDs && tomKsBleedGate > 0) {
      const soloTms = [];
      for (const tcIdx of [3, 5, 7]) {
        const pks = pickPeaks(getCol(tcIdx), effTh[tcIdx], MIN_GAP_FRAMES[tcIdx], { bpm, dynamicSuppression: useDynamicGap });
        for (const tPk of pks) {
          const fpk = Math.min(T - 1, Math.max(0, Math.round(tPk * FPS)));
          const loS = Math.max(0, fpk - 2), hiS = Math.min(T, fpk + 3);
          let kM = 0, sM = 0, tmM = 0;
          for (let k = loS; k < hiS; k++) {
            if (probs[k * 8 + 0] > kM) kM = probs[k * 8 + 0];
            if (probs[k * 8 + 1] > sM) sM = probs[k * 8 + 1];
            if (dsEnvs[2 * T + k] > tmM) tmM = dsEnvs[2 * T + k];
          }
          if (kM < 0.50 && sM < 0.50) soloTms.push(tmM);
        }
      }
      const tomMed = soloTms.length >= 3 ? _median(soloTms) : _percentile(dsEnvs.subarray(2 * T, 3 * T), 99.5);
      if (tomMed >= 0.35) tomRelCap = Math.min(tomKsBleedGate, 0.30 * tomMed);
    }

    const isTomKsBleed = (f, pTom) => {
      if (tomRelCap <= 0 || pTom >= 0.85) return false;
      const lo2 = Math.max(0, f - 2), hi2 = Math.min(T, f + 3);
      let eTm = 0, eKk = 0, eSn = 0, kPr = 0, sPr = 0;
      for (let k = lo2; k < hi2; k++) {
        if (dsEnvs[2 * T + k] > eTm) eTm = dsEnvs[2 * T + k];
        if (dsEnvs[0 * T + k] > eKk) eKk = dsEnvs[0 * T + k];
        if (dsEnvs[1 * T + k] > eSn) eSn = dsEnvs[1 * T + k];
        if (probs[k * 8 + 0] > kPr) kPr = probs[k * 8 + 0];
        if (probs[k * 8 + 1] > sPr) sPr = probs[k * 8 + 1];
      }
      if (eTm >= tomRelCap) return false;
      return (kPr >= 0.82 && eKk >= 0.60) || (sPr >= 0.82 && eSn >= 0.60);
    };

    // Gated tom fill boost (skip K/S bleed anchors)
    const fillMask = new Uint8Array(T);
    const padFill = Math.round(0.28 * FPS);
    for (const cIdx of [3, 5, 7]) {
      const anchors = pickPeaks(getCol(cIdx), Math.min(0.90, effTh[cIdx] + 0.05), MIN_GAP_FRAMES[cIdx], { bpm, dynamicSuppression: useDynamicGap });
      for (const t of anchors) {
        const f = Math.min(T - 1, Math.max(0, Math.round(t * FPS)));
        if (isTomKsBleed(f, probs[f * 8 + cIdx])) continue;
        for (let k = Math.max(0, f - padFill); k <= Math.min(T - 1, f + padFill); k++) fillMask[k] = 1;
      }
    }

    const rawHits = [];
    for (let cIdx = 0; cIdx < NUM_CLASSES; cIdx++) {
      const th = effTh[cIdx];
      const fillTh = (cIdx === 3 || cIdx === 5) ? Math.max(0.56, th - 0.05) : (cIdx === 7 ? Math.max(0.60, th - 0.03) : th);
      const pickTh = (cIdx === 3 || cIdx === 5 || cIdx === 7) ? fillTh : th;
      const times = pickPeaks(getCol(cIdx), pickTh, MIN_GAP_FRAMES[cIdx], { bpm, dynamicSuppression: useDynamicGap });
      const [lane, isCymbal] = CLASS_TO_CH[cIdx];
      for (const t of times) {
        const f = Math.min(T - 1, Math.max(0, Math.round(t * FPS)));
        const pVal = probs[f * 8 + cIdx];
        const cymBusy = probs[f * 8 + 2] >= 0.65 || probs[f * 8 + 4] >= 0.65;
        const inFill = (cIdx === 3 || cIdx === 5 || cIdx === 7) && fillMask[f] === 1 && !cymBusy;
        const usedTh = inFill ? fillTh : th;
        if (pVal < usedTh) continue;

        if (cIdx === 7) {
          let kMax = 0;
          for (let k = Math.max(0, f - 2); k < Math.min(T, f + 3); k++) if (probs[k * 8 + 0] > kMax) kMax = probs[k * 8 + 0];
          if (kMax >= 0.75 && (pVal < 0.72 || (!inFill && pVal < 0.76))) continue;
        }
        // Acoustic song-relative tom bleed gate (suppresses fake toms on pure kicks/snares without harming electronic/cowbell kits)
        if ((cIdx === 3 || cIdx === 5 || cIdx === 7) && hasDs) {
          if (tomSilenceGate > 0 && pVal < 0.94) {
            const lo2 = Math.max(0, f - 2), hi2 = Math.min(T, f + 3);
            let eTm = 0;
            for (let k = lo2; k < hi2; k++) if (dsEnvs[2 * T + k] > eTm) eTm = dsEnvs[2 * T + k];
            if (eTm < tomSilenceGate) continue;
          }
          if (isTomKsBleed(f, pVal)) continue;
        }
        let conf = (pVal - usedTh) / Math.max(0.05, 1.0 - usedTh);
        if (inFill) conf += 0.05;
        rawHits.push({ t, lane, cymbal: isCymbal, conf, prob: pVal, cls: DRUM_CLASSES[cIdx], f });
      }
    }

    rawHits.sort((a, b) => a.t - b.t || b.conf - a.conf);
    const crossLimit = bpm && bpm >= 165.0 ? 0.020 : 0.025;
    const maxScan = Math.max(crossLimit, 4 / FPS);
    const resolved = [];
    for (const h of rawHits) {
      const ci = DRUM_CLASSES.indexOf(h.cls);
      const sameLimit = Math.max(0.012, (MIN_GAP_FRAMES[ci] - 0.5) / FPS);
      let conflict = -1;
      for (let i = resolved.length - 1; i >= 0; i--) {
        const dt = h.t - resolved[i].t;
        if (dt > maxScan) break;
        if (resolved[i].lane === h.lane) {
          const lim = resolved[i].cymbal === h.cymbal ? sameLimit : crossLimit;
          if (dt <= lim) { conflict = i; break; }
        }
      }
      if (conflict < 0) resolved.push(h);
      else if (h.conf > resolved[conflict].conf) resolved[conflict] = h;
    }
    resolved.sort((a, b) => a.t - b.t || a.lane - b.lane);

    // Hi-Hat / Ride Groove Smoother
    const rideTimes = resolved.filter(h => h.cls === 'ride').map(h => h.t);
    const hhTimes = resolved.filter(h => h.cls === 'hihat').map(h => h.t);
    const smoothed = [];
    for (let h of resolved) {
      if (h.cls === 'ride' && h.prob < 0.85) {
        let nearR = -1, nearH = 0;
        for (const rt of rideTimes) if (Math.abs(rt - h.t) <= 1.5) nearR++;
        for (const ht of hhTimes) if (Math.abs(ht - h.t) <= 1.0) nearH++;
        if (nearR <= 0 && nearH >= 2) {
          const pHh = probs[h.f * 8 + 2];
          if (pHh >= 0.32) {
            if (smoothed.slice(-4).some(p => p.lane === 2 && h.t - p.t <= 0.025)) continue;
            h = { t: h.t, lane: 2, cymbal: true, conf: Math.max(0.05, h.conf * 0.8), prob: pHh, cls: 'hihat' };
          } else if (h.prob < 0.76) {
            continue;
          }
        }
      }
      smoothed.push({ t: h.t, lane: h.lane, cymbal: h.cymbal, conf: h.conf, prob: h.prob, cls: h.cls });
    }
    smoothed.sort((a, b) => a.t - b.t || a.lane - b.lane);
    return smoothed;
  }

  function computeQuantizedTicks(times, toTick, toSec, { fastEligible = null, res = RES, antiDriftSec = 0.036, allow64th = true } = {}) {
    const n = times.length;
    if (n === 0) return [];
    const raw = times.map(t => Math.max(0.0, toTick(t)));
    const s16 = res / 4.0, s3 = res / 3.0, s32 = res / 8.0, s64 = res / 16.0;

    const isTrip = new Uint8Array(n);
    const beatTrip = new Map(), barTrip = new Map();
    for (let i = 0; i < n; i++) {
      const rt = raw[i];
      const q16 = Math.round(rt / s16) * s16;
      const q3 = Math.round(rt / s3) * s3;
      const q3Mod = Math.round(q3) % res;
      const interior = Math.abs(q3Mod - Math.round(res / 3)) <= 2 || Math.abs(q3Mod - Math.round((2 * res) / 3)) <= 2;
      if (interior && Math.abs(rt - q3) <= 10.0 && Math.abs(rt - q3) < Math.abs(rt - q16) - 8.0 && Math.abs(rt - q16) > 10.0) {
        isTrip[i] = 1;
        const bi = Math.floor(rt / res), bari = Math.floor(bi / 4);
        beatTrip.set(bi, (beatTrip.get(bi) || 0) + 1);
        barTrip.set(bari, (barTrip.get(bari) || 0) + 1);
      }
    }

    const isFast = new Uint8Array(n);
    for (let i = 1; i < n; i++) {
      if (raw[i] - raw[i - 1] < 36.0 && (!fastEligible || (fastEligible[i] && fastEligible[i - 1]))) {
        isFast[i] = 1; isFast[i - 1] = 1;
      }
    }

    const out = [];
    for (let i = 0; i < n; i++) {
      const rt = raw[i];
      const q16 = Math.round(rt / s16) * s16;
      const bi = Math.floor(rt / res);
      const useTrip = isTrip[i] === 1 && ((beatTrip.get(bi) || 0) >= 2 || (barTrip.get(Math.floor(bi / 4)) || 0) >= 3);
      let qt;
      if (isFast[i]) {
        const q32 = Math.round(rt / s32) * s32;
        qt = Math.abs(rt - q32) < Math.abs(rt - q16) - 4.0 ? q32 : q16;
      } else if (useTrip) {
        qt = Math.round(rt / s3) * s3;
      } else {
        qt = q16;
      }
      if (toSec) {
        const tOrig = times[i];
        let err = Math.abs(toSec(qt) - tOrig);
        if (err > antiDriftSec) {
          const q32 = Math.round(rt / s32) * s32;
          const e32 = Math.abs(toSec(q32) - tOrig);
          if (e32 < err) { qt = q32; err = e32; }
          if (allow64th && err > Math.max(0.034, antiDriftSec - 0.002)) {
            const q64 = Math.round(rt / s64) * s64;
            if (Math.abs(toSec(q64) - tOrig) < err) qt = q64;
          }
        }
      }
      out.push(Math.round(qt));
    }
    return out;
  }

  function quantizeDrumHits(hits, toTick, toSec, { res = RES, chordClusterSec = 0.036 } = {}) {
    if (!hits || !hits.length) return [];
    const ordered = hits.slice().sort((a, b) => a.t - b.t || a.lane - b.lane);
    const prio = h => (h.lane === 1 || h.lane === 0 ? 3 : !h.cymbal ? 2 : 1);

    const clusters = [];
    let cur = [], lanes = new Set(), t0 = 0;
    for (const h of ordered) {
      if (cur.length && h.t - t0 <= chordClusterSec && !lanes.has(h.lane)) {
        cur.push(h); lanes.add(h.lane);
      } else {
        if (cur.length) clusters.push(cur);
        cur = [h]; lanes = new Set([h.lane]); t0 = h.t;
      }
    }
    if (cur.length) clusters.push(cur);

    const clTimes = [], clFast = [];
    for (const cl of clusters) {
      let anc = cl[0];
      for (const h of cl) {
        if (prio(h) > prio(anc) || (prio(h) === prio(anc) && h.conf > anc.conf)) anc = h;
      }
      clTimes.push(anc.t);
      clFast.push(cl.some(h => h.conf >= 0.18));
    }
    const qts = computeQuantizedTicks(clTimes, toTick, toSec, { fastEligible: clFast, res });

    const byTick = new Map();
    for (let i = 0; i < clusters.length; i++) {
      const qt = qts[i];
      if (!byTick.has(qt)) byTick.set(qt, new Map());
      const slot = byTick.get(qt);
      for (const h of clusters[i]) {
        const prev = slot.get(h.lane);
        if (!prev || h.conf > prev.conf) slot.set(h.lane, h);
      }
    }

    // Post-quantization micro-flam guard
    const step16 = Math.round(res / 4), step32 = Math.round(res / 8);
    const sortedQts = [...byTick.keys()].sort((a, b) => a - b);
    for (let i = 0; i < sortedQts.length; i++) {
      const qt = sortedQts[i];
      if (qt % step16 === 0) continue;
      const slot = byTick.get(qt);
      if (!slot || !slot.size) continue;
      let prevStrong = null;
      for (let j = i - 1; j >= 0; j--) {
        const pqt = sortedQts[j];
        if (qt - pqt > step32) break;
        if (pqt % step16 === 0 && byTick.get(pqt)?.size) { prevStrong = pqt; break; }
      }
      if (prevStrong === null) continue;
      const pSlot = byTick.get(prevStrong);
      let tAnchor = Infinity;
      for (const ah of pSlot.values()) if (!ah.cymbal && ah.t < tAnchor) tAnchor = ah.t;
      if (!Number.isFinite(tAnchor)) continue;
      for (const [lane, h] of [...slot.entries()]) {
        if (!h.cymbal || pSlot.has(lane)) continue;
        const dt = h.t - tAnchor;
        if (dt < 0 || dt > 0.044) continue;
        let inFastRun = false;
        for (let k = i + 1; k < sortedQts.length && sortedQts[k] - qt <= step32; k++) {
          if (byTick.get(sortedQts[k])?.has(lane)) { inFastRun = true; break; }
        }
        if (!inFastRun) {
          pSlot.set(lane, h);
          slot.delete(lane);
        }
      }
    }

    // Enforce physical 2-hand limit per tick (kick + at most 2 hands) + anti-double-tom guard
    const notes = [];
    for (const qt of sortedQts) {
      const slot = byTick.get(qt);
      if (!slot || !slot.size) continue;
      const tomEntries = [...slot.entries()].filter(([l, h]) => !h.cymbal && (l === 2 || l === 3 || l === 4));
      if (tomEntries.length >= 2) {
        tomEntries.sort((a, b) => (b[1].prob - a[1].prob) || (b[1].conf - a[1].conf));
        for (const [dropL, th] of tomEntries.slice(1)) {
          if (th.prob < 0.72 || th.conf < 0.14) slot.delete(dropL);
        }
      }
      const hands = [...slot.entries()].filter(([l]) => l !== 0).sort((a, b) => b[1].conf - a[1].conf);
      if (hands.length > 2) for (const [dropL] of hands.slice(2)) slot.delete(dropL);
      for (const l of [...slot.keys()].sort((a, b) => a - b)) {
        notes.push([qt, l, !!slot.get(l).cymbal]);
      }
    }
    return notes;
  }

  /* =========================================================================
     5. Bass V1 Neural Decoder (15-State Viterbi + Sustains)
     ========================================================================= */
  function decodeBassV1Probs(probs27, T, toTick, toSec, { duration = null, sensitivity = 2, res = RES, onsetTh = 0.40, sustainTh = 0.48 } = {}) {
    if (T < 3) return [];
    const sens = Math.max(0, Math.min(3, sensitivity | 0));
    const th = Math.min(0.85, Math.max(0.25, onsetTh + [0.09, 0.04, 0.0, -0.06][sens]));
    const minGap = sens >= 2 ? 4 : 6;

    const onCol = new Float32Array(T);
    for (let t = 0; t < T; t++) onCol[t] = probs27[t * 27];
    let times = pickPeaks(onCol, th, minGap, { fps: FPS });
    if (duration) times = times.filter(t => t < duration - 0.05);
    if (!times.length) return [];

    const qts = computeQuantizedTicks(times, toTick, toSec, { res, antiDriftSec: 0.042, allow64th: false });
    const byTick = new Map();
    for (let i = 0; i < times.length; i++) {
      const f = Math.min(T - 1, Math.max(0, Math.round(times[i] * FPS)));
      const str = probs27[f * 27];
      const prev = byTick.get(qts[i]);
      if (!prev || str > prev[1]) byTick.set(qts[i], [times[i], str]);
    }
    const items = [...byTick.keys()].sort((a, b) => a - b).map(tk => [tk, byTick.get(tk)[0]]);
    const N = items.length;
    if (!N) return [];

    const S = GUITAR_STATES.length;
    const eps = 1e-4;
    const emissions = Array.from({ length: N }, () => new Float32Array(S));
    const logD7 = Array.from({ length: N }, () => new Float32Array(7));
    const frames = new Int32Array(N);

    for (let i = 0; i < N; i++) {
      const f = Math.min(T - 1, Math.max(0, Math.round(items[i][1] * FPS)));
      frames[i] = f;
      const fLo = Math.max(0, f - 1), fHi = Math.min(T - 1, f + 1);
      const blend = (off, len) => {
        const arr = new Float32Array(len);
        let sum = 0;
        for (let k = 0; k < len; k++) {
          const v = Math.max(eps, 0.6 * probs27[f * 27 + off + k] + 0.2 * probs27[fLo * 27 + off + k] + 0.2 * probs27[fHi * 27 + off + k]);
          arr[k] = v; sum += v;
        }
        for (let k = 0; k < len; k++) arr[k] /= sum;
        return arr;
      };
      const pCt = blend(2, 3), pS15 = blend(5, 15), pD7 = blend(20, 7);
      for (let k = 0; k < 7; k++) logD7[i][k] = Math.log(pD7[k]);
      const pAnyChord = pCt[1] + pCt[2];
      const dtPrev = i > 0 ? items[i][1] - items[i - 1][1] : 1.0;
      const dtNext = i + 1 < N ? items[i + 1][1] - items[i][1] : 1.0;
      const isChord = !(dtPrev < 0.145 && dtNext < 0.145) && pAnyChord > Math.max(pCt[0], 0.56);
      const isTriad = isChord && pCt[2] >= 0.60 && dtPrev >= 0.28 && dtNext >= 0.25;
      for (let s = 0; s < S; s++) {
        let sc = Math.log(pS15[s]);
        if (!isChord) {
          if (!STATE_IS_SINGLE[s]) sc = -1e4;
        } else if (!isTriad) {
          if (!STATE_IS_TWO[s]) sc = -1e4;
          else sc += STATE_POWER_BONUS[s] * 0.55;
        } else {
          if (STATE_IS_SINGLE[s]) sc = -1e4;
          else sc += STATE_POWER_BONUS[s] * 0.55 + STATE_TRIAD_BONUS[s] * 0.5;
        }
        emissions[i][s] = sc;
      }
    }

    // Viterbi DP with delta7 direction transitions + ergonomic jump penalty
    const dp = Array.from({ length: N }, () => new Float32Array(S));
    const back = Array.from({ length: N }, () => new Int32Array(S));
    dp[0].set(emissions[0]);
    for (let i = 1; i < N; i++) {
      const dt = Math.max(0.03, items[i][1] - items[i - 1][1]);
      for (let sc = 0; sc < S; sc++) {
        let bestV = -1e18, bestP = 0;
        for (let sp = 0; sp < S; sp++) {
          const dc = STATE_CENTROIDS[sc] - STATE_CENTROIDS[sp];
          const dIdx = Math.max(-3, Math.min(3, Math.round(dc))) + 3;
          let tr = 1.15 * logD7[i][dIdx];
          const jump = Math.abs(dc);
          if (dt < 0.16 && jump > 2.0) tr -= 1.6 * (jump - 2.0);
          else if (jump > 2.5) tr -= 0.45 * (jump - 2.5);
          const v = dp[i - 1][sp] + tr;
          if (v > bestV) { bestV = v; bestP = sp; }
        }
        dp[i][sc] = bestV + emissions[i][sc];
        back[i][sc] = bestP;
      }
    }
    const seq = new Int32Array(N);
    let bestLast = 0;
    for (let s = 1; s < S; s++) if (dp[N - 1][s] > dp[N - 1][bestLast]) bestLast = s;
    seq[N - 1] = bestLast;
    for (let i = N - 2; i >= 0; i--) seq[i] = back[i + 1][seq[i + 1]];

    // Extract sustains from probs27[:, 1]
    const notes = [];
    const minSus = Math.round(res * 0.75);
    const gapTicks = Math.max(12, Math.round(res / 8));
    for (let i = 0; i < N; i++) {
      const tk = items[i][0], tSec = items[i][1];
      const nxtTk = i + 1 < N ? items[i + 1][0] : tk + 4 * res;
      const maxLen = nxtTk - tk - gapTicks;
      let noteLen = 0;
      if (maxLen >= minSus) {
        const f0 = frames[i];
        let endF = f0;
        const maxF = Math.min(T, i + 1 < N ? Math.round((items[i + 1][1] - 0.04) * FPS) : f0 + 250);
        for (let fi = f0 + 3; fi < maxF; fi++) {
          if (probs27[fi * 27 + 1] >= sustainTh) endF = fi;
          else break;
        }
        if (endF > f0 + 18) {
          const rawLen = Math.max(0, toTick(endF / FPS) - tk);
          const qStep = res / 4.0;
          const qLen = Math.floor(Math.min(rawLen, maxLen) / qStep) * qStep;
          if (qLen >= minSus) noteLen = Math.round(qLen);
        }
      }
      notes.push({ tick: tk, t: tSec, lanes: GUITAR_STATES[seq[i]].slice(), len: noteLen });
    }
    return notes;
  }

  /* =========================================================================
     5b. Neural Guitar V9/WebGPU_V1 Decoder (Viterbi + CQ Riff-Lock + Ergonomics + HOPO/TAP)
     ========================================================================= */
  function _extractGuitarPitchAndChroma(ch1Cq, bpNote128, T, itemTimes) {
    if ((!ch1Cq && !bpNote128) || T < 4 || !itemTimes.length) return null;
    const N = itemTimes.length;
    const spec60 = Array.from({ length: N }, () => new Float32Array(60));
    const chroma = Array.from({ length: N }, () => new Float32Array(12));
    const simPrev = new Float32Array(N);
    const chSimPrev = new Float32Array(N);
    const notePitch = new Float32Array(N).fill(NaN);
    const noteConf = new Float32Array(N);
    const bpPoly = new Uint8Array(N);

    for (let i = 0; i < N; i++) {
      const t0 = itemTimes[i];
      const tNxt = i + 1 < N ? itemTimes[i + 1] : t0 + 0.25;
      const wStart = t0 + 0.012;
      const wEnd = Math.max(wStart + 0.015, Math.min(tNxt - 0.015, t0 + 0.12));
      const f0 = Math.min(T - 1, Math.max(0, Math.round(wStart * FPS)));
      const f1 = Math.min(T, Math.max(f0 + 1, Math.round(wEnd * FPS)));
      const cnt = Math.max(1, f1 - f0);

      // 1. Acoustic 60-semitone & 12-bin chroma profile from Log-CQ (or BasicPitch if CQ absent)
      const s60 = spec60[i];
      let norm2 = 0.0;
      if (ch1Cq) {
        for (let st = 0; st < 60; st++) {
          let sum = 0.0;
          for (let f = f0; f < f1; f++) {
            const row = f * 128 + st * 2;
            const v = 0.5 * (Math.exp(Math.max(-13.8, Math.min(6.0, ch1Cq[row]))) + Math.exp(Math.max(-13.8, Math.min(6.0, ch1Cq[row + 1]))));
            sum += Math.sqrt(Math.max(0.0, v));
          }
          const m = sum / cnt;
          s60[st] = m;
          norm2 += m * m;
        }
      }
      const invS = 1.0 / (Math.sqrt(norm2) + 1e-6);
      for (let st = 0; st < 60; st++) s60[st] *= invS;

      const ch = chroma[i];
      let cNorm2 = 0.0;
      for (let pc = 0; pc < 12; pc++) {
        const v = s60[pc] + s60[pc + 12] + s60[pc + 24] + s60[pc + 36];
        ch[pc] = v;
        cNorm2 += v * v;
      }
      const invC = 1.0 / (Math.sqrt(cNorm2) + 1e-6);
      for (let pc = 0; pc < 12; pc++) ch[pc] *= invC;

      if (i > 0) {
        let ds = 0.0, dc = 0.0;
        for (let st = 0; st < 60; st++) ds += s60[st] * spec60[i - 1][st];
        for (let pc = 0; pc < 12; pc++) dc += ch[pc] * chroma[i - 1][pc];
        simPrev[i] = ds;
        chSimPrev[i] = dc;
      }

      // 2. Polyphonic melodic pitch root from Basic Pitch note map (bins 0..119 = 2 bins/semitone, E2..D#7)
      //    Guitar melodic range E2..E6 = semitones 0..48 (bins 0..96); fallback to harmonic-weighted CQ peak
      if (bpNote128) {
        let bestSt = -1, bestVal = 0.0, sumTop = 0.0, wtSt = 0.0;
        for (let st = 0; st < 52; st++) {
          let acc = 0.0;
          for (let f = f0; f < f1; f++) {
            const row = f * 128 + st * 2;
            acc += Math.max(bpNote128[row], bpNote128[row + 1]);
          }
          const avg = acc / cnt;
          if (avg > bestVal) { bestVal = avg; bestSt = st; }
        }
        if (bestVal >= 0.16 && bestSt >= 0) {
          // Compute prominence-weighted pitch centroid AND count distinct active pitch classes (polyphony)
          const thr = Math.max(0.14, bestVal * 0.55);
          const pcThr = Math.max(0.22, bestVal * 0.55);
          let pcMask = 0, pcCount = 0;
          for (let st = 0; st < 52; st++) {
            let acc = 0.0;
            for (let f = f0; f < f1; f++) {
              const row = f * 128 + st * 2;
              acc += Math.max(bpNote128[row], bpNote128[row + 1]);
            }
            const avg = acc / cnt;
            if (avg >= thr) { wtSt += avg * st; sumTop += avg; }
            if (avg >= pcThr) {
              const bit = 1 << (st % 12);
              if (!(pcMask & bit)) { pcMask |= bit; pcCount++; }
            }
          }
          notePitch[i] = sumTop > 1e-6 ? wtSt / sumTop : bestSt;
          noteConf[i] = Math.min(1.0, bestVal * 1.6);
          bpPoly[i] = pcCount;
        }
      }
      if (Number.isNaN(notePitch[i]) && ch1Cq) {
        // Harmonic Product Sum over 60 semitones (fundamental + octave + 5th harmonic)
        let bestSt = 0, bestH = -1.0, meanH = 0.0;
        for (let st = 0; st < 36; st++) {
          const h = s60[st] + 0.65 * (st + 12 < 60 ? s60[st + 12] : 0) + 0.35 * (st + 19 < 60 ? s60[st + 19] : 0);
          meanH += h;
          if (h > bestH) { bestH = h; bestSt = st; }
        }
        meanH /= 36.0;
        if (bestH > meanH * 1.45) {
          notePitch[i] = bestSt;
          noteConf[i] = Math.min(0.75, (bestH / Math.max(1e-6, meanH) - 1.3) * 0.5);
        }
      }
    }

    // Song-wide pitch range (10th..90th percentile) for ergonomic 5-fret mapping
    const validP = [];
    for (let i = 0; i < N; i++) if (Number.isFinite(notePitch[i]) && noteConf[i] >= 0.25) validP.push(notePitch[i]);
    let pLo = 0.0, pSpan = 12.0;
    if (validP.length >= 4) {
      pLo = _percentile(validP, 10);
      const pHi = _percentile(validP, 90);
      pSpan = Math.max(7.0, pHi - pLo);
    }
    return { spec60, chroma, simPrev, chSimPrev, notePitch, noteConf, bpPoly, pLo, pSpan };
  }

  function _viterbiGuitar(emissions, logD7, itemTimes, isChordSeq, specFeats, extraAnchor) {
    const N = emissions.length;
    const S = GUITAR_STATES.length;
    const dp = Array.from({ length: N }, () => new Float32Array(S));
    const back = Array.from({ length: N }, () => new Int32Array(S));
    for (let s = 0; s < S; s++) dp[0][s] = emissions[0][s] + (extraAnchor ? extraAnchor[0][s] : 0.0);

    const simPrev = specFeats ? specFeats.simPrev : null;
    const chSimPrev = specFeats ? specFeats.chSimPrev : null;
    const notePitch = specFeats ? specFeats.notePitch : null;
    const noteConf = specFeats ? specFeats.noteConf : null;

    for (let i = 1; i < N; i++) {
      const dt = Math.max(0.02, itemTimes[i] - itemTimes[i - 1]);
      const hasBothP = notePitch && Number.isFinite(notePitch[i]) && Number.isFinite(notePitch[i - 1]) && noteConf[i] >= 0.25 && noteConf[i - 1] >= 0.25;
      const dpSemi = hasBothP ? (notePitch[i] - notePitch[i - 1]) : 0.0;
      const pitchMoved = hasBothP && Math.abs(dpSemi) >= 1.4;
      // Only lock repetition when pitch did NOT move AND 8192-pt CQ is genuinely identical (>=0.945)
      const strongRep = !pitchMoved && simPrev && chSimPrev && simPrev[i] >= 0.945 && chSimPrev[i] >= 0.94;
      const rep = strongRep ? Math.max(0.0, Math.min(1.0, (simPrev[i] - 0.93) / 0.06)) : 0.0;
      const sameChKind = isChordSeq[i] === isChordSeq[i - 1];
      const wPitchDir = hasBothP ? 0.72 * Math.min(noteConf[i], noteConf[i - 1]) : 0.0;

      for (let sc = 0; sc < S; sc++) {
        let bestV = -1e18, bestP = 0;
        const cCur = STATE_CENTROIDS[sc];
        const chCur = !STATE_IS_SINGLE[sc];
        const lowCur = GUITAR_STATES[sc][0];
        for (let sp = 0; sp < S; sp++) {
          const dc = cCur - STATE_CENTROIDS[sp];
          const absJ = Math.abs(dc);
          const dIdx = Math.max(-3, Math.min(3, Math.round(dc))) + 3;
          let tr = 1.25 * logD7[i][dIdx];

          if (strongRep) {
            if (sameChKind) {
              if (sc === sp) tr += 1.6 * rep;
              tr -= 0.55 * rep * absJ;
            } else if (GUITAR_STATES[sp][0] === lowCur && (chCur !== !STATE_IS_SINGLE[sp])) {
              tr += 1.2 * rep;
            }
          } else if (hasBothP) {
            if (Math.abs(dpSemi) <= 0.45 && sameChKind) {
              if (sc === sp) tr += 0.50 * wPitchDir;
            } else if (dpSemi >= 1.4) {
              if (dc >= 0.35) tr += wPitchDir + (dpSemi >= 4.0 && dc >= 1.5 ? 0.30 * wPitchDir : 0.0);
              else if (dc <= -0.35) tr -= 1.15 * wPitchDir;
              else if (!(STATE_CENTROIDS[sp] >= 3.5 && sc === sp)) tr -= 0.65 * wPitchDir;
            } else if (dpSemi <= -1.4) {
              if (dc <= -0.35) tr += wPitchDir + (dpSemi <= -4.0 && dc <= -1.5 ? 0.30 * wPitchDir : 0.0);
              else if (dc >= 0.35) tr -= 1.15 * wPitchDir;
              else if (!(STATE_CENTROIDS[sp] <= 0.5 && sc === sp)) tr -= 0.65 * wPitchDir;
            }
          }
          if (dt < 0.14 && absJ > 2.0) tr -= 2.2 * (absJ - 2.0);
          else if (dt < 0.25 && absJ > 3.0) tr -= 1.0 * (absJ - 3.0);
          if (dt < 0.24 && chCur && !STATE_IS_SINGLE[sp] && absJ > 1.5) tr -= 1.2 * (absJ - 1.5);

          const v = dp[i - 1][sp] + tr;
          if (v > bestV) { bestV = v; bestP = sp; }
        }
        dp[i][sc] = bestV + emissions[i][sc] + (extraAnchor ? extraAnchor[i][sc] : 0.0);
        back[i][sc] = bestP;
      }
    }
    const seq = new Int32Array(N);
    let bestLast = 0;
    for (let s = 1; s < S; s++) if (dp[N - 1][s] > dp[N - 1][bestLast]) bestLast = s;
    seq[N - 1] = bestLast;
    for (let i = N - 2; i >= 0; i--) seq[i] = back[i + 1][seq[i + 1]];
    return seq;
  }

  function _closestPowerChord(rootFret, targetCenter) {
    const f = Math.max(0, Math.min(4, rootFret | 0));
    if (f <= 0) return [0, 2];
    if (f === 1) return [1, 3];
    if (f === 2) return (targetCenter !== null && targetCenter < 2.0) ? [0, 2] : [2, 4];
    if (f === 3) return [1, 3];
    return [2, 4];
  }

  function decodeGuitarV9Probs(
    probs29,
    T,
    toTick,
    toSec,
    {
      ch1Cq = null,
      bpNote128 = null,
      duration = null,
      sensitivity = 2,
      res = RES,
      downbeatTick = 0,
      onsetTh = 0.48,
      sustainTh = 0.48,
      stride = 29,
    } = {}
  ) {
    if (T < 3) return [];
    const sens = Math.max(0, Math.min(3, sensitivity | 0));
    const th = Math.min(0.85, Math.max(0.25, onsetTh + [0.09, 0.04, 0.0, -0.06][sens]));
    const minGap = sens >= 2 ? 4 : 6;

    const onCol = new Float32Array(T);
    for (let t = 0; t < T; t++) onCol[t] = probs29[t * stride];
    let times = pickPeaks(onCol, th, minGap, { fps: FPS });
    if (duration) times = times.filter(t => t < duration - 0.05);
    if (!times.length) return [];

    const qts = computeQuantizedTicks(times, toTick, toSec, { res, antiDriftSec: 0.036, allow64th: true });
    const byTick = new Map();
    for (let i = 0; i < times.length; i++) {
      const f = Math.min(T - 1, Math.max(0, Math.round(times[i] * FPS)));
      const str = probs29[f * stride];
      const prev = byTick.get(qts[i]);
      if (!prev || str > prev[1]) byTick.set(qts[i], [times[i], str]);
    }
    const items = [...byTick.keys()].sort((a, b) => a - b).map(tk => [tk, byTick.get(tk)[0]]);
    const N = items.length;
    if (!N) return [];

    const itemTimes = items.map(it => it[1]);
    const specFeats = _extractGuitarPitchAndChroma(ch1Cq, bpNote128, T, itemTimes);

    const S = GUITAR_STATES.length;
    const eps = 1e-4;
    const priorD7 = [0.04, 0.08, 0.16, 0.44, 0.16, 0.08, 0.04];
    const logPriorD7 = priorD7.map(v => Math.log(v));
    const emissions = Array.from({ length: N }, () => new Float32Array(S));
    const logD7 = Array.from({ length: N }, () => new Float32Array(7));
    const frames = new Int32Array(N);
    const isChordSeq = new Uint8Array(N);
    const isTriadSeq = new Uint8Array(N);

    for (let i = 0; i < N; i++) {
      const f = Math.min(T - 1, Math.max(0, Math.round(itemTimes[i] * FPS)));
      frames[i] = f;
      const fLo = Math.max(0, f - 1), fHi = Math.min(T - 1, f + 1);
      const blend = (off, len) => {
        const arr = new Float32Array(len);
        let sum = 0.0;
        for (let k = 0; k < len; k++) {
          const v = Math.max(eps, 0.6 * probs29[f * stride + off + k] + 0.2 * probs29[fLo * stride + off + k] + 0.2 * probs29[fHi * stride + off + k]);
          arr[k] = v; sum += v;
        }
        for (let k = 0; k < len; k++) arr[k] /= sum;
        return arr;
      };
      const pCt = blend(2, 3), pS15 = blend(5, 15), pD7 = blend(20, 7);
      // Light prior unbiasing on delta7 so Viterbi never collapses to repeating the center fret
      let mxD = -1e9;
      for (let k = 0; k < 7; k++) {
        const v = Math.log(pD7[k]) - 0.18 * logPriorD7[k];
        logD7[i][k] = v;
        if (v > mxD) mxD = v;
      }
      let sumE = 0.0;
      for (let k = 0; k < 7; k++) sumE += Math.exp(logD7[i][k] - mxD);
      const lse = mxD + Math.log(sumE);
      for (let k = 0; k < 7; k++) logD7[i][k] -= lse;

      const dtPrev = i > 0 ? itemTimes[i] - itemTimes[i - 1] : 1.0;
      const dtNext = i + 1 < N ? itemTimes[i + 1] - itemTimes[i] : 1.0;
      const pSingle = pCt[0], pAnyChord = pCt[1] + pCt[2];

      let allowChord;
      const bpCount = specFeats && specFeats.bpPoly ? specFeats.bpPoly[i] : 0;
      const hasBp = specFeats && specFeats.noteConf[i] >= 0.25 && bpCount > 0;
      if (dtPrev < 0.145 && dtNext < 0.145) {
        const sameStrum = specFeats && specFeats.simPrev[i] >= 0.92;
        allowChord = (pAnyChord >= 0.80) && !!sameStrum;
      } else if (hasBp && bpCount <= 1) {
        // BasicPitch hears a single melodic line -> prevent Rock Band power-chord spam unless model is overwhelmingly sure
        allowChord = pAnyChord >= 0.72;
      } else {
        allowChord = pAnyChord > Math.max(pSingle, bpCount >= 2 ? 0.56 : 0.64);
      }
      const isChord = allowChord ? 1 : 0;
      const isTriad = (isChord && pCt[2] >= 0.58 && dtPrev >= 0.28 && dtNext >= 0.25) ? 1 : 0;
      isChordSeq[i] = isChord;
      isTriadSeq[i] = isTriad;

      // Melodic pitch anchor from BasicPitch / CQ (maps song pitch register cleanly across all 5 frets G..O!)
      let targetFret = null, anchorW = 0.0;
      if (specFeats && Number.isFinite(specFeats.notePitch[i]) && specFeats.noteConf[i] >= 0.22) {
        const normV = Math.max(0.0, Math.min(1.0, (specFeats.notePitch[i] - specFeats.pLo) / specFeats.pSpan));
        targetFret = normV * 4.0;
        anchorW = 0.52 * specFeats.noteConf[i];
      }

      for (let s = 0; s < S; s++) {
        let sc = Math.log(pS15[s]);
        if (targetFret !== null) sc -= anchorW * Math.abs(STATE_CENTROIDS[s] - targetFret);
        if (!isChord) {
          if (!STATE_IS_SINGLE[s]) sc = -1e4;
        } else if (!isTriad) {
          if (!STATE_IS_TWO[s]) sc = -1e4;
          else sc += STATE_POWER_BONUS[s] * 0.55;
        } else {
          if (STATE_IS_SINGLE[s]) sc = -1e4;
          else sc += STATE_POWER_BONUS[s] * 0.55 + STATE_TRIAD_BONUS[s] * 0.5;
        }
        emissions[i][s] = sc;
      }
    }

    // Pass 1: Exact 15-state Viterbi DP (with BasicPitch pitch contour + delta7 transitions)
    let seq = _viterbiGuitar(emissions, logD7, itemTimes, isChordSeq, specFeats, null);

    // Pass 2: Song-Wide 4-Beat Bar Riff-Lock (locks repeated verses/choruses to same riff!)
    if (specFeats && N >= 8) {
      const barTicks = 4 * res;
      const bars = new Map();
      for (let i = 0; i < N; i++) {
        const bIdx = Math.floor((items[i][0] - downbeatTick) / barTicks);
        if (!bars.has(bIdx)) bars.set(bIdx, []);
        bars.get(bIdx).push(i);
      }
      const barChroma = new Map();
      for (const [bIdx, idxs] of bars.entries()) {
        if (idxs.length < 4) continue;
        const v = new Float32Array(12);
        for (const ix of idxs) for (let p = 0; p < 12; p++) v[p] += specFeats.chroma[ix][p];
        let n2 = 0.0;
        for (let p = 0; p < 12; p++) n2 += v[p] * v[p];
        const inv = 1.0 / (Math.sqrt(n2) + 1e-6);
        for (let p = 0; p < 12; p++) v[p] *= inv;
        barChroma.set(bIdx, v);
      }
      const validBars = [...barChroma.keys()].sort((a, b) => a - b);
      if (validBars.length >= 2) {
        const anchor = Array.from({ length: N }, () => new Float32Array(S));
        let matchedAny = false;
        for (let pb = 1; pb < validBars.length; pb++) {
          const bIdx = validBars[pb];
          const idxsB = bars.get(bIdx);
          const vecB = barChroma.get(bIdx);
          let bestA = null, bestSim = 0.92;
          for (let pa = 0; pa < pb; pa++) {
            const aIdx = validBars[pa];
            const idxsA = bars.get(aIdx);
            if (Math.abs(idxsA.length - idxsB.length) > Math.max(1, Math.round(0.15 * Math.max(idxsA.length, idxsB.length)))) continue;
            const vecA = barChroma.get(aIdx);
            let sim = 0.0;
            for (let p = 0; p < 12; p++) sim += vecA[p] * vecB[p];
            if (sim >= bestSim) { bestSim = sim; bestA = aIdx; }
          }
          if (bestA === null) continue;
          const relA = bars.get(bestA).map(ia => [((items[ia][0] - downbeatTick) % barTicks + barTicks) % barTicks, ia]);
          for (const ib of idxsB) {
            const tb = ((items[ib][0] - downbeatTick) % barTicks + barTicks) % barTicks;
            let bestIa = -1, bestDt = 25;
            for (const [ta, ia] of relA) {
              const dt = Math.abs(tb - ta);
              if (dt < bestDt) { bestDt = dt; bestIa = ia; }
            }
            if (bestIa < 0) continue;
            const stA = seq[bestIa];
            if ((isChordSeq[ib] === 1) !== !STATE_IS_SINGLE[stA]) continue;
            if (!isTriadSeq[ib] && GUITAR_STATES[stA].length >= 3) continue;
            anchor[ib][stA] += 1.1;
            matchedAny = true;
          }
        }
        if (matchedAny) {
          seq = _viterbiGuitar(emissions, logD7, itemTimes, isChordSeq, specFeats, anchor);
        }
      }
    }

    // Smooth sustain curve (3-frame moving average with hysteresis)
    const sustCurve = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      const a = probs29[Math.max(0, t - 1) * stride + 1];
      const b = probs29[t * stride + 1];
      const c = probs29[Math.min(T - 1, t + 1) * stride + 1];
      sustCurve[t] = (a + b + c) / 3.0;
    }
    const offTh = Math.max(0.25, sustainTh - 0.10);
    const minSusTicks = Math.round(res * 0.5);
    const gapMargin = Math.max(12, Math.round(res / 8));

    const notes = [];
    for (let i = 0; i < N; i++) {
      const tk = items[i][0], tSec = items[i][1];
      let lanes = GUITAR_STATES[seq[i]].slice();
      const f0 = frames[i];
      const nxtT = i + 1 < N ? itemTimes[i + 1] : tSec + 2.0;
      const maxF = Math.min(T, Math.round((nxtT - 0.04) * FPS));
      let sustEndF = f0;
      if (maxF > f0 + 12) {
        let lowStreak = 0, activeCnt = 0;
        for (let fi = f0 + 4; fi < maxF; fi++) {
          const v = sustCurve[fi];
          if (v >= sustainTh) activeCnt++;
          if (v >= offTh) { sustEndF = fi; lowStreak = 0; }
          else { lowStreak++; if (fi > f0 + 6 && lowStreak >= 2) break; }
        }
        if (activeCnt < 2) sustEndF = f0;
      }
      const nxtTk = i + 1 < N ? items[i + 1][0] : tk + 4 * res;
      const gap = nxtTk - tk;
      let noteLen = 0;
      if (sustEndF > f0 + 10 && gap >= res) {
        const rawLen = Math.max(0.0, toTick(sustEndF / FPS) - tk);
        const qStep = res / 4.0;
        const qLen = Math.floor(Math.min(rawLen, gap - gapMargin) / qStep) * qStep;
        if (qLen >= minSusTicks) noteLen = Math.round(qLen);
      }

      // Ergonomic chord guard (prevents impossible rapid chord leaps G+Y <-> Y+O)
      if (lanes.length >= 2) {
        const dtPrev = i > 0 ? tSec - itemTimes[i - 1] : 1.0;
        const dtNext = i + 1 < N ? itemTimes[i + 1] - tSec : 1.0;
        const prevL = i > 0 ? notes[i - 1].lanes : [];
        if (lanes.length >= 3 && (dtPrev < 0.26 || dtNext < 0.22) && lanes.join(',') !== prevL.join(',')) {
          lanes = _closestPowerChord(lanes[0], lanes.reduce((a, b) => a + b, 0) / lanes.length);
        }
        const key = lanes.join(',');
        const legalFast = key === '0,2' || key === '1,3' || key === '2,4';
        if (lanes.length === 2 && !legalFast && (dtPrev < 0.24 || dtNext < 0.22 || (lanes[1] - lanes[0]) >= 3 || key === '1,2' || key === '2,3')) {
          lanes = _closestPowerChord(lanes[0], 0.5 * (lanes[0] + lanes[1]));
        }
        if (prevL.length >= 2 && key !== prevL.join(',') && dtPrev < 0.17) {
          const cPrev = prevL.reduce((a, b) => a + b, 0) / prevL.length;
          const cCur = lanes.reduce((a, b) => a + b, 0) / lanes.length;
          if (Math.abs(cCur - cPrev) >= 1.9) lanes = [1, 3];
          else if (dtPrev < 0.105) lanes = [lanes[0]];
        }
      }

      // Neural HOPO / Tap flags (cols 27 & 28) — Clone Hero safe (never flip natural <=65-tick HOPOs!)
      let tap = false, hopo = false;
      if (stride >= 29 && i > 0 && lanes.length === 1 && notes[i - 1].lanes.length === 1 && lanes[0] !== notes[i - 1].lanes[0]) {
        const tickGap = tk - notes[i - 1].tick;
        const prevLen = notes[i - 1].len || 0;
        if (tickGap >= Math.round(0.08 * res) && prevLen <= (tickGap >> 1)) {
          const fLo = Math.max(0, f0 - 1), fHi = Math.min(T - 1, f0 + 1);
          const pHopo = Math.max(probs29[fLo * stride + 27], probs29[f0 * stride + 27], probs29[fHi * stride + 27]);
          const pTap = Math.max(probs29[fLo * stride + 28], probs29[f0 * stride + 28], probs29[fHi * stride + 28]);
          if (pTap >= 0.52 && tickGap <= Math.round(0.45 * res)) {
            tap = true;
          } else if (pHopo >= 0.55 && tickGap > Math.round(res * 0.34) && tickGap <= Math.round(res * 0.58)) {
            // Only emit N 5 0 beyond Clone Hero's native 65-tick HOPO threshold so natural HOPOs stay HOPOs!
            hopo = true;
          }
        }
      }

      notes.push({ tick: tk, t: tSec, lanes, len: noteLen, hopo, tap });
    }
    return notes;
  }

  /* =========================================================================
     6. Musical C3 EMHX Down-Charter (matching tuned ml/emhx_downcharter.py)
     ========================================================================= */
  function _beatImp(tick, dbTick, res) {
    const rel = ((tick - dbTick) % (res * 4) + res * 4) % (res * 4);
    if (rel < 16 || res * 4 - rel < 16) return 4.0;
    const bRem = ((tick - dbTick) % res + res) % res;
    if (bRem < 16 || res - bRem < 16) return 3.0;
    if (Math.abs(bRem - res / 2) < 16) return 2.0;
    return 1.0;
  }

  function downchartProDrumsEMHX(expertNotes, { bpm = 120.0, downbeatTick = 0, res = RES } = {}) {
    if (!expertNotes || !expertNotes.length) return { expert: [], hard: [], medium: [], easy: [] };
    const seen = new Set();
    const exp = [];
    for (const [tk, ln, cym] of expertNotes) {
      const k = `${tk}:${ln}:${cym ? 1 : 0}`;
      if (!seen.has(k)) { seen.add(k); exp.push([tk | 0, ln | 0, !!cym]); }
    }
    exp.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const bpmScale = Math.max(0.92, Math.min(1.18, bpm / 120.0));

    const reduce = (src, diff) => {
      const byT = new Map();
      for (const [tk, ln, cym] of src) {
        if (!byT.has(tk)) byT.set(tk, []);
        byT.get(tk).push([ln, cym]);
      }
      const ticks = [...byT.keys()].sort((a, b) => a - b);
      const out = [];
      let lastKick = -1e9, lastHand = -1e9, handRun = 0;
      const minK = Math.round(res * (diff === 'hard' ? 0.68 : diff === 'medium' ? 0.95 : 1.85) * bpmScale);
      const minH = Math.round(res * (diff === 'hard' ? 0.34 : diff === 'medium' ? 0.48 : 0.92) * bpmScale);
      const denseH = Math.round(res * 0.56 * bpmScale);

      for (const tk of ticks) {
        const hits = byT.get(tk);
        const imp = _beatImp(tk, downbeatTick, res);
        const hasK = hits.some(([l]) => l === 0);
        const hands = hits.filter(([l]) => l !== 0);
        let keepK = hasK && (tk - lastKick >= minK || (diff === 'hard' && imp >= 3.0 && tk - lastKick >= Math.round(res * 0.48 * bpmScale)));
        let keepH = [];
        if (hands.length) {
          const dtH = tk - lastHand;
          if (dtH >= minH || (diff === 'hard' && imp >= 3.0 && dtH >= Math.round(res * 0.26 * bpmScale))) {
            if (diff === 'easy') {
              const pr = ([l, c]) => (l === 1 ? 0 : l === 4 && c ? 1 : c ? 2 : 3);
              keepH = [hands.slice().sort((a, b) => pr(a) - pr(b))[0]];
            } else if (diff === 'medium') {
              const pureCym = hands.every(([l, c]) => c && (l === 2 || l === 3));
              if (dtH <= denseH && handRun >= 2 && imp < 2.5 && pureCym) { handRun = 0; keepH = []; }
              else if (keepK && hands.length >= 2) {
                if (hands.some(([l]) => l === 1)) { keepK = false; keepH = hands.slice(0, 2); }
                else keepH = hands.slice(0, 1);
              } else keepH = hands.slice(0, 2);
            } else {
              const pureCym = hands.every(([l, c]) => c && (l === 2 || l === 3));
              if (dtH <= denseH && handRun >= 4 && imp < 2.5 && pureCym) { handRun = 0; keepH = []; }
              else {
                keepH = hands.slice(0, 2);
                if (keepK && keepH.length >= 2 && imp < 3.0) {
                  if (keepH.some(([l]) => l === 1)) keepK = false;
                  else {
                    const pr = ([l, c]) => (l === 4 && c ? 0 : !c ? 1 : 2);
                    keepH = [keepH.slice().sort((a, b) => pr(a) - pr(b))[0]];
                  }
                }
              }
            }
          }
        }
        if (diff === 'easy' && keepK && keepH.length && (keepH[0][0] === 1 || !keepH[0][1])) keepK = false;
        if (keepK) { out.push([tk, 0, false]); lastKick = tk; }
        for (const [l, c] of keepH) out.push([tk, l, c]);
        if (keepH.length) { handRun = tk - lastHand <= denseH ? handRun + 1 : 1; lastHand = tk; }
      }
      return out;
    };

    const thinWeak = (notes, targetN, allowQuarterCym) => {
      if (notes.length <= targetN) return notes;
      const scored = [];
      for (let i = 0; i < notes.length; i++) {
        const [tk, ln, cym] = notes[i];
        const imp = _beatImp(tk, downbeatTick, res);
        if (ln === 1 || (ln === 4 && cym) || imp >= 4.0) continue;
        if (imp >= 3.0 && !(allowQuarterCym && cym && (ln === 2 || ln === 3))) continue;
        const sc = (cym && (ln === 2 || ln === 3)) ? imp - 1.0 : ln === 0 ? imp - 0.4 : imp + 0.6;
        scored.push([sc, i]);
      }
      scored.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const dropN = Math.min(scored.length, Math.max(0, notes.length - targetN));
      const drop = new Set(scored.slice(0, dropN).map(x => x[1]));
      return notes.filter((_, i) => !drop.has(i));
    };

    let hard = reduce(exp, 'hard');
    if (exp.length >= 60 && hard.length > Math.round(exp.length * 0.80)) hard = thinWeak(hard, Math.round(exp.length * 0.76), false);
    let medium = reduce(hard, 'medium');
    if (exp.length >= 60 && medium.length > Math.round(hard.length * 0.82)) medium = thinWeak(medium, Math.round(hard.length * 0.76), true);
    const easy = reduce(medium, 'easy');
    return { expert: exp, hard, medium, easy };
  }

  function _fixFiveFret(lanes, diff) {
    if (lanes.length === 1 && lanes[0] === 7) return (diff === 'expert' || diff === 'hard') ? [7] : [0];
    let fs = [...new Set(lanes.filter(f => f >= 0 && f <= 4))].sort((a, b) => a - b);
    if (!fs.length) return [0];
    if (diff === 'easy') return [fs[0] <= 1 ? 0 : fs[0] <= 2 ? 1 : 2];
    if (diff === 'medium') {
      fs = [...new Set(fs.map(f => Math.min(3, f)))].sort((a, b) => a - b);
      if (fs.length >= 3) fs = [fs[0], fs[fs.length - 1]];
      if (fs.length === 2 && fs[0] === 0 && fs[1] === 3) fs = [0, 2];
      return fs;
    }
    if (diff === 'hard') {
      if (fs.length >= 3) fs = [fs[0], fs[fs.length - 1]];
      if (fs.length === 2 && fs[0] === 0 && fs[1] === 4) fs = [0, 3];
      return fs;
    }
    if (fs.length >= 3 && fs.includes(0) && fs.includes(4)) {
      fs = fs.filter(f => f !== 4);
      if (fs.length < 2) fs = [0, 2];
    }
    return fs;
  }

  function downchartFiveFretEMHX(expertNotes, { bpm = 120.0, downbeatTick = 0, res = RES, isBass = false } = {}) {
    if (!expertNotes || !expertNotes.length) return { expert: [], hard: [], medium: [], easy: [] };
    const clean = (arr) => {
      const ord = arr.slice().sort((a, b) => a.tick - b.tick);
      const merged = [];
      for (const n of ord) {
        if (merged.length && merged[merged.length - 1].tick === n.tick) {
          merged[merged.length - 1].lanes = [...new Set([...merged[merged.length - 1].lanes, ...n.lanes])].sort((a, b) => a - b);
          merged[merged.length - 1].len = Math.max(merged[merged.length - 1].len || 0, n.len || 0);
          if (n.tap) merged[merged.length - 1].tap = true;
          if (n.hopo) merged[merged.length - 1].hopo = true;
        } else merged.push({ tick: n.tick | 0, lanes: n.lanes.slice(), len: n.len | 0, hopo: !!n.hopo, tap: !!n.tap });
      }
      const minSus = Math.round(res * (bpm >= 100 ? 0.75 : 0.50));
      const gap = Math.max(12, Math.round(res / 8));
      for (let i = 0; i < merged.length; i++) {
        let sl = merged[i].len;
        if (sl < minSus) sl = 0;
        if (sl > 0 && i + 1 < merged.length) {
          const mx = merged[i + 1].tick - merged[i].tick - gap;
          sl = mx < minSus ? 0 : Math.min(sl, mx);
        }
        merged[i].len = Math.max(0, sl);
      }
      return merged;
    };

    const exp = clean(expertNotes.map(n => ({ tick: n.tick, lanes: _fixFiveFret(n.lanes, 'expert'), len: n.len || 0, hopo: !!n.hopo, tap: !!n.tap })));
    const bpmScale = Math.max(0.92, Math.min(1.18, bpm / 120.0));

    const buildDiff = (src, diff, minGapB, denseCap) => {
      const minGap = Math.round(res * minGapB * bpmScale);
      const denseGap = Math.round(res * 0.56 * bpmScale);
      const out = [];
      let denseRun = 0;
      for (let i = 0; i < src.length; i++) {
        const n = src[i], tk = n.tick;
        let lanes = _fixFiveFret(n.lanes, diff);
        const imp = _beatImp(tk, downbeatTick, res);
        const isCh = lanes.length >= 2, isSus = n.len > 0;
        if (out.length) {
          const dt = tk - out[out.length - 1].tick;
          if (dt < minGap) {
            const prevImp = _beatImp(out[out.length - 1].tick, downbeatTick, res);
            if (imp > prevImp + 0.5 && dt <= res / 2 && out.length >= 2 && tk - out[out.length - 2].tick >= minGap) out.pop();
            else continue;
          }
          if (denseCap > 0 && dt <= denseGap && denseRun >= denseCap && imp < 2.5 && !isSus) { denseRun = 0; continue; }
          if (diff === 'easy' && dt < Math.round(res * 0.90 * bpmScale) && imp < 2.5 && !isSus) continue;
          if (diff === 'medium' && dt < Math.round(res * 0.48 * bpmScale) && imp < 2.5 && !isCh && !isSus) continue;
        }
        if (diff === 'hard' && out.length && lanes.length === 1 && out[out.length - 1].lanes.length === 1) {
          const pf = out[out.length - 1].lanes[0], cf = lanes[0];
          if (tk - out[out.length - 1].tick <= denseGap && Math.abs(cf - pf) === 4) lanes = [cf === 4 ? 3 : 1];
        }
        if (out.length && tk - out[out.length - 1].tick <= denseGap) denseRun++;
        else denseRun = 1;
        out.push({ tick: tk, lanes, len: n.len, hopo: false, tap: diff === 'hard' && lanes.length === 1 && !!n.tap });
      }
      return clean(out);
    };

    const thinWeak = (notes, targetN, allowQ) => {
      if (notes.length <= targetN) return notes;
      const scored = [];
      for (let i = 0; i < notes.length; i++) {
        const rec = notes[i], imp = _beatImp(rec.tick, downbeatTick, res);
        if (rec.len > 0 || imp >= 4.0 || (imp >= 3.0 && !allowQ)) continue;
        let sc = imp + (rec.lanes.length >= 2 ? 0.9 : 0);
        if (i > 0) {
          if (notes[i - 1].lanes.join(',') === rec.lanes.join(',')) sc -= 1.1;
          if (rec.tick - notes[i - 1].tick <= Math.round(res * 0.56)) sc -= 0.4;
        }
        scored.push([sc, i]);
      }
      scored.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const drop = new Set(scored.slice(0, Math.min(scored.length, notes.length - targetN)).map(x => x[1]));
      return clean(notes.filter((_, i) => !drop.has(i)));
    };

    let hard = buildDiff(exp, 'hard', isBass ? 0.36 : 0.33, 4);
    if (exp.length >= 60 && hard.length < Math.round(exp.length * 0.62)) hard = buildDiff(exp, 'hard', isBass ? 0.25 : 0.23, 3);
    if (exp.length >= 60 && hard.length > Math.round(exp.length * 0.80)) hard = thinWeak(hard, Math.round(exp.length * 0.76), false);
    let medium = buildDiff(hard, 'medium', isBass ? 0.52 : 0.48, 2);
    if (exp.length >= 60 && medium.length > Math.round(hard.length * 0.82)) medium = thinWeak(medium, Math.round(hard.length * 0.75), true);
    const easy = buildDiff(medium, 'easy', isBass ? 1.00 : 0.92, 0);
    return { expert: exp, hard, medium, easy };
  }

  /* =========================================================================
     7. Chart / MIDI Serialization & Community Song Patching
     ========================================================================= */
  function formatDrumsChartSection(sectionName, drumNotes) {
    const lines = [];
    for (const [tk, ln, cym] of drumNotes) {
      lines.push(`  ${tk} = N ${ln} 0`);
      if (cym && ln >= 2 && ln <= 4) lines.push(`  ${tk} = N ${64 + ln} 0`);
    }
    return `[${sectionName}]\r\n{\r\n${lines.join('\r\n')}\r\n}\r\n`;
  }

  function formatFiveFretChartSection(sectionName, notes) {
    const lines = [];
    for (const n of notes) {
      for (const ln of n.lanes) lines.push(`  ${n.tick} = N ${ln} ${n.len || 0}`);
      if (n.tap && n.lanes.length === 1) lines.push(`  ${n.tick} = N 6 0`);
      else if (n.hopo && n.lanes.length === 1) lines.push(`  ${n.tick} = N 5 0`);
    }
    return `[${sectionName}]\r\n{\r\n${lines.join('\r\n')}\r\n}\r\n`;
  }

  function replaceOrAppendChartSection(chartText, sectionName, sectionBlock) {
    const re = new RegExp(`\\[${sectionName}\\]\\s*\\{[\\s\\S]*?\\}\\r?\\n?`, 'i');
    if (re.test(chartText)) return chartText.replace(re, () => sectionBlock);
    return chartText.replace(/\s*$/, '\r\n') + sectionBlock;
  }

  function estimateDiffTier(nNotes, duration) {
    const nps = nNotes / Math.max(10.0, duration);
    if (nps < 2.0) return 1;
    if (nps < 3.4) return 2;
    if (nps < 4.8) return 3;
    if (nps < 6.4) return 4;
    if (nps < 8.2) return 5;
    return 6;
  }

  function buildFullChartText({ name, artist, musicStream = 'song.ogg', clock, drumsEmhx, bassEmhx, guitarEmhx, lyrics = null }) {
    const escQ = s => String(s || '').replace(/"/g, "'");
    // Strictly sorted [SyncTrack]: ascending tick, with B (0) ALWAYS before TS (1) at the same tick!
    const syncEv = [];
    for (const b of clock.syncBpm) syncEv.push([b.tick, 0, `  ${b.tick} = B ${b.mbpm}`]);
    const ts = clock.timeSig || 4;
    const db = clock.downbeatIdx || 0;
    if (db > 0 && db < ts) {
      syncEv.push([0, 1, `  0 = TS ${db}`]);
      syncEv.push([db * (clock.res || RES), 1, `  ${db * (clock.res || RES)} = TS ${ts}`]);
    } else {
      syncEv.push([0, 1, `  0 = TS ${ts}`]);
    }
    syncEv.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const syncLines = syncEv.map(e => e[2]);

    const evLines = [];
    if (lyrics && lyrics.length) {
      for (const p of lyrics) {
        evLines.push(`  ${Math.round(clock.toTick(p.t))} = E "phrase_start"`);
        for (const w of p.words) evLines.push(`  ${Math.round(clock.toTick(w.t))} = E "lyric ${escQ(w.text)}"`);
        evLines.push(`  ${Math.round(clock.toTick(p.end))} = E "phrase_end"`);
      }
    }

    let txt = `[Song]\r\n{\r\n` +
      `  Name = "${escQ(name)}"\r\n` +
      `  Artist = "${escQ(artist)}"\r\n` +
      `  Charter = "CH AI Studio (WebGPU)"\r\n` +
      `  Offset = 0\r\n` +
      `  Resolution = ${clock.res || RES}\r\n` +
      `  Player2 = bass\r\n` +
      `  Difficulty = 0\r\n` +
      `  PreviewStart = 0\r\n` +
      `  PreviewEnd = 0\r\n` +
      `  Genre = "rock"\r\n` +
      `  MediaType = "cd"\r\n` +
      `  MusicStream = "${escQ(musicStream)}"\r\n` +
      `}\r\n` +
      `[SyncTrack]\r\n{\r\n${syncLines.join('\r\n')}\r\n}\r\n` +
      `[Events]\r\n{\r\n${evLines.join('\r\n')}\r\n}\r\n`;

    const diffs = [['Expert', 'expert'], ['Hard', 'hard'], ['Medium', 'medium'], ['Easy', 'easy']];
    if (guitarEmhx) {
      for (const [label, key] of diffs) {
        if (guitarEmhx[key]?.length) txt += formatFiveFretChartSection(`${label}Single`, guitarEmhx[key]);
      }
    }
    if (bassEmhx) {
      for (const [label, key] of diffs) {
        if (bassEmhx[key]?.length) txt += formatFiveFretChartSection(`${label}DoubleBass`, bassEmhx[key]);
      }
    }
    if (drumsEmhx) {
      for (const [label, key] of diffs) {
        if (drumsEmhx[key]?.length) txt += formatDrumsChartSection(`${label}Drums`, drumsEmhx[key]);
      }
    }
    return txt;
  }

  /**
   * Inject Pro Drums EMHX (and optionally Bass EMHX) into a parsed CHB MIDI structure.
   */
  function buildMidiDrumTrackEvents(drumsEmhx, res = RES, includeEmhx = true) {
    const enc = new TextEncoder();
    const ev = [{ t: 0, meta: 3, data: enc.encode('PART DRUMS') }];
    const len = Math.max(1, res >> 4);
    const diffs = includeEmhx
      ? [['easy', 60], ['medium', 72], ['hard', 84], ['expert', 96]]
      : [['expert', 96]];

    // Track tom markers (110/111/112) across all active drum ticks (Pro Drums markers apply across difficulties in RB/CH!)
    const tomTicks = new Map();
    for (const [key, base] of diffs) {
      for (const [tk, ln, cym] of (drumsEmhx[key] || [])) {
        ev.push({ t: tk, st: 0x90, d1: base + ln, d2: 100, n: 2, pri: 1 });
        ev.push({ t: tk + len, st: 0x80, d1: base + ln, d2: 0, n: 2, pri: -1 });
        if (ln >= 2 && ln <= 4 && !cym) {
          const mk = 108 + ln;
          tomTicks.set(`${tk}:${mk}`, [tk, mk]);
        }
      }
    }
    for (const [tk, mk] of tomTicks.values()) {
      ev.push({ t: tk, st: 0x90, d1: mk, d2: 100, n: 2, pri: 1 });
      ev.push({ t: tk + len, st: 0x80, d1: mk, d2: 0, n: 2, pri: -1 });
    }
    ev.forEach((e, i) => { e._i = i; });
    ev.sort((a, b) => a.t - b.t || (a.pri || 0) - (b.pri || 0) || a._i - b._i);
    return ev;
  }

  function buildMidiFiveFretTrackEvents(trackName, emhx, res = RES) {
    const enc = new TextEncoder();
    const ev = [{ t: 0, meta: 3, data: enc.encode(trackName) }];
    const minLen = Math.max(1, res >> 4);
    const diffs = [['easy', 60], ['medium', 72], ['hard', 84], ['expert', 96]];
    for (const [key, base] of diffs) {
      for (const n of (emhx[key] || [])) {
        const dur = Math.max(minLen, n.len || 0);
        for (const ln of n.lanes) {
          if (ln < 0 || ln > 4) continue;
          ev.push({ t: n.tick, st: 0x90, d1: base + ln, d2: 100, n: 2, pri: 1 });
          ev.push({ t: n.tick + dur, st: 0x80, d1: base + ln, d2: 0, n: 2, pri: -1 });
        }
      }
    }
    ev.forEach((e, i) => { e._i = i; });
    ev.sort((a, b) => a.t - b.t || (a.pri || 0) - (b.pri || 0) || a._i - b._i);
    return ev;
  }

  const api = {
    FPS, SAMPLE_RATE, HOP_LENGTH, RES, NUM_CLASSES, DRUM_CLASSES, CLASS_TO_CH, MIN_GAP_FRAMES,
    resampleMono, peakNormalizeMono, computeMelFromBank, computeBassV1Features,
    computeGuitarAudioFeatures, prepareBasicPitchWindows, projectBasicPitchTo128,
    decodeBeatThisLogits, buildClockFromBeats,
    prepareRefinerCandidates, buildRefinerContext, spliceRefinedProbs,
    pickPeaks, probsToDrumHits, computeQuantizedTicks, quantizeDrumHits,
    decodeBassV1Probs, decodeGuitarV9Probs,
    downchartProDrumsEMHX, downchartFiveFretEMHX,
    formatDrumsChartSection, formatFiveFretChartSection, replaceOrAppendChartSection,
    estimateDiffTier, buildFullChartText, buildMidiDrumTrackEvents, buildMidiFiveFretTrackEvents,
  };

  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.CHB_DSP = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
