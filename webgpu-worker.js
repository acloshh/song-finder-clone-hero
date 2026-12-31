/* CH AI Studio — Browser WebGPU / ONNX Runtime Web Inference Worker.
   Runs Beat This!, MelSplitDrumsV1, DrumsConformerV12, DrumOnsetRefinerV11,
   Basic Pitch + GuitarWebGPU_V1, and Bass V1 100% locally on the user's GPU via WebGPU
   (with automatic WASM CPU fallback). Models stream once from public Hugging Face into Cache API. */
'use strict';

importScripts('webgpu-dsp.js', 'core/chb-core.js');

const DEFAULT_MODEL_BASE = 'https://huggingface.co/datasets/santiagod912/chb-v12-checkpoints/resolve/main/webgpu';
const CACHE_NAME = 'chb-webgpu-models-v1';
const ORT_VERSION = '1.21.0';
const ORT_CDNS = [
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
  `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/`,
];

let ortLoaded = false;
let activeBackend = 'unknown'; // 'webgpu' | 'wasm'
let modelBaseUrl = DEFAULT_MODEL_BASE;
let manifestCache = null;
let melBanksCache = null;
const sessionCache = new Map();

function postProg(id, stage, pct, message, extra = {}) {
  self.postMessage({ type: 'progress', id, stage, pct, message, ...extra });
}

async function ensureOrt() {
  if (ortLoaded && self.ort) return self.ort;
  let lastErr = null;
  for (const base of ORT_CDNS) {
    try {
      importScripts(base + 'ort.webgpu.min.js');
      if (self.ort) {
        self.ort.env.wasm.wasmPaths = base;
        self.ort.env.wasm.numThreads = 1; // works on GitHub Pages without COOP/COEP
        self.ort.env.wasm.simd = true;
        ortLoaded = true;
        break;
      }
    } catch (e) {
      lastErr = e;
    }
  }
  if (!ortLoaded || !self.ort) {
    throw new Error('Could not load ONNX Runtime Web from CDN: ' + (lastErr?.message || lastErr));
  }
  // Probe real WebGPU adapter availability inside the worker
  let hasWebGPU = false;
  try {
    if (typeof navigator !== 'undefined' && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) hasWebGPU = true;
    }
  } catch (_) {
    hasWebGPU = false;
  }
  activeBackend = hasWebGPU ? 'webgpu' : 'wasm';
  return self.ort;
}

async function openModelCache() {
  try {
    if (typeof caches !== 'undefined') return await caches.open(CACHE_NAME);
  } catch (_) {}
  return null;
}

async function fetchCachedBytes(filename, { onBytes = null, forceNetwork = false, cacheTag = '' } = {}) {
  const url = `${modelBaseUrl.replace(/\/+$/, '')}/${filename}`;
  const cacheKey = cacheTag ? `${url}?v=${cacheTag}` : url;
  const cache = await openModelCache();
  if (cache && !forceNetwork) {
    const hit = await cache.match(cacheKey);
    if (hit && hit.ok) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      if (buf.byteLength > 0) {
        if (onBytes) onBytes(buf.byteLength, buf.byteLength, true);
        return buf;
      }
    }
    // Backward compatibility: if un-tagged Phase 1 cached file exists AND sha didn't change (e.g. drums_conformer/beat_this/bass_v1), reuse it!
    if (cacheTag) {
      const oldHit = await cache.match(url);
      if (oldHit && oldHit.ok && !filename.startsWith('melsplit_drums')) {
        const buf = new Uint8Array(await oldHit.arrayBuffer());
        if (buf.byteLength > 0) {
          if (onBytes) onBytes(buf.byteLength, buf.byteLength, true);
          return buf;
        }
      }
    }
  }

  const res = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!res.ok) throw new Error(`HTTP ${res.status} downloading ${filename}`);
  const total = Number(res.headers.get('content-length') || 0);

  let data;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    let lastEmit = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (onBytes && (now - lastEmit > 120 || (total && loaded >= total))) {
        onBytes(loaded, total || loaded, false);
        lastEmit = now;
      }
    }
    data = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) { data.set(c, off); off += c.byteLength; }
  } else {
    data = new Uint8Array(await res.arrayBuffer());
    if (onBytes) onBytes(data.byteLength, data.byteLength, false);
  }

  if (cache) {
    try {
      await cache.put(cacheKey, new Response(data, {
        headers: { 'Content-Type': filename.endsWith('.json') ? 'application/json' : 'application/octet-stream' },
      }));
    } catch (_) {}
  }
  return data;
}

async function ensureManifestAndBanks() {
  if (!manifestCache) {
    // Always try network first for tiny manifest (~5 KB) so Phase 1 users seamlessly pick up Phase 2 Guitar models!
    let b;
    try {
      b = await fetchCachedBytes('webgpu_manifest.json', { forceNetwork: true });
    } catch (_) {
      b = await fetchCachedBytes('webgpu_manifest.json', { forceNetwork: false });
    }
    manifestCache = JSON.parse(new TextDecoder('utf-8').decode(b));
  }
  if (!melBanksCache) {
    const bankFile = manifestCache.mel_banks?.file || 'mel_banks.json';
    let b = await fetchCachedBytes(bankFile, { forceNetwork: false });
    let parsed = JSON.parse(new TextDecoder('utf-8').decode(b));
    if (!parsed.guitar_cq || !parsed.guitar_fast_mel) {
      try {
        b = await fetchCachedBytes(bankFile, { forceNetwork: true });
        parsed = JSON.parse(new TextDecoder('utf-8').decode(b));
      } catch (_) {}
    }
    melBanksCache = parsed;
  }
  return { manifest: manifestCache, banks: melBanksCache };
}

async function getCacheStatus() {
  const cache = await openModelCache();
  let cachedBytes = 0;
  let cachedFiles = [];
  if (cache) {
    const keys = await cache.keys();
    for (const req of keys) {
      const resp = await cache.match(req);
      if (resp) {
        const ab = await resp.arrayBuffer();
        cachedBytes += ab.byteLength;
        cachedFiles.push(req.url.split('/').pop());
      }
    }
  }
  return { cachedBytes, cachedFiles, backend: activeBackend };
}

async function clearModelCache() {
  for (const s of sessionCache.values()) {
    try { await s.release(); } catch (_) {}
  }
  sessionCache.clear();
  manifestCache = null;
  melBanksCache = null;
  try {
    if (typeof caches !== 'undefined') await caches.delete(CACHE_NAME);
  } catch (_) {}
  return { ok: true };
}

async function createSession(modelKey, { id, pctStart, pctSpan, keepCached = false } = {}) {
  if (keepCached && sessionCache.has(modelKey)) return sessionCache.get(modelKey);
  const ort = await ensureOrt();
  const { manifest } = await ensureManifestAndBanks();
  const meta = manifest.models?.[modelKey];
  if (!meta) throw new Error(`Model '${modelKey}' missing from webgpu_manifest.json`);

  const bytes = await fetchCachedBytes(meta.file, {
    cacheTag: meta.sha256 ? String(meta.sha256).slice(0, 8) : '',
    onBytes: (loaded, total, fromCache) => {
      if (!id) return;
      const mbL = (loaded / 1048576).toFixed(1);
      const mbT = ((total || meta.bytes) / 1048576).toFixed(1);
      const frac = total > 0 ? Math.min(1, loaded / total) : 0;
      const pct = pctStart !== undefined ? pctStart + frac * (pctSpan || 5) : 10;
      postProg(
        id,
        fromCache ? 'loading_cache' : 'downloading',
        pct,
        fromCache
          ? `Cargando ${modelKey} desde caché (${mbT} MB)...`
          : `Descargando ${modelKey} (${mbL} / ${mbT} MB)...`,
        { modelKey, loaded, total: total || meta.bytes, fromCache }
      );
    },
  });

  const providers = activeBackend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
  let sess;
  try {
    sess = await ort.InferenceSession.create(bytes, {
      executionProviders: providers,
      graphOptimizationLevel: 'all',
    });
  } catch (gpuErr) {
    // Clean automatic fallback to WASM if a specific WebGPU driver rejects an op or OOMs
    if (activeBackend === 'webgpu') {
      sess = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    } else {
      throw gpuErr;
    }
  }
  if (keepCached) sessionCache.set(modelKey, sess);
  return sess;
}

async function releaseSession(sess, keepCached = false) {
  if (!sess || keepCached) return;
  try { await sess.release(); } catch (_) {}
}

/* =========================================================================
   Model Runners (Chunked Overlap-Add matching Python inference bit-for-bit!)
   ========================================================================= */

function _hanningBlendWin(n) {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const h = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / (n - 1));
    w[i] = h > 0.15 ? h : 0.15;
  }
  return w;
}

function _chunkStarts(T, seg, overlap) {
  const hop = Math.max(8, Math.round(seg * (1.0 - overlap)));
  const starts = [];
  for (let st = 0; st <= Math.max(0, T - seg); st += hop) starts.push(st);
  if (!starts.length || starts[starts.length - 1] + seg < T) starts.push(Math.max(0, T - seg));
  return starts;
}

async function runBeatThis(mono44k, duration, bpmOverride, id, pctBase, pctSpan) {
  const { banks } = await ensureManifestAndBanks();
  postProg(id, 'beat_this', pctBase, 'Analizando tempo y compás (Beat This! WebGPU)...');
  const mono22k = CHB_DSP.resampleMono(mono44k, 44100, 22050);
  const { data: spect, T } = CHB_DSP.computeMelFromBank(mono22k, banks.beat_this_mel);
  if (T < 16) {
    return { ...CHB_DSP.decodeBeatThisLogits(new Float32Array(0), new Float32Array(0), duration, bpmOverride), mono22k };
  }

  const sess = await createSession('beat_this', { id, pctStart: pctBase, pctSpan: pctSpan * 0.35 });
  const ort = self.ort;
  const chunk = 1500, border = 6;
  const beatOut = new Float32Array(T);
  const dbOut = new Float32Array(T);

  try {
    if (T <= chunk) {
      const inp = new ort.Tensor('float32', spect, [1, T, 128]);
      const res = await sess.run({ spect: inp });
      const lg = res.logits.data; // (1, T, 2)
      for (let t = 0; t < T; t++) {
        beatOut[t] = lg[t * 2];
        dbOut[t] = lg[t * 2 + 1];
      }
      inp.dispose?.();
      res.logits.dispose?.();
    } else {
      const step = chunk - 2 * border;
      const starts = [];
      for (let st = 0; st < T; st += step) {
        if (st + chunk >= T) { starts.push(Math.max(0, T - chunk)); break; }
        starts.push(st);
      }
      const filled = new Uint8Array(T);
      for (let ci = 0; ci < starts.length; ci++) {
        const st = starts[ci];
        const len = Math.min(chunk, T - st);
        const sl = spect.subarray(st * 128, (st + len) * 128);
        const inp = new ort.Tensor('float32', sl, [1, len, 128]);
        const res = await sess.run({ spect: inp });
        const lg = res.logits.data;
        const keepLo = ci === 0 ? 0 : border;
        const keepHi = ci === starts.length - 1 ? len : len - border;
        for (let k = keepLo; k < keepHi; k++) {
          const ti = st + k;
          if (!filled[ti]) {
            beatOut[ti] = lg[k * 2];
            dbOut[ti] = lg[k * 2 + 1];
            filled[ti] = 1;
          }
        }
        inp.dispose?.();
        res.logits.dispose?.();
        postProg(id, 'beat_this', pctBase + pctSpan * (0.35 + 0.65 * ((ci + 1) / starts.length)), `Beat This! (${ci + 1}/${starts.length})...`);
      }
    }
  } finally {
    await releaseSession(sess, false);
  }
  return { ...CHB_DSP.decodeBeatThisLogits(beatOut, dbOut, duration, bpmOverride), mono22k };
}

async function runMelSplitAndProDrums(drumsMono44k, { isIsolated = false, id, pctBase, pctSpan }) {
  const { manifest, banks } = await ensureManifestAndBanks();
  const ort = self.ort;
  const normMono = CHB_DSP.peakNormalizeMono(drumsMono44k, 0.95);
  postProg(id, 'dsp', pctBase, 'Calculando espectrograma Log-Mel (100 FPS)...');
  const { data: mixMelTF, T } = CHB_DSP.computeMelFromBank(normMono, banks.drums_mel);
  if (T < 16) return { probs: new Float32Array(0), T: 0, dsEnvs: new Float32Array(0) };

  // 1. MelSplitDrumsV1 (chunked 512 frames, 50% overlap, Hanning blend)
  const msSess = await createSession('melsplit_drums', { id, pctStart: pctBase + pctSpan * 0.04, pctSpan: pctSpan * 0.14 });
  const segMs = 512;
  const msStarts = _chunkStarts(T, segMs, 0.5);
  const msWin = _hanningBlendWin(segMs);
  const accF7 = new Float32Array(7 * T * 128);
  const accQ3 = new Float32Array(3 * T * 96);
  const accE6 = new Float32Array(6 * T);
  const wSumMs = new Float32Array(T);
  const isoVal = isIsolated ? 1.0 : 0.0;
  const xBuf = new Float32Array(2 * 128 * segMs);
  xBuf.fill(isoVal, 128 * segMs);

  try {
    for (let si = 0; si < msStarts.length; si++) {
      const st = msStarts[si];
      const alen = Math.min(segMs, T - st);
      // Fill ch0 = mixMel transposed to (128, segMs) with edge padding
      for (let t = 0; t < segMs; t++) {
        const ti = st + (t < alen ? t : alen - 1);
        const srcRow = ti * 128;
        for (let f = 0; f < 128; f++) xBuf[f * segMs + t] = mixMelTF[srcRow + f];
      }
      const inp = new ort.Tensor('float32', xBuf, [1, 2, 128, segMs]);
      const res = await msSess.run({ mix_and_iso: inp });
      const pf7 = res.feat7.data;    // (1, 7, 128, segMs)
      const pq3 = res.tom_cqt.data;  // (1, 3, 96, segMs)
      const pe6 = res.ds_envs.data;  // (1, 6, segMs)

      for (let t = 0; t < alen; t++) {
        let w = msWin[t];
        if (st === 0 && (T <= segMs || t < (segMs >> 1))) w = 1.0;
        if (st + alen === T && T > segMs && t >= (alen >> 1)) w = 1.0;
        const ti = st + t;
        wSumMs[ti] += w;
        for (let c = 0; c < 7; c++) {
          const dstOff = (c * T + ti) * 128;
          const srcC = c * 128 * segMs;
          for (let f = 0; f < 128; f++) accF7[dstOff + f] += pf7[srcC + f * segMs + t] * w;
        }
        for (let c = 0; c < 3; c++) {
          const dstOff = (c * T + ti) * 96;
          const srcC = c * 96 * segMs;
          for (let f = 0; f < 96; f++) accQ3[dstOff + f] += pq3[srcC + f * segMs + t] * w;
        }
        for (let c = 0; c < 6; c++) accE6[c * T + ti] += pe6[c * segMs + t] * w;
      }
      inp.dispose?.();
      res.feat7.dispose?.();
      res.tom_cqt.dispose?.();
      res.ds_envs.dispose?.();
      postProg(
        id, 'melsplit',
        pctBase + pctSpan * (0.18 + 0.24 * ((si + 1) / msStarts.length)),
        `Separando piezas de batería (${activeBackend.toUpperCase()} · ${si + 1}/${msStarts.length})...`
      );
    }
  } finally {
    await releaseSession(msSess, false);
  }

  for (let t = 0; t < T; t++) {
    const inv = 1.0 / Math.max(wSumMs[t], 1e-6);
    for (let c = 0; c < 7; c++) {
      const o = (c * T + t) * 128;
      for (let f = 0; f < 128; f++) accF7[o + f] *= inv;
    }
    for (let c = 0; c < 3; c++) {
      const o = (c * T + t) * 96;
      for (let f = 0; f < 96; f++) accQ3[o + f] *= inv;
    }
    for (let c = 0; c < 6; c++) accE6[c * T + t] *= inv;
  }

  // 2. DrumsConformerV12 (chunked 1024 frames, 50% overlap, calibrated 8-class probs)
  const cfSess = await createSession('drums_conformer', { id, pctStart: pctBase + pctSpan * 0.42, pctSpan: pctSpan * 0.16 });
  const segCf = 1024;
  const cfStarts = _chunkStarts(T, segCf, 0.5);
  const cfWin = _hanningBlendWin(segCf);
  const accP = new Float32Array(T * 8);
  const wSumCf = new Float32Array(T);
  const f7Seg = new Float32Array(7 * 128 * segCf);
  const q3Seg = new Float32Array(3 * 96 * segCf);

  try {
    for (let si = 0; si < cfStarts.length; si++) {
      const st = cfStarts[si];
      const alen = Math.min(segCf, T - st);
      for (let t = 0; t < segCf; t++) {
        const ti = st + (t < alen ? t : alen - 1);
        for (let c = 0; c < 7; c++) {
          const src = (c * T + ti) * 128;
          const dstC = c * 128 * segCf;
          for (let f = 0; f < 128; f++) f7Seg[dstC + f * segCf + t] = accF7[src + f];
        }
        for (let c = 0; c < 3; c++) {
          const src = (c * T + ti) * 96;
          const dstC = c * 96 * segCf;
          for (let f = 0; f < 96; f++) q3Seg[dstC + f * segCf + t] = accQ3[src + f];
        }
      }
      const tF7 = new ort.Tensor('float32', f7Seg, [1, 7, 128, segCf]);
      const tQ3 = new ort.Tensor('float32', q3Seg, [1, 3, 96, segCf]);
      const res = await cfSess.run({ f7_bf_t: tF7, cqt3_bf_t: tQ3 });
      const pr = res.probs.data; // (1, segCf, 8)
      for (let t = 0; t < alen; t++) {
        let w = cfWin[t];
        if (st === 0 && (T <= segCf || t < (segCf >> 1))) w = 1.0;
        if (st + alen === T && T > segCf && t >= (alen >> 1)) w = 1.0;
        const ti = st + t;
        wSumCf[ti] += w;
        for (let c = 0; c < 8; c++) accP[ti * 8 + c] += pr[t * 8 + c] * w;
      }
      tF7.dispose?.();
      tQ3.dispose?.();
      res.probs.dispose?.();
      postProg(
        id, 'conformer',
        pctBase + pctSpan * (0.58 + 0.24 * ((si + 1) / cfStarts.length)),
        `Transcribiendo Pro Drums (${activeBackend.toUpperCase()} · ${si + 1}/${cfStarts.length})...`
      );
    }
  } finally {
    await releaseSession(cfSess, false);
  }

  for (let t = 0; t < T; t++) {
    const inv = 1.0 / Math.max(wSumCf[t], 1e-6);
    for (let c = 0; c < 8; c++) accP[t * 8 + c] *= inv;
  }

  // 3. Stage-2 DrumOnsetRefinerV11 (2-pass contextual refinement!)
  let finalProbs = accP;
  const refMeta = manifest.models?.drum_refiner;
  if (refMeta && T >= 16) {
    const prep = CHB_DSP.prepareRefinerCandidates(accP, accF7, accQ3, accE6, T, refMeta.cand_min_prob || 0.20);
    if (prep && prep.N > 0) {
      const refSess = await createSession('drum_refiner', { id, pctStart: pctBase + pctSpan * 0.82, pctSpan: pctSpan * 0.06 });
      try {
        const runRefPass = async (ctxFlat) => {
          const N = prep.N;
          const out = new Float32Array(N * 8);
          const bs = activeBackend === 'webgpu' ? 64 : 32;
          const mStride = 7 * 32 * 64, qStride = 6 * 32 * 96;
          for (let st = 0; st < N; st += bs) {
            const cnt = Math.min(bs, N - st);
            const tM = new ort.Tensor('float32', prep.melBatch.subarray(st * mStride, (st + cnt) * mStride), [cnt, 7, 32, 64]);
            const tQ = new ort.Tensor('float32', prep.cqtBatch.subarray(st * qStride, (st + cnt) * qStride), [cnt, 6, 32, 96]);
            const tC = new ort.Tensor('float32', ctxFlat.subarray(st * 108, (st + cnt) * 108), [cnt, 108]);
            const r = await refSess.run({ mel_p: tM, cqt_p: tQ, ctx: tC });
            out.set(r.probs.data, st * 8);
            tM.dispose?.(); tQ.dispose?.(); tC.dispose?.(); r.probs.dispose?.();
          }
          return out;
        };
        postProg(id, 'refiner', pctBase + pctSpan * 0.90, `Refinando toms y platillos (Pasada 1/2 · ${prep.N} golpes)...`);
        const ctx1 = CHB_DSP.buildRefinerContext(prep.cands, accE6, accP, prep.centroids, T, null);
        let pred = await runRefPass(ctx1.ctx);
        if (refMeta.two_pass !== false) {
          postProg(id, 'refiner', pctBase + pctSpan * 0.95, 'Refinando coherencia de fills (Pasada 2/2)...');
          const nbBlend = new Float32Array(prep.N * 8);
          for (let i = 0; i < nbBlend.length; i++) nbBlend[i] = 0.5 * ctx1.baseAt[i] + 0.5 * pred[i];
          const ctx2 = CHB_DSP.buildRefinerContext(prep.cands, accE6, accP, prep.centroids, T, nbBlend);
          pred = await runRefPass(ctx2.ctx);
        }
        const weights = refMeta.class_weights || [0.15, 0.15, 0.20, 0.45, 0.40, 0.45, 0.25, 0.50];
        finalProbs = CHB_DSP.spliceRefinedProbs(accP, prep.cands, pred, weights, T);
      } finally {
        await releaseSession(refSess, false);
      }
    }
  }

  const valThresholds = manifest.models?.drums_conformer?.val_thresholds || [0.53, 0.62, 0.50, 0.74, 0.71, 0.74, 0.65, 0.65];
  return { probs: finalProbs, T, dsEnvs: accE6, valThresholds };
}

async function runBassV1(bassMono44k, { id, pctBase, pctSpan }) {
  const { manifest, banks } = await ensureManifestAndBanks();
  const ort = self.ort;
  postProg(id, 'bass', pctBase, 'Extrayendo frecuencias de bajo (Bass IA)...');
  const { data: f3, T } = CHB_DSP.computeBassV1Features(bassMono44k, banks.bass_wide_mel, banks.bass_tight_mel);
  if (T < 16) return { probs27: new Float32Array(0), T: 0, onsetTh: 0.40 };

  const sess = await createSession('bass_v1', { id, pctStart: pctBase + pctSpan * 0.15, pctSpan: pctSpan * 0.20 });
  const seg = 1024;
  const starts = _chunkStarts(T, seg, 0.25);
  const win = _hanningBlendWin(seg);
  const acc = new Float32Array(T * 27);
  const wSum = new Float32Array(T);
  const segBuf = new Float32Array(3 * seg * 96);
  const strideSrc = T * 96;
  const strideDst = seg * 96;

  try {
    for (let si = 0; si < starts.length; si++) {
      const st = starts[si];
      const alen = Math.min(seg, T - st);
      for (let c = 0; c < 3; c++) {
        const sOff = c * strideSrc + st * 96;
        const dOff = c * strideDst;
        segBuf.set(f3.subarray(sOff, sOff + alen * 96), dOff);
        if (alen < seg) {
          const lastRow = f3.subarray(c * strideSrc + (st + alen - 1) * 96, c * strideSrc + (st + alen) * 96);
          for (let t = alen; t < seg; t++) segBuf.set(lastRow, dOff + t * 96);
        }
      }
      const inp = new ort.Tensor('float32', segBuf, [1, 3, seg, 96]);
      const res = await sess.run({ mel: inp });
      const pr = res.probs.data; // (1, seg, 27)
      for (let t = 0; t < alen; t++) {
        let w = win[t];
        if (st === 0 && (T <= seg || t < (seg >> 1))) w = 1.0;
        if (st + alen === T && T > seg && t >= (alen >> 1)) w = 1.0;
        const ti = st + t;
        wSum[ti] += w;
        for (let k = 0; k < 27; k++) acc[ti * 27 + k] += pr[t * 27 + k] * w;
      }
      inp.dispose?.();
      res.probs.dispose?.();
      postProg(
        id, 'bass',
        pctBase + pctSpan * (0.35 + 0.65 * ((si + 1) / starts.length)),
        `Transcribiendo Bajo IA (${activeBackend.toUpperCase()} · ${si + 1}/${starts.length})...`
      );
    }
  } finally {
    await releaseSession(sess, false);
  }

  for (let t = 0; t < T; t++) {
    const inv = 1.0 / Math.max(wSum[t], 1e-6);
    for (let k = 0; k < 27; k++) acc[t * 27 + k] *= inv;
  }
  return { probs27: acc, T, onsetTh: manifest.models?.bass_v1?.onset_th || 0.40 };
}

async function runGuitarWebGPU(mono44k, mono22k, { id, pctBase, pctSpan }) {
  const { manifest, banks } = await ensureManifestAndBanks();
  const ort = self.ort;
  if (!manifest.models?.guitar_v1 || !banks.guitar_fast_mel || !banks.guitar_cq) {
    throw new Error('Modelo de Guitarra IA WebGPU no disponible en el manifiesto.');
  }

  postProg(id, 'guitar_dsp', pctBase, 'Extrayendo frecuencias y armónicos de guitarra (Log-CQ 24-bin/oct)...');
  const { ch0, ch1, ch2, T } = CHB_DSP.computeGuitarAudioFeatures(mono44k, banks.guitar_fast_mel, banks.guitar_cq);
  if (T < 16) return { probs29: new Float32Array(0), T: 0, ch1Cq: ch1, onsetTh: 0.45 };

  // 1. Spotify Basic Pitch ONNX (225 KB) -> polyphonic pitch note & onset piano-rolls aligned to Log-CQ
  let bpNote128 = new Float32Array(T * 128);
  let bpOnset128 = new Float32Array(T * 128);
  if (manifest.models?.basic_pitch) {
    const bpSess = await createSession('basic_pitch', { id, pctStart: pctBase + pctSpan * 0.08, pctSpan: pctSpan * 0.06 });
    const bpw = CHB_DSP.prepareBasicPitchWindows(mono44k, mono22k);
    const { padded, origLen, nWin, winLen, hopSize, nOlapFrames } = bpw;
    const rawNote = new Float32Array(nWin * 172 * 88);
    const rawOnset = new Float32Array(nWin * 172 * 88);
    const batchSz = activeBackend === 'webgpu' ? 6 : 4;
    const winBuf = new Float32Array(batchSz * winLen);

    try {
      for (let st = 0; st < nWin; st += batchSz) {
        const cnt = Math.min(batchSz, nWin - st);
        for (let b = 0; b < cnt; b++) {
          const srcOff = (st + b) * hopSize;
          const avail = Math.min(winLen, Math.max(0, padded.length - srcOff));
          const dstOff = b * winLen;
          if (avail > 0) winBuf.set(padded.subarray(srcOff, srcOff + avail), dstOff);
          if (avail < winLen) winBuf.fill(0.0, dstOff + avail, dstOff + winLen);
        }
        const slice = cnt === batchSz ? winBuf : winBuf.subarray(0, cnt * winLen);
        const inp = new ort.Tensor('float32', slice, [cnt, winLen, 1]);
        const res = await bpSess.run({ 'serving_default_input_2:0': inp }, ['StatefulPartitionedCall:1', 'StatefulPartitionedCall:2']);
        rawNote.set(res['StatefulPartitionedCall:1'].data, st * 172 * 88);
        rawOnset.set(res['StatefulPartitionedCall:2'].data, st * 172 * 88);
        inp.dispose?.();
        res['StatefulPartitionedCall:1'].dispose?.();
        res['StatefulPartitionedCall:2'].dispose?.();
        postProg(
          id, 'guitar_bp',
          pctBase + pctSpan * (0.14 + 0.24 * (Math.min(nWin, st + cnt) / nWin)),
          `Analizando notas polifónicas de guitarra (${Math.min(nWin, st + cnt)}/${nWin})...`
        );
      }
    } finally {
      await releaseSession(bpSess, false);
    }
    const proj = CHB_DSP.projectBasicPitchTo128(rawNote, rawOnset, nWin, origLen, T, nOlapFrames);
    bpNote128 = proj.bpNote128;
    bpOnset128 = proj.bpOnset128;
  }

  // 2. GuitarWebGPU_V1 (16.3 MB FP16) — chunked 1024 frames, 25% overlap, Hanning blend
  const gSess = await createSession('guitar_v1', { id, pctStart: pctBase + pctSpan * 0.38, pctSpan: pctSpan * 0.16 });
  const seg = manifest.models.guitar_v1.seg_frames || 1024;
  const starts = _chunkStarts(T, seg, manifest.models.guitar_v1.overlap || 0.25);
  const win = _hanningBlendWin(seg);
  const acc = new Float32Array(T * 29);
  const wSum = new Float32Array(T);
  const segBuf = new Float32Array(5 * seg * 128);
  const chans = [ch0, ch1, ch2, bpNote128, bpOnset128];
  const strideDst = seg * 128;

  try {
    for (let si = 0; si < starts.length; si++) {
      const st = starts[si];
      const alen = Math.min(seg, T - st);
      for (let c = 0; c < 5; c++) {
        const src = chans[c];
        const dOff = c * strideDst;
        segBuf.set(src.subarray(st * 128, (st + alen) * 128), dOff);
        if (alen < seg) {
          const lastRow = src.subarray((st + alen - 1) * 128, (st + alen) * 128);
          for (let t = alen; t < seg; t++) segBuf.set(lastRow, dOff + t * 128);
        }
      }
      const inp = new ort.Tensor('float32', segBuf, [1, 5, seg, 128]);
      const res = await gSess.run({ mel: inp });
      const pr = res.probs.data; // (1, seg, 29)
      for (let t = 0; t < alen; t++) {
        let w = win[t];
        if (st === 0 && (T <= seg || t < (seg >> 1))) w = 1.0;
        if (st + alen === T && T > seg && t >= (alen >> 1)) w = 1.0;
        const ti = st + t;
        wSum[ti] += w;
        for (let k = 0; k < 29; k++) acc[ti * 29 + k] += pr[t * 29 + k] * w;
      }
      inp.dispose?.();
      res.probs.dispose?.();
      postProg(
        id, 'guitar',
        pctBase + pctSpan * (0.54 + 0.46 * ((si + 1) / starts.length)),
        `Transcribiendo Guitarra IA (${activeBackend.toUpperCase()} · ${si + 1}/${starts.length})...`
      );
    }
  } finally {
    await releaseSession(gSess, false);
  }

  for (let t = 0; t < T; t++) {
    const inv = 1.0 / Math.max(wSum[t], 1e-6);
    for (let k = 0; k < 29; k++) acc[t * 29 + k] *= inv;
  }
  return { probs29: acc, T, ch1Cq: ch1, bpNote128, onsetTh: Math.min(0.49, manifest.models.guitar_v1.onset_th || 0.48) };
}

/* =========================================================================
   Helpers: Parse existing community chart/MIDI clock & update song.ini
   ========================================================================= */
function parseCommunityClock(chartText, midBytes, delayMs = 0) {
  let res = 192, offset = (Number(delayMs) || 0) / 1000.0;
  const tempo = [];
  if (chartText) {
    const mRes = chartText.match(/Resolution\s*=\s*(\d+)/i);
    if (mRes) res = +mRes[1];
    const mOff = chartText.match(/Offset\s*=\s*([-\d.]+)/i);
    if (mOff) offset += parseFloat(mOff[1]) || 0;
    for (const m of chartText.matchAll(/^\s*(\d+)\s*=\s*B\s+(\d+)/gm)) {
      if (+m[2] > 0) tempo.push({ tick: +m[1], uspq: 6e10 / +m[2] });
    }
  } else if (midBytes) {
    const p = CHB.parseMidi(midBytes);
    res = p.div || 480;
    for (const tr of p.tracks) {
      for (const e of tr) {
        if (e.meta === 0x51 && e.data.length === 3) {
          tempo.push({ tick: e.t, uspq: (e.data[0] << 16) | (e.data[1] << 8) | e.data[2] });
        }
      }
    }
  }
  tempo.sort((a, b) => a.tick - b.tick);
  const list = tempo.length && tempo[0].tick === 0 ? tempo : [{ tick: 0, uspq: 500000 }, ...tempo];
  const segs = [];
  let sec = 0;
  for (let i = 0; i < list.length; i++) {
    segs.push({ tick: list[i].tick, sec, uspq: list[i].uspq });
    if (i + 1 < list.length) sec += ((list[i + 1].tick - list[i].tick) / res) * (list[i].uspq / 1e6);
  }
  const toTick = seconds => {
    const t = seconds - offset;
    let lo = 0, hi = segs.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (segs[m].sec <= t) lo = m; else hi = m - 1; }
    return Math.max(0, segs[lo].tick + ((t - segs[lo].sec) * 1e6 / segs[lo].uspq) * res);
  };
  const toSec = tick => {
    let lo = 0, hi = segs.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (segs[m].tick <= tick) lo = m; else hi = m - 1; }
    return offset + segs[lo].sec + ((tick - segs[lo].tick) / res) * (segs[lo].uspq / 1e6);
  };
  const bpms = list.map(x => 6e7 / x.uspq).sort((a, b) => a - b);
  const medBpm = bpms.length ? bpms[bpms.length >> 1] : 120.0;
  return { res, offset, medBpm, toTick, toSec, hasChartTempo: tempo.length > 0 };
}

function updateIniKey(iniText, key, val) {
  const nl = iniText.includes('\r\n') ? '\r\n' : '\n';
  const re = new RegExp(`^(\\s*${key}\\s*=).*$`, 'im');
  if (re.test(iniText)) return iniText.replace(re, `$1 ${val}`);
  return iniText.replace(/\s*$/, '') + nl + `${key} = ${val}` + nl;
}

function parseIniObject(iniText) {
  const obj = {};
  for (const line of String(iniText || '').replace(/^\uFEFF/, '').split(/\r?\n/)) {
    const m = line.match(/^\s*([a-z0-9_]+)\s*=\s*(.*)$/i);
    if (m) obj[m[1].trim().toLowerCase()] = m[2].trim();
  }
  return obj;
}

function parseChartFiveFretSection(chartText, sectionName) {
  const re = new RegExp(`\\[${sectionName}\\]\\s*\\{([\\s\\S]*?)\\}`, 'i');
  const m = chartText.match(re);
  if (!m) return null;
  const byTick = new Map();
  for (const row of m[1].matchAll(/^\s*(\d+)\s*=\s*N\s+(\d+)\s+(\d+)/gm)) {
    const tk = +row[1], ln = +row[2], len = +row[3];
    if (ln > 4 && ln !== 7) continue;
    if (!byTick.has(tk)) byTick.set(tk, { tick: tk, lanes: [], len: 0 });
    const entry = byTick.get(tk);
    if (!entry.lanes.includes(ln)) entry.lanes.push(ln);
    if (len > entry.len) entry.len = len;
  }
  return [...byTick.values()].sort((a, b) => a.tick - b.tick);
}

/* =========================================================================
   Pipeline A: Community Song Pro Drums + Bass + Guitar EMHX Injection
   ========================================================================= */
async function handleCommunityInject(msg) {
  const { id, drumsMono, mixMono, duration, files, options } = msg;
  const sensitivity = Number(options.sensitivity ?? 2);
  const includeEmhx = options.includeEmhx !== false;
  const guitarEmhx = options.guitarEmhx !== false;
  const addBass = options.addBass !== false;
  const isIsolated = !!options.hasDrumStem;
  const outputMode = options.outputMode || 'zip_full';
  const utf8 = new TextDecoder('utf-8'), enc = new TextEncoder();

  // Locate song.ini, notes.chart, notes.mid
  const fileMap = new Map();
  for (const f of files) fileMap.set(f.name.toLowerCase(), { name: f.name, data: new Uint8Array(f.data) });
  const iniEntry = fileMap.get('song.ini');
  let iniText = iniEntry ? utf8.decode(iniEntry.data) : `[song]\r\nname = ${options.folderLabel || 'Song'}\r\nartist = Unknown\r\n`;
  const iniObj = parseIniObject(iniText);
  const chartEntry = [...fileMap.values()].find(f => /\.chart$/i.test(f.name));
  const midEntry = [...fileMap.values()].find(f => /\.midi?$/i.test(f.name));
  const chartTextOrig = chartEntry ? utf8.decode(chartEntry.data).replace(/^\uFEFF/, '') : null;

  let clock = parseCommunityClock(chartTextOrig, midEntry?.data, iniObj.delay || 0);
  let tempoSource = clock.hasChartTempo ? (chartEntry ? 'notes.chart' : 'notes.mid') : 'Beat This! WebGPU';

  // If no existing chart/mid tempo map exists, run Beat This! WebGPU to build SyncTrack
  let beatResult = null;
  if (!clock.hasChartTempo) {
    beatResult = await runBeatThis(mixMono, duration, null, id, 4, 18);
    clock = {
      res: beatResult.clock.res,
      offset: 0,
      medBpm: beatResult.bpm,
      toTick: beatResult.clock.toTick,
      toSec: beatResult.clock.toSec,
      hasChartTempo: false,
    };
  }

  // 1. Run MelSplitDrumsV1 -> DrumsConformerV12 -> DrumOnsetRefinerV11
  const drStartPct = beatResult ? 22 : 5;
  const drSpanPct = addBass ? 58 : 82;
  const dr = await runMelSplitAndProDrums(drumsMono, { isIsolated, id, pctBase: drStartPct, pctSpan: drSpanPct });
  const hits = CHB_DSP.probsToDrumHits(dr.probs, dr.T, dr.valThresholds, { sensitivity, bpm: clock.medBpm, useDynamicGap: true, dsEnvs: dr.dsEnvs });
  const expertDrums = CHB_DSP.quantizeDrumHits(hits, clock.toTick, clock.toSec, { res: clock.res });
  const drumsEmhx = includeEmhx
    ? CHB_DSP.downchartProDrumsEMHX(expertDrums, { bpm: clock.medBpm, downbeatTick: 0, res: clock.res })
    : { expert: expertDrums, hard: [], medium: [], easy: [] };

  // 2. Optional AI Bass (or fill missing Bass EMH if Expert Bass already exists)
  let bassEmhx = null, bassAdded = false, bassNotesCount = 0;
  let bassEmhxAdded = [], bassEmhxCounts = {};
  if (addBass) {
    const existingExpBass = chartTextOrig ? parseChartFiveFretSection(chartTextOrig, 'ExpertDoubleBass') : null;
    if (existingExpBass && existingExpBass.length >= 10) {
      const fullB = CHB_DSP.downchartFiveFretEMHX(existingExpBass, { bpm: clock.medBpm, downbeatTick: 0, res: clock.res, isBass: true });
      bassEmhx = fullB;
      for (const [label, key] of [['Hard', 'hard'], ['Medium', 'medium'], ['Easy', 'easy']]) {
        if (!parseChartFiveFretSection(chartTextOrig, `${label}DoubleBass`)?.length && fullB[key].length) {
          bassEmhxAdded.push(key);
          bassEmhxCounts[key] = fullB[key].length;
        }
      }
    } else {
      const bRes = await runBassV1(mixMono, { id, pctBase: drStartPct + drSpanPct, pctSpan: 24 });
      const bExp = CHB_DSP.decodeBassV1Probs(bRes.probs27, bRes.T, clock.toTick, clock.toSec, {
        duration, sensitivity, res: clock.res, onsetTh: bRes.onsetTh,
      });
      if (bExp.length >= 8) {
        bassEmhx = CHB_DSP.downchartFiveFretEMHX(bExp, { bpm: clock.medBpm, downbeatTick: 0, res: clock.res, isBass: true });
        bassAdded = true;
        bassNotesCount = bassEmhx.expert.length;
      }
    }
  }

  postProg(id, 'packaging', 93, 'Inyectando pistas y empaquetando canción...');

  // 3. Patch notes.chart and/or notes.mid
  let guitarEmhxAdded = [], guitarEmhxCounts = {};
  const injectedTargets = [];
  const patchedFiles = new Map();

  if (chartEntry) {
    let txt = chartTextOrig;
    const drumDiffs = includeEmhx
      ? [['Expert', 'expert'], ['Hard', 'hard'], ['Medium', 'medium'], ['Easy', 'easy']]
      : [['Expert', 'expert']];
    for (const [label, key] of drumDiffs) {
      if (drumsEmhx[key]?.length) {
        txt = CHB_DSP.replaceOrAppendChartSection(txt, `${label}Drums`, CHB_DSP.formatDrumsChartSection(`${label}Drums`, drumsEmhx[key]));
      }
    }
    if (bassAdded && bassEmhx) {
      for (const [label, key] of [['Expert', 'expert'], ['Hard', 'hard'], ['Medium', 'medium'], ['Easy', 'easy']]) {
        if (bassEmhx[key]?.length) {
          txt = CHB_DSP.replaceOrAppendChartSection(txt, `${label}DoubleBass`, CHB_DSP.formatFiveFretChartSection(`${label}DoubleBass`, bassEmhx[key]));
        }
      }
    } else if (bassEmhxAdded.length && bassEmhx) {
      for (const [label, key] of [['Hard', 'hard'], ['Medium', 'medium'], ['Easy', 'easy']]) {
        if (bassEmhxAdded.includes(key) && bassEmhx[key]?.length) {
          txt = CHB_DSP.replaceOrAppendChartSection(txt, `${label}DoubleBass`, CHB_DSP.formatFiveFretChartSection(`${label}DoubleBass`, bassEmhx[key]));
        }
      }
    }
    if (guitarEmhx) {
      const expGtr = parseChartFiveFretSection(txt, 'ExpertSingle');
      if (expGtr && expGtr.length >= 10) {
        const gFull = CHB_DSP.downchartFiveFretEMHX(expGtr, { bpm: clock.medBpm, downbeatTick: 0, res: clock.res, isBass: false });
        for (const [label, key] of [['Hard', 'hard'], ['Medium', 'medium'], ['Easy', 'easy']]) {
          if (!parseChartFiveFretSection(txt, `${label}Single`)?.length && gFull[key].length) {
            txt = CHB_DSP.replaceOrAppendChartSection(txt, `${label}Single`, CHB_DSP.formatFiveFretChartSection(`${label}Single`, gFull[key]));
            guitarEmhxAdded.push(key);
            guitarEmhxCounts[key] = gFull[key].length;
          }
        }
      }
    }
    patchedFiles.set(chartEntry.name.toLowerCase(), { name: chartEntry.name, data: enc.encode(txt) });
    injectedTargets.push(chartEntry.name);
  }

  if (midEntry) {
    const m = CHB.parseMidi(midEntry.data);
    const latin = new TextDecoder('latin1');
    const trackNameOf = tr => {
      const n = tr.find(e => e.meta === 3);
      return n ? latin.decode(n.data).trim().toUpperCase() : '';
    };
    // Replace or append PART DRUMS
    m.tracks = m.tracks.filter(tr => trackNameOf(tr) !== 'PART DRUMS');
    m.tracks.push(CHB_DSP.buildMidiDrumTrackEvents(drumsEmhx, clock.res, includeEmhx));
    // Replace or append PART BASS if newly transcribed
    if (bassAdded && bassEmhx) {
      m.tracks = m.tracks.filter(tr => trackNameOf(tr) !== 'PART BASS');
      m.tracks.push(CHB_DSP.buildMidiFiveFretTrackEvents('PART BASS', bassEmhx, clock.res));
    }
    let midBytesOut = CHB.writeMidi(m);
    // Fill missing Guitar / Bass EMH on MIDI via CHB.reduceMidi if requested
    if (guitarEmhx || (addBass && !bassAdded)) {
      const rMid = CHB.reduceMidi(midBytesOut, ['E', 'M', 'H'], true, CHB.DEFAULT_KNOBS);
      if (rMid && rMid.added?.length) {
        midBytesOut = rMid.data;
        const mapK = { E: 'easy', M: 'medium', H: 'hard' };
        for (const tag of rMid.added) {
          const [dk, inst] = tag.split(':');
          if (inst === 'guitar' && mapK[dk] && !guitarEmhxAdded.includes(mapK[dk])) guitarEmhxAdded.push(mapK[dk]);
          if (inst === 'bass' && mapK[dk] && !bassEmhxAdded.includes(mapK[dk])) bassEmhxAdded.push(mapK[dk]);
        }
      }
    }
    patchedFiles.set(midEntry.name.toLowerCase(), { name: midEntry.name, data: midBytesOut });
    injectedTargets.push(midEntry.name);
  }

  if (!chartEntry && !midEntry) {
    const newChart = CHB_DSP.buildFullChartText({
      name: iniObj.name || options.folderLabel || 'Song',
      artist: iniObj.artist || 'Unknown',
      musicStream: options.mixFilename || 'song.ogg',
      clock: beatResult ? beatResult.clock : CHB_DSP.buildClockFromBeats([0, 0.5], 192, 4, 0),
      drumsEmhx,
      bassEmhx,
      guitarEmhx: null,
    });
    patchedFiles.set('notes.chart', { name: 'notes.chart', data: enc.encode(newChart) });
    injectedTargets.push('notes.chart');
  }

  const diffDrums = CHB_DSP.estimateDiffTier(expertDrums.length, duration);
  iniText = updateIniKey(iniText, 'pro_drums', 'True');
  iniText = updateIniKey(iniText, 'diff_drums', String(diffDrums));
  iniText = updateIniKey(iniText, 'diff_drums_real', String(diffDrums));
  if (bassAdded && bassEmhx) {
    iniText = updateIniKey(iniText, 'diff_bass', String(CHB_DSP.estimateDiffTier(bassEmhx.expert.length, duration)));
  }
  patchedFiles.set('song.ini', { name: 'song.ini', data: enc.encode(iniText) });

  // Package final bytes
  const artist = iniObj.artist || 'Unknown';
  const name = iniObj.name || options.folderLabel || 'Song';
  const safeBase = `${artist && artist !== 'Unknown' ? artist + ' - ' : ''}${name}`.replace(/[<>:"/\\|?*\u0000-\u001F]/g, '').trim() || 'song';
  let outBytes, filename;

  if (outputMode === 'zip_patch') {
    outBytes = CHB.makeZip([...patchedFiles.values()]);
    filename = `${safeBase} (Pro Drums patch).zip`;
  } else if (outputMode === 'sng') {
    const merged = new Map(fileMap);
    for (const [k, v] of patchedFiles.entries()) merged.set(k, v);
    const metaPairs = Object.entries(parseIniObject(iniText));
    const sngFiles = [...merged.entries()].filter(([k]) => k !== 'song.ini').map(([, v]) => v);
    outBytes = CHB.writeSng({ version: 1, meta: metaPairs, files: sngFiles });
    filename = `${safeBase}.sng`;
  } else {
    const merged = new Map(fileMap);
    for (const [k, v] of patchedFiles.entries()) merged.set(k, v);
    const folder = safeBase;
    outBytes = CHB.makeZip([...merged.values()].map(f => ({ name: `${folder}/${f.name}`, data: f.data })));
    filename = `${safeBase} (Pro Drums).zip`;
  }

  const cymbals = expertDrums.filter(([, , cym]) => cym).length;
  const toms = expertDrums.filter(([, ln, cym]) => !cym && ln >= 2).length;
  const summary = {
    filename,
    artist,
    name,
    drumHits: expertDrums.length,
    cymbals,
    toms,
    bpm: Math.round(clock.medBpm * 10) / 10,
    tempoSource,
    diffDrums,
    emhx: includeEmhx,
    injectedTargets,
    fromStems: isIsolated,
    guitarEmhxAdded,
    guitarEmhxCounts,
    bassAdded,
    bassNotes: bassNotesCount,
    bassEmhxAdded,
    bassEmhxCounts,
    engine: `webgpu (${activeBackend})`,
  };

  postProg(id, 'done', 100, 'Listo');
  self.postMessage({ type: 'result', id, bytes: outBytes.buffer, summary }, [outBytes.buffer]);
}

/* =========================================================================
   Pipeline B: Full Audio-to-Chart (Beat This! + Pro Drums + Neural Guitar + Bass)
   ========================================================================= */
function encodeMonoWav16(samples, sampleRate = 44100) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const wr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
  wr(0, 'RIFF'); dv.setUint32(4, 36 + n * 2, true); wr(8, 'WAVE');
  wr(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true); dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  wr(36, 'data'); dv.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = samples[i] < -1 ? -1 : samples[i] > 1 ? 1 : samples[i];
    dv.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Uint8Array(buf);
}

async function handleAudioToChart(msg) {
  const { id, mono44k, duration, audioBytes, audioName, options } = msg;
  const sensitivity = Number(options.sensitivity ?? 2);
  const includeDrums = options.drums !== false;
  const includeBass = options.bass !== false;
  const bpmOverride = options.bpmOverride ? Number(options.bpmOverride) : null;
  const artist = options.artist || 'Desconocido';
  const name = options.name || 'Sin título';
  const enc = new TextEncoder();

  // 1. Neural Beat This! tempo & downbeat grid
  const beatRes = await runBeatThis(mono44k, duration, bpmOverride, id, 3, 15);
  const clock = beatRes.clock;

  // 2. Pro Drums (MelSplitDrumsV1 -> DrumsConformerV12 -> DrumOnsetRefinerV11)
  let drumsEmhx = null, drumHitsCount = 0, cymbals = 0, toms = 0;
  if (includeDrums) {
    const dr = await runMelSplitAndProDrums(mono44k, {
      isIsolated: false, id, pctBase: 18, pctSpan: includeBass ? 36 : 46,
    });
    const hits = CHB_DSP.probsToDrumHits(dr.probs, dr.T, dr.valThresholds, { sensitivity, bpm: beatRes.bpm, useDynamicGap: true, dsEnvs: dr.dsEnvs });
    const expDrums = CHB_DSP.quantizeDrumHits(hits, clock.toTick, clock.toSec, { res: clock.res });
    drumsEmhx = CHB_DSP.downchartProDrumsEMHX(expDrums, { bpm: beatRes.bpm, downbeatTick: clock.downbeatTick, res: clock.res });
    drumHitsCount = expDrums.length;
    cymbals = expDrums.filter(([, , c]) => c).length;
    toms = expDrums.filter(([, l, c]) => !c && l >= 2).length;
  }

  // 3. Neural Bass V1
  let bassEmhx = null, bassCount = 0;
  if (includeBass) {
    const bStart = includeDrums ? 54 : 18;
    const bRes = await runBassV1(mono44k, { id, pctBase: bStart, pctSpan: 14 });
    const bExp = CHB_DSP.decodeBassV1Probs(bRes.probs27, bRes.T, clock.toTick, clock.toSec, {
      duration, sensitivity, res: clock.res, onsetTh: bRes.onsetTh,
    });
    if (bExp.length >= 6) {
      bassEmhx = CHB_DSP.downchartFiveFretEMHX(bExp, { bpm: beatRes.bpm, downbeatTick: clock.downbeatTick, res: clock.res, isBass: true });
      bassCount = bassEmhx.expert.length;
    }
  }

  // 4. Neural Guitar IA (Basic Pitch 225 KB + GuitarWebGPU_V1 16.3 MB + Viterbi/Riff-Lock/HOPO-TAP)
  const gStart = includeDrums ? (includeBass ? 68 : 64) : (includeBass ? 32 : 18);
  const gRes = await runGuitarWebGPU(mono44k, beatRes.mono22k, { id, pctBase: gStart, pctSpan: 94 - gStart });
  const gtrExp = CHB_DSP.decodeGuitarV9Probs(gRes.probs29, gRes.T, clock.toTick, clock.toSec, {
    ch1Cq: gRes.ch1Cq,
    bpNote128: gRes.bpNote128,
    duration,
    sensitivity,
    res: clock.res,
    downbeatTick: clock.downbeatTick,
    onsetTh: gRes.onsetTh,
  });
  const guitarEmhx = CHB_DSP.downchartFiveFretEMHX(gtrExp, { bpm: beatRes.bpm, downbeatTick: clock.downbeatTick, res: clock.res, isBass: false });

  // 5. Build .chart + .sng container
  postProg(id, 'packaging', 95, 'Empaquetando archivo .sng para Clone Hero...');
  const ext = ((audioName || 'song.ogg').match(/\.[^.]+$/) || ['.ogg'])[0].toLowerCase();
  const nativeExt = ['.ogg', '.opus', '.mp3', '.wav'].includes(ext);
  const audioEntryName = nativeExt ? ('song' + ext) : 'song.wav';
  const audioEntryData = nativeExt ? new Uint8Array(audioBytes) : encodeMonoWav16(mono44k, 44100);

  const chartText = CHB_DSP.buildFullChartText({
    name,
    artist,
    musicStream: audioEntryName,
    clock,
    drumsEmhx,
    bassEmhx,
    guitarEmhx,
    lyrics: options.lyricsPhrases || null,
  });

  const meta = [
    ['name', name],
    ['artist', artist],
    ['charter', 'CH AI Studio (WebGPU)'],
    ['song_length', String(Math.round(duration * 1000))],
    ['diff_guitar', String(CHB_DSP.estimateDiffTier(guitarEmhx.expert.length, duration))],
    ['diff_bass', bassEmhx ? String(CHB_DSP.estimateDiffTier(bassEmhx.expert.length, duration)) : '-1'],
    ['diff_drums', drumsEmhx ? String(CHB_DSP.estimateDiffTier(drumHitsCount, duration)) : '-1'],
    ['diff_drums_real', drumsEmhx ? String(CHB_DSP.estimateDiffTier(drumHitsCount, duration)) : '-1'],
    ['pro_drums', drumsEmhx ? 'True' : 'False'],
    ['preview_start_time', String(Math.round(Math.min(30000, duration * 250)))],
    ['delay', '0'],
  ];

  const sngFiles = [
    { name: 'notes.chart', data: enc.encode(chartText) },
    { name: audioEntryName, data: audioEntryData },
  ];
  if (options.bgMedia && options.bgMedia.data) {
    const tmp = { version: 1, meta, files: sngFiles };
    try { CHB.setBackground(tmp, { name: options.bgMedia.name, data: new Uint8Array(options.bgMedia.data) }); } catch (_) {}
  }

  const sngBytes = CHB.writeSng({ version: 1, meta, files: sngFiles });
  const filename = CHB.fileName({ artist, name });

  const summary = {
    filename,
    artist,
    name,
    bpm: Math.round(beatRes.bpm * 10) / 10,
    isClick: beatRes.isClick,
    timeSig: beatRes.timeSig,
    guitarNotes: guitarEmhx.expert.length,
    bassNotes: bassCount,
    drumHits: drumHitsCount,
    cymbals,
    toms,
    emhx: true,
    engine: `webgpu (${activeBackend})`,
  };
  postProg(id, 'done', 100, 'Listo');
  self.postMessage({ type: 'result', id, bytes: sngBytes.buffer, summary }, [sngBytes.buffer]);
}

/* =========================================================================
   Pipeline C: Enrich Search/Top .sng with Pro Drums (WebGPU)
   ========================================================================= */
async function handleEnrichDrums(msg) {
  const { id, drumsMono, duration, sngBytes, isIsolated = false, sensitivity = 2 } = msg;
  const sng = CHB.readSng(new Uint8Array(sngBytes));
  const dr = await runMelSplitAndProDrums(drumsMono, { isIsolated, id, pctBase: 5, pctSpan: 85 });
  const hits = CHB_DSP.probsToDrumHits(dr.probs, dr.T, dr.valThresholds, { sensitivity, bpm: 120, useDynamicGap: true, dsEnvs: dr.dsEnvs });
  CHB.addDrumTrack(sng, hits);
  const out = CHB.writeSng(sng);
  postProg(id, 'done', 100, 'Listo');
  self.postMessage({ type: 'result', id, bytes: out.buffer, summary: { drumHits: hits.length, engine: `webgpu (${activeBackend})` } }, [out.buffer]);
}

/* =========================================================================
   Worker Message Router
   ========================================================================= */
self.onmessage = async (ev) => {
  const msg = ev.data || {};
  const { type, id } = msg;
  try {
    if (msg.modelBaseUrl) modelBaseUrl = msg.modelBaseUrl;
    if (type === 'probe') {
      await ensureOrt();
      const cache = await getCacheStatus();
      self.postMessage({ type: 'probe_result', id, ok: true, backend: activeBackend, ...cache });
      return;
    }
    if (type === 'clear_cache') {
      await clearModelCache();
      self.postMessage({ type: 'clear_result', id, ok: true });
      return;
    }
    if (type === 'community_inject') {
      await handleCommunityInject(msg);
      return;
    }
    if (type === 'audio_to_chart') {
      await handleAudioToChart(msg);
      return;
    }
    if (type === 'enrich_drums') {
      await handleEnrichDrums(msg);
      return;
    }
    throw new Error('Unknown worker message type: ' + type);
  } catch (err) {
    self.postMessage({ type: 'error', id, error: err?.message || String(err) });
  }
};
