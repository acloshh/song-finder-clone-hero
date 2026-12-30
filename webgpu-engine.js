/* CH AI Studio — Main-Thread WebGPU Engine Bridge (`window.CHB_WEBGPU`).
   Decodes uploaded audio cleanly at 44.1 kHz via Web Audio API, mixes stems if present,
   and delegates all ONNX neural inference + packaging to `webgpu-worker.js` without freezing the UI. */
(function (root) {
  'use strict';

  const DEFAULT_MODEL_BASE = 'https://huggingface.co/datasets/santiagod912/chb-v12-checkpoints/resolve/main/webgpu';
  let worker = null;
  let reqSeq = 0;
  const pending = new Map();
  let probeState = { ready: false, probed: false, backend: 'unknown', cachedBytes: 0, cachedFiles: [] };

  function getModelBaseUrl() {
    try {
      const qs = new URLSearchParams(location.search).get('webgpu_models');
      if (qs) return qs.replace(/\/+$/, '');
    } catch (_) {}
    return DEFAULT_MODEL_BASE;
  }

  function ensureWorker() {
    if (worker) return worker;
    worker = new Worker('webgpu-worker.js');
    worker.onmessage = (ev) => {
      const msg = ev.data || {};
      const entry = pending.get(msg.id);
      if (!entry) return;
      if (msg.type === 'progress') {
        try { entry.onProgress(msg.message || '', (msg.pct || 0) / 100, msg); } catch (_) {}
        return;
      }
      pending.delete(msg.id);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.error || 'WebGPU worker error'));
      } else {
        entry.resolve(msg);
      }
    };
    worker.onerror = (err) => {
      const e = new Error(err?.message || 'WebGPU worker crashed');
      for (const [, entry] of pending) entry.reject(e);
      pending.clear();
      worker = null;
    };
    return worker;
  }

  function callWorker(payload, transfer = [], onProgress = () => {}) {
    return new Promise((resolve, reject) => {
      const id = ++reqSeq;
      pending.set(id, { resolve, reject, onProgress });
      const w = ensureWorker();
      w.postMessage({ ...payload, id, modelBaseUrl: getModelBaseUrl() }, transfer);
    });
  }

  /**
   * Decode any browser-supported audio file (MP3/OGG/OPUS/WAV/FLAC/M4A) into 44.1 kHz mono Float32Array.
   */
  async function decodeAudioToMono44k(arrayBuffer) {
    const AudioCtx = root.AudioContext || root.webkitAudioContext;
    if (!AudioCtx) throw new Error('Web Audio API no disponible en este navegador.');
    const ctx = new AudioCtx();
    try {
      // decodeAudioData detaches its input buffer in some browsers -> always slice a copy
      const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
      const sr = decoded.sampleRate;
      const len = decoded.length;
      const nCh = decoded.numberOfChannels;
      const mono = new Float32Array(len);
      for (let c = 0; c < nCh; c++) {
        const ch = decoded.getChannelData(c);
        for (let i = 0; i < len; i++) mono[i] += ch[i] / nCh;
      }
      const duration = decoded.duration;
      if (Math.abs(sr - 44100) < 1) {
        return { mono44k: mono, duration };
      }
      // High-quality native browser polyphase resampling via OfflineAudioContext
      try {
        const targetLen = Math.max(1, Math.round(duration * 44100));
        const off = new OfflineAudioContext(1, targetLen, 44100);
        const buf = off.createBuffer(1, len, sr);
        buf.copyToChannel(mono, 0);
        const src = off.createBufferSource();
        src.buffer = buf;
        src.connect(off.destination);
        src.start(0);
        const rendered = await off.startRendering();
        return { mono44k: rendered.getChannelData(0).slice(), duration };
      } catch (_) {
        // Fallback to pure-JS windowed-sinc resampler
        return { mono44k: root.CHB_DSP.resampleMono(mono, sr, 44100), duration };
      }
    } finally {
      try { await ctx.close(); } catch (_) {}
    }
  }

  function sumMonoArrays(arrays) {
    let maxLen = 0;
    for (const a of arrays) if (a.length > maxLen) maxLen = a.length;
    const out = new Float32Array(maxLen);
    for (const a of arrays) {
      for (let i = 0; i < a.length; i++) out[i] += a[i];
    }
    return out;
  }

  async function probe() {
    // Fast synchronous check for Worker + WebAssembly support
    if (typeof Worker === 'undefined' || typeof WebAssembly === 'undefined') {
      probeState = { ready: false, probed: true, backend: 'none', cachedBytes: 0, cachedFiles: [] };
      return probeState;
    }
    // Check WebGPU directly on main thread for instant status pill without blocking on CDN script
    let hasWebGPU = false;
    try {
      if (navigator.gpu) {
        const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (ad) hasWebGPU = true;
      }
    } catch (_) {}

    let cachedBytes = 0, cachedFiles = [];
    try {
      if (typeof caches !== 'undefined') {
        const cache = await caches.open('chb-webgpu-models-v1');
        const keys = await cache.keys();
        for (const req of keys) {
          const r = await cache.match(req);
          if (r) {
            const cl = Number(r.headers.get('content-length') || 0);
            if (cl > 0) cachedBytes += cl;
            else cachedBytes += (await r.clone().arrayBuffer()).byteLength;
            cachedFiles.push(req.url.split('/').pop());
          }
        }
      }
    } catch (_) {}

    probeState = {
      ready: true,
      probed: true,
      backend: hasWebGPU ? 'webgpu' : 'wasm',
      hasWebGPU,
      cachedBytes,
      cachedFiles,
    };
    return probeState;
  }

  function getStatus() {
    return probeState;
  }

  async function clearCache() {
    try {
      if (worker) await callWorker({ type: 'clear_cache' });
      else if (typeof caches !== 'undefined') await caches.delete('chb-webgpu-models-v1');
    } catch (_) {}
    probeState.cachedBytes = 0;
    probeState.cachedFiles = [];
    return { ok: true };
  }

  /**
   * Community Song Pro Drums + Bass + Guitar EMHX injection (100% client-side WebGPU).
   */
  async function runCommunityInject(cdFiles, options, onProgress = () => {}) {
    onProgress('Decodificando audio de la canción...', 0.02);
    const AUDIO_RE = /\.(ogg|opus|mp3|wav|flac|m4a)$/i;
    const DRUM_STEM_RE = /^drums(?:_[1-4])?\.(ogg|opus|mp3|wav|flac|m4a)$/i;
    const EXCLUDE_MIX_RE = /^(preview|crowd)\./i;

    const drumFiles = cdFiles.filter(f => DRUM_STEM_RE.test(f.name.split('/').pop()));
    const audioFiles = cdFiles.filter(f => AUDIO_RE.test(f.name.split('/').pop()) && !EXCLUDE_MIX_RE.test(f.name.split('/').pop()));
    if (!audioFiles.length) throw new Error('No se encontró ningún archivo de audio en la carpeta.');

    const decodedDrums = [];
    const decodedAll = [];
    let maxDur = 0;

    // Decode drum stems (if isolated stems exist)
    for (const f of drumFiles) {
      const ab = await f.arrayBuffer();
      const d = await decodeAudioToMono44k(ab);
      decodedDrums.push(d.mono44k);
      if (d.duration > maxDur) maxDur = d.duration;
    }

    // Decode mix (or bass stem if present!) for Bass V1 & Beat This!
    const bassStemFile = audioFiles.find(f => /^rhythm|bass\./i.test(f.name.split('/').pop()) && /^bass\./i.test(f.name.split('/').pop()));
    const songAudioFile = audioFiles.find(f => /^song\./i.test(f.name.split('/').pop()));
    let mixMono, drumsMono;

    if (drumFiles.length) {
      drumsMono = decodedDrums.length === 1 ? decodedDrums[0] : sumMonoArrays(decodedDrums);
      if (bassStemFile) {
        const d = await decodeAudioToMono44k(await bassStemFile.arrayBuffer());
        mixMono = d.mono44k;
        if (d.duration > maxDur) maxDur = d.duration;
      } else if (songAudioFile) {
        const d = await decodeAudioToMono44k(await songAudioFile.arrayBuffer());
        mixMono = d.mono44k;
        if (d.duration > maxDur) maxDur = d.duration;
      } else {
        mixMono = drumsMono.slice();
      }
    } else {
      const primary = songAudioFile || audioFiles[0];
      const d = await decodeAudioToMono44k(await primary.arrayBuffer());
      drumsMono = d.mono44k;
      mixMono = d.mono44k.slice();
      maxDur = d.duration;
    }

    // Pack all uploaded files for the worker (needed for full zip / sng output)
    const packedFiles = [];
    const transfers = [drumsMono.buffer, mixMono.buffer];
    for (const f of cdFiles) {
      const ab = await f.arrayBuffer();
      const baseName = f.name.split('/').pop();
      packedFiles.push({ name: baseName, data: ab });
      transfers.push(ab);
    }

    const res = await callWorker({
      type: 'community_inject',
      drumsMono,
      mixMono,
      duration: maxDur,
      files: packedFiles,
      options: {
        ...options,
        hasDrumStem: drumFiles.length > 0,
        mixFilename: (songAudioFile || audioFiles[0]).name.split('/').pop(),
      },
    }, transfers, onProgress);

    probe().catch(() => {});
    return { data: new Uint8Array(res.bytes), summary: res.summary };
  }

  /**
   * Full Audio-to-Chart (Beat This! + Pro Drums + Bass V1 + synced Guitar) 100% client-side WebGPU.
   */
  async function runAudioToChart(audioFile, options, onProgress = () => {}) {
    onProgress('Decodificando audio a 44.1 kHz...', 0.02);
    const rawAb = await audioFile.arrayBuffer();
    const { mono44k, duration } = await decodeAudioToMono44k(rawAb);

    const audioCopy = rawAb.slice(0);
    const transfers = [mono44k.buffer, audioCopy];
    let bgMedia = null;
    if (options.bgFile) {
      const bgAb = await options.bgFile.arrayBuffer();
      bgMedia = { name: options.bgFile.name, data: bgAb };
      transfers.push(bgAb);
    }

    const res = await callWorker({
      type: 'audio_to_chart',
      mono44k,
      duration,
      audioBytes: audioCopy,
      audioName: audioFile.name,
      options: {
        artist: options.artist,
        name: options.name,
        drums: options.drums !== false,
        bass: options.bass !== false,
        sensitivity: options.sensitivity ?? 2,
        bpmOverride: options.bpmOverride || null,
        lyricsPhrases: options.lyricsPhrases || null,
        bgMedia,
      },
    }, transfers, onProgress);

    probe().catch(() => {});
    return { bytes: new Uint8Array(res.bytes), summary: res.summary };
  }

  /**
   * Enrich an existing downloaded .sng with Pro Drums via WebGPU (used by Search/Top download toggle).
   */
  async function enrichSngWithDrums(sngBytes, onProgress = () => {}) {
    const sng = root.CHB.readSng(sngBytes);
    const AUDIO_RE = /\.(ogg|opus|mp3|wav)$/i;
    const audio = sng.files.find(f => /^drums\./i.test(f.name)) || sng.files.find(f => /^song\./i.test(f.name)) || sng.files.find(f => AUDIO_RE.test(f.name));
    if (!audio) return null;
    const ab = audio.data.buffer.slice(audio.data.byteOffset, audio.data.byteOffset + audio.data.byteLength);
    const { mono44k, duration } = await decodeAudioToMono44k(ab);
    const sngCopy = sngBytes.slice().buffer;
    const isIsolated = /^drums(?:_[1-4])?\./i.test(audio.name);
    const res = await callWorker({
      type: 'enrich_drums',
      drumsMono: mono44k,
      duration,
      sngBytes: sngCopy,
      isIsolated,
      sensitivity: 2,
    }, [mono44k.buffer, sngCopy], onProgress);
    return new Uint8Array(res.bytes);
  }

  root.CHB_WEBGPU = {
    probe,
    getStatus,
    clearCache,
    runCommunityInject,
    runAudioToChart,
    enrichSngWithDrums,
    decodeAudioToMono44k,
  };
})(typeof window !== 'undefined' ? window : globalThis);
