'use strict';
const { processSng, findSongs, nativeDiffs, fileName, summarize, INST_LABEL, FILES } = CHB;
const tr = (k, v) => (typeof I18N !== 'undefined' ? I18N.t(k, v) : k);

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const want = () => [['E', '#needE'], ['M', '#needM'], ['H', '#needH']].filter(([, s]) => $(s).checked).map(([k]) => k);
const store = {
  get(k, d) { try { const v = localStorage.getItem('chb-' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('chb-' + k, JSON.stringify(v)); } catch { } },
};

/* ---------- folder handling ---------- */
let dirHandle = null;
const canPickDir = 'showDirectoryPicker' in window;

function idb() {
  return new Promise((ok, ko) => { const r = indexedDB.open('ch-buscador', 1); r.onupgradeneeded = () => r.result.createObjectStore('kv'); r.onsuccess = () => ok(r.result); r.onerror = () => ko(r.error); });
}
async function kv(key, val) {
  try {
    const db = await idb();
    return await new Promise((ok, ko) => {
      const tx = db.transaction('kv', val === undefined ? 'readonly' : 'readwrite'), st = tx.objectStore('kv');
      const r = val === undefined ? st.get(key) : st.put(val, key);
      r.onsuccess = () => ok(r.result); r.onerror = () => ko(r.error);
    });
  } catch { return undefined; }
}
async function ensurePermission() {
  if (!dirHandle) return false;
  const o = { mode: 'readwrite' };
  if ((await dirHandle.queryPermission(o)) === 'granted') return true;
  return (await dirHandle.requestPermission(o)) === 'granted';
}
function showFolder() {
  $('#pickFolder').classList.toggle('hidden', !canPickDir);
  $('#clearFolder')?.classList.toggle('hidden', !canPickDir || !dirHandle);
  if (canPickDir) {
    const txt = dirHandle
      ? tr('prefs_folder_set', { name: esc(dirHandle.name) })
      : tr('prefs_folder_none');
    $('#folderLabel').innerHTML = txt;
    if ($('#folderDetail')) $('#folderDetail').innerHTML = txt;
    return;
  }
  $('#folderLabel').textContent = tr('prefs_folder_dl_short');
  if ($('#folderDetail')) $('#folderDetail').textContent = tr('prefs_folder_dl');
}
async function pickFolder() {
  if (!canPickDir) return false;
  try { dirHandle = await window.showDirectoryPicker({ id: 'ch-songs', mode: 'readwrite' }); await kv('dir', dirHandle); showFolder(); return true; }
  catch { return false; }
}
async function clearFolder() {
  dirHandle = null;
  await kv('dir', null);
  showFolder();
}
// Browsers allow one automatic download per user click; multi-song async queues emit links after the first.
let autoSaved = 0;
function triggerBrowserDownload(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
function deliver(name, blob, forceDirect = false) {
  if (forceDirect || !(autoSaved++)) {
    triggerBrowserDownload(name, blob);
    return null;
  }
  return { name, url: URL.createObjectURL(blob) };
}
const saveLink = l => `<a class="save-link" href="${l.url}" download="${esc(l.name)}">${esc(tr('btn_save'))}</a>`;

// returns { where, link }; with a link the file isn't saved until the person clicks it
async function saveSong(name, bytes, forceDirect = false) {
  if (dirHandle && await ensurePermission().catch(() => false)) {
    const fh = await dirHandle.getFileHandle(name, { create: true });
    const w = await fh.createWritable(); await w.write(bytes); await w.close();
    return { where: tr('q_saved_dir', { name: dirHandle.name }) };
  }
  const link = deliver(name, new Blob([bytes], { type: 'application/octet-stream' }), forceDirect);
  return link ? { where: tr('q_saved_link'), link } : { where: tr('q_saved_dl') };
}

/* ---------- download + generation ---------- */
// automatic calibrated defaults for generated levels
const knobs = { ...CHB.DEFAULT_KNOBS };
function savePrefs() { kv('prefs', { w: want(), all: $('#allInst').checked, lyrics: $('#addLyrics').checked, drums: $('#addDrums').checked }); }

/* ---------- extras: lyrics, drums and background ---------- */
const askedFor = {};        // md5 -> { lyrics, drums } requested from the preview for one song
const enrichedCache = new Map();
let bgMedia = null;         // { name, data } for all songs that have no image of their own
const songBg = {};          // md5 -> { name, data } chosen for one song
const KOFI_URL = 'https://ko-fi.com/acloshh';
// URL pública del motor IA serverless (Modal.com — cuota 2/usuario y 35/día)
const DEFAULT_CLOUD_API_URL = 'https://santitornau--ch-ai-studio-v12-web.us-east.modal.run';
const LOCAL_API_URL = 'http://127.0.0.1:8080';

let aiInfo = null;          // populated when Local or custom Cloud FastAPI backend is active
let aiBaseUrl = '';         // '' = same-origin, or 'http://127.0.0.1:8080' / custom URL
let webgpuInfo = null;      // populated when Browser WebGPU/WASM ONNX engine is available

function cleanApiUrl(u) { return String(u || '').trim().replace(/\/+$/, ''); }
function apiUrl(path) { return aiBaseUrl ? `${aiBaseUrl}${path}` : path; }

async function probeAiServer(base, timeoutMs = 2000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(`${base}/api/ai/status`, { signal: ctl.signal, cache: 'no-store' });
    clearTimeout(timer);
    if (!r.ok) return null;
    const info = await r.json();
    return (info && info.ready) ? info : null;
  } catch {
    clearTimeout(timer);
    return null;
  }
}

function renderWebGpuState(wg) {
  aiInfo = null;
  const isGpu = wg.backend === 'webgpu';
  const backendLabel = isGpu ? 'WebGPU' : 'WASM CPU';
  const cachedMb = (wg.cachedBytes || 0) / 1048576;
  const cacheStr = cachedMb >= 20
    ? tr('banner_webgpu_cache_ok', { mb: Math.round(cachedMb) })
    : tr('banner_webgpu_cache_dl');
  const wasmTip = isGpu ? '' : tr('banner_webgpu_wasm_tip');
  const vars = { backend: backendLabel, cache: cacheStr + wasmTip };
  const kofiHref = esc(KOFI_URL);

  const pill = $('#enginePill');
  if (pill) {
    pill.classList.remove('live', 'cloud', 'webgpu');
    pill.classList.add('webgpu');
    $('#enginePillText').textContent = isGpu ? tr('nav_engine_webgpu') : tr('nav_engine_wasm');
  }
  const lbox = $('#localStatusBox');
  if (lbox) {
    lbox.className = 'ai-banner cloud';
    $('#localStatusText').innerHTML = tr('loc_status_webgpu', vars);
  }
  $('#webgpuClearCacheBtn')?.classList.toggle('hidden', cachedMb < 5);

  const banner = $('#aiBanner');
  if (banner) {
    banner.className = 'ai-banner cloud';
    banner.innerHTML = `<span>${tr('banner_webgpu_ac', vars)}</span><span class="row" style="gap:8px"><a href="${kofiHref}" target="_blank" rel="noopener">☕ Ko-fi</a></span>`;
    banner.classList.remove('hidden');
  }
  const cdBanner = $('#cdAiBanner');
  if (cdBanner) {
    cdBanner.className = 'ai-banner cloud';
    cdBanner.innerHTML = `<span>${tr('banner_webgpu_cd', vars)}</span><span class="row" style="gap:8px"><a href="${kofiHref}" target="_blank" rel="noopener">☕ Ko-fi</a></span>`;
    cdBanner.classList.remove('hidden');
  }
  if ($('#cdBadge')) $('#cdBadge').textContent = tr('cd_badge_pill');
  if ($('#acModeBadge')) $('#acModeBadge').classList.add('hidden');
  $('#acAiOpts')?.classList.remove('hidden');
  $('#acStemsWrap')?.classList.add('hidden');
  $('#acStudioWrap')?.classList.add('hidden');
  $('#cdSaveStemWrap')?.classList.add('hidden');
  $('#acEngine')?.classList.add('hidden');
  $('#cdEngine')?.classList.add('hidden');
  $('#acAutochartCredit')?.classList.add('hidden');
  const useAiWrap = $('#acUseAiWrap');
  if (useAiWrap) {
    const inp = useAiWrap.querySelector('#acUseAi');
    if (inp) {
      const checked = inp.checked;
      useAiWrap.textContent = '';
      inp.checked = checked;
      useAiWrap.append(inp, ' ' + tr('ac_use_ai'));
    }
  }
  if ($('#addDrumsLabel')) $('#addDrumsLabel').textContent = tr('prefs_drums_ai');
}

function renderOfflineAiState() {
  if (webgpuInfo && webgpuInfo.ready) { renderWebGpuState(webgpuInfo); return; }
  aiInfo = null;
  const pill = $('#enginePill');
  if (pill) {
    pill.classList.remove('live', 'cloud', 'webgpu');
    $('#enginePillText').textContent = tr('nav_engine_offline');
  }
  const lbox = $('#localStatusBox');
  if (lbox) {
    lbox.className = 'ai-banner warn';
    $('#localStatusText').innerHTML = tr('loc_status_off');
  }
  $('#webgpuClearCacheBtn')?.classList.add('hidden');
  const banner = $('#aiBanner');
  if (banner) {
    banner.className = 'ai-banner warn';
    banner.innerHTML = `<span>${tr('banner_offline_ac')}</span><button type="button" class="chip" data-go-local="1">${esc(tr('banner_btn_local'))}</button>`;
    banner.classList.remove('hidden');
  }
  const cdBanner = $('#cdAiBanner');
  if (cdBanner) {
    cdBanner.className = 'ai-banner warn';
    cdBanner.innerHTML = `<span>${tr('banner_offline_cd')}</span><button type="button" class="chip" data-go-local="1">${esc(tr('banner_btn_local'))}</button>`;
    cdBanner.classList.remove('hidden');
  }
  $('#acAiOpts')?.classList.add('hidden');
  $('#acEngine')?.classList.add('hidden');
  $('#cdEngine')?.classList.add('hidden');
  $('#acAutochartCredit')?.classList.add('hidden');
  if ($('#acModeBadge')) { $('#acModeBadge').textContent = tr('ac_mode_browser'); $('#acModeBadge').classList.remove('hidden'); }
  if ($('#addDrumsLabel')) $('#addDrumsLabel').textContent = tr('prefs_drums');
}

function renderAiStatusUi(info) {
  if (!info || !info.ready) { renderOfflineAiState(); return; }
  const isCloud = !!(info.quota && info.quota.enabled);
  const q = info.quota || {};
  const kofiHref = esc(info.kofi_url || KOFI_URL);
  const vars = {
    gpu: esc(info.gpu || 'GPU'),
    remU: q.remaining_user ?? 0,
    limU: q.limit_user ?? 2,
    remG: q.remaining_global ?? 0,
    limG: q.limit_global ?? 35,
  };

  const pill = $('#enginePill');
  if (pill) {
    pill.classList.remove('live', 'cloud', 'webgpu');
    pill.classList.add(isCloud ? 'cloud' : 'live');
    $('#enginePillText').textContent = isCloud
      ? tr('nav_engine_cloud', { rem: vars.remU, lim: vars.limU })
      : tr('nav_engine_local');
  }

  const lbox = $('#localStatusBox');
  if (lbox) {
    lbox.className = isCloud ? 'ai-banner cloud' : 'ai-banner';
    $('#localStatusText').innerHTML = isCloud ? tr('loc_status_cloud', vars) : tr('loc_status_local', vars);
  }
  $('#webgpuClearCacheBtn')?.classList.toggle('hidden', !webgpuInfo || (webgpuInfo.cachedBytes || 0) < 5 * 1048576);

  const banner = $('#aiBanner');
  if (banner) {
    banner.className = isCloud ? 'ai-banner cloud' : 'ai-banner';
    banner.innerHTML = `<span>${isCloud ? tr('banner_cloud_ac', vars) : tr('banner_local_ac', vars)}</span><span class="row" style="gap:8px">${isCloud ? `<button type="button" class="chip" data-go-local="1">${esc(tr('banner_unlimited_btn'))}</button>` : ''}<a href="${kofiHref}" target="_blank" rel="noopener">☕ Ko-fi</a></span>`;
    banner.classList.remove('hidden');
  }
  const cdBanner = $('#cdAiBanner');
  if (cdBanner) {
    cdBanner.className = isCloud ? 'ai-banner cloud' : 'ai-banner';
    cdBanner.innerHTML = `<span>${isCloud ? tr('banner_cloud_cd', vars) : tr('banner_local_cd', vars)}</span><span class="row" style="gap:8px">${isCloud ? `<button type="button" class="chip" data-go-local="1">${esc(tr('banner_unlimited_btn'))}</button>` : ''}<a href="${kofiHref}" target="_blank" rel="noopener">☕ Ko-fi</a></span>`;
    cdBanner.classList.remove('hidden');
  }
  if ($('#cdBadge')) $('#cdBadge').textContent = tr('cd_badge_pill');
  if ($('#acModeBadge')) $('#acModeBadge').classList.add('hidden');
  $('#acAiOpts')?.classList.remove('hidden');
  $('#acStemsWrap')?.classList.remove('hidden');
  $('#cdSaveStemWrap')?.classList.remove('hidden');
  const hasF3 = !!(info.fretformer_v3 && info.fretformer_v3.available);
  const savedEng = store.get('ai-engine', 'fusion');
  const validEng = ['fusion', 'fretformer3', 'ch_local'].includes(savedEng) ? savedEng : 'fusion';
  for (const selId of ['#acEngine', '#cdEngine']) {
    const sel = $(selId);
    if (sel) {
      sel.classList.toggle('hidden', !hasF3);
      if (hasF3) sel.value = validEng;
    }
  }
  $('#acAutochartCredit')?.classList.toggle('hidden', !hasF3);
  if ($('#acStudioWrap')) $('#acStudioWrap').classList.toggle('hidden', !info.studio_mode_ready);
  const useAiWrap = $('#acUseAiWrap');
  if (useAiWrap) {
    const inp = useAiWrap.querySelector('#acUseAi');
    if (inp) {
      const checked = inp.checked;
      useAiWrap.textContent = '';
      inp.checked = checked;
      useAiWrap.append(inp, ' ' + tr('ac_use_ai'));
    }
  }
  if ($('#addDrumsLabel')) $('#addDrumsLabel').textContent = tr('prefs_drums_ai');
}

async function initAiStatus(explicitUrl = null) {
  const qsApi = cleanApiUrl(new URLSearchParams(location.search).get('api') || '');
  if (qsApi) store.set('ai-url', qsApi);
  const savedUrl = explicitUrl !== null ? cleanApiUrl(explicitUrl) : cleanApiUrl(store.get('ai-url', ''));
  if ($('#aiServerUrl') && explicitUrl === null) $('#aiServerUrl').value = savedUrl;

  // Probe Browser WebGPU/WASM availability in parallel (instant < 20ms)
  if (window.CHB_WEBGPU) {
    webgpuInfo = await window.CHB_WEBGPU.probe().catch(() => null);
  }

  const isLocalHost = /^(localhost|127\.0\.0\.1|0\.0\.0\.0)$/i.test(location.hostname);
  const candidates = [];
  if (explicitUrl) {
    candidates.push({ base: savedUrl, ms: 8000 });
  } else if (isLocalHost && location.protocol.startsWith('http')) {
    candidates.push({ base: '', ms: 1800 });
  } else {
    // Always check Local Python GPU (127.0.0.1:8080) FIRST so local PC users never get stuck on WebGPU/saved URL!
    candidates.push({ base: LOCAL_API_URL, ms: 1500 });
    candidates.push({ base: 'http://localhost:8080', ms: 1000 });
    if (savedUrl && savedUrl !== LOCAL_API_URL && savedUrl !== 'http://localhost:8080') {
      candidates.push({ base: savedUrl, ms: 6000 });
    }
    // Only probe cloud fallback if browser doesn't support WebGPU/WASM engine
    if ((!webgpuInfo || !webgpuInfo.ready) && DEFAULT_CLOUD_API_URL) {
      candidates.push({ base: cleanApiUrl(DEFAULT_CLOUD_API_URL), ms: 35000 });
    }
  }

  let found = null, foundBase = '';
  for (const c of candidates) {
    const res = await probeAiServer(c.base, c.ms);
    if (res) { found = res; foundBase = c.base; break; }
  }
  if (!found) {
    renderOfflineAiState();
    return null;
  }

  aiInfo = found;
  aiBaseUrl = foundBase;
  renderAiStatusUi(found);
  return found;
}

async function runAiJob(endpoint, formData, onProgress = () => { }, responseType = 'json') {
  const res = await fetch(apiUrl(endpoint), { method: 'POST', body: formData });
  if (!res.ok) {
    let msg = tr('err_ai_status', { status: res.status });
    let code = '';
    let quota = null;
    try {
      const j = await res.json();
      if (j && typeof j.detail === 'object' && j.detail !== null) {
        if (j.detail.message) msg = j.detail.message;
        if (j.detail.code) code = j.detail.code;
        if (j.detail.quota) quota = j.detail.quota;
      } else if (j && j.detail) {
        msg = String(j.detail);
      }
    } catch { }
    const err = new Error(msg);
    if (res.status === 429 || code === 'QUOTA_EXCEEDED') {
      err.code = 'QUOTA_EXCEEDED';
      err.quota = quota;
      initAiStatus().catch(() => { });
    }
    throw err;
  }
  const { job_id } = await res.json();
  for (;;) {
    await new Promise(r => setTimeout(r, 450));
    const st = await fetch(apiUrl(`/api/ai/jobs/${job_id}`), { cache: 'no-store' });
    if (!st.ok) throw new Error(tr('err_ai_lost'));
    const job = await st.json();
    onProgress(job.message || tr('ai_processing'), (job.pct || 0) / 100);
    if (job.status === 'error') {
      initAiStatus().catch(() => { });
      throw new Error(job.error || job.message || tr('err_ai_run'));
    }
    if (job.status === 'done') {
      const out = await fetch(apiUrl(`/api/ai/jobs/${job_id}/result`), { cache: 'no-store' });
      if (!out.ok) throw new Error(tr('err_ai_result'));
      const data = responseType === 'bytes' ? new Uint8Array(await out.arrayBuffer()) : await out.json();
      initAiStatus().catch(() => { });
      return { data, summary: job.summary || {} };
    }
  }
}

function extrasFlags(s) {
  const a = askedFor[s.md5] || {};
  return { lyrics: $('#addLyrics').checked || !!a.lyrics, drums: $('#addDrums').checked || !!a.drums };
}

// returns { bytes, extras: { lyrics: 'added'|'have'|'none', drums: 'added'|'stems'|'have'|'none' } }
async function enrichBytes(s, raw, flags, onStep = () => { }) {
  const extras = {};
  if (!flags.lyrics && !flags.drums) return { bytes: raw, extras };
  const sng = CHB.readSng(raw), meta = Object.fromEntries(sng.meta);
  let changed = false;
  if (flags.lyrics) {
    if (CHB.hasLyrics(sng)) extras.lyrics = 'have';
    else {
      onStep(tr('step_find_lyrics'));
      const duration = (+meta.song_length || s.song_length || 0) / 1000;
      const lines = await CHB.findLyrics({ artist: meta.artist || s.artist, name: meta.name || s.name, duration }).catch(() => null);
      const phrases = lines ? CHB.lrcToPhrases(lines, duration) : [];
      if (phrases.length && CHB.addLyrics(sng, phrases)) { extras.lyrics = 'added'; changed = true; } else extras.lyrics = 'none';
    }
  }
  if (flags.drums) {
    if (CHB.hasDrums(sng)) extras.drums = 'have';
    else if (aiInfo && aiInfo.ready) {
      onStep(tr('step_ai_drums'));
      try {
        const fd = new FormData();
        fd.append('file', new Blob([raw]), 'song.sng');
        fd.append('sensitivity', '2');
        const { data } = await runAiJob('/api/ai/drums', fd, msg => onStep(msg), 'json');
        if (data.hits && data.hits.length && CHB.addDrumTrack(sng, data.hits)) {
          extras.drums = data.fromStems ? 'stems' : 'added';
          changed = true;
        } else extras.drums = 'none';
      } catch { extras.drums = 'none'; }
    } else if (webgpuInfo && webgpuInfo.ready && window.CHB_WEBGPU) {
      onStep(tr('step_ai_drums'));
      try {
        const outBytes = await window.CHB_WEBGPU.enrichSngWithDrums(raw, msg => onStep(msg));
        if (outBytes) {
          const enriched = CHB.readSng(outBytes);
          sng.meta = enriched.meta; sng.files = enriched.files;
          extras.drums = 'added';
          changed = true;
        } else extras.drums = 'none';
      } catch { extras.drums = 'none'; }
    } else {
      onStep(tr('step_make_drums'));
      try { const r = await AutoChart.addDrums(sng); extras.drums = r.fromStems ? 'stems' : 'added'; changed = true; }
      catch { extras.drums = 'none'; }
    }
  }
  return { bytes: changed ? CHB.writeSng(sng) : raw, extras };
}

function enrichCached(s, raw, onStep) {
  const flags = extrasFlags(s), key = `${s.md5}|${+flags.lyrics}|${+flags.drums}`;
  if (!enrichedCache.has(key)) {
    const job = enrichBytes(s, raw, flags, onStep);
    job.catch(() => enrichedCache.delete(key));
    enrichedCache.set(key, job);
    while (enrichedCache.size > 3) enrichedCache.delete(enrichedCache.keys().next().value);
  }
  return enrichedCache.get(key);
}

async function prepareFrom(s, rawPromise, onStep) {
  const raw = await rawPromise;
  const { bytes: rich, extras } = await enrichCached(s, raw, onStep);
  const out = processSng(rich, want(), $('#allInst').checked, knobs);
  const added = [...out.added];
  if (extras.drums === 'added' || extras.drums === 'stems') added.push('X:drums');
  let bytes = out.bytes;
  const media = songBg[s.md5] || bgMedia;
  if (media) bytes = CHB.writeSng(CHB.setBackground(CHB.readSng(bytes), media));
  return { bytes, added, extras, hasLyrics: CHB.hasLyrics(CHB.readSng(bytes)) };
}

function extrasText(x) {
  const parts = [];
  if (x.lyrics === 'added') parts.push(tr('ex_lyr_added'));
  if (x.lyrics === 'none') parts.push(tr('ex_lyr_none'));
  if (x.drums === 'added') parts.push(tr('ex_drm_added'));
  if (x.drums === 'stems') parts.push(tr('ex_drm_stems'));
  if (x.drums === 'none') parts.push(tr('ex_drm_none'));
  return parts.join(' · ');
}

// md5 given: the image is only for that song; otherwise it's the one for all songs without their own
async function chooseBackground(file, md5) {
  if (!file) return;
  if (!/\.(png|jpe?g|mp4|avi|webm|vp8|ogv|mpeg)$/i.test(file.name)) { FX.toast(tr('q_bg_bad')); return; }
  const media = { name: file.name, data: new Uint8Array(await file.arrayBuffer()) };
  if (md5) { songBg[md5] = media; showSongBg(md5); } else { bgMedia = media; showBackground(); }
  if (file.size > 200 * 1048576) FX.toast(tr('q_bg_big'), 6000);
}
function showBackground() {
  $('#bgLabel').textContent = bgMedia ? bgMedia.name : tr('prefs_bg_none');
  $('#bgClear').classList.toggle('hidden', !bgMedia);
}
const bgButton = md5 => {
  if (songBg[md5]) return `<span class="song-bg" data-bg="${esc(md5)}"><button class="bg-btn on" title="${esc(tr('tip_chg_img'))}">🖼 ${esc(songBg[md5].name.slice(0, 18))}</button><button class="bg-x" title="${esc(tr('tip_rem_img'))}">✕</button></span>`;
  const info = infoLoaded[md5], has = info && (info.background || info.video);
  return `<span class="song-bg" data-bg="${esc(md5)}"><button class="bg-btn" title="${esc(has ? tr('tip_has_bg') : tr('tip_add_bg'))}">🖼 ${esc(has ? tr('btn_chg_img') : tr('btn_add_img'))}</button></span>`;
};
function showSongBg(md5) {
  for (const el of document.querySelectorAll(`[data-bg="${md5}"]`)) el.outerHTML = bgButton(md5);
  for (const el of document.querySelectorAll(`[data-info="${md5}"]`)) fillInfo(el);
}

/* ---------- what each song brings: read when its row comes into view ---------- */
const infoLoaded = {}, infoJobs = {}, infoWaiting = [];
let infoActive = 0;
function nextInfo() {
  while (infoActive < 4 && infoWaiting.length) {
    const md5 = infoWaiting.shift();
    infoActive++;
    CHB.peekSng(md5).then(i => { infoLoaded[md5] = i; }).catch(() => { infoLoaded[md5] = null; }).finally(() => {
      infoActive--; showSongBg(md5); nextInfo();
    });
  }
}
function fillInfo(el) {
  const md5 = el.dataset.info, i = infoLoaded[md5];
  if (i === undefined) { el.innerHTML = `<span class="ic wait">${esc(tr('info_checking'))}</span>`; return; }
  if (i === null) { el.innerHTML = ''; return; }
  const chip = (state, text, tip) => `<span class="ic ${state}" title="${esc(tip)}">${esc(text)}</span>`;
  const lyr = $('#addLyrics').checked, drm = $('#addDrums').checked;
  el.innerHTML = [
    i.lyrics ? chip('si', tr('info_has_lyr'), tr('info_has_lyr_tip')) : chip(lyr ? 'add' : 'no', tr(lyr ? 'info_add_lyr' : 'info_no_lyr'), tr(lyr ? 'info_add_lyr_tip' : 'info_no_lyr_tip')),
    songBg[md5] ? chip('add', tr('info_your_bg'), tr('info_your_bg_tip')) : i.background ? chip('si', tr('info_has_bg'), tr('info_has_bg_tip')) : chip('no', tr('info_no_bg'), tr('info_no_bg_tip')),
    i.video ? chip('si', tr('info_has_vid'), tr('info_has_vid_tip')) : chip('no', tr('info_no_vid'), tr('info_no_vid_tip')),
    i.album ? chip('si', tr('info_has_alb'), tr('info_has_alb_tip')) : chip('no', tr('info_no_alb'), tr('info_no_alb_tip')),
    i.drums ? chip('si', tr('info_has_drm'), tr('info_has_drm_tip')) : chip(drm ? 'add' : 'no', tr(drm ? 'info_add_drm' : 'info_no_drm'), tr(drm ? 'info_add_drm_tip' : 'info_no_drm_tip')),
  ].join('');
}
const infoObserver = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    infoObserver.unobserve(e.target);
    const md5 = e.target.dataset.info;
    if (!/^[0-9a-f]{32}$/.test(md5) || infoLoaded[md5] !== undefined || infoJobs[md5]) continue;
    infoJobs[md5] = true; infoWaiting.push(md5); nextInfo();
  }
}, { rootMargin: '300px' }) : null;
// rows just rendered: draw what is known and ask for the rest when they are seen
function watchInfo(root) {
  for (const el of root.querySelectorAll('[data-info]')) { fillInfo(el); if (infoObserver) infoObserver.observe(el); }
}

// the original file is cached, so the preview, the knobs and the download share one fetch
const raws = new Map();
function getRaw(s, onProgress) {
  if (!raws.has(s.md5)) {
    const job = CHB.fetchSng(s.md5, onProgress);
    job.catch(() => raws.delete(s.md5));
    raws.set(s.md5, job);
    while (raws.size > 3) raws.delete(raws.keys().next().value);
  }
  return raws.get(s.md5);
}
const prepare = (s, onProgress, onStep) => prepareFrom(s, getRaw(s, onProgress), onStep);

async function exportSong(s, getBytes = () => prepare(s)) {
  try {
    FX.toast(tr('q_export_prep'), 2000);
    const { bytes } = await getBytes();
    const { folder, bytes: zip } = CHB.sngToZip(bytes);
    const link = deliver(folder + '.zip', new Blob([zip], { type: 'application/zip' }), true);
    FX.toast(tr('q_export_ok', { link: link ? ' ' + saveLink(link) : '', folder: esc(folder) }), link ? 60000 : 9000);
  } catch (e) { FX.toast('✖ ' + esc(e.message)); }
}

/* ---------- download queue ---------- */
const queue = { jobs: [], done: 0, ok: 0, fail: 0, running: false, cur: 0 };
// Browser download works out of the box everywhere; if the user previously chose a Songs folder, keep using it.
async function folderReady() {
  if (dirHandle) await ensurePermission().catch(() => false);
  return true;
}

// must be called straight from a click
async function enqueue(songs) {
  const fresh = songs.filter(s => !queue.jobs.some(j => j.s.md5 === s.md5 && !j.finished));
  if (!fresh.length) return;
  autoSaved = 0;
  await folderReady();
  for (const s of fresh) queue.jobs.push({ s });
  for (const s of fresh) setStatus(s.md5, tr('q_in_queue'));
  for (const s of fresh) Analytics.track('download_song', { song: `${s.artist} - ${s.name}` });
  FX.pick();
  runQueue();
}

// without a folder (Firefox, Safari) several songs go out as a few .zip files instead of one download each
const ZIP_EVERY = 10;
let zipBatch = [], zipPart = 0;
function flushZip() {
  if (!zipBatch.length) return;
  zipPart++;
  const zip = CHB.makeZip(zipBatch.map(x => ({ name: x.name, data: x.bytes })));
  const zipName = `CH AI Studio - songs ${zipPart}.zip`;
  const link = deliver(zipName, new Blob([zip], { type: 'application/zip' }));
  for (const x of zipBatch) setStatus(x.md5, `${link ? tr('q_zip_in_link') : tr('q_zip_in_ok')} "${zipName}" · ${x.gen}`, 'ok', link);
  if (link) FX.toast(`${tr('q_zip_ready', { name: esc(zipName) })} ${saveLink(link)}`, 120000);
  zipBatch = [];
}

async function runQueue() {
  if (queue.running) return;
  queue.running = true;
  clearTimeout(queue.timer);
  // songs from an earlier run don't belong to this one
  queue.jobs = queue.jobs.filter(j => !j.finished); queue.done = queue.ok = queue.fail = 0;
  showQueue();
  if (dirHandle) await ensurePermission().catch(() => false);
  const batch = !dirHandle && queue.jobs.length > 1;
  const links = [];
  for (let j; (j = queue.jobs.find(x => !x.finished));) {
    const s = j.s; queue.cur = 0; showQueue(s);
    try {
      setStatus(s.md5, tr('q_downloading'));
      const { bytes, added, extras, hasLyrics } = await prepare(s, (a, b) => { queue.cur = b ? a / b : 0; showQueue(s); }, t => setStatus(s.md5, t));
      const g = CHB.sngDifficulties(bytes).guitar || [];
      const ok = want().every(k => g.includes(k));
      const levels = added.filter(a => a !== 'X:drums');
      const gen = [levels.length ? tr('q_created', { lv: summarize(levels) }) : tr('q_had_levels'), extrasText(extras), extras.lyrics === 'added' || extras.lyrics === 'none' ? '' : (hasLyrics ? tr('info_has_lyr') : tr('info_no_lyr'))].filter(Boolean).join(' · ');
      if (batch) {
        zipBatch.push({ md5: s.md5, name: fileName(s), bytes, gen });
        setStatus(s.md5, tr('q_packing'));
        if (zipBatch.length >= ZIP_EVERY) flushZip();
      } else {
        const { where, link } = await saveSong(fileName(s), bytes);
        setStatus(s.md5, `${link ? '' : '✔ '}${where} · ${gen}${ok ? '' : tr('q_warn_guitar')}`, ok ? 'ok' : 'err', link);
        if (link) { links.push({ s, link }); pendingSaves[link.url] = s; }
      }
      // a song waiting for its Guardar click counts when it's clicked
      if (!pendingSaves[statusOf[s.md5]?.link?.url]) Community.recordDownload(s);
      queue.ok++;
    } catch (e) { setStatus(s.md5, '✖ ' + e.message, 'err'); queue.fail++; }
    j.finished = true; queue.done++;
  }
  flushZip(); zipPart = 0;
  queue.running = false; showQueue();
  const n = queue.ok, f = queue.fail;
  const how = batch ? tr('q_how_batch') : tr('q_how_single');
  if (links.length) {
    // nothing is saved yet: say so, with the button at hand (also over the preview)
    FX.toast(links.map(x => `${tr('q_song_ready', { name: esc(x.s.name) })} ${saveLink(x.link)}`).join('<br>'), 120000);
  } else if (n) { FX.sparks(); FX.strum(); FX.toast(tr('q_rock_on', { n, word: tr(n === 1 ? 'q_song_one' : 'q_song_many'), fail: f ? tr('q_fail_suffix', { f }) : '', how }), batch ? 10000 : 6000); }
  else if (f) FX.toast(tr('q_fail_all', { what: f === 1 ? tr('q_fail_one') : tr('q_fail_many', { f }) }));
  queue.timer = setTimeout(() => { if (!queue.running) { queue.jobs = []; queue.done = queue.ok = queue.fail = 0; showQueue(); } }, 4000);
}

// the Guardar link is what really saves the file: only now it counts, and the status can say so
const pendingSaves = {};
document.addEventListener('click', e => {
  const a = e.target.closest('.save-link'); if (!a) return;
  const url = a.getAttribute('href'), s = pendingSaves[url];
  // the same file can have its button in the list and in a notice
  for (const same of document.querySelectorAll('.save-link')) {
    if (same.getAttribute('href') !== url) continue;
    same.textContent = tr('btn_saved'); same.classList.add('done');
    const toast = same.closest('.toast');
    // once everything in the notice is saved, it fades away
    if (toast && !toast.querySelector('.save-link:not(.done)')) FX.dismiss(toast, 900);
  }
  if (s) { Community.recordDownload(s); delete pendingSaves[url]; setStatus(s.md5, '✔ ' + tr('q_saved_dl'), 'ok'); FX.sparks(50); }
  setTimeout(() => URL.revokeObjectURL(url), 60000);
});
function showQueue(cur) {
  const box = $('#queue'), total = queue.jobs.length;
  box.classList.toggle('hidden', !total);
  if (!total) return;
  const frac = (queue.done + (queue.running ? queue.cur : 0)) / total;
  $('#qText').innerHTML = queue.running
    ? tr('q_bar_running', { i: queue.done + 1, total, cur: cur ? ' · ' + esc(cur.artist) + ' – ' + esc(cur.name) : '' })
    : tr('q_bar_done', { ok: queue.ok, total });
  $('#qBar').style.width = (frac * 100).toFixed(1) + '%';
}

/* ---------- search results ---------- */
let state = { args: null, limit: 20, items: [], sel: new Set(), done: false };
const statusOf = {};
const flames = s => {
  const d = s.diff_guitar >= 0 ? s.diff_guitar : s.diff_band;
  if (!(d >= 0)) return '';
  const n = Math.min(6, Math.max(0, d));
  const label = tr('flames_' + n);
  return `<span class="flames" title="${esc(tr('flames_tip', { n, label }))}">${'<i class="on">🔥</i>'.repeat(n)}${'<i>🔥</i>'.repeat(6 - n)}</span>`;
};

function songCard(s) {
  const w = want(), all = $('#allInst').checked;
  const nd = nativeDiffs(s);
  const badges = Object.entries(nd).map(([inst, set]) => {
    const gen = set.has('X') && (inst === 'guitar' || all);
    const ds = ['E', 'M', 'H', 'X'].map(k => {
      const cls = set.has(k) ? 'n' : (gen && w.includes(k) ? 'g' : '');
      const tip = tr('lv_' + k) + tr(cls === 'n' ? 'song_diff_native' : cls === 'g' ? 'song_diff_gen' : 'song_diff_none');
      return `<i class="d ${cls} lv-${k}" title="${esc(tip)}">${esc(tr('lv_' + k + '_short'))}</i>`;
    }).join('');
    return `<span class="inst"><span>${esc(tr('inst_' + inst) || INST_LABEL[inst] || inst)}</span>${ds}</span>`;
  }).join('');
  const mins = s.song_length ? `${Math.floor(s.song_length / 60000)}:${String(Math.floor(s.song_length / 1000) % 60).padStart(2, '0')}` : '';
  const art = s.albumArtMd5 ? `style="background-image:url('${FILES}${s.albumArtMd5}.jpg')"` : '';
  const st = statusOf[s.md5] || {};
  const meta = [s.genre && esc(s.genre), mins, s.charter && esc(tr('song_chart_by', { charter: s.charter }))].filter(Boolean).join(' · ');
  return `<div class="song ${state.sel.has(s.md5) ? 'sel' : ''}" data-md5="${s.md5}">
    <button class="art play" ${art} title="${esc(tr('btn_preview'))}"><span>▶</span></button>
    <div class="info"><div class="title">${esc(s.name)}</div>
      <div class="meta"><span class="artist">${esc(s.artist)}</span>${meta ? ' · ' + meta : ''}</div>
      <div class="badges">${flames(s)}${badges}</div><div class="info" data-info="${s.md5}"></div></div>
    <div class="actions">
      <label class="chk"><input type="checkbox" class="pick" ${state.sel.has(s.md5) ? 'checked' : ''}> ${esc(tr('btn_select'))}</label>
      <div class="row" style="gap:6px">${bgButton(s.md5)}<button class="pv-btn" title="${esc(tr('btn_preview'))}">${esc(tr('btn_view'))}</button><button class="dl">${esc(tr('btn_download'))}</button></div>
      <div class="status ${st.cls || ''}" id="st-${s.md5}">${statusHtml(s.md5)}</div>
    </div></div>`;
}

function render() {
  const box = $('#results');
  if (!state.items.length) box.innerHTML = state.args ? `<div class="empty">${esc(tr('search_empty'))}</div>` : '';
  else box.innerHTML = state.items.map(songCard).join('');
  watchInfo(box);
  $('#moreBtn').classList.toggle('hidden', !state.args || state.done);
  $('#shareSearch').classList.toggle('hidden', !state.args);
  $('#resultsHead').classList.toggle('hidden', !state.items.length);
  $('#resultsCount').textContent = state.items.length ? tr('search_n_results', { n: state.items.length }) : '';
  $('#batchBar').classList.toggle('hidden', !state.sel.size);
  $('#selCount').textContent = tr('search_n_selected', { n: state.sel.size });
}

function statusHtml(md5) {
  const st = statusOf[md5] || {};
  return esc(st.text || '') + (st.link ? ' ' + saveLink(st.link) : '');
}
function setStatus(md5, text, cls, link) {
  statusOf[md5] = { text, cls, link };
  for (const el of document.querySelectorAll(`[id="st-${md5}"]`)) { el.innerHTML = statusHtml(md5); el.className = 'status ' + (cls || ''); }
}

async function doSearch(args, limit, push = true) {
  const more = args === state.args && state.items.length;
  tab('search');
  if (more) $('#moreBtn').disabled = true;
  else $('#results').innerHTML = `<div class="empty loading">${esc(tr('search_loading'))}</div>`;
  const text = args.query || args.artist || args.genre;
  rememberSearch(text);
  if (push) { setUrl({ q: text, por: Object.keys(args)[0] }); Analytics.track('search', { search_term: text }); }
  try {
    const items = await findSongs({ ...args, want: want(), limit, onlyNative: $('#filter').value === 'native' });
    state = { args, limit, items, sel: more ? state.sel : new Set(), done: items.length < limit };
  } catch (e) { $('#results').innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  finally { $('#moreBtn').disabled = false; }
  render();
}

function openPreview(s) {
  setBackdrop(s);
  Analytics.track('preview', { song: `${s.artist} - ${s.name}` });
  Preview.open({
    song: s,
    fetchBytes: onProgress => prepare(s, onProgress),
    extra: (kind, onStep) => { (askedFor[s.md5] = askedFor[s.md5] || {})[kind] = true; return prepare(s, undefined, onStep); },
    background: async file => { await chooseBackground(file, s.md5); return prepare(s); },
    rating: Community.canRate(s.md5) ? { summary: () => Community.summary(s.md5), mine: level => Community.myVote(s.md5, level), rate: (level, stars) => Community.rate(s.md5, level, stars) } : null,
    onDownload: () => enqueue([s]),
    onExport: () => exportSong(s),
    preferDiff: want().includes('M') ? 'M' : want()[0],
  });
}

/* ---------- community: counter and most downloaded (this week / all time) ---------- */
let topSongs = [], topPeriod = 'week', topLoaded = false;
async function loadCommunity() {
  // Keep hero clean (community top downloads still load on demand in the Top tab)
}
function renderTop() {
  if (!topLoaded) return;
  if (!topSongs.length) {
    $('#topList').innerHTML = `<div class="empty">${esc(tr(topPeriod === 'week' ? 'top_empty_week' : 'top_empty_all'))}</div>`;
    return;
  }
  const loc = I18N.lang === 'es' ? 'es' : 'en';
  $('#topList').innerHTML = topSongs.map((s, i) => `
    <div class="prow" data-md5="${esc(s.md5)}">
      <span class="pn">${i + 1}</span>
      <span class="pt"><b>${esc(s.name)}</b><small>${esc(s.artist)} · ${Number(s.downloads).toLocaleString(loc)} ${esc(tr(s.downloads === 1 ? 'top_dl_one' : 'top_dl_many'))}</small><span class="info" data-info="${esc(s.md5)}"></span></span>
      <span class="row" style="gap:6px">${bgButton(s.md5)}<button class="pv-btn" title="${esc(tr('btn_preview'))}">▶</button><button class="dl">${esc(tr('btn_download'))}</button></span>
      <div class="status ${statusOf[s.md5]?.cls || ''}" id="st-${esc(s.md5)}">${statusHtml(s.md5)}</div>
    </div>`).join('');
  watchInfo($('#topList'));
}
async function loadTop(period = topPeriod) {
  topPeriod = period;
  topLoaded = false;
  $('#topPeriodWeek').classList.toggle('on', period === 'week');
  $('#topPeriodAll').classList.toggle('on', period === 'all');
  $('#topList').innerHTML = `<div class="empty loading">${esc(tr('top_loading'))}</div>`;
  const list = await Community.top(25, period);
  if (period !== topPeriod) return;   // the other tab was chosen meanwhile
  topSongs = (list || []).map(x => ({ md5: x.md5, artist: x.artist, name: x.name, downloads: x.downloads }));
  topLoaded = true;
  renderTop();
}

/* ---------- packs ---------- */
let currentPackId = null;
const packSongs = p => p.songs.map(x => ({ md5: x.m, artist: x.a, name: x.n }));
function renderPacks() {
  const groups = [...new Set(PACKS.map(p => p.group || 'Listas especiales'))];
  $('#packGrid').innerHTML = groups.map(g => `
    <h2 class="pack-group">${esc(I18N.packGroup(g))}</h2>
    <div class="packs">${PACKS.filter(p => (p.group || 'Listas especiales') === g).map(p => {
      const m = I18N.packMeta(p);
      return `
      <button class="pack" data-pack="${p.id}" style="--c1:${p.colors[0]};--c2:${p.colors[1]}">
        <span class="pack-emoji">${p.emoji}</span>
        <span class="pack-title">${esc(m.title)}</span>
        <span class="pack-desc">${esc(m.desc)}</span>
        <span class="pack-count">${esc(tr('pack_songs_count', { n: p.songs.length }))}</span>
      </button>`;
    }).join('')}</div>`).join('');
}
function openPack(id, push = true) {
  const p = PACKS.find(x => x.id === id);
  if (!p) return;
  currentPackId = id;
  const m = I18N.packMeta(p);
  tab('packs');
  if (push) setUrl({ pack: id });
  Analytics.track('pack_open', { pack: id });
  const songs = packSongs(p);
  $('#packGrid').classList.add('hidden');
  $('#packDetail').classList.remove('hidden');
  $('#packDetail').style.setProperty('--c1', p.colors[0]); $('#packDetail').style.setProperty('--c2', p.colors[1]);
  $('#packHead').innerHTML = `<span class="pack-emoji">${p.emoji}</span><div><h2>${esc(m.title)}</h2><p class="sub">${esc(m.desc)} · ${esc(tr('pack_songs_count', { n: songs.length }))}</p></div>`;
  $('#packList').innerHTML = songs.map((s, i) => `
    <div class="prow" data-md5="${s.md5}">
      <span class="pn">${i + 1}</span>
      <span class="pt"><b>${esc(s.name)}</b><small>${esc(s.artist)}</small><span class="info" data-info="${s.md5}"></span></span>
      <span class="row" style="gap:6px">${bgButton(s.md5)}<button class="pv-btn" title="${esc(tr('btn_preview'))}">▶</button></span>
      <div class="status ${statusOf[s.md5]?.cls || ''}" id="st-${s.md5}">${statusHtml(s.md5)}</div>
    </div>`).join('');
  watchInfo($('#packList'));
  $('#packDl').onclick = () => { Analytics.track('pack_download', { pack: id }); enqueue(songs); };
  $('#packShare').onclick = () => share({ pack: id }, tr('pack_share_title', { title: m.title }));
}
function closePack() { currentPackId = null; $('#packGrid').classList.remove('hidden'); $('#packDetail').classList.add('hidden'); setUrl({}); }

/* ---------- suggestions, recent searches, sharing ---------- */
const POPULAR = ['Metallica', 'Soda Stereo', 'Queen', 'AC/DC', 'Nirvana', "Guns N' Roses", 'Los Prisioneros', 'Mägo de Oz', 'Red Hot Chili Peppers', 'Selena'];
function rememberSearch(t) {
  if (!t) return;
  const r = store.get('recent', []).filter(x => x.toLowerCase() !== t.toLowerCase());
  r.unshift(t); store.set('recent', r.slice(0, 8)); renderSuggestions();
}
function renderSuggestions() {
  const recent = store.get('recent', []);
  $('#sugs').innerHTML = [...recent, ...POPULAR.filter(p => !recent.includes(p))].map(x => `<option value="${esc(x)}">`).join('');
  $('#chips').innerHTML = (recent.length ? `<span class="chips-l">${esc(tr('search_recent'))}</span>${recent.slice(0, 4).map(x => `<button class="chip" data-q="${esc(x)}">${esc(x)}</button>`).join('')}` : '')
    + `<span class="chips-l">${esc(tr('search_popular'))}</span>${POPULAR.slice(0, 7).map(x => `<button class="chip hot" data-q="${esc(x)}">${esc(x)}</button>`).join('')}`;
}
function setUrl(params) {
  const u = new URL(location.href);
  u.search = new URLSearchParams(Object.entries(params).filter(([, v]) => v)).toString();
  try { history.replaceState(null, '', u); } catch { }
}
async function share(params, title) {
  const u = new URL(location.href);
  u.search = new URLSearchParams(params).toString();
  const url = u.toString();
  if (location.protocol === 'file:') { FX.toast(tr('q_share_local')); return; }
  try {
    if (navigator.share && matchMedia('(pointer: coarse)').matches) await navigator.share({ title, url });
    else { await navigator.clipboard.writeText(url); FX.toast(tr('q_share_copied')); }
  } catch { prompt(tr('q_share_prompt'), url); }
}

/* ---------- backdrop from album art ---------- */
let bdTimer = 0;
function setBackdrop(s) {
  clearTimeout(bdTimer);
  bdTimer = setTimeout(() => {
    const url = s && s.albumArtMd5 ? `url('${FILES}${s.albumArtMd5}.jpg')` : 'none';
    document.body.style.setProperty('--bgart', url);
    document.body.classList.toggle('has-art', url !== 'none');
  }, 120);
}

/* ---------- library: fix and stats ---------- */
async function* walk(dir, path = '') {
  for await (const [name, h] of dir.entries()) {
    if (h.kind === 'directory') yield* walk(h, path + name + '/');
    else if (/\.sng$/i.test(name)) yield { dir, name, h, path: path + name };
  }
}
// the same library, read from a writable folder (Chrome, Edge) or from a read-only folder selection (Firefox, Safari)
async function* libraryEntries(files) {
  if (files) {
    for (const file of files) if (/\.sng$/i.test(file.name)) yield { path: file.webkitRelativePath || file.name, name: file.name, getFile: async () => file };
    return;
  }
  for await (const f of walk(dirHandle)) yield { path: f.path, name: f.name, getFile: () => f.h.getFile(), dir: f.dir, h: f.h };
}
async function fixLibrary(files) {
  const log = $('#libLog'); const say = t => { log.textContent += t + '\n'; log.scrollTop = log.scrollHeight; };
  if (!files) {
    if (!dirHandle && !(await pickFolder())) return;
    if (!(await ensurePermission())) { say(tr('lib_no_perm')); return; }
  }
  log.classList.remove('hidden'); log.textContent = ''; $('#fixLib').disabled = true;
  let n = 0, fixed = 0;
  for await (const f of libraryEntries(files)) {
    n++;
    try {
      const buf = new Uint8Array(await (await f.getFile()).arrayBuffer());
      const { bytes: rich, extras } = await enrichBytes({ md5: f.path, artist: '', name: '' }, buf, { lyrics: $('#addLyrics').checked, drums: $('#addDrums').checked }, t => say(`           ${f.path}: ${t}`));
      const { bytes, added } = processSng(rich, want(), $('#allInst').checked, knobs);
      const note = [added.length ? summarize(added) : '', extrasText(extras)].filter(Boolean).join(' · ');
      if (bytes === buf) { say(`OK         ${f.path}${note ? ' → ' + note : ''}`); continue; }
      if (f.h) {
        const bk = await f.dir.getFileHandle(f.name + '.original', { create: true });
        let w = await bk.createWritable(); await w.write(buf); await w.close();
        w = await f.h.createWritable(); await w.write(bytes); await w.close();
      } else {
        zipBatch.push({ md5: 'lib-' + n, name: f.path, bytes, gen: note });
        if (zipBatch.length >= ZIP_EVERY) flushZip();
      }
      fixed++; say(`UPDATED    ${f.path} → ${note}`);
    } catch (e) { say(`ERROR      ${f.path}: ${e.message}`); }
  }
  if (files) { flushZip(); zipPart = 0; }
  say(tr('lib_done_log', { n, fixed, zipNote: files && fixed ? tr('lib_done_zip') : '' }));
  $('#fixLib').disabled = false;
  if (fixed) { FX.sparks(); FX.strum(); }
}
// picks the library the right way for this browser, straight from the click
function runLibrary(action) {
  if (canPickDir) return action === 'fix' ? fixLibrary() : libraryStats();
  $('#libInput').dataset.action = action; $('#libInput').value = ''; $('#libInput').click();
}

// reads only the header and the chart of each .sng, so big libraries are fast
async function readLite(file) {
  const head = new Uint8Array(await file.slice(0, 262144).arrayBuffer());
  const { mask, meta, index } = CHB.readSngIndex(head);
  const chart = index.find(f => /\.(chart|midi?)$/i.test(f.name));
  if (!chart) return { meta, diffs: {} };
  const raw = new Uint8Array(await file.slice(chart.off, chart.off + chart.len).arrayBuffer());
  const mini = { meta: [], files: [{ name: chart.name, data: CHB.xorData(raw, mask) }] };
  return { meta, diffs: CHB.sngDifficulties(mini), lyrics: CHB.hasLyrics(mini) };
}
async function libraryStats(files) {
  if (!files) {
    if (!dirHandle && !(await pickFolder())) return;
    if (!(await ensurePermission())) return;
  }
  const out = $('#stats'); out.classList.remove('hidden');
  out.innerHTML = `<div class="empty loading">${esc(tr('lib_scanning'))}</div>`;
  $('#statsLib').disabled = true;
  const rows = []; let bytes = 0, n = 0;
  for await (const f of libraryEntries(files)) {
    try {
      const file = await f.getFile(); bytes += file.size;
      const { meta, diffs, lyrics } = await readLite(file);
      rows.push({ path: f.path, artist: meta.artist || '?', name: meta.name || f.name, genre: meta.genre || tr('lib_no_genre'), g: diffs.guitar || [], insts: Object.keys(diffs), lyrics: !!lyrics });
    } catch { rows.push({ path: f.path, artist: '?', name: f.name, genre: tr('lib_no_genre'), g: [], insts: [], bad: true }); }
    if (++n % 20 === 0) out.innerHTML = `<div class="empty loading">${esc(tr('lib_scanning_n', { n }))}</div>`;
  }
  $('#statsLib').disabled = false;
  if (!rows.length) { out.innerHTML = `<div class="empty">${esc(tr('lib_empty'))}</div>`; return; }
  const w = want();
  const full = rows.filter(r => w.every(k => r.g.includes(k)));
  const fixable = rows.filter(r => !w.every(k => r.g.includes(k)) && r.g.includes('X'));
  const count = key => Object.entries(rows.reduce((m, r) => (m[r[key]] = (m[r[key]] || 0) + 1, m), {})).sort((a, b) => b[1] - a[1]);
  const bars = (list, max) => list.slice(0, 8).map(([k, v]) => `<div class="bar-row"><span>${esc(k)}</span><div><i style="width:${(v / max * 100).toFixed(1)}%"></i></div><b>${v}</b></div>`).join('');
  const artists = count('artist'), genres = count('genre');
  const pct = Math.round(full.length / rows.length * 100);
  const lv = w.map(k => tr('lv_' + k)).join(', ');
  out.innerHTML = `
    <div class="tiles">
      <div class="tile"><b>${rows.length}</b><span>${esc(tr('lib_tile_songs'))}</span></div>
      <div class="tile"><b>${pct}%</b><span>${esc(tr('lib_tile_have', { lv }))}</span></div>
      <div class="tile"><b>${fixable.length}</b><span>${esc(tr('lib_tile_fixable'))}</span></div>
      <div class="tile"><b>${rows.filter(r => r.lyrics).length}</b><span>${esc(tr('lib_tile_lyrics'))}</span></div>
      <div class="tile"><b>${rows.filter(r => r.insts.includes('drums')).length}</b><span>${esc(tr('lib_tile_drums'))}</span></div>
      <div class="tile"><b>${(bytes / 1073741824).toFixed(2)} GB</b><span>${esc(tr('lib_tile_disk'))}</span></div>
    </div>
    <div class="meter"><i style="width:${pct}%"></i></div>
    <div class="cols">
      <div><h3>${esc(tr('lib_top_artists'))}</h3>${bars(artists, artists[0][1])}</div>
      <div><h3>${esc(tr('lib_top_genres'))}</h3>${bars(genres, genres[0][1])}</div>
    </div>
    ${fixable.length ? `<h3>${esc(tr('lib_missing_h', { n: fixable.length }))}</h3><div class="missing">${fixable.slice(0, 60).map(r => `<div><b>${esc(r.name)}</b> <small>${esc(r.artist)}</small> <span>${['E', 'M', 'H'].map(k => `<i class="d lv-${k} ${r.g.includes(k) ? 'n' : ''}">${esc(tr('lv_' + k + '_short'))}</i>`).join('')}</span></div>`).join('')}${fixable.length > 60 ? `<div class="sub">${esc(tr('lib_more_n', { n: fixable.length - 60 }))}</div>` : ''}</div>
      <p class="sub">${tr('lib_fix_hint')}</p>` : `<p class="sub">${esc(tr('lib_all_ok'))}</p>`}`;
}

/* ---------- create a chart from an audio file (experimental) ---------- */
let acFile = null, created = null;
function pickAudio(file) {
  if (!file) return;
  acFile = file;
  $('#drop').classList.add('has');
  $('#dropText').textContent = file.name;
  const base = file.name.replace(/\.[^.]+$/, '').replace(/_/g, ' ');
  const [a, ...rest] = base.split(' - ');
  if (rest.length) { $('#acArtist').value = a.trim(); $('#acName').value = rest.join(' - ').trim(); }
  else { $('#acName').value = base.trim(); }
  // a new song starts without the lyrics and image of the previous one
  $('#acLrc').value = ''; $('#acImage').value = ''; $('#acImageName').textContent = tr('ac_img');
  $('#acGo').disabled = false;
}
const createdLevels = onStep => prepareFrom(created.song, Promise.resolve(created.bytes), onStep);
async function createFromAudio() {
  if (!acFile) return;
  const artist = $('#acArtist').value.trim() || tr('ac_unknown'), name = $('#acName').value.trim() || tr('ac_untitled');
  $('#acGo').disabled = true; $('#acProg').classList.remove('hidden'); $('#acResult').classList.add('hidden');
  $('#acQuotaAlert')?.classList.add('hidden');
  const t0 = performance.now();
  try {
    const useServerAi = !!(aiInfo && aiInfo.ready && (!$('#acUseAi') || $('#acUseAi').checked));
    const useWebGpu = !!(!useServerAi && webgpuInfo && webgpuInfo.ready && window.CHB_WEBGPU && (!$('#acUseAi') || $('#acUseAi').checked));
    const sensVal = $('#acSens') ? $('#acSens').value : '2';
    let r;
    if (useServerAi) {
      const fd = new FormData();
      fd.append('file', acFile, acFile.name);
      fd.append('name', name);
      fd.append('artist', artist);
      fd.append('sensitivity', sensVal);
      fd.append('drums', $('#acDrums').checked ? 'true' : 'false');
      fd.append('guitar', 'true');
      fd.append('bass', (!$('#acBass') || $('#acBass').checked) ? 'true' : 'false');
      fd.append('include_stems', (!$('#acStems') || $('#acStems').checked) ? 'true' : 'false');
      fd.append('studio_mode', ($('#acStudio') && $('#acStudio').checked) ? 'true' : 'false');
      const acEng = ($('#acEngine') && !$('#acEngine').classList.contains('hidden')) ? $('#acEngine').value : 'ch_local';
      fd.append('ai_engine', acEng);
      if ($('#acBpm')?.value.trim()) fd.append('bpm', $('#acBpm').value.trim());
      const { data, summary } = await runAiJob('/api/ai/create', fd, (text, f) => {
        $('#acProgText').textContent = text;
        $('#acProgBar').style.width = Math.round(f * 100) + '%';
      }, 'bytes');
      r = {
        bytes: data,
        bpm: summary.bpm || 120,
        notes: summary.guitarNotes || summary.drumHits || 0,
        bassNotes: summary.bassNotes || 0,
        sections: summary.sections || 0,
        solos: summary.solos || 0,
        hopos: summary.hopos || 0,
        duration: summary.duration || 1,
        drumHits: summary.drumHits || 0,
        cymbals: summary.cymbals || 0,
        toms: summary.toms || 0,
        usedAi: true,
      };
    } else if (useWebGpu) {
      const { bytes, summary } = await window.CHB_WEBGPU.runAudioToChart(acFile, {
        name,
        artist,
        drums: $('#acDrums').checked,
        bass: !$('#acBass') || $('#acBass').checked,
        sensitivity: Number(sensVal),
        bpmOverride: $('#acBpm')?.value.trim() || null,
      }, (text, f) => {
        $('#acProgText').textContent = text;
        $('#acProgBar').style.width = Math.round(f * 100) + '%';
      });
      // Refresh cached model size badge after first download
      webgpuInfo = await window.CHB_WEBGPU.probe().catch(() => webgpuInfo);
      renderAiStatusUi(aiInfo);
      r = {
        bytes,
        bpm: summary.bpm || 120,
        notes: summary.guitarNotes || summary.drumHits || 0,
        bassNotes: summary.bassNotes || 0,
        sections: 0,
        solos: 0,
        hopos: 0,
        duration: Math.max(1, (CHB.readSng(bytes).meta.find(m => m[0] === 'song_length')?.[1] || 1000) / 1000),
        drumHits: summary.drumHits || 0,
        cymbals: summary.cymbals || 0,
        toms: summary.toms || 0,
        usedAi: true,
      };
    } else {
      r = await AutoChart.create(acFile, {
        name, artist, sensitivity: Number(sensVal), drums: $('#acDrums').checked,
        onProgress: (text, f) => { $('#acProgText').textContent = text; $('#acProgBar').style.width = (f * 100).toFixed(0) + '%'; },
      });
    }
    Analytics.track('chart_from_audio', { song: `${artist} - ${name}` });
    created = { ...r, song: { md5: 'local-' + Date.now(), artist, name } };
    const md5 = created.song.md5;
    const say = t => { $('#acProgText').textContent = t; };
    // lyrics pasted by hand win over the search
    const pasted = CHB.parseLrc($('#acLrc').value);
    if (pasted.length) {
      const sng = CHB.readSng(r.bytes);
      if (CHB.addLyrics(sng, CHB.lrcToPhrases(pasted, r.duration))) created.bytes = CHB.writeSng(sng);
    } else if ($('#acLyrics').checked) askedFor[md5] = { lyrics: true };
    if ($('#acImage').files[0]) await chooseBackground($('#acImage').files[0], md5);
    const done = await createdLevels(say);
    say(tr('ac_done'));
    const lyricText = pasted.length ? tr('t_lyr_pasted') : done.hasLyrics ? tr('t_lyr_ok') : $('#acLyrics').checked ? tr('t_lyr_no') : tr('t_lyr_off');
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    const drumTile = r.drumHits
      ? `<div class="tile"><b>${r.drumHits}</b><span>${esc(tr('t_drums_tile', { det: r.usedAi ? tr('t_drums_det', { cym: r.cymbals, toms: r.toms }) : '' }))}</span></div>`
      : '';
    const bassTile = r.bassNotes
      ? `<div class="tile"><b>${r.bassNotes}</b><span>${esc(tr('t_bass'))}</span></div>`
      : '';
    const secTile = r.sections
      ? `<div class="tile"><b>${r.sections}</b><span>${esc(tr('t_secs_tile', { solos: r.solos ? tr('t_secs_solos', { n: r.solos, pl: r.solos > 1 ? 's' : '' }) : '' }))}</span></div>`
      : '';
    $('#acTitle').textContent = `${artist} – ${name}`;
    $('#acTiles').innerHTML = `
      <div class="tile"><b>${Math.round(r.bpm)}</b><span>${esc(tr('t_bpm'))}</span></div>
      <div class="tile"><b>${r.notes}</b><span>${esc(tr('t_gtr'))}</span></div>
      ${bassTile}
      ${drumTile}
      ${secTile}
      <div class="tile"><b>${(r.notes / r.duration).toFixed(1)}</b><span>${esc(tr('t_nps'))}</span></div>
      <div class="tile"><b>${secs} s</b><span>${esc(tr('t_time'))}</span></div>
      <div class="tile"><b class="tile-small">${esc(lyricText)}</b><span>${esc(tr('t_lyr'))}</span></div>
      <div class="tile"><b class="tile-small">${songBg[md5] ? '✔ ' + esc(songBg[md5].name.slice(0, 20)) : esc(tr('t_bg_no'))}</b><span>${esc(tr('t_bg'))}</span></div>`;
    $('#acImageNow').innerHTML = bgButton(md5);
    $('#acResult').classList.remove('hidden');
    FX.sparks(60); FX.strum();
  } catch (e) {
    if (e && e.code === 'QUOTA_EXCEEDED' && $('#acQuotaAlert')) {
      $('#acProg').classList.add('hidden');
      $('#acQuotaMsg').textContent = e.message;
      $('#acQuotaAlert').classList.remove('hidden');
    } else {
      $('#acProgText').textContent = '✖ ' + (e.message || tr('ac_err_read'));
    }
  } finally { $('#acGo').disabled = false; }
}
function previewCreated() {
  if (!created) return;
  Preview.open({
    song: created.song,
    fetchBytes: () => createdLevels(),
    extra: (kind, onStep) => { (askedFor[created.song.md5] = askedFor[created.song.md5] || {})[kind] = true; return createdLevels(onStep); },
    background: async file => { await chooseBackground(file, created.song.md5); return createdLevels(); },
    onDownload: saveCreated,
    onExport: () => exportSong(created.song, () => createdLevels()),
    preferDiff: 'X',
  });
}
async function saveCreated() {
  if (!created) return;
  await folderReady();
  try {
    const { where, link } = await saveSong(fileName(created.song), (await createdLevels()).bytes, true);
    if (link) { FX.toast(`${tr('q_song_ready', { name: esc(created.song.name) })} ${saveLink(link)}`, 120000); return; }
    FX.sparks(); FX.strum();
    FX.toast(`<b>${I18N.lang === 'es' ? '¡Rock on! 🤘' : 'Rock on! 🤘'}</b> ${esc(created.song.name)} ${esc(where)}<br><small>${tr('q_how_single')}</small>`, 6000);
  } catch (e) { FX.toast('✖ ' + esc(e.message)); }
}

/* ---------- tabs ---------- */
function tab(name) {
  for (const t of ['search', 'top', 'packs', 'lib', 'audio', 'drums-add', 'local']) {
    $('#view-' + t)?.classList.toggle('hidden', t !== name);
    $('#tab-' + t)?.classList.toggle('on', t === name);
  }
  const hidePrefs = ['audio', 'drums-add', 'local'].includes(name);
  $('#globalPrefsCard')?.classList.toggle('hidden', hidePrefs);
}

/* ---------- local tutorial OS switcher & copy helpers ---------- */
let currentOsKey = 'win-cuda';
const LOCAL_OS_CMDS = {
  'win-cuda': {
    step1: `git clone https://github.com/acloshh/song-finder-clone-hero.git\ncd song-finder-clone-hero\npython -m venv ml/.venv\nml\\.venv\\Scripts\\Activate.ps1`,
    noteKey: 'loc_note_win',
    step2: `pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121\npip install "numpy>=1.26,<2.0" scipy librosa soundfile mido==1.3.3 pyloudnorm==0.2.0 soxr einops rotary-embedding-torch demucs\npip install onnxruntime fastapi "uvicorn[standard]" python-multipart "huggingface_hub>=0.25,<1.0" transformers==4.45.1 audio-separator==0.49.1 beat-this`,
    step4: `uvicorn ml.server:app --host 127.0.0.1 --port 8080`,
  },
  'linux-rocm': {
    step1: `git clone https://github.com/acloshh/song-finder-clone-hero.git\ncd song-finder-clone-hero\npython3 -m venv ml/.venv_rocm\nsource ml/.venv_rocm/bin/activate`,
    noteKey: 'loc_note_lin',
    step2: `pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/rocm6.2\npip install "numpy>=1.26,<2.0" scipy librosa soundfile mido==1.3.3 pyloudnorm==0.2.0 soxr einops rotary-embedding-torch demucs\npip install onnxruntime fastapi "uvicorn[standard]" python-multipart "huggingface_hub>=0.25,<1.0" transformers==4.45.1 audio-separator==0.49.1 beat-this`,
    step4: `bash ml/start_server_v11.sh --gpu`,
  },
  'cpu': {
    step1: `git clone https://github.com/acloshh/song-finder-clone-hero.git\ncd song-finder-clone-hero\npython -m venv ml/.venv\n# Windows: ml\\.venv\\Scripts\\Activate.ps1\n# Linux/Mac: source ml/.venv/bin/activate`,
    noteKey: 'loc_note_cpu',
    step2: `pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu\npip install "numpy>=1.26,<2.0" scipy librosa soundfile mido==1.3.3 pyloudnorm==0.2.0 soxr einops rotary-embedding-torch demucs\npip install onnxruntime fastapi "uvicorn[standard]" python-multipart "huggingface_hub>=0.25,<1.0" transformers==4.45.1 audio-separator==0.49.1 beat-this`,
    step4: `uvicorn ml.server:app --host 127.0.0.1 --port 8080`,
  },
};

function selectLocalOs(osKey) {
  currentOsKey = LOCAL_OS_CMDS[osKey] ? osKey : 'win-cuda';
  const cfg = LOCAL_OS_CMDS[currentOsKey];
  if ($('#cmdStep1')) $('#cmdStep1').textContent = cfg.step1;
  if ($('#step2Note')) $('#step2Note').innerHTML = tr(cfg.noteKey);
  if ($('#cmdStep2')) $('#cmdStep2').textContent = cfg.step2;
  if ($('#cmdStep4')) $('#cmdStep4').textContent = cfg.step4;
  for (const b of document.querySelectorAll('#osTabs button')) {
    b.classList.toggle('on', b.dataset.os === currentOsKey);
  }
}

/* ---------- inject Pro Drums IA into community Clone Hero song folder ---------- */
let cdFiles = [];
let cdFolderLabel = '';
let cdOutput = null; // { bytes, filename, outputMode, summary }

async function collectDroppedFiles(dataTransfer) {
  const out = [];
  const items = dataTransfer?.items ? [...dataTransfer.items] : [];
  if (items.length && typeof items[0].webkitGetAsEntry === 'function') {
    const readEntry = entry => new Promise(resolve => {
      if (!entry) return resolve();
      if (entry.isFile) {
        entry.file(f => { out.push(f); resolve(); }, () => resolve());
      } else if (entry.isDirectory) {
        if (!cdFolderLabel) cdFolderLabel = entry.name || '';
        const reader = entry.createReader();
        const readAll = () => reader.readEntries(async entries => {
          if (!entries.length) return resolve();
          for (const sub of entries) await readEntry(sub);
          readAll();
        }, () => resolve());
        readAll();
      } else resolve();
    });
    for (const it of items) {
      const entry = it.webkitGetAsEntry();
      if (entry) await readEntry(entry);
    }
    if (out.length) return out;
  }
  return [...(dataTransfer?.files || [])];
}

async function setCommunityFiles(rawFiles) {
  const list = [...rawFiles].filter(f => f && f.name && !f.name.startsWith('.'));
  if (!list.length) return;
  // Deduplicate by lowercase filename (prefer first folder level)
  const byName = new Map();
  let folderName = cdFolderLabel || '';
  for (const f of list) {
    const rel = (f.webkitRelativePath || '').replace(/\\/g, '/');
    if (!folderName && rel.includes('/')) folderName = rel.split('/')[0];
    const key = f.name.toLowerCase();
    if (!byName.has(key)) byName.set(key, f);
  }
  cdFiles = [...byName.values()];
  cdFolderLabel = folderName;
  cdOutput = null;
  $('#cdResult').classList.add('hidden');
  $('#cdClear').classList.remove('hidden');
  $('#cdDrop').classList.add('has');

  const audioRe = /\.(ogg|opus|mp3|wav|flac|m4a)$/i;
  const drumRe = /^drums(?:_[1-4])?\.[^.]+$/i;
  const exclRe = /^(crowd|preview)\b/i;

  const hasChart = byName.has('notes.chart');
  const hasMid = byName.has('notes.mid');
  const iniFile = byName.get('song.ini');
  const drumStems = cdFiles.filter(f => drumRe.test(f.name));
  const mixAudios = cdFiles.filter(f => audioRe.test(f.name) && !exclRe.test(f.name));

  let metaName = folderName || tr('cd_comm_song');
  let metaArtist = '';
  let delayMs = '';
  if (iniFile) {
    try {
      const txt = await iniFile.text();
      for (const line of txt.split(/\r?\n/)) {
        const m = line.match(/^\s*([a-z0-9_]+)\s*=\s*(.+)$/i);
        if (!m) continue;
        const k = m[1].toLowerCase(), v = m[2].trim();
        if (k === 'name' && v) metaName = v;
        if (k === 'artist' && v) metaArtist = v;
        if (k === 'delay' && v) delayMs = v;
      }
    } catch { }
  }

  let hasExistingDrums = false;
  let guitarDiffs = [];
  let bassDiffs = [];
  const inspectFile = byName.get('notes.chart') || byName.get('notes.mid');
  if (inspectFile) {
    try {
      const rawBytes = new Uint8Array(await inspectFile.arrayBuffer());
      const diffsMap = CHB.sngDifficulties({ meta: [], files: [{ name: inspectFile.name, data: rawBytes }] });
      if (diffsMap.drums && diffsMap.drums.length) hasExistingDrums = true;
      if (diffsMap.guitar && diffsMap.guitar.length) guitarDiffs = diffsMap.guitar;
      if (diffsMap.bass && diffsMap.bass.length) bassDiffs = diffsMap.bass;
    } catch { }
  }
  if ((!hasExistingDrums || !bassDiffs.length) && hasChart) {
    try {
      const txt = await byName.get('notes.chart').text();
      if (/\[ExpertDrums\]/i.test(txt)) hasExistingDrums = true;
      if (!bassDiffs.length && /\[ExpertDoubleBass\]/i.test(txt)) {
        bassDiffs = ['X'];
        if (/\[HardDoubleBass\]/i.test(txt)) bassDiffs.push('H');
        if (/\[MediumDoubleBass\]/i.test(txt)) bassDiffs.push('M');
        if (/\[EasyDoubleBass\]/i.test(txt)) bassDiffs.push('E');
      }
    } catch { }
  }

  const stripChTags = s => String(s || '').replace(/<\/?(?:color|b|i|size|material|quad)[^>]*>/gi, '').trim();
  const cleanName = stripChTags(metaName) || metaName;
  const cleanArtist = stripChTags(metaArtist) || metaArtist;

  $('#cdDropText').textContent = folderName
    ? tr('cd_folder_loaded', { folder: folderName, n: cdFiles.length })
    : tr('cd_files_loaded', { n: cdFiles.length });
  $('#cdMetaLine').textContent = cleanArtist ? `${cleanArtist} – ${cleanName}` : cleanName;

  const badges = [];
  if (hasMid) badges.push('<span class="ic si">✅ notes.mid</span>');
  if (hasChart) badges.push('<span class="ic si">✅ notes.chart</span>');
  if (!hasMid && !hasChart) badges.push(`<span class="ic add">${esc(tr('cd_badge_no_chart'))}</span>`);
  if (iniFile) badges.push(`<span class="ic si">✅ song.ini${delayMs && delayMs !== '0' ? ` (delay ${esc(delayMs)}ms)` : ''}</span>`);
  else badges.push(`<span class="ic add">${esc(tr('cd_badge_no_ini'))}</span>`);
  if (drumStems.length) badges.push(`<span class="ic si">${esc(tr('cd_badge_stem', { files: drumStems.map(f => f.name).join(', ') }))}</span>`);
  else if (mixAudios.length) badges.push(`<span class="ic si">${esc(tr('cd_badge_mix', { files: mixAudios.map(f => f.name).join(', ') }))}</span>`);
  else badges.push(`<span class="ic no">${esc(tr('cd_badge_no_audio'))}</span>`);
  if (hasExistingDrums) badges.push(`<span class="ic add">${esc(tr('cd_badge_replace'))}</span>`);
  if (guitarDiffs.includes('X')) {
    const missG = ['E', 'M', 'H'].filter(k => !guitarDiffs.includes(k));
    if (!missG.length) {
      badges.push(`<span class="ic si">${esc(tr('cd_badge_gtr_full'))}</span>`);
    } else if ($('#cdGuitarEmhx')?.checked) {
      if (missG.length === 3) badges.push(`<span class="ic add">${esc(tr('cd_badge_gtr_x_only'))}</span>`);
      else badges.push(`<span class="ic add">${esc(tr('cd_badge_gtr_missing', { missing: missG.map(k => tr('lv_' + k + '_short')).join('·') }))}</span>`);
    }
  }
  if ($('#cdAddBass')?.checked) {
    if (!bassDiffs.includes('X')) {
      badges.push(`<span class="ic add">${esc(tr('cd_badge_bass_none'))}</span>`);
    } else {
      const missB = ['E', 'M', 'H'].filter(k => !bassDiffs.includes(k));
      if (!missB.length) badges.push(`<span class="ic si">${esc(tr('cd_badge_bass_full'))}</span>`);
      else if (missB.length === 3) badges.push(`<span class="ic add">${esc(tr('cd_badge_bass_x_only'))}</span>`);
      else badges.push(`<span class="ic add">${esc(tr('cd_badge_bass_missing', { missing: missB.map(k => tr('lv_' + k + '_short')).join('·') }))}</span>`);
    }
  }

  $('#cdBadges').innerHTML = badges.join('');
  $('#cdFileList').textContent = tr('cd_files_list', { list: cdFiles.map(f => f.name).sort().join(' · ') });
  $('#cdSummary').classList.remove('hidden');
  $('#cdPreviewInput').classList.toggle('hidden', !(hasChart || hasMid));
  $('#cdGo').disabled = mixAudios.length === 0;
}

function clearCommunityFiles() {
  cdFiles = [];
  cdFolderLabel = '';
  cdOutput = null;
  $('#cdFolderInput').value = '';
  $('#cdFilesInput').value = '';
  $('#cdDrop').classList.remove('has');
  $('#cdDropText').textContent = tr('cd_drop');
  $('#cdSummary').classList.add('hidden');
  $('#cdResult').classList.add('hidden');
  $('#cdProg').classList.add('hidden');
  $('#cdPreviewInput').classList.add('hidden');
  $('#cdClear').classList.add('hidden');
  $('#cdGo').disabled = true;
}

async function runCommunityDrumsInject() {
  if (!cdFiles.length) return;
  $('#cdQuotaAlert')?.classList.add('hidden');
  const useServerAi = !!(aiInfo && aiInfo.ready);
  const useWebGpu = !!(!useServerAi && webgpuInfo && webgpuInfo.ready && window.CHB_WEBGPU);
  if (!useServerAi && !useWebGpu) {
    $('#cdProg').classList.remove('hidden');
    $('#cdProgText').textContent = tr('cd_need_ai');
    $('#cdProgBar').style.width = '0%';
    return;
  }
  $('#cdGo').disabled = true;
  $('#cdProg').classList.remove('hidden');
  $('#cdResult').classList.add('hidden');
  $('#cdProgText').textContent = useWebGpu ? 'Iniciando IA WebGPU en tu navegador…' : tr('cd_uploading');
  $('#cdProgBar').style.width = '4%';
  const t0 = performance.now();

  try {
    const outputMode = $('#cdOutputMode').value || 'zip_full';
    let data, summary;
    if (useServerAi) {
      const fd = new FormData();
      for (const f of cdFiles) fd.append('files', f, f.name);
      fd.append('sensitivity', $('#cdSens').value || '2');
      fd.append('include_emhx', $('#cdEmhx').checked ? 'true' : 'false');
      fd.append('guitar_emhx', (!$('#cdGuitarEmhx') || $('#cdGuitarEmhx').checked) ? 'true' : 'false');
      fd.append('add_bass', (!$('#cdAddBass') || $('#cdAddBass').checked) ? 'true' : 'false');
      fd.append('save_drums_stem', $('#cdSaveStem').checked ? 'true' : 'false');
      fd.append('output_mode', outputMode);
      fd.append('folder_label', cdFolderLabel || '');
      const cdEng = ($('#cdEngine') && !$('#cdEngine').classList.contains('hidden')) ? $('#cdEngine').value : 'ch_local';
      fd.append('ai_engine', cdEng);
      const res = await runAiJob('/api/ai/inject-drums', fd, (text, f) => {
        $('#cdProgText').textContent = text;
        $('#cdProgBar').style.width = Math.round(f * 100) + '%';
      }, 'bytes');
      data = res.data;
      summary = res.summary;
    } else {
      const res = await window.CHB_WEBGPU.runCommunityInject(cdFiles, {
        sensitivity: Number($('#cdSens').value || 2),
        includeEmhx: $('#cdEmhx').checked,
        guitarEmhx: !$('#cdGuitarEmhx') || $('#cdGuitarEmhx').checked,
        addBass: !$('#cdAddBass') || $('#cdAddBass').checked,
        outputMode,
        folderLabel: cdFolderLabel || '',
      }, (text, f) => {
        $('#cdProgText').textContent = text;
        $('#cdProgBar').style.width = Math.round(f * 100) + '%';
      });
      data = res.data;
      summary = res.summary;
      webgpuInfo = await window.CHB_WEBGPU.probe().catch(() => webgpuInfo);
      renderAiStatusUi(aiInfo);
    }

    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    const filename = summary.filename || (outputMode === 'sng' ? 'song_pro_drums.sng' : 'song_pro_drums.zip');
    cdOutput = { bytes: data, filename, outputMode, summary };

    const cleanTag = s => String(s || '').replace(/<\/?(?:color|b|i|size|material|quad)[^>]*>/gi, '').trim();
    const dispArtist = cleanTag(summary.artist);
    const dispName = cleanTag(summary.name) || tr('ac_untitled');
    $('#cdProgText').textContent = tr('cd_done_in', { s: secs });
    $('#cdProgBar').style.width = '100%';
    $('#cdResultTitle').textContent = `${dispArtist && dispArtist !== 'Unknown' ? dispArtist + ' – ' : ''}${dispName}`;
    const gtrAdded = Array.isArray(summary.guitarEmhxAdded) ? summary.guitarEmhxAdded : [];
    const gtrCounts = summary.guitarEmhxCounts || {};
    const gtrDiffLetter = { easy: tr('lv_E_short'), medium: tr('lv_M_short'), hard: tr('lv_H_short') };
    const gtrTile = gtrAdded.length
      ? `<div class="tile"><b>+${gtrAdded.map(d => esc(gtrDiffLetter[d] || d)).join('·')}</b><span>${esc(tr('cd_tile_gtr_emhx', { counts: gtrAdded.map(d => `${gtrDiffLetter[d] || d}:${gtrCounts[d] ?? 0}`).join(' · ') }))}</span></div>`
      : '';
    const bassAdded = !!summary.bassAdded;
    const bassEmhxAdded = Array.isArray(summary.bassEmhxAdded) ? summary.bassEmhxAdded : [];
    const bassEmhxCounts = summary.bassEmhxCounts || {};
    const bassTile = bassAdded
      ? `<div class="tile"><b>${summary.bassNotes || 0}</b><span>${esc(tr('cd_tile_bass_ai'))}</span></div>`
      : (bassEmhxAdded.length
        ? `<div class="tile"><b>+${bassEmhxAdded.map(d => esc(gtrDiffLetter[d] || d)).join('·')}</b><span>${esc(tr('cd_tile_bass_emhx', { counts: bassEmhxAdded.map(d => `${gtrDiffLetter[d] || d}:${bassEmhxCounts[d] ?? 0}`).join(' · ') }))}</span></div>`
        : '');
    $('#cdTiles').innerHTML = `
      <div class="tile"><b>${summary.drumHits || 0}</b><span>${esc(tr('cd_tile_hits', { cym: summary.cymbals || 0, toms: summary.toms || 0 }))}</span></div>
      ${bassTile}
      ${gtrTile}
      <div class="tile"><b>${Math.round(summary.bpm || 120)}</b><span>${esc(tr('cd_tile_bpm', { src: summary.tempoSource || 'chart' }))}</span></div>
      <div class="tile"><b>${summary.diffDrums ?? '-'}</b><span>${esc(tr('cd_tile_diff'))}</span></div>
      <div class="tile"><b>${summary.emhx ? 'E·M·H·X' : esc(tr('cd_only_x'))}</b><span>${esc((summary.injectedTargets || []).join(' + '))}</span></div>
      <div class="tile"><b>${secs}s</b><span>${esc(summary.fromStems ? tr('t_from_stem') : (useWebGpu ? tr('t_from_webgpu') : tr('t_from_ai')))}</span></div>`;
    $('#cdResultHint').textContent = outputMode === 'zip_patch'
      ? tr('cd_hint_patch')
      : outputMode === 'sng' ? tr('cd_hint_sng') : tr('cd_hint_full');
    $('#cdResult').classList.remove('hidden');
    FX.sparks(60); FX.strum();
  } catch (e) {
    if (e && e.code === 'QUOTA_EXCEEDED' && $('#cdQuotaAlert')) {
      $('#cdProg').classList.add('hidden');
      $('#cdQuotaMsg').textContent = e.message;
      $('#cdQuotaAlert').classList.remove('hidden');
    } else {
      $('#cdProgText').textContent = 'Error: ' + (e.message || e);
      $('#cdProgBar').style.width = '0%';
    }
  } finally {
    $('#cdGo').disabled = cdFiles.length === 0;
  }
}

function downloadCommunityResult() {
  if (!cdOutput) return;
  const mime = cdOutput.outputMode === 'sng' ? 'application/octet-stream' : 'application/zip';
  triggerBrowserDownload(cdOutput.filename, new Blob([cdOutput.bytes], { type: mime }));
}

function parseIniMeta(text) {
  const meta = [];
  for (const line of String(text || '').replace(/^\uFEFF/, '').split(/\r?\n/)) {
    const m = line.match(/^\s*([a-z0-9_]+)\s*=\s*(.*)$/i);
    if (m) meta.push([m[1].trim().toLowerCase(), m[2].trim()]);
  }
  return meta;
}

function buildSngFromEntries(entryMap) {
  const utf8 = new TextDecoder('utf-8');
  let meta = [];
  const files = [];
  for (const [low, f] of entryMap.entries()) {
    if (low === 'song.ini') meta = parseIniMeta(utf8.decode(f.data));
    else files.push(f);
  }
  return { meta, files };
}

async function buildCommunityPreviewSng() {
  if (!cdOutput) throw new Error(tr('cd_no_output'));
  if (cdOutput.outputMode === 'sng') return CHB.readSng(cdOutput.bytes);
  const entryMap = new Map();
  // For zip_patch, seed with the original uploaded folder files (audio + album art)
  if (cdOutput.outputMode === 'zip_patch') {
    for (const f of cdFiles) {
      const base = f.name.split('/').pop();
      entryMap.set(base.toLowerCase(), { name: base, data: new Uint8Array(await f.arrayBuffer()) });
    }
  }
  const zipFiles = await CHB.readZip(cdOutput.bytes);
  for (const zf of zipFiles) {
    const base = zf.name.replace(/\\/g, '/').split('/').pop();
    if (!base) continue;
    entryMap.set(base.toLowerCase(), { name: base, data: zf.data });
  }
  return buildSngFromEntries(entryMap);
}

async function exportCommunityMoonscraper() {
  if (!cdOutput) return;
  let zipBytes = cdOutput.bytes;
  let fname = cdOutput.filename;
  if (cdOutput.outputMode === 'sng') {
    const z = CHB.sngToZip(cdOutput.bytes);
    zipBytes = z.bytes;
    fname = z.folder + '.zip';
  } else if (cdOutput.outputMode === 'zip_patch') {
    const sng = await buildCommunityPreviewSng();
    const z = CHB.sngToZip(sng);
    zipBytes = z.bytes;
    fname = z.folder + ' (Pro Drums).zip';
  }
  triggerBrowserDownload(fname, new Blob([zipBytes], { type: 'application/zip' }));
}

function previewCommunityResult() {
  if (!cdOutput) return;
  const s = {
    md5: 'cd-' + Date.now(),
    artist: cdOutput.summary.artist || tr('ac_unknown'),
    name: cdOutput.summary.name || tr('ac_untitled'),
    local: true,
  };
  const added = cdOutput.summary.emhx
    ? ['E:drums', 'M:drums', 'H:drums', 'X:drums']
    : ['X:drums'];
  const gtrKeyMap = { easy: 'E:guitar', medium: 'M:guitar', hard: 'H:guitar' };
  for (const gd of (cdOutput.summary.guitarEmhxAdded || [])) {
    if (gtrKeyMap[gd]) added.push(gtrKeyMap[gd]);
  }
  Preview.open({
    song: s,
    fetchBytes: async () => ({ sng: await buildCommunityPreviewSng(), added }),
    onDownload: downloadCommunityResult,
    onExport: exportCommunityMoonscraper,
    preferInst: 'drums',
    preferDiff: 'X',
  });
}

function previewCommunityInput() {
  if (!cdFiles.length) return;
  const titleParts = ($('#cdMetaLine').textContent || '').split(' – ');
  const s = {
    md5: 'cd-in-' + Date.now(),
    artist: titleParts.length > 1 ? titleParts[0] : tr('ac_unknown'),
    name: titleParts.length > 1 ? titleParts.slice(1).join(' – ') : (titleParts[0] || cdFolderLabel || tr('ac_untitled')),
    local: true,
  };
  Preview.open({
    song: s,
    fetchBytes: async () => {
      const map = new Map();
      for (const f of cdFiles) {
        const base = f.name.split('/').pop();
        map.set(base.toLowerCase(), { name: base, data: new Uint8Array(await f.arrayBuffer()) });
      }
      return { sng: buildSngFromEntries(map), added: [] };
    },
    preferInst: 'drums',
    preferDiff: 'X',
  });
}

/* ---------- events ---------- */
$('#pickFolder').onclick = pickFolder;
$('#clearFolder')?.addEventListener('click', clearFolder);
$('#searchForm').onsubmit = e => {
  e.preventDefault();
  const q = $('#q').value.trim(); if (!q) return;
  FX.pick();
  doSearch({ [$('#mode').value]: q }, +$('#limit').value);
};
$('#chips').onclick = e => { const q = e.target.dataset.q; if (!q) return; $('#q').value = q; $('#searchForm').requestSubmit(); };
$('#moreBtn').onclick = () => doSearch(state.args, state.limit + 20, false);
$('#filter').onchange = () => { if (state.args) doSearch({ ...state.args }, state.limit, false); };
$('#shareSearch').onclick = () => { const a = state.args; const [por, q] = Object.entries(a)[0]; share({ q, por }, tr('search_share_title', { q })); };
for (const id of ['#needE', '#needM', '#needH', '#allInst', '#addLyrics', '#addDrums']) $(id).onchange = () => { render(); for (const el of document.querySelectorAll('[data-info]')) fillInfo(el); savePrefs(); };
// the image button of any song row shares one file picker
let bgTarget = null;
document.addEventListener('click', e => {
  const box = e.target.closest('.song-bg'); if (!box) return;
  const md5 = box.dataset.bg;
  if (e.target.closest('.bg-x')) { delete songBg[md5]; showSongBg(md5); return; }
  if (e.target.closest('.bg-btn')) { bgTarget = md5; $('#songBgFile').click(); }
});
$('#songBgFile').onchange = e => { chooseBackground(e.target.files[0], bgTarget); e.target.value = ''; };
$('#bgFile').onchange = e => { chooseBackground(e.target.files[0]); e.target.value = ''; };
$('#bgClear').onclick = () => { bgMedia = null; showBackground(); };
$('#libInput').onchange = e => {
  const files = [...e.target.files];
  if (e.target.dataset.action === 'fix') fixLibrary(files); else libraryStats(files);
};

$('#results').onclick = e => {
  const card = e.target.closest('.song'); if (!card) return;
  const s = state.items.find(x => x.md5 === card.dataset.md5);
  if (e.target.closest('.dl')) enqueue([s]);
  if (e.target.closest('.play, .pv-btn')) openPreview(s);
  if (e.target.classList.contains('pick')) { e.target.checked ? state.sel.add(s.md5) : state.sel.delete(s.md5); render(); }
};
$('#results').addEventListener('mouseover', e => {
  const card = e.target.closest('.song'); if (!card) return;
  setBackdrop(state.items.find(x => x.md5 === card.dataset.md5));
});
$('#topList').onclick = e => {
  const row = e.target.closest('.prow'); if (!row) return;
  const s = topSongs.find(x => x.md5 === row.dataset.md5); if (!s) return;
  if (e.target.closest('.dl')) enqueue([s]);
  if (e.target.closest('.pv-btn')) openPreview(s);
};
$('#dlSel').onclick = () => { enqueue(state.items.filter(s => state.sel.has(s.md5))); state.sel.clear(); render(); };

$('#packGrid').onclick = e => { const b = e.target.closest('.pack'); if (b) { FX.pick(); openPack(b.dataset.pack); } };
$('#packBack').onclick = closePack;
$('#packList').onclick = e => {
  const row = e.target.closest('.prow'); if (!row || !e.target.closest('.pv-btn')) return;
  const p = PACKS.find(x => x.songs.some(s => s.m === row.dataset.md5));
  const s = p && packSongs(p).find(x => x.md5 === row.dataset.md5);
  if (s) openPreview(s);
};

$('#tab-search').onclick = () => { tab('search'); };
$('#tab-packs').onclick = () => { tab('packs'); };
$('#tab-lib').onclick = () => tab('lib');
$('#tab-audio').onclick = () => tab('audio');
$('#tab-drums-add').onclick = () => tab('drums-add');
$('#tab-local').onclick = () => tab('local');
$('#enginePill')?.addEventListener('click', () => { tab('local'); window.scrollTo({ top: 0, behavior: 'smooth' }); });
$('#heroGoAudio')?.addEventListener('click', () => { tab('audio'); $('#view-audio')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); });
$('#heroGoDrums')?.addEventListener('click', () => { tab('drums-add'); $('#view-drums-add')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); });
$('#heroGoLocal')?.addEventListener('click', () => { tab('local'); $('#view-local')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); });
$('#footLocalLink')?.addEventListener('click', e => { e.preventDefault(); tab('local'); $('#view-local')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); });
document.addEventListener('click', e => {
  const goAudio = e.target.closest('[data-go-audio]');
  if (goAudio) { tab('audio'); $('#view-audio')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); return; }
  const goLoc = e.target.closest('[data-go-local]');
  if (goLoc) { tab('local'); $('#view-local')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); return; }
  const cp = e.target.closest('[data-copy]');
  if (cp) {
    const pre = document.getElementById(cp.dataset.copy);
    if (pre && navigator.clipboard) {
      navigator.clipboard.writeText(pre.textContent).then(() => {
        cp.textContent = tr('loc_copied');
        cp.classList.add('ok');
        setTimeout(() => { cp.textContent = tr('loc_copy'); cp.classList.remove('ok'); }, 1800);
      }).catch(() => { });
    }
  }
});
$('#osTabs')?.addEventListener('click', e => {
  const btn = e.target.closest('button[data-os]');
  if (btn) selectLocalOs(btn.dataset.os);
});
$('#langBtn')?.addEventListener('click', () => I18N.toggle());
$('#aiServerSave')?.addEventListener('click', async () => {
  const val = cleanApiUrl($('#aiServerUrl')?.value || '');
  store.set('ai-url', val);
  const ok = await initAiStatus(val);
  FX.toast(ok ? tr('t_toast_ok', { gpu: esc(ok.gpu) }) : tr('t_toast_no'));
});
$('#aiServerReset')?.addEventListener('click', async () => {
  store.set('ai-url', '');
  if ($('#aiServerUrl')) $('#aiServerUrl').value = '';
  const ok = await initAiStatus('');
  FX.toast(ok ? tr('t_toast_ok', { gpu: esc(ok.gpu) }) : tr('t_toast_auto'));
});
$('#localRetestBtn')?.addEventListener('click', async () => {
  const ok = await initAiStatus();
  FX.toast(ok ? tr('t_toast_ok', { gpu: esc(ok.gpu) }) : tr('t_toast_no'));
});
$('#webgpuClearCacheBtn')?.addEventListener('click', async () => {
  if (!window.CHB_WEBGPU) return;
  await window.CHB_WEBGPU.clearCache();
  webgpuInfo = await window.CHB_WEBGPU.probe().catch(() => webgpuInfo);
  renderAiStatusUi(aiInfo);
  FX.toast(tr('loc_cache_cleared'));
});
$('#localTestStep4')?.addEventListener('click', async () => {
  const msg = $('#localStep4Msg');
  if (msg) msg.textContent = tr('loc_testing');
  const ok = await initAiStatus(LOCAL_API_URL);
  if (ok) {
    store.set('ai-url', LOCAL_API_URL);
    if ($('#aiServerUrl')) $('#aiServerUrl').value = LOCAL_API_URL;
    if (msg) msg.innerHTML = `<b style="color:var(--ok)">${esc(tr('loc_test_ok', { gpu: ok.gpu }))}</b>`;
    FX.sparks(40);
  } else {
    if (msg) msg.innerHTML = `<span style="color:var(--warn)">${esc(tr('loc_test_fail'))}</span>`;
  }
});
$('#cdPickFolder').onclick = () => $('#cdFolderInput').click();
$('#cdPickFiles').onclick = () => $('#cdFilesInput').click();
$('#cdPreviewInput').onclick = previewCommunityInput;
$('#cdClear').onclick = clearCommunityFiles;
$('#cdFolderInput').onchange = e => { cdFolderLabel = ''; setCommunityFiles(e.target.files); };
$('#cdFilesInput').onchange = e => { cdFolderLabel = ''; setCommunityFiles(e.target.files); };
$('#cdDrop').addEventListener('dragover', e => { e.preventDefault(); $('#cdDrop').classList.add('over'); });
$('#cdDrop').addEventListener('dragleave', () => $('#cdDrop').classList.remove('over'));
$('#cdDrop').addEventListener('drop', async e => {
  e.preventDefault();
  $('#cdDrop').classList.remove('over');
  cdFolderLabel = '';
  const files = await collectDroppedFiles(e.dataTransfer);
  await setCommunityFiles(files);
});
$('#cdGo').onclick = runCommunityDrumsInject;
for (const selId of ['#acEngine', '#cdEngine']) {
  $(selId)?.addEventListener('change', e => {
    const val = e.target.value;
    store.set('ai-engine', val);
    if ($('#acEngine') && $('#acEngine').value !== val) $('#acEngine').value = val;
    if ($('#cdEngine') && $('#cdEngine').value !== val) $('#cdEngine').value = val;
  });
}
$('#cdGuitarEmhx')?.addEventListener('change', () => { if (cdFiles.length) setCommunityFiles(cdFiles); });
$('#cdAddBass')?.addEventListener('change', () => { if (cdFiles.length) setCommunityFiles(cdFiles); });
$('#cmpCloudBox')?.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); tab('audio'); $('#view-audio')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
});
$('#cdDl').onclick = downloadCommunityResult;
$('#cdPreview').onclick = previewCommunityResult;
$('#tab-top').onclick = () => { tab('top'); loadTop(); };
$('#topPeriodWeek').onclick = () => loadTop('week');
$('#topPeriodAll').onclick = () => loadTop('all');
$('#audioFile').onchange = e => pickAudio(e.target.files[0]);
$('#drop').addEventListener('dragover', e => { e.preventDefault(); $('#drop').classList.add('over'); });
$('#drop').addEventListener('dragleave', () => $('#drop').classList.remove('over'));
$('#drop').addEventListener('drop', e => { e.preventDefault(); $('#drop').classList.remove('over'); pickAudio(e.dataTransfer.files[0]); });
$('#acGo').onclick = createFromAudio;
if ($('#acSens')) {
  const savedSens = store.get('ac-sens', '2');
  if (['1', '2', '3'].includes(savedSens)) $('#acSens').value = savedSens;
  $('#acSens').disabled = !$('#acDrums').checked;
  $('#acSens').addEventListener('change', e => store.set('ac-sens', e.target.value));
}
$('#acDrums')?.addEventListener('change', () => {
  if ($('#acSens')) $('#acSens').disabled = !$('#acDrums').checked;
});
$('#acImage').onchange = e => { $('#acImageName').textContent = e.target.files[0] ? e.target.files[0].name : tr('ac_img'); };
$('#acPreview').onclick = previewCreated;
$('#acDl').onclick = saveCreated;
$('#acEdit').onclick = () => created && exportSong(created.song, async () => createdLevels());
$('#fixLib').onclick = () => runLibrary('fix');
$('#statsLib').onclick = () => runLibrary('stats');
function updateSoundLabel() {
  $('#soundBtn').classList.toggle('on', FX.soundOn);
  $('#soundBtn').textContent = FX.soundOn ? tr('nav_sound_on') : tr('nav_sound_off');
}
$('#soundBtn').onclick = () => {
  FX.setSound(!FX.soundOn);
  updateSoundLabel();
  if (FX.soundOn) FX.strum();
};

I18N.onChange(() => {
  updateSoundLabel();
  showFolder();
  showBackground();
  selectLocalOs(currentOsKey);
  renderAiStatusUi(aiInfo);
  renderSuggestions();
  render();
  renderPacks();
  if (currentPackId && !$('#packDetail').classList.contains('hidden')) openPack(currentPackId, false);
  renderTop();
  if (acFile && $('#dropText')) $('#dropText').textContent = acFile.name;
  if ($('#acImage')?.files?.[0] && $('#acImageName')) $('#acImageName').textContent = $('#acImage').files[0].name;
  if (cdFiles.length) setCommunityFiles(cdFiles);
});

/* ---------- start ---------- */
(async () => {
  I18N.applyDom();
  selectLocalOs(currentOsKey);
  const d = await kv('dir'); if (d) dirHandle = d;
  const p = await kv('prefs');
  if (p) { $('#needE').checked = p.w.includes('E'); $('#needM').checked = p.w.includes('M'); $('#needH').checked = p.w.includes('H'); $('#allInst').checked = p.all; }
  if (p && p.lyrics !== undefined) $('#addLyrics').checked = p.lyrics;
  if (p && p.drums !== undefined) $('#addDrums').checked = p.drums;
  showBackground(); Analytics.init(); loadCommunity(); initAiStatus();
  // Silently re-detect Local GPU (127.0.0.1:8080) when user returns to the tab after starting server.py
  let _lastLocalRecheck = 0;
  const _recheckLocalOnFocus = () => {
    if (aiInfo && aiInfo.ready && !aiInfo.public_quota) return; // already on Local GPU
    const now = Date.now();
    if (now - _lastLocalRecheck < 12000) return;
    _lastLocalRecheck = now;
    initAiStatus().catch(() => { });
  };
  window.addEventListener('focus', _recheckLocalOnFocus);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) _recheckLocalOnFocus(); });
  updateSoundLabel();
  showFolder(); renderPacks(); renderSuggestions(); render();
  const qs = new URLSearchParams(location.search);
  const wantTab = qs.get('tab') || (location.hash === '#local' ? 'local' : '');
  if (['search', 'top', 'packs', 'lib', 'audio', 'drums-add', 'local'].includes(wantTab)) tab(wantTab);
  if (qs.get('pack')) openPack(qs.get('pack'), false);
  else if (qs.get('q')) {
    const por = ['query', 'artist', 'genre'].includes(qs.get('por')) ? qs.get('por') : 'query';
    $('#q').value = qs.get('q'); $('#mode').value = por;
    doSearch({ [por]: qs.get('q') }, +$('#limit').value, false);
  }
  if ('serviceWorker' in navigator && location.protocol.startsWith('http')) navigator.serviceWorker.register('sw.js').catch(() => { });
})();
