'use strict';
/* Playable preview: a Clone Hero style note highway drawn on a canvas, synced to the song audio. */
const Preview = (() => {
  const LANE = ['#2fd36b', '#ff3b3b', '#ffd21f', '#3f8bff', '#ff8a1f'];
  const DRUM = ['#ff3b3b', '#ffd21f', '#3f8bff', '#2fd36b', '#ff8a1f'];
  const OPEN = '#b45cff', KICK = '#ff8a1f', SP = '#7df9ff';
  const LOOK = 1.5;          // seconds of notes visible ahead
  const DEPTH = 2.8;         // perspective depth at the far end

  let el, cv, ctx2d, actx, gain, buffers = [], sources = [], tl = null, song = null;
  let playing = false, startCtx = 0, startPos = 0, pausedPos = 0, duration = 0, raf = 0, clock0 = 0;
  let inst = 'guitar', diff = 'X', generated = [], onDownload = null, onExport = null, hitFlash = [0, 0, 0, 0, 0, 0];
  let extraFn = null, backgroundFn = null, bgUrl = null, bgVideoEl = null, lastLyric = null;
  let ratingApi = null, ratingData = [];

  const $ = s => el.querySelector(s);
  const tr = (k, v) => (typeof I18N !== 'undefined' ? I18N.t(k, v) : k);
  const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

  function applyLang() {
    if (!el) return;
    $('.pv-box')?.setAttribute('aria-label', tr('pv_aria'));
    if ($('.pv-x')) $('.pv-x').title = tr('pv_close');
    if ($('.pv-vol')) $('.pv-vol').title = tr('pv_vol');
    if ($('.pv-kl')) $('.pv-kl').textContent = tr('pv_rate_q');
    $('.pv-stars')?.setAttribute('aria-label', tr('pv_rate_aria'));
    if ($('.pv-lyr')) $('.pv-lyr').textContent = tr('pv_add_lyr');
    if ($('.pv-drm')) $('.pv-drm').textContent = tr('pv_add_drm');
    if ($('.pv-bg-lbl')) $('.pv-bg-lbl').textContent = tr('pv_bg');
    if ($('.pv-edit')) { $('.pv-edit').textContent = tr('pv_edit'); $('.pv-edit').title = tr('pv_edit_tip'); }
    if ($('.pv-dl')) $('.pv-dl').textContent = tr('pv_dl');
    if (tl) { renderControls(); extraButtons(); }
  }

  function build() {
    el = document.createElement('div');
    el.className = 'pv hidden';
    el.innerHTML = `
      <div class="pv-box" role="dialog" aria-modal="true" aria-label="${tr('pv_aria')}">
        <div class="pv-head">
          <div class="pv-art"></div>
          <div class="pv-info"><div class="pv-title"></div><div class="pv-artist"></div></div>
          <button class="pv-x" title="${tr('pv_close')}">✕</button>
        </div>
        <div class="pv-stage">
          <div class="pv-bgm"></div>
          <canvas></canvas>
          <div class="pv-lyrics"></div>
          <div class="pv-load"><div class="pv-load-txt">${tr('pv_loading')}</div><div class="pv-load-bar"><i></i></div></div>
        </div>
        <div class="pv-ctrl">
          <div class="pv-row">
            <div class="pv-inst"></div>
            <div class="pv-diff"></div>
          </div>
          <div class="pv-row">
            <button class="pv-play primary" disabled>▶</button>
            <span class="pv-time">0:00</span>
            <input class="pv-seek" type="range" min="0" max="1000" value="0" disabled>
            <span class="pv-dur">0:00</span>
            <input class="pv-vol" type="range" min="0" max="100" value="80" title="${tr('pv_vol')}">
          </div>
          <div class="pv-row pv-rate hidden">
            <span class="pv-kl">${tr('pv_rate_q')}</span>
            <span class="pv-stars" role="group" aria-label="${tr('pv_rate_aria')}"></span>
            <span class="pv-avg sub"></span>
          </div>
          <div class="pv-row pv-foot">
            <span><span class="pv-lyrst"></span><span class="pv-stats"></span></span>
            <div class="row" style="gap:8px">
              <button class="pv-extra pv-lyr hidden">${tr('pv_add_lyr')}</button>
              <button class="pv-extra pv-drm hidden">${tr('pv_add_drm')}</button>
              <label class="btn-file"><span class="pv-bg-lbl">${tr('pv_bg')}</span><input type="file" class="pv-bgf" accept="image/png,image/jpeg,video/*,.mp4,.webm,.avi,.ogv,.mpeg,.vp8" hidden></label>
              <button class="pv-edit" disabled title="${tr('pv_edit_tip')}">${tr('pv_edit')}</button>
              <button class="pv-dl primary" disabled>${tr('pv_dl')}</button>
            </div>
          </div>
        </div>
      </div>`;
    document.body.appendChild(el);
    if (typeof I18N !== 'undefined') I18N.onChange(applyLang);
    cv = $('canvas'); ctx2d = cv.getContext('2d');
    $('.pv-x').onclick = close;
    el.addEventListener('click', e => { if (e.target === el) close(); });
    document.addEventListener('keydown', e => {
      if (el.classList.contains('hidden')) return;
      if (e.key === 'Escape') close();
      if (e.key === ' ' && e.target.tagName !== 'INPUT') { e.preventDefault(); toggle(); }
    });
    $('.pv-play').onclick = toggle;
    $('.pv-seek').oninput = e => seek(e.target.value / 1000 * duration);
    $('.pv-vol').oninput = e => { if (gain) gain.gain.value = e.target.value / 100; };
    $('.pv-dl').onclick = () => onDownload && onDownload();
    $('.pv-edit').onclick = () => onExport && onExport();
    $('.pv-stars').onclick = e => { const s = +e.target.dataset.s; if (s) vote(s); };
    $('.pv-lyr').onclick = () => askExtra('lyrics');
    $('.pv-drm').onclick = () => askExtra('drums');
    $('.pv-bgf').onchange = async e => {
      const file = e.target.files[0]; e.target.value = '';
      if (!file || !backgroundFn || !tl) return;
      $('.pv-stats').textContent = tr('pv_bg_setting');
      try { refresh(await backgroundFn(file)); } catch (err) { $('.pv-stats').textContent = '✖ ' + err.message; }
    };
    new ResizeObserver(resize).observe($('.pv-stage'));
  }

  function resize() {
    const r = $('.pv-stage').getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.max(1, r.width * dpr); cv.height = Math.max(1, r.height * dpr);
    cv.style.width = r.width + 'px'; cv.style.height = r.height + 'px';
    draw();
  }

  /* ---------- audio ---------- */
  function now() {
    if (!playing) return pausedPos;
    return actx && buffers.length ? actx.currentTime - startCtx + startPos : (performance.now() - clock0) / 1000 + startPos;
  }
  function stopSources() { for (const s of sources) { try { s.stop(); } catch { } } sources = []; }
  function play(from) {
    stopSources();
    startPos = Math.max(0, Math.min(from, duration));
    if (actx && buffers.length) {
      if (actx.state === 'suspended') actx.resume();
      startCtx = actx.currentTime + 0.05;
      for (const b of buffers) {
        const s = actx.createBufferSource(); s.buffer = b; s.connect(gain);
        if (startPos < b.duration) s.start(startCtx, startPos);
        sources.push(s);
      }
    } else clock0 = performance.now();
    playing = true; $('.pv-play').textContent = '❚❚';
    if (bgVideoEl) { bgVideoEl.currentTime = startPos; bgVideoEl.play().catch(() => { }); }
    loop();
  }
  function pause() { pausedPos = now(); playing = false; stopSources(); if (bgVideoEl) bgVideoEl.pause(); $('.pv-play').textContent = '▶'; draw(); }
  function toggle() { if (!tl) return; playing ? pause() : play(pausedPos >= duration - 0.2 ? 0 : pausedPos); }
  function seek(t) {
    if (playing) play(t);
    else { pausedPos = t; $('.pv-time').textContent = fmt(t); if (bgVideoEl) bgVideoEl.currentTime = t; draw(); }
  }

  function loop() {
    cancelAnimationFrame(raf);
    const tick = () => {
      draw();
      const t = now();
      $('.pv-time').textContent = fmt(t);
      $('.pv-seek').value = duration ? Math.round(t / duration * 1000) : 0;
      if (t >= duration) { pause(); pausedPos = duration; return; }
      if (playing) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }

  /* ---------- drawing ---------- */
  function draw() {
    if (!cv || !ctx2d) return;
    const W = cv.width, H = cv.height, g = ctx2d;
    g.clearRect(0, 0, W, H);
    if (!bgUrl) {
      const bg = g.createLinearGradient(0, 0, 0, H);
      bg.addColorStop(0, '#07060a'); bg.addColorStop(1, '#170e10');
      g.fillStyle = bg; g.fillRect(0, 0, W, H);
    }
    showLyrics();
    const notes = tl && tl.tracks[inst] && tl.tracks[inst][diff];
    const drums = inst === 'drums';
    const lanes = drums ? (notes && notes.some(n => n.lanes.includes(5)) ? 5 : 4) : 5;
    const strikeY = H * 0.86, horizon = H * 0.02, cx = W / 2;
    const wb = Math.min(W * 0.78, H * 1.05);
    const P = (p, x) => { const z = 1 + p * (DEPTH - 1); return { y: horizon + (strikeY - horizon) / z, x: cx + x / z, s: 1 / z }; };
    const laneX = i => (i + 0.5 - lanes / 2) * (wb / lanes);
    const t = now();

    // highway body
    const a = P(1, -wb / 2), b = P(1, wb / 2), c = P(0, wb / 2), d = P(0, -wb / 2);
    const hw = g.createLinearGradient(0, a.y, 0, H);
    hw.addColorStop(0, 'rgba(40,24,22,0)'); hw.addColorStop(0.35, '#211617'); hw.addColorStop(1, '#2e1c18');
    g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.lineTo(c.x, H); g.lineTo(d.x, H); g.closePath(); g.fillStyle = hw; g.fill();
    // time grid (every half second) scrolling toward the player
    g.strokeStyle = 'rgba(255,255,255,.08)'; g.lineWidth = 2;
    for (let k = Math.ceil(t * 2) / 2; k < t + LOOK; k += 0.5) {
      const p = (k - t) / LOOK, l = P(p, -wb / 2), r = P(p, wb / 2);
      g.beginPath(); g.moveTo(l.x, l.y); g.lineTo(r.x, r.y); g.stroke();
    }
    // lane dividers and rails
    for (let i = 0; i <= lanes; i++) {
      const x = -wb / 2 + i * wb / lanes, f = P(1, x), n = P(0, x);
      g.strokeStyle = i === 0 || i === lanes ? '#7a4320' : 'rgba(255,255,255,.12)';
      g.lineWidth = i === 0 || i === lanes ? 4 : 1.5;
      g.beginPath(); g.moveTo(f.x, f.y); g.lineTo(n.x, n.y); g.stroke();
    }
    // strike line rings
    const gemW = wb / lanes * 0.62, gemH = gemW * 0.42;
    for (let i = 0; i < lanes; i++) {
      const col = drums ? DRUM[i] : LANE[i], x = cx + laneX(i), fl = hitFlash[i] > t - 0.12;
      g.lineWidth = 4; g.strokeStyle = col; g.fillStyle = fl ? col : '#120d0f';
      g.shadowColor = col; g.shadowBlur = fl ? 30 : 8;
      g.beginPath(); g.ellipse(x, strikeY, gemW / 2, gemH / 2, 0, 0, Math.PI * 2); g.fill(); g.stroke();
      g.shadowBlur = 0;
    }
    if (!notes) return;

    // notes: find the first visible one with a binary search
    let lo = 0, hi = notes.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if ((notes[m].end || notes[m].t) < t - 0.1) lo = m + 1; else hi = m; }
    const visible = [];
    for (let i = lo; i < notes.length && notes[i].t < t + LOOK; i++) visible.push(notes[i]);
    // sustains first (behind the gems)
    for (const n of visible) {
      if (!n.end || n.end < t) continue;
      for (const ln of n.lanes) {
        if (ln < 0) continue;
        const p0 = Math.max(0, (n.t - t) / LOOK), p1 = Math.min(1, (n.end - t) / LOOK);
        const x = laneX(ln), s0 = P(p0, x), s1 = P(p1, x);
        g.strokeStyle = n.sp ? SP : LANE[ln]; g.globalAlpha = 0.75;
        g.lineCap = 'round';
        g.beginPath(); g.lineWidth = gemW * 0.22 * s0.s; g.moveTo(s0.x, s0.y); g.lineTo(s1.x, s1.y); g.stroke();
        g.globalAlpha = 1;
      }
    }
    // gems from far to near
    for (let i = visible.length - 1; i >= 0; i--) {
      const n = visible[i];
      if (n.t < t) {   // just played: light up the strike line
        for (const ln of n.lanes) if (n.t > t - 0.05) hitFlash[drums ? Math.max(0, ln - 1) : Math.max(0, ln)] = t;
        continue;
      }
      const p = (n.t - t) / LOOK;
      for (const ln of n.lanes) {
        if ((drums && ln === 0) || (!drums && ln < 0)) {          // kick / open note: a bar across the highway
          const l = P(p, -wb / 2 + 6), r = P(p, wb / 2 - 6);
          g.fillStyle = n.sp ? SP : drums ? KICK : OPEN; g.shadowColor = g.fillStyle; g.shadowBlur = 12;
          const h = Math.max(3, gemH * 0.35 * l.s);
          g.fillRect(l.x, l.y - h / 2, r.x - l.x, h); g.shadowBlur = 0;
          continue;
        }
        const lane = drums ? ln - 1 : ln;
        const pos = P(p, laneX(lane)), w = gemW * pos.s, h = gemH * pos.s;
        const col = n.sp ? SP : drums ? DRUM[lane] : LANE[lane];
        const isCym = drums && n.cym && n.cym.includes(ln);
        if (isCym) {
          const cw = w * 1.18, ch = h * 0.72;
          const gr = g.createRadialGradient(pos.x, pos.y - ch * 0.35, 1, pos.x, pos.y, cw / 2);
          gr.addColorStop(0, '#fff'); gr.addColorStop(0.35, col); gr.addColorStop(1, shade(col));
          g.fillStyle = gr; g.shadowColor = col; g.shadowBlur = 16 * pos.s;
          g.beginPath(); g.ellipse(pos.x, pos.y - ch * 0.12, cw / 2, ch / 2, 0, Math.PI, 0);
          g.ellipse(pos.x, pos.y + ch * 0.04, cw / 2, ch * 0.32, 0, 0, Math.PI);
          g.closePath(); g.fill();
          g.shadowBlur = 0; g.lineWidth = 2 * pos.s; g.strokeStyle = 'rgba(255,255,255,.85)'; g.stroke();
          g.fillStyle = '#fff'; g.beginPath(); g.ellipse(pos.x, pos.y - ch * 0.2, cw * 0.14, ch * 0.16, 0, 0, Math.PI * 2); g.fill();
        } else {
          const gr = g.createRadialGradient(pos.x, pos.y - h * 0.25, 1, pos.x, pos.y, w / 2);
          gr.addColorStop(0, '#fff'); gr.addColorStop(0.25, col); gr.addColorStop(1, shade(col));
          g.fillStyle = gr; g.shadowColor = col; g.shadowBlur = 14 * pos.s;
          g.beginPath(); g.ellipse(pos.x, pos.y, w / 2, h / 2, 0, 0, Math.PI * 2); g.fill();
          g.shadowBlur = 0; g.lineWidth = 2 * pos.s; g.strokeStyle = 'rgba(0,0,0,.45)'; g.stroke();
        }
      }
    }
  }
  function shade(hex) {
    const n = parseInt(hex.slice(1), 16), f = 0.45;
    return `rgb(${(n >> 16 & 255) * f | 0},${(n >> 8 & 255) * f | 0},${(n & 255) * f | 0})`;
  }

  /* ---------- controls ---------- */
  const INST_KEYS = ['guitar', 'bass', 'rhythm', 'keys', 'drums'];
  function renderControls() {
    const tracks = tl.tracks;
    $('.pv-inst').innerHTML = INST_KEYS.filter(k => tracks[k]).map(k =>
      `<button data-i="${k}" class="${k === inst ? 'on' : ''}">${tr('inst_' + k)}</button>`).join('');
    $('.pv-diff').innerHTML = ['E', 'M', 'H', 'X'].map(k => {
      const has = tracks[inst] && tracks[inst][k], gen = generated.includes(k + ':' + inst);
      return `<button data-d="${k}" class="gemb lv-${k} ${k === diff ? 'on' : ''}" ${has ? '' : 'disabled'} title="${has ? tr(gen ? 'pv_tip_gen' : 'pv_tip_orig') : tr('pv_tip_none')}">${tr('lv_' + k)}${gen ? ` <small>${tr('pv_created_tag')}</small>` : ''}</button>`;
    }).join('');
    $('.pv-inst').onclick = e => { const k = e.target.dataset.i; if (!k) return; inst = k; pickDiff(); renderControls(); draw(); };
    $('.pv-diff').onclick = e => { const b = e.target.closest('button'); if (!b || b.disabled) return; diff = b.dataset.d; renderControls(); draw(); };
    showRating();
    const notes = tracks[inst] && tracks[inst][diff];
    const count = notes ? notes.reduce((s, n) => s + n.lanes.length, 0) : 0;
    const nps = notes && duration ? (notes.length / duration).toFixed(1) : 0;
    $('.pv-stats').textContent = notes ? tr('pv_stats', { count, nps }) : '';
  }
  function pickDiff() {
    const t = tl.tracks[inst] || {};
    if (!t[diff]) diff = ['M', 'E', 'H', 'X'].find(k => t[k]) || 'X';
  }

  /* ---------- ratings of the created levels ---------- */
  function showRating() {
    // only levels the app created on this song, and only those that can be voted
    const on = ratingApi && ['E', 'M', 'H'].includes(diff) && generated.includes(diff + ':' + inst);
    $('.pv-rate').classList.toggle('hidden', !on);
    if (!on) return;
    const mine = ratingApi.mine(diff);
    $('.pv-stars').innerHTML = [1, 2, 3, 4, 5].map(n => `<button data-s="${n}" class="star ${n <= mine ? 'on' : ''}" aria-label="${tr('pv_star_of5', { n })}" title="${tr('pv_star_of5', { n })}">★</button>`).join('');
    const r = ratingData.find(x => x.level === diff);
    $('.pv-avg').textContent = r ? tr('pv_avg', { avg: Number(r.average).toFixed(1), votes: r.votes, word: tr(r.votes === 1 ? 'pv_vote_one' : 'pv_vote_many') }) : tr('pv_first_vote');
  }
  async function vote(stars) {
    if (!ratingApi) return;
    const level = diff, my = song;
    try {
      await ratingApi.rate(level, stars);
      showRating();
      const fresh = await ratingApi.summary();
      if (song === my) { ratingData = fresh; showRating(); }
    } catch { $('.pv-avg').textContent = tr('pv_vote_err'); }
  }

  /* ---------- lyrics, background and on-demand extras ---------- */
  function showLyrics() {
    if (!tl || !tl.lyrics || !tl.lyrics.length) { if (lastLyric !== '') { $('.pv-lyrics').innerHTML = ''; lastLyric = ''; } return; }
    const t = now(), p = tl.lyrics.find(x => t >= x.t - 0.3 && t <= x.end + 0.4);
    let html = '';
    if (p) {
      const esc = s => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
      p.words.forEach((w, i) => {
        // chart lyric symbols: - joins syllables, = is a literal hyphen, _ a space, the rest only guide singing
        const joined = /[-=]$/.test(w.text);
        const txt = esc(w.text.replace(/-$/, '').replace(/=/g, '-').replace(/_/g, ' ').replace(/[§/%+#^*$]/g, ''));
        html += (w.t <= t ? `<b>${txt}</b>` : txt) + (joined || i === p.words.length - 1 ? '' : ' ');
      });
    }
    if (html !== lastLyric) { $('.pv-lyrics').innerHTML = html; lastLyric = html; }
  }
  function showBg() {
    const box = $('.pv-bgm');
    if (bgUrl) URL.revokeObjectURL(bgUrl);
    bgUrl = null; bgVideoEl = null; box.innerHTML = '';
    if (!tl) return;
    const f = tl.bgVideo || tl.bgImage;
    if (!f) return;
    bgUrl = URL.createObjectURL(new Blob([f.data]));
    if (tl.bgVideo) {
      bgVideoEl = document.createElement('video');
      bgVideoEl.src = bgUrl; bgVideoEl.muted = true; bgVideoEl.playsInline = true; bgVideoEl.loop = true;
      box.appendChild(bgVideoEl);
      if (playing) { bgVideoEl.currentTime = now(); bgVideoEl.play().catch(() => { }); }
    } else {
      const img = document.createElement('img'); img.src = bgUrl; img.alt = ''; box.appendChild(img);
    }
  }
  function extraButtons() {
    $('.pv-lyr').classList.toggle('hidden', !tl || !extraFn || tl.lyrics.length > 0);
    const st = $('.pv-lyrst');
    st.className = 'pv-lyrst ' + (tl && tl.lyrics.length ? 'si' : 'no');
    st.textContent = !tl ? '' : tl.lyrics.length ? tr('pv_lyr_on', { n: tl.lyrics.length }) : tr('pv_lyr_off');
    $('.pv-drm').classList.toggle('hidden', !tl || !extraFn || !!tl.tracks.drums);
  }
  // result: { bytes, added, extras } with the song rebuilt
  function refresh(r) {
    if (!tl) return;
    const n = CHB.songTimeline(CHB.readSng(r.bytes));
    tl.tracks = n.tracks; tl.lyrics = n.lyrics; tl.bgImage = n.bgImage; tl.bgVideo = n.bgVideo;
    generated = r.added; lastLyric = null;
    pickDiff(); showBg(); renderControls(); extraButtons(); draw();
  }
  async function askExtra(kind) {
    if (!extraFn) return;
    const b = kind === 'lyrics' ? $('.pv-lyr') : $('.pv-drm'), my = song;
    b.disabled = true;
    try {
      const r = await extraFn(kind, t => { $('.pv-stats').textContent = t; });
      if (song !== my) return;
      refresh(r);
      if (kind === 'lyrics' && r.extras.lyrics === 'none') $('.pv-stats').textContent = tr('pv_lyr_not_found');
      if (kind === 'drums' && r.extras.drums === 'none') $('.pv-stats').textContent = tr('pv_drm_failed');
      if (kind === 'drums' && (r.extras.drums === 'added' || r.extras.drums === 'stems')) { inst = 'drums'; pickDiff(); renderControls(); draw(); }
    } catch (e) { $('.pv-stats').textContent = '✖ ' + e.message; }
    finally { b.disabled = false; }
  }

  function setLoading(text, frac) {
    $('.pv-load').classList.toggle('hidden', text === null);
    if (text !== null) { $('.pv-load-txt').textContent = text; $('.pv-load-bar i').style.width = Math.round((frac || 0) * 100) + '%'; }
  }

  /* opts: { song, fetchBytes(onProgress) -> Promise<{bytes, added}>,
             onDownload, onExport, preferDiff } */
  async function open(opts) {
    if (!el) build();
    applyLang();
    close(true);
    song = opts.song; onDownload = opts.onDownload; onExport = opts.onExport; generated = [];
    extraFn = opts.extra || null; backgroundFn = opts.background || null; lastLyric = null;
    ratingApi = opts.rating || null; ratingData = []; $('.pv-rate').classList.add('hidden');
    if (ratingApi) { const my = opts.song; ratingApi.summary().then(d => { if (song === my) { ratingData = d; if (tl) showRating(); } }); }
    el.classList.remove('hidden'); document.body.classList.add('pv-open');
    const cleanTag = s => String(s || '').replace(/<\/?(?:color|b|i|size|material|quad)[^>]*>/gi, '').trim();
    $('.pv-title').textContent = cleanTag(song.name) || song.name; $('.pv-artist').textContent = cleanTag(song.artist) || song.artist;
    $('.pv-art').style.backgroundImage = song.albumArtMd5 ? `url('${CHB.FILES}${song.albumArtMd5}.jpg')` : '';
    $('.pv-play').disabled = true; $('.pv-seek').disabled = true; $('.pv-dl').disabled = true; $('.pv-edit').disabled = true;
    $('.pv-dl').classList.toggle('hidden', !onDownload);
    $('.pv-edit').classList.toggle('hidden', !onExport);
    $('.pv-inst').innerHTML = ''; $('.pv-diff').innerHTML = ''; $('.pv-stats').textContent = '';
    resize();
    const my = song;
    try {
      setLoading(tr('pv_dl_song'), 0);
      const res = await opts.fetchBytes((a, b) => setLoading(tr('pv_dl_mb', { mb: (a / 1048576).toFixed(1) }), b ? a / b * 0.7 : 0.3));
      if (song !== my) return;
      generated = res.added || [];
      setLoading(tr('pv_prep_notes'), 0.72);
      tl = CHB.songTimeline(res.sng || CHB.readSng(res.bytes));
      if (!Object.keys(tl.tracks).length) throw new Error(tr('pv_no_notes'));
      if (!song.albumArtMd5 && tl.image) {
        const url = URL.createObjectURL(new Blob([tl.image.data]));
        $('.pv-art').style.backgroundImage = `url('${url}')`;
        document.body.style.setProperty('--bgart', `url('${url}')`); document.body.classList.add('has-art');
      }
      inst = (opts.preferInst && tl.tracks[opts.preferInst]) ? opts.preferInst : (tl.tracks.guitar ? 'guitar' : Object.keys(tl.tracks)[0]);
      diff = opts.preferDiff || 'M'; pickDiff();
      setLoading(tr('pv_prep_audio'), 0.8);
      actx = actx || new (window.AudioContext || window.webkitAudioContext)();
      gain = actx.createGain(); gain.gain.value = $('.pv-vol').value / 100; gain.connect(actx.destination);
      const decoded = await Promise.all(tl.audio.map(f => actx.decodeAudioData(f.data.slice().buffer).catch(() => null)));
      if (song !== my) return;
      buffers = decoded.filter(Boolean);
      const lastNote = Math.max(0, ...Object.values(tl.tracks).flatMap(lv => Object.values(lv).map(n => n.length ? (n[n.length - 1].end || n[n.length - 1].t) : 0)));
      duration = Math.max(lastNote + 1, ...buffers.map(b => b.duration));
      $('.pv-dur').textContent = fmt(duration);
      setLoading(null);
      if (!buffers.length) $('.pv-stats').textContent = tr('pv_no_audio');
      $('.pv-play').disabled = false; $('.pv-seek').disabled = false; $('.pv-dl').disabled = false; $('.pv-edit').disabled = false;
      showBg(); extraButtons();
      renderControls(); pausedPos = 0; draw();
      play(0);
    } catch (e) {
      if (song === my) setLoading('✖ ' + e.message, 0);
    }
  }

  function close(keepOpen) {
    cancelAnimationFrame(raf); stopSources(); playing = false; pausedPos = 0;
    buffers = []; tl = null;
    if (el) { showBg(); $('.pv-lyrics').innerHTML = ''; extraButtons(); }
    if (gain) { try { gain.disconnect(); } catch { } gain = null; }
    if (el && keepOpen !== true) { el.classList.add('hidden'); document.body.classList.remove('pv-open'); song = null; }
    if (el) $('.pv-play').textContent = '▶';
  }

  return { open, close };
})();
