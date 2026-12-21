/* Generate + PNG Info.
 *
 * Atlas never runs a model: Forge does, behind its /sdapi API, and the server
 * proxies it (forge.py). What this page adds over Forge's own UI is the
 * library — LoRAs are picked from it with their weights and trigger words, a
 * picture's LoRAs link back to their cards, and every generation counts as a
 * use.
 *
 * Progress arrives on the same EventSource as everything else ('generate'
 * events), so there is no polling from the browser.
 */

import * as paint from './imgedit.js';

let ctx = null;                    // helpers handed over by app.js
const $ = (id) => document.getElementById(id);

const FORM_KEY = 'atlas-gen-form';
const PRESETS = [[832, 1216], [896, 1152], [1024, 1024], [1152, 896], [1216, 832]];

const gen = {
  status: null,
  catalog: { models: [], samplers: [], schedulers: [], upscalers: [], detailers: [] },
  loras: [],              // { id, stem, name, weight, preview, triggers: [] }
  lastSeed: null,
  running: false,
  selected: null,         // history path shown on the stage
  pollTimer: 0,
  pickers: {},
  active: false,
  pendingParsed: null,    // settings to apply once the catalogue has loaded
  init: null,             // img2img input: { path } in the generation folder, or { data }
  initFull: '',           // the same picture at full size, for painting on
  initImg: null,          // ...loaded, once something needs its pixels
  tool: 'img2img',        // what to do with it (TOOLS)
  marks: { sketch: [], inpaint: [], inpaint_sketch: [] },   // strokes per tool
  brush: {},              // last brush size and colour, kept between edits
  mode: 'txt2img',        // which of Generate's pages: txt2img, img2img or extras
  sizeMode: 'by',         // img2img output: resize "by" a scale or "to" Width × Height
  exMode: 'by',           // Extras: scale "by" or "to" a size
  maskUpload: null,       // Inpaint upload: the mask picture, as data
  modules: [],            // text encoder / VAE files sent with the checkpoint (Anima)
  lastFamily: 'sdxl',     // family the form's steps/CFG were set for (the defaults are SDXL's)
  engines: [],
};

/* ------------------------------------------------------- model families

   A LoRA only works on the family of model it was trained for. Checkpoints
   are told apart by name (Forge's API does not say), library LoRAs by the
   base model their provider reported. */

function checkpointFamily(title) {
  const t = String(title || '').toLowerCase();
  if (t.includes('anima')) return 'anima';
  if (t.includes('flux')) return 'flux';
  return 'sdxl';
}

function loraFamily(base) {
  const b = String(base || '').toLowerCase();
  if (!b) return null;                                   // unknown: don't guess
  if (b.includes('anima')) return 'anima';
  if (b.includes('flux')) return 'flux';
  if (/illustrious|noob|pony|sdxl|xl/.test(b)) return 'sdxl';
  if (/sd ?1|sd1\.5|sd 1\.5/.test(b)) return 'sd15';
  return null;
}

const FAMILY_LABEL = { anima: 'Anima', sdxl: 'SDXL / Illustrious', flux: 'Flux', sd15: 'SD 1.5' };

function currentFamily() {
  return checkpointFamily(gen.pickers.checkpoint.value || (gen.status && gen.status.model));
}

/** Why this LoRA won't apply to the chosen checkpoint, or '' if it should. */
function loraProblem(base) {
  const lf = loraFamily(base);
  const cf = currentFamily();
  if (!lf || lf === cf) return '';
  return `Made for ${base}: won't apply to ${FAMILY_LABEL[cf] || cf} checkpoints`;
}

const mediaUrl = (path) => `/media/${path.split('/').map(encodeURIComponent).join('/')}`;
const genUrl = (path, full = false) =>
  `/gen/${path.split('/').map(encodeURIComponent).join('/')}${full ? '?full=1' : ''}`;
const stemOf = (filename) => String(filename || '').replace(/\.[^.]+$/, '');

/* ------------------------------------------------------------------ setup */

export function initGenerate(helpers) {
  // The form lives in the sidebar: on the Generate page the sidebar widens
  // into it instead of disappearing. Moved once; ids and handlers go with it.
  const sidePane = document.createElement('div');
  sidePane.className = 'sidebar-gen';
  sidePane.append(document.querySelector('.gen-form'));
  document.getElementById('sidebar').append(sidePane);
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(() => {
      const box = document.getElementById('gen-history');
      const fit = Math.max(2, Math.floor((box.clientWidth + 8) / (92 + 8)));
      if (gen.history && box.clientWidth && fit !== gen.historyFit) paintHistoryRow();
    }).observe(document.getElementById('gen-history'));
  }
  document.getElementById('gen-image').addEventListener('click', () => {
    if (gen.selected) viewHistory(gen.selected);
  });
  ctx = helpers;
  const { searchPicker } = ctx;

  const pick = (id, opts) => {
    const picker = searchPicker({ compact: true, allowEmpty: false, ...opts });
    $(id).replaceWith(picker.node);
    picker.node.id = id;
    return picker;
  };
  gen.pickers.checkpoint = pick('gen-checkpoint', {
    placeholder: 'Search checkpoints…', emptyLabel: 'Current model',
    options: () => gen.catalog.models.map((m) => ({ name: m.title })),
    onPick: () => onCheckpoint(),
  });
  gen.pickers.engine = pick('gen-engine', {
    placeholder: 'Forge installs…', emptyLabel: 'Not found',
    options: () => gen.engines.map((e) => ({ name: e.name })),
    onPick: (name) => switchEngine(name),
  });
  gen.pickers.sampler = pick('gen-sampler', {
    placeholder: 'Search samplers…', emptyLabel: 'Euler a',
    options: () => gen.catalog.samplers.map((name) => ({ name })),
    onPick: saveForm,
  });
  gen.pickers.scheduler = pick('gen-scheduler', {
    placeholder: 'Search schedules…', emptyLabel: 'Automatic',
    options: () => [{ name: 'Automatic' },
      ...gen.catalog.schedulers.filter((s) => s.label !== 'Automatic').map((s) => ({ name: s.label }))],
    onPick: saveForm,
  });
  gen.pickers.detailer = pick('gen-ad-model', {
    placeholder: 'Search detectors…', emptyLabel: 'face_yolov8n.pt',
    options: () => gen.catalog.detailers.map((name) => ({ name })),
    onPick: saveForm,
  });
  gen.pickers.upscaler = pick('gen-hr-upscaler', {
    placeholder: 'Search upscalers…', emptyLabel: 'Latent',
    options: () => gen.catalog.upscalers.map((name) => ({ name })),
    onPick: saveForm,
  });
  // Extras upscalers work on pixels: the Latent ones are for hires fix only.
  const pixelUpscalers = () => [{ name: 'None' },
    ...gen.catalog.upscalers.filter((n) => !/^latent/i.test(n) && n !== 'None').map((name) => ({ name }))];
  gen.pickers.extrasUpscaler = pick('gen-up-upscaler', {
    placeholder: 'Search upscalers…', emptyLabel: 'R-ESRGAN 4x+ Anime6B',
    options: pixelUpscalers,
    onPick: onFormChange,
  });
  gen.pickers.extrasUpscaler2 = pick('gen-up-upscaler2', {
    placeholder: 'Search upscalers…', emptyLabel: 'None',
    options: pixelUpscalers,
    onPick: onFormChange,
  });

  PRESETS.forEach(([w, h]) => {
    const b = ctx.el('button', 'btn tiny ghost', `${w}×${h}`);
    b.type = 'button';
    b.onclick = () => { $('gen-width').value = w; $('gen-height').value = h; onFormChange(); };
    $('gen-presets').append(b);
  });

  $('gen-swap').onclick = () => {
    const w = $('gen-width').value;
    $('gen-width').value = $('gen-height').value;
    $('gen-height').value = w;
    onFormChange();
  };
  $('gen-seed-random').onclick = () => { $('gen-seed').value = -1; saveForm(); };
  $('gen-seed-last').onclick = () => {
    if (gen.lastSeed == null) return ctx.toast('No seed yet — generate something first.');
    $('gen-seed').value = gen.lastSeed;
    saveForm();
  };
  $('gen-hr').onchange = onFormChange;
  $('gen-ad').onchange = onFormChange;
  // The form now lives in the sidebar, not in #view-generate.
  document.querySelectorAll('.gen-form input, .gen-form textarea, .gen-form select').forEach((node) => {
    if (node.id !== 'gen-lora-q' && node.type !== 'file' && !node.closest('#gen-conn')) {
      node.addEventListener('change', onFormChange);
    }
  });
  $('gen-prompt').addEventListener('input', debounce(saveForm, 400));
  $('gen-negative').addEventListener('input', debounce(saveForm, 400));

  $('gen-go').onclick = generate;
  $('gen-interrupt').onclick = async () => {
    try { await ctx.apiPost('/api/generate/interrupt', {}); }
    catch (err) { ctx.toast(err.message, 'error'); }
  };
  document.addEventListener('keydown', (event) => {
    if (gen.active && event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      generate();
    }
  });

  $('gen-retry').onclick = () => refreshStatus(true);
  $('gen-launch').onclick = launchForge;
  $('gen-stop').onclick = async () => {
    try { ctx.toast((await ctx.apiPost('/api/forge/stop', {})).message); refreshStatus(); }
    catch (err) { ctx.toast(err.message, 'error'); }
  };
  $('gen-conn-toggle').onclick = () => {
    const box = $('gen-conn-settings');
    box.hidden = !box.hidden;
    $('gen-conn-toggle').setAttribute('aria-expanded', String(!box.hidden));
    if (!box.hidden) fillConnection();
  };
  $('gen-set-save').onclick = saveConnection;
  $('gen-open-folder').onclick = async () => {
    if (!gen.status || !gen.status.output_dir) return;
    try { await ctx.apiPost('/api/open-folder', { path: gen.status.output_dir }); }
    catch (err) { ctx.toast(err.message, 'error'); }
  };

  bindLoraSearch();
  bindImg2Img();
  bindGenMenu();
  restoreForm();
  setMode(gen.mode);
  bindPngInfo();
  bindIndicator();
}

/** Called by showView. Forge's status itself arrives as 'forge' events. */
export function activateGenerate(on) {
  gen.active = on;
  if (ctx) paintNav();
  if (!on) { $('gen-lora-results').hidden = true; return; }
  // Undo a page shift that the old scrollIntoView could leave behind.
  [document.documentElement, document.body, document.querySelector('.layout'),
    $('view-generate')].forEach((node) => { if (node) node.scrollTop = 0; });
  if (!gen.status) refreshStatus(true);
  else if (gen.status.online && !gen.catalog.models.length) loadCatalog_(false);
  refreshHistory();
}

/** A 'forge' event: the server's view of Forge changed (see forge.monitor). */
export function onForgeEvent(status) {
  const wasOnline = !!(gen.status && gen.status.online);
  gen.status = status;
  paintStatus();
  paintIndicator();
  if (status.online && !wasOnline) loadCatalog_(true);
}

let indicatorTimer = 0;

/** The pill in the top status bar. Visible on every page. */
function paintIndicator() {
  const s = gen.status;
  const pill = $('status-forge');
  if (!s) return;
  pill.hidden = false;
  clearInterval(indicatorTimer);
  let state;
  let text;
  if (gen.running) {
    state = 'busy';
    text = gen.progressText || 'Forge · generating';
  } else if (s.online) {
    state = 'ready';
    text = `Forge ready · ${shortModel(s.model) || 'no model'}`;
  } else if (s.launching) {
    state = 'starting';
    const tick = () => {
      const secs = s.started_at ? Math.max(0, Math.round(Date.now() / 1000 - s.started_at)) : 0;
      $('status-forge-text').textContent =
        `Forge starting · ${s.stage || 'Starting'} · ${ctx.fmtDuration(secs) || '0s'}`;
    };
    tick();
    indicatorTimer = setInterval(tick, 1000);
  } else if (s.reason === 'exited' || s.reason === 'error') {
    state = 'failed';
    text = 'Forge stopped unexpectedly';
  } else if (s.reason === 'no-api') {
    state = 'failed';
    text = 'Forge running without API';
  } else {
    state = 'off';
    text = 'Forge off';
  }
  pill.className = `status-forge is-${state}`;
  $('status-forge-dot').className = `status-dot ${
    { ready: 'ok', busy: 'running', starting: 'running', failed: 'err' }[state] || ''}`;
  $('status-forge-bar').hidden = state !== 'starting';
  if (text) $('status-forge-text').textContent = text;
  pill.title = s.error || (state === 'starting'
    ? 'Forge is loading. Generate becomes available when it is ready.'
    : 'Forge: the image generator. Click to open Generate.');
}

/* ------------------------------------------------------------- connection */

async function refreshStatus(loadCatalog = false) {
  let status;
  try { status = await ctx.apiGet('/api/forge/status'); }
  catch (err) { status = { online: false, reason: 'error', error: err.message }; }
  const wasOnline = gen.status && gen.status.online;
  gen.status = status;
  paintStatus();
  paintIndicator();
  if (status.online && (loadCatalog || !wasOnline)) loadCatalog_(!wasOnline && !loadCatalog);
}

function paintStatus() {
  const s = gen.status;
  const dot = $('gen-dot');
  dot.className = `status-dot ${s.online ? 'ok' : s.launching ? 'running' : 'err'}`;
  let text;
  if (s.online) {
    text = `Forge connected — ${shortModel(s.model) || 'no model loaded'}`;
  } else if (s.launching) {
    text = `Forge is starting (${s.stage || 'Starting'})… the first load takes a minute or two.`;
  } else if (s.reason === 'no-api') {
    text = 'Forge is running without its API. Restart it with --api, or stop it and start it from here.';
  } else if (s.reason === 'bad-url') {
    text = s.error;
  } else {
    text = s.can_launch ? 'Forge is not running.' : 'Forge is not running, and its folder is not known.';
  }
  $('gen-conn-text').textContent = text;
  $('gen-launch').hidden = s.online || s.launching || !s.can_launch || s.reason === 'no-api';
  $('gen-stop').hidden = !(s.online || s.launching);
  $('gen-go').disabled = !s.online || gen.running;
  if (!gen.running) {
    $('gen-go').textContent = s.online ? goLabel()
      : s.launching ? 'Waiting for Forge to finish loading…' : 'Forge is not running';
  }
  $('gen-out-dir').textContent = s.output_dir ? `Pictures are saved to ${s.output_dir}` : '';
}

async function loadCatalog_(refresh) {
  try {
    gen.catalog = await ctx.apiGet(`/api/forge/catalog${refresh ? '?refresh=1' : ''}`);
  } catch (err) {
    ctx.toast(`Could not read Forge's models: ${err.message}`, 'error');
    return;
  }
  const known = gen.catalog.models.some((m) => m.title === gen.pickers.checkpoint.value);
  if ((!gen.pickers.checkpoint.value || !known) && gen.status.model) {
    gen.pickers.checkpoint.value = matchCheckpoint(gen.status.model);
  }
  gen.modules = gen.modules.filter((m) => gen.catalog.modules.includes(m));
  onCheckpoint();            // the engine may have brought a different family
  fillLoraFamilies();
  paintDetailer();
  if (gen.pendingParsed) {
    applyParsed(gen.pendingParsed);
    gen.pendingParsed = null;
  }
}

async function launchForge() {
  try {
    const res = await ctx.apiPost('/api/forge/launch', {});
    ctx.toast(res.message, res.started ? 'ok' : 'info');
  } catch (err) { ctx.toast(err.message, 'error'); }
  refreshStatus();
}

export function bindIndicator() {
  $('status-forge').onclick = () => ctx.showView('generate');
}

async function loadEngines() {
  try {
    gen.engines = (await ctx.apiGet('/api/forge/engines')).engines || [];
  } catch { gen.engines = []; }
  const current = gen.engines.find((e) => e.current);
  gen.pickers.engine.value = current ? current.name : '';
  $('gen-engine-note').textContent = current
    ? `${current.dir} · port ${current.port}${current.anima ? ' · runs Anima' : ''}`
    : 'No Forge install found next to your library.';
}

async function switchEngine(name) {
  const engine = gen.engines.find((e) => e.name === name);
  if (!engine || engine.current) return;
  try {
    const res = await ctx.apiPost('/api/forge/engine', { dir: engine.dir });
    // Another WebUI may keep its LoRAs elsewhere: then the library changes.
    if (res.engine && res.engine.library_changed) { location.reload(); return; }
    gen.catalog = { models: [], samplers: [], schedulers: [], upscalers: [], detailers: [], modules: [] };
    ctx.toast(`Switched to ${engine.name}. ${engine.anima ? 'It can run Anima.' : ''}`
      + ' Start it from here if it is not running.', 'ok');
    await loadEngines();
    fillConnection(false);
    refreshStatus(true);
  } catch (err) { ctx.toast(err.message, 'error'); }
}

async function fillConnection(withEngines = true) {
  if (withEngines) loadEngines();
  try {
    const { settings } = await ctx.apiGet('/api/settings');
    $('gen-set-url').value = settings.forge_url || '';
    $('gen-set-dir').value = settings.forge_dir || '';
    $('gen-set-args').value = settings.forge_args || '';
    $('gen-set-auto').checked = settings.forge_autostart !== false;
  } catch (err) { ctx.toast(err.message, 'error'); }
}

async function saveConnection() {
  try {
    const res = await ctx.apiPost('/api/settings', {
      forge_url: $('gen-set-url').value.trim() || 'http://127.0.0.1:7860',
      forge_dir: $('gen-set-dir').value.trim(),
      forge_args: $('gen-set-args').value.trim(),
      forge_autostart: $('gen-set-auto').checked,
    });
    if (res.library_changed) { location.reload(); return; }
    ctx.toast('Connection saved', 'ok');
    fillConnection(true);
    refreshStatus(true);
  } catch (err) { ctx.toast(err.message, 'error'); }
}

const shortModel = (title) => String(title || '').replace(/\s*\[[0-9a-f]+\]$/i, '').replace(/\.safetensors$/i, '');

function matchCheckpoint(name) {
  const want = shortModel(name).toLowerCase();
  if (!want) return '';
  const hit = gen.catalog.models.find((m) => shortModel(m.title).toLowerCase() === want)
    || gen.catalog.models.find((m) => m.title.toLowerCase().includes(want));
  return hit ? hit.title : '';
}

/* ------------------------------------------------------------------ LoRAs */

function bindLoraSearch() {
  const input = $('gen-lora-q');
  const results = $('gen-lora-results');
  let seq = 0;
  const run = debounce(async () => {
    const q = input.value.trim();
    const mine = ++seq;
    // The whole library (the API caps a page at 500). Rows are light and
    // their thumbnails load lazily, only as the list is scrolled.
    const params = new URLSearchParams({ q, page_size: '500', sort: q ? 'name' : 'used' });
    try {
      const data = await ctx.apiGet(`/api/models?${params}`);
      if (mine !== seq) return;
      paintLoraResults(data.items || [], data.total || 0, q);
    } catch (err) { ctx.toast(err.message, 'error'); }
  }, 180);
  document.body.append(results);          // out of the form: see .gen-lora-results
  input.addEventListener('input', run);
  input.addEventListener('focus', run);
  window.addEventListener('resize', () => { if (!results.hidden) placeResults(); });
  // The field moves when the form scrolls; a fixed panel would not.
  document.querySelector('.gen-form').addEventListener('scroll', () => { results.hidden = true; },
    { passive: true });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') { results.hidden = true; input.blur(); }
    if (event.key === 'Enter') {
      event.preventDefault();
      const first = results.querySelector('.gen-lora-hit');
      if (first) first.click();
    }
  });
  document.addEventListener('mousedown', (event) => {
    if (!$('gen-lora-search').contains(event.target) && !results.contains(event.target)) {
      results.hidden = true;
    }
  });
}

/** Put the list under the field, or above it when there is more room there. */
function placeResults() {
  const results = $('gen-lora-results');
  const field = $('gen-lora-q').getBoundingClientRect();
  const margin = 8;
  const width = Math.min(Math.max(field.width, 360), window.innerWidth - margin * 2);
  const left = Math.min(Math.max(margin, field.right - width), window.innerWidth - width - margin);
  const below = window.innerHeight - field.bottom - margin * 2;
  const above = field.top - margin * 2;
  results.style.left = `${left}px`;
  results.style.width = `${width}px`;
  if (below >= 260 || below >= above) {
    results.style.top = `${field.bottom + 4}px`;
    results.style.bottom = '';
    results.style.maxHeight = `${Math.min(480, below)}px`;
  } else {
    results.style.top = '';
    results.style.bottom = `${window.innerHeight - field.top + 4}px`;
    results.style.maxHeight = `${Math.min(480, above)}px`;
  }
}

function paintLoraResults(items, total, q) {
  const { el } = ctx;
  const results = $('gen-lora-results');
  results.replaceChildren();
  if (!items.length) results.append(el('div', 'picker-empty', 'No LoRAs match'));
  else {
    const shown = items.length < total ? `${items.length} of ${total}` : `${total}`;
    results.append(el('div', 'gen-lora-count',
      `${shown} LoRA${total === 1 ? '' : 's'}${q ? ` matching “${q}”` : ' · most used first'}`));
  }
  items.forEach((item) => {
    const row = el('button', 'gen-lora-hit');
    row.type = 'button';
    row.append(thumbNode(item.preview, true));
    const text = el('span', 'gen-lora-hit-text');
    text.append(el('strong', null, item.name));
    text.append(el('span', 'muted small',
      [item.base_model, item.version_name].filter(Boolean).join(' · ') || stemOf(item.filename)));
    row.append(text);
    if (gen.loras.some((l) => l.id === item.id)) row.classList.add('on');
    const problem = loraProblem(item.base_model);
    if (problem) {
      row.classList.add('mismatch');
      row.title = problem;
      text.lastChild.textContent = `${item.base_model} · not for this checkpoint`;
    }
    row.onclick = () => { addLora(item); results.hidden = true; $('gen-lora-q').value = ''; };
    results.append(row);
  });
  results.hidden = false;
  results.scrollTop = 0;
  placeResults();
}

function thumbNode(preview, lazy = false) {
  const box = ctx.el('span', 'gen-thumb');
  if (preview) {
    const img = ctx.el('img');
    img.alt = '';
    if (lazy) img.loading = 'lazy';
    img.decoding = 'async';
    img.src = mediaUrl(preview);
    box.append(img);
  }
  return box;
}

/** Add a library model as a LoRA chip. Also the gallery's "Generate with this". */
export function addLora(model, weight = null) {
  if (gen.mode === 'extras') setMode('txt2img');      // LoRAs mean nothing to Extras
  if (gen.loras.some((l) => l.id === model.id)) return;
  const fallback = (ctx.defaultWeight && ctx.defaultWeight()) || 1;
  gen.loras.push({
    id: model.id,
    stem: stemOf(model.filename),
    name: model.name,
    preview: model.preview || '',
    weight: weight ?? model.weight ?? model.preferred_weight ?? fallback,
    triggers: [...(model.trained_words || []), ...(model.personal_triggers || [])],
    base: model.base_model || '',
  });
  paintLoras();
  saveForm();
}

function paintLoras() {
  const { el } = ctx;
  const box = $('gen-loras');
  box.replaceChildren();
  if (!gen.loras.length) {
    box.append(el('p', 'muted small', 'None. Search above, or use “Generate with this” on a card.'));
    return;
  }
  gen.loras.forEach((lora, index) => {
    const chip = el('div', 'gen-lora');
    chip.append(thumbNode(lora.preview));
    const problem = loraProblem(lora.base);
    if (problem) {
      chip.classList.add('mismatch');
      chip.title = problem;
    }

    const body = el('div', 'gen-lora-body');
    const name = el('button', 'gen-lora-name', lora.name);
    name.type = 'button';
    name.title = 'Open in the library';
    name.onclick = () => ctx.openDetail(lora.id);
    body.append(name);

    const row = el('div', 'gen-lora-row');
    const weight = el('input');
    weight.type = 'number';
    weight.step = '0.05';
    weight.min = '-5';
    weight.max = '5';
    weight.value = lora.weight;
    weight.title = 'Weight';
    weight.setAttribute('aria-label', `${lora.name} weight`);
    weight.onchange = () => { lora.weight = Number(weight.value) || 0; saveForm(); };
    row.append(weight);

    if (lora.triggers.length) {
      const trig = el('button', 'btn tiny', 'Triggers');
      trig.type = 'button';
      trig.onclick = () => toggleTriggerMenu(chip, lora);
      row.append(trig);
    }
    const remove = el('button', 'btn tiny ghost', 'Remove');
    remove.type = 'button';
    remove.onclick = () => { gen.loras.splice(index, 1); paintLoras(); saveForm(); };
    row.append(remove);
    body.append(row);
    chip.append(body);
    if (problem) chip.append(el('div', 'gen-lora-warn', problem));
    box.append(chip);
  });
}

function toggleTriggerMenu(chip, lora) {
  const open = chip.querySelector('.gen-trigger-menu');
  if (open) return open.remove();
  const menu = ctx.el('div', 'gen-trigger-menu');
  menu.append(ctx.el('span', 'muted small', 'Click to add to the prompt:'));
  lora.triggers.forEach((words) => {
    const b = ctx.el('button', 'chip', words);
    b.type = 'button';
    b.onclick = () => { insertIntoPrompt(words); b.classList.add('on'); };
    menu.append(b);
  });
  chip.append(menu);
}

function insertIntoPrompt(words) {
  const box = $('gen-prompt');
  const current = box.value.trim();
  if (current.toLowerCase().includes(words.toLowerCase())) return;
  box.value = current ? `${current.replace(/,\s*$/, '')}, ${words}` : words;
  saveForm();
}

/* ------------------------------------------------------------------- form */

function paintDetailer() {
  const have = gen.catalog.detailers.length > 0;
  $('gen-ad-label').hidden = !have;
  $('gen-ad-missing').hidden = have || !(gen.status && gen.status.online);
  if (have && !gen.catalog.detailers.includes(gen.pickers.detailer.value)) {
    gen.pickers.detailer.value = gen.catalog.detailers.find((d) => d.startsWith('face_yolov8n'))
      || gen.catalog.detailers[0];
  }
  onFormChange();
}

function onFormChange() {
  $('gen-ad-fields').hidden = !$('gen-ad').checked || $('gen-ad-label').hidden;
  // Hires fix is a txt2img feature: CSS hides it on the other pages.
  $('gen-hr-fields').hidden = !$('gen-hr').checked;
  paintTool();
  const scale = Number($('gen-hr-scale').value) || 1;
  const w = Number($('gen-width').value) || 0;
  const h = Number($('gen-height').value) || 0;
  $('gen-hr-size').textContent = `Final size: ${Math.round(w * scale)}×${Math.round(h * scale)}`;
  saveForm();
}

function readForm() {
  const num = (id) => Number($(id).value);
  const scheduler = gen.pickers.scheduler.value || 'Automatic';
  const sched = gen.catalog.schedulers.find((s) => s.label === scheduler);
  return {
    prompt: $('gen-prompt').value,
    negative_prompt: $('gen-negative').value,
    checkpoint: gen.pickers.checkpoint.value,
    sampler_name: gen.pickers.sampler.value || 'Euler a',
    scheduler: sched ? sched.name : scheduler,
    scheduler_label: scheduler,
    steps: num('gen-steps'),
    cfg_scale: num('gen-cfg'),
    width: num('gen-width'),
    height: num('gen-height'),
    seed: num('gen-seed'),
    n_iter: num('gen-count'),
    batch_size: num('gen-size-n'),
    clip_skip: num('gen-clip'),
    enable_hr: $('gen-hr').checked,
    hr_upscaler: gen.pickers.upscaler.value || 'Latent',
    hr_scale: num('gen-hr-scale'),
    denoising_strength: num('gen-hr-denoise'),
    hr_second_pass_steps: num('gen-hr-steps'),
    loras: gen.loras.map(({ id, stem, name, weight, preview, triggers, base }) =>
      ({ id, name: stem, label: name, weight, preview, triggers, base })),
    modules: gen.modules.slice(),
    mode: gen.mode,
    img2img: gen.mode === 'img2img',
    resize_mode: num('gen-resize-mode'),
    size_mode: gen.sizeMode,
    resize_scale: num('gen-resize-scale'),
    init_denoise: num('gen-i2i-denoise'),
    tool: gen.tool,
    mask_blur: num('gen-mask-blur'),
    inpainting_fill: num('gen-mask-fill'),
    inpaint_full_res: $('gen-mask-area').value === 'masked',
    inpaint_full_res_padding: num('gen-mask-pad'),
    inpainting_mask_invert: $('gen-mask-invert').checked,
    extend: { left: num('gen-ext-left'), right: num('gen-ext-right'),
      top: num('gen-ext-top'), bottom: num('gen-ext-bottom') },
    extras: {
      resize: gen.exMode,
      upscale_by: num('gen-up-scale'),
      upscale_w: num('gen-ex-w'),
      upscale_h: num('gen-ex-h'),
      upscale_crop: $('gen-ex-crop').checked,
      upscaler: gen.pickers.extrasUpscaler.value || 'R-ESRGAN 4x+ Anime6B',
      upscaler_2: gen.pickers.extrasUpscaler2.value || 'None',
      upscaler_2_visibility: num('gen-ex-vis2'),
      gfpgan_visibility: num('gen-ex-gfpgan'),
      codeformer_visibility: num('gen-ex-cf'),
      codeformer_weight: num('gen-ex-cfw'),
      upscale_first: $('gen-ex-first').checked,
    },
    face_fix: $('gen-ad').checked,
    face: {
      model: gen.pickers.detailer.value || 'face_yolov8n.pt',
      denoising_strength: num('gen-ad-denoise'),
      confidence: num('gen-ad-conf'),
      prompt: $('gen-ad-prompt').value,
    },
  };
}

/** What is sent: the form, plus the starting picture when img2img is on. */
async function requestBody() {
  const body = readForm();
  if (gen.mode === 'extras') {
    if (!gen.init) throw new Error('Choose a picture first.');
    return { tool: 'extras', init_image: gen.init, ...body.extras };
  }
  delete body.extras;
  const wrong = gen.loras.filter((l) => loraProblem(l.base));
  if (wrong.length) {
    const cf = FAMILY_LABEL[currentFamily()] || currentFamily();
    throw new Error(wrong.map((l) => `${shortName(l.name)} is made for ${l.base}`).join('; ')
      + ` and won't apply to ${cf} checkpoints. Remove it, or pick a matching checkpoint.`);
  }
  // Forge versions without separate text encoders / VAEs get no modules field.
  if (!gen.catalog.modules || !gen.catalog.modules.length) delete body.modules;
  // Only when Forge actually has ADetailer; otherwise the option is hidden.
  if (body.face_fix && !$('gen-ad-label').hidden) body.adetailer = body.face;
  if (body.img2img) {
    if (!gen.init) throw new Error('Choose a starting picture first, or turn off img2img.');
    body.init_image = gen.init;
    body.denoising_strength = body.init_denoise;
    body.enable_hr = false;
    await pictureInputs(body);
  }
  delete body.extend;
  return body;
}

/** The sketched picture, the mask or the extended canvas, made only now. */
async function pictureInputs(body) {
  const tool = gen.tool;
  const img = await initImage();
  // "Resize by": the picture's own size, scaled. "Resize to" keeps the form's.
  if (tool !== 'extend' && gen.sizeMode === 'by') Object.assign(body, scaledSize(img));
  if (tool === 'img2img') return;
  if (tool === 'inpaint_upload') {
    if (!gen.maskUpload) throw new Error('Drop a mask picture first (white is redrawn).');
    const mask = await paint.loadImage(gen.maskUpload);
    body.mask = { data: await paint.pngData(paint.fitted(mask, img)) };
    return;
  }
  const strokes = gen.marks[tool] || [];
  if (tool !== 'extend' && !strokes.length) {
    throw new Error(tool === 'sketch' ? 'Draw on the picture first (Paint on the picture).'
      : 'Paint over the part to change first (Paint on the picture).');
  }
  if (tool === 'sketch' || tool === 'inpaint_sketch') {
    body.init_image = { data: await paint.pngData(paint.sketched(img, strokes)) };
  }
  if (tool === 'inpaint' || tool === 'inpaint_sketch') {
    body.mask = { data: await paint.pngData(paint.maskOf(img, strokes)) };
  }
  if (tool === 'extend') {
    const pad = extendPad();
    if (!pad.left && !pad.right && !pad.top && !pad.bottom) {
      throw new Error('Say how much room to add on at least one side.');
    }
    const overlap = Math.max(8, Math.round(body.mask_blur * 2));
    const out = paint.extended(img, pad, overlap);
    if (out.width > 4096 || out.height > 4096) throw new Error('That would be bigger than 4096 px.');
    body.init_image = { data: await paint.pngData(out.picture) };
    body.mask = { data: await paint.pngData(out.mask) };
    body.width = out.width;
    body.height = out.height;
    body.inpainting_mask_invert = false;
  }
}

// Per-browser convenience: the form you left is the form you come back to.
function saveForm() {
  const form = readForm();
  if (gen.init && gen.init.path) form.init_path = gen.init.path;   // never the raw picture
  try { localStorage.setItem(FORM_KEY, JSON.stringify(form)); } catch { /* private window */ }
}

function restoreForm() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(FORM_KEY) || 'null'); } catch { /* ignore */ }
  if (saved) {
    const set = (id, v) => { if (v != null && v !== '') $(id).value = v; };
    set('gen-prompt', saved.prompt);
    set('gen-negative', saved.negative_prompt);
    set('gen-steps', saved.steps);
    set('gen-cfg', saved.cfg_scale);
    set('gen-width', saved.width);
    set('gen-height', saved.height);
    set('gen-seed', saved.seed);
    set('gen-count', saved.n_iter);
    set('gen-size-n', saved.batch_size);
    set('gen-clip', saved.clip_skip);
    set('gen-hr-scale', saved.hr_scale);
    set('gen-hr-denoise', saved.denoising_strength);
    set('gen-hr-steps', saved.hr_second_pass_steps);
    $('gen-hr').checked = !!saved.enable_hr;
    set('gen-i2i-denoise', saved.init_denoise);
    set('gen-mask-blur', saved.mask_blur);
    set('gen-mask-fill', saved.inpainting_fill);
    set('gen-mask-pad', saved.inpaint_full_res_padding);
    if (saved.inpaint_full_res != null) $('gen-mask-area').value = saved.inpaint_full_res ? 'masked' : 'whole';
    $('gen-mask-invert').checked = !!saved.inpainting_mask_invert;
    if (saved.extend) ['left', 'right', 'top', 'bottom'].forEach((k) => set(`gen-ext-${k}`, saved.extend[k]));
    set('gen-resize-mode', saved.resize_mode);
    set('gen-resize-scale', saved.resize_scale);
    if (saved.size_mode === 'by' || saved.size_mode === 'to') gen.sizeMode = saved.size_mode;
    const ex = saved.extras || {};
    set('gen-up-scale', ex.upscale_by);
    set('gen-ex-w', ex.upscale_w);
    set('gen-ex-h', ex.upscale_h);
    set('gen-ex-vis2', ex.upscaler_2_visibility);
    set('gen-ex-gfpgan', ex.gfpgan_visibility);
    set('gen-ex-cf', ex.codeformer_visibility);
    set('gen-ex-cfw', ex.codeformer_weight);
    if (ex.upscale_crop != null) $('gen-ex-crop').checked = !!ex.upscale_crop;
    $('gen-ex-first').checked = !!ex.upscale_first;
    if (ex.resize === 'by' || ex.resize === 'to') gen.exMode = ex.resize;
    if (ex.upscaler) gen.pickers.extrasUpscaler.value = ex.upscaler;
    if (ex.upscaler_2) gen.pickers.extrasUpscaler2.value = ex.upscaler_2;
    if (TOOLS[saved.tool]) gen.tool = saved.tool;
    if (saved.mode === 'txt2img' || saved.mode === 'img2img' || saved.mode === 'extras') gen.mode = saved.mode;
    $('gen-ad').checked = !!saved.face_fix;
    if (saved.face) {
      set('gen-ad-denoise', saved.face.denoising_strength);
      set('gen-ad-conf', saved.face.confidence);
      set('gen-ad-prompt', saved.face.prompt);
      gen.pickers.detailer.value = saved.face.model || 'face_yolov8n.pt';
    }
    if (saved.init_path) {
      setInit({ path: saved.init_path }, genUrl(saved.init_path), false);
    }
    gen.pickers.checkpoint.value = saved.checkpoint || '';
    gen.pickers.sampler.value = saved.sampler_name || 'Euler a';
    gen.pickers.scheduler.value = saved.scheduler_label || 'Automatic';
    gen.pickers.upscaler.value = saved.hr_upscaler || 'R-ESRGAN 4x+ Anime6B';
    gen.loras = (saved.loras || []).map((l) => ({
      id: l.id, stem: l.name, name: l.label || l.name, weight: l.weight,
      preview: l.preview || '', triggers: l.triggers || [], base: l.base || '',
    }));
    gen.modules = saved.modules || [];
    gen.lastFamily = checkpointFamily(saved.checkpoint || '');
  } else {
    gen.pickers.sampler.value = 'Euler a';
    gen.pickers.scheduler.value = 'Automatic';
    gen.pickers.upscaler.value = 'R-ESRGAN 4x+ Anime6B';
  }
  paintLoras();
  onFormChange();
}

/** Put a picture's settings back into the form. ``parsed`` is /api/pnginfo's. */
export function applyParsed(result) {
  const parsed = result.parsed;
  if (!parsed) return;
  if (!gen.catalog.models.length && gen.status && gen.status.online) {
    gen.pendingParsed = result;          // pickers need the catalogue to match names
  }
  const p = parsed.params || {};
  const set = (id, v) => { if (v != null && v !== '') $(id).value = v; };

  // LoRAs found in the library become chips; the rest stay as text.
  let prompt = parsed.prompt;
  gen.loras = [];
  (result.loras || []).forEach((lora) => {
    if (!lora.model) return;
    addLora(lora.model, lora.weight);
    prompt = prompt.replace(new RegExp(`\\s*<lora:${escapeRe(lora.name)}(:[^>]*)?>\\s*,?`, 'i'), ' ');
  });
  $('gen-prompt').value = prompt.replace(/\s{2,}/g, ' ').replace(/,\s*$/, '').trim();
  $('gen-negative').value = parsed.negative_prompt || '';

  set('gen-steps', p.Steps);
  set('gen-cfg', p['CFG scale']);
  set('gen-seed', p.Seed);
  set('gen-clip', p['Clip skip']);
  if (p.Size && /^\d+x\d+$/.test(p.Size)) {
    const [w, h] = p.Size.split('x');
    set('gen-width', w);
    set('gen-height', h);
  }
  if (p.Sampler) gen.pickers.sampler.value = p.Sampler;
  if (p['Schedule type']) gen.pickers.scheduler.value = p['Schedule type'];
  if (p.Model) {
    const hit = matchCheckpoint(p.Model);
    if (hit) gen.pickers.checkpoint.value = hit;
  }
  // Neo records the text encoder / VAE as "Module 1", "Module 2", … (no extension).
  const recorded = Object.keys(p).filter((k) => /^Module \d+$/.test(k)).map((k) => p[k]);
  const available = gen.catalog.modules || [];
  gen.modules = recorded
    .map((name) => available.find((m) => m.replace(/\.[^.]+$/, '') === name))
    .filter(Boolean);
  if (!gen.modules.length && currentFamily() === 'anima') gen.modules = defaultModules('anima');
  gen.lastFamily = currentFamily();
  paintModules();
  $('gen-ad').checked = !!p['ADetailer model'];
  if (p['ADetailer model']) {
    gen.pickers.detailer.value = p['ADetailer model'];
    set('gen-ad-denoise', p['ADetailer denoising strength']);
    set('gen-ad-conf', p['ADetailer confidence']);
    $('gen-ad-prompt').value = p['ADetailer prompt'] || '';
  }
  const hires = p['Hires upscale'] || p['Hires upscaler'];
  $('gen-hr').checked = !!hires;
  if (hires) {
    set('gen-hr-scale', p['Hires upscale']);
    set('gen-hr-denoise', p['Denoising strength']);
    set('gen-hr-steps', p['Hires steps']);
    if (p['Hires upscaler']) gen.pickers.upscaler.value = p['Hires upscaler'];
  }
  paintLoras();
  onFormChange();
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/* ------------------------------------------------------------- generating */

async function generate() {
  if (gen.running || !gen.status || !gen.status.online) return;
  saveForm();
  try {
    await ctx.apiPost('/api/generate', await requestBody());
  } catch (err) {
    ctx.toast(err.message, 'error');
  }
}

/** One 'generate' event from the server: progress, a live preview, or the end. */
export function onGenerateEvent(data) {
  const wasRunning = gen.running;
  gen.running = !!data.running;
  $('gen-go').disabled = gen.running || !(gen.status && gen.status.online);
  $('gen-go').textContent = gen.running ? (isUpscale() ? 'Upscaling…' : 'Generating…') : goLabel();
  $('gen-interrupt').hidden = !gen.running;
  $('gen-progress').hidden = !gen.running;

  if (gen.running) {
    const pct = Math.round((data.progress || 0) * 100);
    $('gen-progress-fill').style.width = `${pct}%`;
    let text;
    if (!pct && !data.step) {
      // Nothing sampled yet: Forge loads the checkpoint into VRAM on the
      // first generation after it starts (about a minute on 8 GB), and its
      // time estimate is meaningless until sampling begins.
      text = 'Loading the model… the first image after Forge starts takes about a minute longer';
      gen.progressText = 'Forge · loading the model';
    } else {
      const parts = [];
      if (data.job_count > 1) parts.push(`Image ${Math.min(data.job_no + 1, data.job_count)}/${data.job_count}`);
      if (data.steps) parts.push(`Step ${data.step}/${data.steps}`);
      parts.push(`${pct}%`);
      if (data.eta) parts.push(`${ctx.fmtDuration(data.eta)} left`);
      text = parts.join(' · ');
      gen.progressText = `Forge · generating ${pct}%`;
    }
    $('gen-progress-text').textContent = text;
    if (data.preview) showStage(data.preview);
    paintIndicator();
    return;
  }

  gen.progressText = '';
  paintIndicator();
  if (!wasRunning) return;
  if (data.error) {
    ctx.toast(`Generation failed: ${data.error}`, 'error');
    return;
  }
  if (data.seed != null) gen.lastSeed = data.seed;
  const first = (data.images || [])[0];
  refreshHistory().then(() => { if (first) selectImage(first); });
}

function showStage(src) {
  const img = $('gen-image');
  img.src = src;
  img.hidden = false;
  $('gen-placeholder').hidden = true;
}

/* ---------------------------------------------------------------- history */

async function refreshHistory() {
  let data;
  try { data = await ctx.apiGet('/api/generate?limit=60'); }
  catch { return; }
  if (data.state && data.state.running && !gen.running) onGenerateEvent(data.state);
  gen.history = data.history;
  paintHistoryRow();
  if (data.history.length && !gen.selected) selectImage(data.history[0].path, false);
}

/** Recent pictures: one row only, as many as fit, the last place being
 *  "Show all". Only that row's thumbnails are ever loaded here. */
function paintHistoryRow() {
  const box = $('gen-history');
  const list = gen.history || [];
  box.replaceChildren();
  if (!list.length) {
    box.append(ctx.el('p', 'muted small', 'Nothing generated yet.'));
    return;
  }
  const fit = Math.max(2, Math.floor((box.clientWidth + 8) / (92 + 8)));
  gen.historyFit = fit;
  const more = list.length > fit;
  list.slice(0, more ? fit - 1 : fit).forEach((item) => {
    const b = ctx.el('button', `gen-hist${item.path === gen.selected ? ' on' : ''}`);
    b.type = 'button';
    b.dataset.path = item.path;
    const img = ctx.el('img');
    img.alt = '';
    img.loading = 'lazy';
    img.decoding = 'async';
    img.src = genUrl(item.path);
    b.append(img);
    // Opens the picture large, with its settings beside it, and lets you
    // step through the whole history from there.
    b.onclick = () => viewHistory(item.path);
    box.append(b);
  });
  if (more) {
    const all = ctx.el('button', 'gen-hist gen-hist-all');
    all.type = 'button';
    all.title = 'Show every picture in the outputs folder';
    const bg = ctx.el('img');
    bg.alt = '';
    bg.loading = 'lazy';
    bg.src = genUrl(list[fit - 1].path);
    all.append(bg, ctx.el('span', 'gen-hist-all-label', 'Show all'));
    all.onclick = showAllHistory;
    box.append(all);
  }
}

/** Every picture, newest first, fetched only when asked for. */
function showAllHistory() {
  const load = async () => (await ctx.apiGet('/api/generate?limit=5000')).history;
  ctx.openGrid('Your pictures', load, (list, i) => ctx.openViewer(
    list.map((h) => ({ src: genUrl(h.path, true), path: h.path })), i, null, { info: true }));
}

function viewHistory(path) {
  const list = gen.history && gen.history.some((h) => h.path === path)
    ? gen.history : [{ path }];
  ctx.openViewer(list.map((h) => ({ src: genUrl(h.path, true), path: h.path })),
    list.findIndex((h) => h.path === path), null, { info: true });
}

async function selectImage(path, scrollUp = true) {
  gen.selected = path;
  document.querySelectorAll('.gen-hist').forEach((n) => n.classList.toggle('on', n.dataset.path === path));
  showStage(genUrl(path, true));
  if (scrollUp) scrollWithin(document.querySelector('.gen-output'), $('gen-stage'));
  let info;
  try { info = await ctx.apiPost('/api/pnginfo', { path }); }
  catch (err) { ctx.toast(err.message, 'error'); return; }
  if (gen.selected !== path) return;
  // Only the seed is needed here (for "reuse last seed"). The picture's
  // settings and its actions live in the viewer: click the picture.
  const seed = info.parsed && info.parsed.params.Seed;
  if (seed) gen.lastSeed = Number(seed);
}

/* ----------------------------------- actions the picture viewer calls on */

export function reuseSeed(seed) {
  $('gen-seed').value = seed;
  saveForm();
}

export function useAsInput(path, tool) {
  if (tool === 'upscale' || tool === 'extras') {
    setMode('extras');
  } else {
    setMode('img2img');
    if (TOOLS[tool]) { gen.tool = tool; setToolDenoise(); }
  }
  setInit({ path }, genUrl(path, true));
  scrollWithin(document.querySelector('.gen-form'), $('gen-pic-panel'));
}

export async function showInFolder(path) {
  try {
    const status = gen.status || await ctx.apiGet('/api/forge/status');
    await ctx.apiPost('/api/open-folder', { path: `${status.output_dir}/${path}` });
  } catch (err) { ctx.toast(err.message, 'error'); }
}

/* --------------------------------------------------------------- PNG info */

let piLast = null;
let piSource = null;          // what was inspected, so it can become an img2img input

function bindPngInfo() {
  const drop = $('pi-drop');
  const file = $('pi-file');
  drop.onclick = () => file.click();
  drop.onkeydown = (event) => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); file.click(); }
  };
  file.onchange = () => { if (file.files[0]) readFile(file.files[0]); file.value = ''; };
  ['dragenter', 'dragover'].forEach((type) => drop.addEventListener(type, (event) => {
    event.preventDefault();
    drop.classList.add('over');
  }));
  ['dragleave', 'drop'].forEach((type) => drop.addEventListener(type, () => drop.classList.remove('over')));
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    const item = [...event.dataTransfer.files].find((f) => f.type.startsWith('image/'));
    if (item) readFile(item);
  });
  document.addEventListener('paste', (event) => {
    if (ctx.currentView() !== 'pnginfo') return;
    const item = [...(event.clipboardData?.files || [])].find((f) => f.type.startsWith('image/'));
    if (item) { event.preventDefault(); readFile(item); }
  });
}

function readFile(blob) {
  const reader = new FileReader();
  reader.onload = () => inspect({ data: reader.result }, reader.result);
  reader.readAsDataURL(blob);
}

export function openInPnginfo(path) {
  inspect({ path }, genUrl(path, true));
}

async function inspect(body, src) {
  piSource = { body: body.path ? { path: body.path } : { data: body.data }, src };
  const img = $('pi-image');
  img.src = src;
  img.hidden = false;
  $('pi-hint').hidden = true;
  $('pi-result').replaceChildren(ctx.el('p', 'muted', 'Reading…'));
  try {
    piLast = await ctx.apiPost('/api/pnginfo', body);
  } catch (err) {
    $('pi-result').replaceChildren(ctx.el('p', 'muted', err.message));
    return;
  }
  paintPngInfo(piLast);
}

function paintPngInfo(info) {
  const { el } = ctx;
  const out = $('pi-result');
  out.replaceChildren();
  if (!info.parsed) {
    out.append(el('p', 'muted', 'This picture has no generation settings saved in it. '
      + 'Sites and chat apps often strip them when an image is uploaded.'));
    appendOther(out, info.other);
    return;
  }
  const { parsed } = info;

  const top = el('div', 'row');
  const send = el('button', 'btn primary', 'Send to Generate');
  send.type = 'button';
  send.onclick = () => { applyParsed(info); ctx.showView('generate'); ctx.toast('Settings loaded', 'ok'); };
  top.append(send);
  if (piSource) {
    const asInput = el('button', 'btn', 'Use as img2img input');
    asInput.type = 'button';
    asInput.onclick = () => {
      setMode('img2img');
      setInit(piSource.body, piSource.src);
      ctx.showView('generate');
    };
    top.append(asInput);
  }
  out.append(top);

  out.append(textBlock('Prompt', parsed.prompt));
  if (parsed.negative_prompt) out.append(textBlock('Negative prompt', parsed.negative_prompt));

  if (info.loras.length) {
    const panel = el('section', 'panel pi-section');
    panel.append(el('h3', null, 'LoRAs'));
    info.loras.forEach((lora) => {
      const row = el('div', 'pi-lora');
      row.append(thumbNode(lora.model && lora.model.preview));
      const text = el('div', 'grow');
      text.append(el('strong', null, lora.model ? lora.model.name : lora.name));
      text.append(el('span', 'muted small', lora.model
        ? ` · weight ${lora.weight}` : ` · weight ${lora.weight} · not in your library`));
      row.append(text);
      if (lora.model) {
        const open = el('button', 'btn tiny', 'Open');
        open.type = 'button';
        open.onclick = () => ctx.openDetail(lora.model.id);
        row.append(open);
      }
      panel.append(row);
    });
    out.append(panel);
  }

  const settings = el('section', 'panel pi-section');
  settings.append(el('h3', null, 'Settings'));
  const table = el('dl', 'pi-params');
  Object.entries(parsed.params).forEach(([key, value]) => {
    table.append(el('dt', null, key), el('dd', null, String(value)));
  });
  settings.append(table);
  out.append(settings);

  const raw = el('details', 'panel pi-section');
  raw.append(el('summary', null, 'Raw text'));
  raw.append(el('pre', 'gen-infotext', info.parameters));
  out.append(raw);
  appendOther(out, info.other);
}

function textBlock(title, text) {
  const { el } = ctx;
  const panel = el('section', 'panel pi-section');
  const head = el('div', 'gen-label-row');
  head.append(el('h3', null, title));
  const copy = el('button', 'btn tiny ghost', 'Copy');
  copy.type = 'button';
  copy.onclick = () => ctx.copyText(text, title.toLowerCase());
  head.append(copy);
  panel.append(head, el('p', 'pi-text', text));
  return panel;
}

function appendOther(out, other) {
  const entries = Object.entries(other || {});
  if (!entries.length) return;
  const panel = ctx.el('details', 'panel pi-section');
  panel.append(ctx.el('summary', null, 'Other embedded text'));
  const table = ctx.el('dl', 'pi-params');
  entries.forEach(([k, v]) => table.append(ctx.el('dt', null, k), ctx.el('dd', null, String(v).slice(0, 2000))));
  panel.append(table);
  out.append(panel);
}

/* ------------------------------------------------- checkpoint families */

/** LoRAs restored from an older saved form don't know their base model; ask the library. */
async function fillLoraFamilies() {
  const missing = gen.loras.filter((l) => !l.base && l.id);
  if (!missing.length) return;
  await Promise.all(missing.map(async (lora) => {
    try { lora.base = (await ctx.apiGet(`/api/models/${lora.id}`)).base_model || ''; }
    catch { /* deleted from the library: leave it unknown */ }
  }));
  paintLoras();
  saveForm();
}

function defaultModules(family) {
  if (family !== 'anima') return [];
  const all = gen.catalog.modules || [];
  const encoder = all.find((m) => /anima/i.test(m)) || all.find((m) => /qwen_?3/i.test(m));
  const vae = all.find((m) => /qwen_image_vae/i.test(m)) || all.find((m) => /qwen.*vae/i.test(m));
  return [encoder, vae].filter(Boolean);
}

/** A new checkpoint: when its family changes, bring along what that family needs. */
function onCheckpoint() {
  const family = currentFamily();
  if (family === gen.lastFamily) {
    if (family === 'anima' && !gen.modules.length) gen.modules = defaultModules('anima');
  } else {
    gen.modules = defaultModules(family);
    if (family === 'anima') {
      // Anima's model card: 30–50 steps, CFG 4–5.
      $('gen-steps').value = 30;
      $('gen-cfg').value = 4.5;
      const picked = gen.modules.length === 2 ? 'Text encoder and VAE selected' : 'Pick its text encoder and VAE below';
      ctx.toast(`Anima checkpoint: ${picked}, steps 30, CFG 4.5 (its recommended settings).`, 'ok');
    } else if (gen.lastFamily === 'anima') {
      $('gen-steps').value = 28;
      $('gen-cfg').value = 5.5;
    }
  }
  gen.lastFamily = family;
  paintModules();
  paintLoras();
  saveForm();
}

function paintModules() {
  const all = gen.catalog.modules || [];
  const field = $('gen-modules-field');
  // Shown when the engine has them and the checkpoint needs them (or some are picked).
  field.hidden = !all.length || (currentFamily() !== 'anima' && !gen.modules.length);
  const box = $('gen-modules');
  box.replaceChildren();
  all.forEach((name) => {
    const chip = ctx.el('button', `chip${gen.modules.includes(name) ? ' on' : ''}`, name.replace(/\.safetensors$/i, ''));
    chip.type = 'button';
    chip.setAttribute('aria-pressed', String(gen.modules.includes(name)));
    chip.onclick = () => {
      gen.modules = gen.modules.includes(name)
        ? gen.modules.filter((m) => m !== name) : [...gen.modules, name];
      paintModules();
      saveForm();
    };
    box.append(chip);
  });
}

/* ---------------------------------------------------------------- img2img */

function bindImg2Img() {
  const drop = $('gen-i2i-drop');
  const file = $('gen-i2i-file');
  bindDrop(drop, file, readInit);
  bindDrop($('gen-mask-drop'), $('gen-mask-file'), readMask);
  $('gen-i2i-clear').onclick = () => {
    gen.init = null;
    gen.initFull = '';
    gen.initImg = null;
    clearMarks();
    $('gen-i2i-img').hidden = true;
    $('gen-i2i-preview').hidden = true;
    $('gen-i2i-hint').hidden = false;
    $('gen-i2i-drop').classList.remove('has-image');
    onFormChange();
  };
  document.querySelectorAll('#gen-tools [data-tool]').forEach((b) => {
    b.onclick = () => { gen.tool = b.dataset.tool; setToolDenoise(); onFormChange(); };
  });
  bindSegment('gen-size-mode', (v) => { gen.sizeMode = v; });
  bindSegment('gen-ex-mode', (v) => { gen.exMode = v; });
  $('gen-i2i-edit').onclick = editPicture;
  [['+128 all round', [128, 128, 128, 128]], ['+256 below', [0, 0, 0, 256]],
    ['+256 sides', [256, 256, 0, 0]], ['To 16:9', 'wide'], ['None', [0, 0, 0, 0]]]
    .forEach(([label, v]) => {
      const b = ctx.el('button', 'btn tiny ghost', label);
      b.type = 'button';
      b.onclick = async () => {
        let sides = v;
        if (v === 'wide') {
          const img = await initImage().catch(() => null);
          if (!img) return;
          const w = Math.max(img.naturalWidth, Math.round((img.naturalHeight * 16) / 9));
          const add = Math.round((w - img.naturalWidth) / 16) * 8;
          sides = [add, add, 0, 0];
        }
        ['left', 'right', 'top', 'bottom'].forEach((k, i) => { $(`gen-ext-${k}`).value = sides[i]; });
        onFormChange();
      };
      $('gen-ext-presets').append(b);
    });
}

/** Click, Enter or drop a picture on ``zone`` to read it with ``read``. */
function bindDrop(zone, input, read) {
  zone.onclick = () => input.click();
  zone.onkeydown = (event) => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
  };
  input.onchange = () => { if (input.files[0]) read(input.files[0]); input.value = ''; };
  ['dragenter', 'dragover'].forEach((type) => zone.addEventListener(type, (event) => {
    event.preventDefault();
    zone.classList.add('over');
  }));
  ['dragleave', 'drop'].forEach((type) => zone.addEventListener(type, () => zone.classList.remove('over')));
  zone.addEventListener('drop', (event) => {
    event.preventDefault();
    const item = [...event.dataTransfer.files].find((f) => f.type.startsWith('image/'));
    if (item) read(item);
  });
}

/** A row of buttons that acts as one choice (data-v on each). */
function bindSegment(id, set) {
  $(id).querySelectorAll('[data-v]').forEach((b) => {
    b.onclick = () => { set(b.dataset.v); onFormChange(); };
  });
}

function paintSegment(id, value) {
  $(id).querySelectorAll('[data-v]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === value)));
}

function readMask(blob) {
  const reader = new FileReader();
  reader.onload = () => {
    gen.maskUpload = reader.result;
    $('gen-mask-img').src = reader.result;
    $('gen-mask-img').hidden = false;
    $('gen-mask-hint').hidden = true;
    $('gen-mask-drop').classList.add('has-image');
    onFormChange();
  };
  reader.readAsDataURL(blob);
}

/* ------------------------------------------------- Generate's three pages

   One form, three pages, as in Forge's own tabs: Text to image, Image to
   image and Extras. Each shows only its own settings (CSS reads
   body[data-gen]); the prompt, checkpoint and sampler settings are shared by
   the first two. PNG Info sits in the same menu. */

const MODES = {
  txt2img: 'Text to image', img2img: 'Image to image', extras: 'Extras', pnginfo: 'PNG Info',
};

function bindGenMenu() {
  const btn = $('nav-generate');
  const list = $('nav-gen-list');
  const items = () => [...list.querySelectorAll('[data-gen]')].filter((b) => b.offsetParent !== null);
  const close = (focus = false) => {
    list.hidden = true;
    btn.setAttribute('aria-expanded', 'false');
    if (focus) btn.focus();
  };
  const open = () => {
    paintNav();
    list.hidden = false;
    btn.setAttribute('aria-expanded', 'true');
    const all = items();
    (all.find((b) => b.getAttribute('aria-checked') === 'true') || all[0]).focus();
  };
  btn.onclick = () => {
    // A gallery-only set-up has nothing to generate with: straight to PNG Info.
    if (document.body.dataset.mode === 'gallery') { ctx.showView('pnginfo'); return; }
    if (list.hidden) open(); else close();
  };
  btn.onkeydown = (event) => {
    if (event.key === 'ArrowDown' && list.hidden && document.body.dataset.mode !== 'gallery') {
      event.preventDefault();
      open();
    }
  };
  list.onclick = (event) => {
    const b = event.target.closest('[data-gen]');
    if (!b) return;
    close();
    openMode(b.dataset.gen);
  };
  list.onkeydown = (event) => {
    const all = items();
    const i = all.indexOf(document.activeElement);
    if (event.key === 'Escape') { event.preventDefault(); close(true); } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      all[(i + 1) % all.length].focus();
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      all[(i - 1 + all.length) % all.length].focus();
    } else if (event.key === 'Tab') close();
  };
  document.addEventListener('pointerdown', (event) => {
    if (!list.hidden && !event.target.closest('#nav-gen-menu')) close();
  });
}

/** Go to one of Generate's pages (or PNG Info). */
export function openMode(mode) {
  if (mode === 'pnginfo') { ctx.showView('pnginfo'); return; }
  setMode(mode);
  ctx.showView('generate');
}

function setMode(mode) {
  if (!MODES[mode] || mode === 'pnginfo') return;
  gen.mode = mode;
  document.body.dataset.gen = mode;
  onFormChange();
  paintNav();
}

/** The nav button names the page you are on. */
export function paintNav() {
  const view = ctx.currentView();
  const galleryOnly = document.body.dataset.mode === 'gallery';
  let label = 'Generate';
  if (galleryOnly) label = 'PNG Info';
  else if (view === 'generate') label = MODES[gen.mode];
  else if (view === 'pnginfo') label = 'PNG Info';
  $('nav-gen-label').textContent = label;
  const current = view === 'pnginfo' ? 'pnginfo' : view === 'generate' ? gen.mode : '';
  $('nav-gen-list').querySelectorAll('[data-gen]').forEach((b) => {
    b.setAttribute('aria-checked', String(b.dataset.gen === current));
  });
}

/* What each img2img tool does with the starting picture. */
const TOOLS = {
  img2img: { label: 'Generate', denoise: 0.55,
    note: 'Redraws the whole picture from your prompt. Low denoising keeps it close; high changes more.' },
  sketch: { label: 'Generate', denoise: 0.6, paint: true,
    note: 'Draw rough shapes and colours on the picture; the whole picture is redrawn following them.' },
  inpaint: { label: 'Inpaint', denoise: 0.75, paint: true, mask: true,
    note: 'Paint over the part to change. Only that part is redrawn, from your prompt.' },
  inpaint_sketch: { label: 'Inpaint', denoise: 0.7, paint: true, mask: true,
    note: 'Draw colours over the part to change. Only that part is redrawn, following your colours.' },
  inpaint_upload: { label: 'Inpaint', denoise: 0.75, mask: true, upload: true,
    note: 'Use a mask you made elsewhere: white is redrawn, black is kept.' },
  extend: { label: 'Extend', denoise: 0.9, mask: true,
    note: 'Adds room around the picture and fills it to match (outpainting). Describe the whole scene in the prompt.' },
};

const isUpscale = () => gen.mode === 'extras';
function goLabel() {
  if (gen.mode === 'img2img') return (TOOLS[gen.tool] || TOOLS.img2img).label;
  if (gen.mode === 'extras') {
    const up = (gen.pickers.extrasUpscaler && gen.pickers.extrasUpscaler.value) || 'R-ESRGAN 4x+ Anime6B';
    return up !== 'None' ? 'Upscale' : 'Restore faces';
  }
  return 'Generate';
}

function setToolDenoise() {
  const t = TOOLS[gen.tool];
  if (t && t.denoise != null) $('gen-i2i-denoise').value = t.denoise;
}

function clearMarks() {
  gen.marks = { sketch: [], inpaint: [], inpaint_sketch: [] };
}

/** Show the chosen page and tool, and only the options they use. */
function paintTool() {
  if (!TOOLS[gen.tool]) gen.tool = 'img2img';
  const i2i = gen.mode === 'img2img';
  const t = TOOLS[gen.tool];
  document.querySelectorAll('#gen-tools [data-tool]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.tool === gen.tool));
  });
  $('gen-tool-note').textContent = i2i ? t.note
    : 'Upscale a picture and restore faces, as in Forge\u2019s Extras tab. The prompt is not used.';
  const strokes = gen.marks[gen.tool] || [];
  const painting = i2i && t.paint && gen.init;
  $('gen-i2i-edit').hidden = !painting;
  $('gen-i2i-edit').textContent = strokes.length ? 'Edit painting' : 'Paint on the picture';
  $('gen-i2i-marks').hidden = !painting;
  $('gen-i2i-marks').textContent = strokes.length
    ? `${strokes.length} stroke${strokes.length === 1 ? '' : 's'}` : 'Nothing painted yet.';
  $('gen-mask-drop').hidden = !(i2i && t.upload);
  $('gen-mask-fields').hidden = !t.mask;
  $('gen-mask-invert-field').hidden = gen.tool !== 'inpaint' && gen.tool !== 'inpaint_upload';
  $('gen-mask-pad-field').hidden = $('gen-mask-area').value !== 'masked' || gen.tool === 'extend';
  $('gen-mask-area').closest('.gen-field').hidden = gen.tool === 'extend';
  const fill = $('gen-mask-fill').value;
  $('gen-mask-note').textContent = gen.tool === 'extend' ? 'Masked content "Original" starts from '
    + 'the stretched edges; "Fill" or "Latent noise" give the model a freer hand.'
    : fill === '2' || fill === '3' ? 'Latent noise / nothing need a high denoising strength (0.9 or more).' : '';
  $('gen-extend-fields').hidden = gen.tool !== 'extend';
  // Extend works out its own size; the others follow "Resize by / to".
  $('gen-resize-fields').hidden = gen.tool === 'extend';
  paintSegment('gen-size-mode', gen.sizeMode);
  $('gen-resize-scale-field').hidden = gen.sizeMode !== 'by';
  $('gen-width').closest('.gen-field.span-all').classList.toggle('is-off',
    i2i && (gen.sizeMode === 'by' || gen.tool === 'extend'));
  paintSegment('gen-ex-mode', gen.exMode);
  $('gen-ex-by-field').hidden = gen.exMode !== 'by';
  document.querySelectorAll('.ex-to').forEach((n) => { n.hidden = gen.exMode !== 'to'; });
  if (!gen.running && gen.status && gen.status.online) $('gen-go').textContent = goLabel();
  paintSizes();
  paintPreview();
}

const extendPad = () => ({
  left: Math.max(0, Number($('gen-ext-left').value) || 0),
  right: Math.max(0, Number($('gen-ext-right').value) || 0),
  top: Math.max(0, Number($('gen-ext-top').value) || 0),
  bottom: Math.max(0, Number($('gen-ext-bottom').value) || 0),
});

/** img2img's output size when resizing by a scale: the picture's, scaled, to a multiple of 8. */
function scaledSize(img) {
  const by = Math.max(0.05, Number($('gen-resize-scale').value) || 1);
  let w = img.naturalWidth * by;
  let h = img.naturalHeight * by;
  const fit = Math.min(1, 4096 / Math.max(w, h));
  w = Math.max(64, Math.round((w * fit) / 8) * 8);
  h = Math.max(64, Math.round((h * fit) / 8) * 8);
  return { width: w, height: h };
}

function paintSizes() {
  const img = gen.initImg;
  const known = img && img.naturalWidth;
  const from = known ? `${img.naturalWidth}×${img.naturalHeight}` : '';
  $('gen-ext-size').textContent = known && gen.tool === 'extend'
    ? (() => { const s = paint.extendSize(img, extendPad()); return `${from} → ${s.width}×${s.height}`; })() : '';
  if (known && gen.sizeMode === 'by') {
    const s = scaledSize(img);
    $('gen-resize-note').textContent = `${from} → ${s.width}×${s.height}`;
  } else {
    $('gen-resize-note').textContent = 'Uses Width and Height below.';
  }
  let up = '';
  if (known) {
    const by = Number($('gen-up-scale').value) || 1;
    up = gen.exMode === 'by'
      ? `${from} → ${Math.round(img.naturalWidth * by)}×${Math.round(img.naturalHeight * by)}`
      : `${from} → ${$('gen-ex-w').value}×${$('gen-ex-h').value}`;
  }
  $('gen-up-size').textContent = up;
}

/** The full-size starting picture, loaded once (painting needs its pixels). */
async function initImage() {
  if (!gen.initFull) throw new Error('Choose a starting picture first.');
  if (!gen.initImg || gen.initImg.dataset.src !== gen.initFull) {
    const img = await paint.loadImage(gen.initFull);
    img.dataset.src = gen.initFull;
    gen.initImg = img;
  }
  return gen.initImg;
}

let previewTicket = 0;
/** The box shows what will be sent: strokes, or the added room for Extend. */
async function paintPreview() {
  const ticket = ++previewTicket;
  const i2i = gen.mode === 'img2img';
  const strokes = i2i ? (gen.marks[gen.tool] || []) : [];
  const canvas = $('gen-i2i-preview');
  if (!gen.init) { canvas.hidden = true; return; }
  let img;
  try { img = await initImage(); } catch { return; }
  if (ticket !== previewTicket) return;
  paintSizes();
  if (!strokes.length && !(i2i && gen.tool === 'extend')) {
    canvas.hidden = true;
    $('gen-i2i-img').hidden = false;
    return;
  }
  paint.preview(canvas, img, strokes, gen.tool, extendPad());
  canvas.hidden = false;
  $('gen-i2i-img').hidden = true;
}

async function editPicture() {
  let img;
  try { img = await initImage(); } catch (err) { ctx.toast(err.message, 'error'); return; }
  const tool = gen.tool;
  const result = await paint.openEditor({ img, strokes: gen.marks[tool] || [], mode: tool, brush: gen.brush });
  if (result) gen.marks[tool] = result;
  paintTool();
}

function readInit(blob) {
  const reader = new FileReader();
  reader.onload = () => setInit({ data: reader.result }, reader.result);
  reader.readAsDataURL(blob);
}

/** Show the starting picture and size the output to match it. */
function setInit(source, src, resize = true) {
  gen.init = source;
  gen.initFull = source.path ? genUrl(source.path, true) : source.data;
  gen.initImg = null;
  clearMarks();
  const img = $('gen-i2i-img');
  img.onload = () => {
    if (!resize) return;
    let w = img.naturalWidth;
    let h = img.naturalHeight;
    const scale = Math.min(1, 2048 / Math.max(w, h));
    w = Math.round((w * scale) / 8) * 8;
    h = Math.round((h * scale) / 8) * 8;
    if (w >= 64 && h >= 64) { $('gen-width').value = w; $('gen-height').value = h; }
    onFormChange();
  };
  img.src = src;
  img.hidden = false;
  $('gen-i2i-hint').hidden = true;
  $('gen-i2i-drop').classList.add('has-image');
  onFormChange();
}

/* ------------------------------------------------------------------ cover */

const shortName = (name) => {
  const head = String(name || '').split('|')[0].replace(/\[.*?\]/g, '').trim();
  return head.length > 22 ? `${head.slice(0, 21)}…` : head;
};

export async function setCover(model, path) {
  try {
    const res = await ctx.apiPost(`/api/models/${model.id}/cover`, { path });
    if (res.model && ctx.modelChanged) ctx.modelChanged(res.model);
    gen.loras.filter((l) => l.id === model.id).forEach((l) => { l.preview = res.preview; });
    paintLoras();
    ctx.toast(`New cover set for ${shortName(model.name)}. The old preview is kept.`, 'ok');
  } catch (err) { ctx.toast(err.message, 'error'); }
}

/* ------------------------------------------------------------------ utils */

/** Bring ``target`` into view by scrolling ``box`` only.
 *
 *  Element.scrollIntoView also scrolls every scrollable ancestor — including
 *  <body>, which is overflow:hidden here. That shifted the whole page up with
 *  no scrollbar to bring it back. */
function scrollWithin(box, target) {
  if (!box || !target) return;
  const b = box.getBoundingClientRect();
  const t = target.getBoundingClientRect();
  if (t.top < b.top) box.scrollTop += t.top - b.top - 8;
  else if (t.bottom > b.bottom) box.scrollTop += Math.min(t.bottom - b.bottom + 8, t.top - b.top - 8);
}

function debounce(fn, ms) {
  let timer = 0;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), ms); };
}
