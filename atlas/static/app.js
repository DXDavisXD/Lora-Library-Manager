/* Lora Atlas — client
 *
 * Two ideas carry the whole file:
 *
 * 1. Virtualised grid. Cards are a fixed size, so row/column geometry is pure
 *    arithmetic and only the visible window (plus a small overscan) is ever in
 *    the DOM. 1500 models cost the same as 50.
 * 2. No polling. One EventSource carries jobs, stats and logs. The UI is a
 *    function of pushed state.
 *
 * Rows of model data are fetched a page at a time and cached by absolute index,
 * so scrolling back never refetches.
 */

import {
  initGenerate, activateGenerate, onGenerateEvent, onForgeEvent, addLora, applyParsed,
  reuseSeed, useAsInput, showInFolder, setCover,
} from './generate.js';

const CARD_W = 224, CARD_H = 396, GAP = 16, OVERSCAN_ROWS = 3;

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};

/* ------------------------------------------------------------------ state */

const EMPTY_FILTERS = {
  q: '', sort: 'name', base_model: '', creator: '', collection: '', category: '', subcategory: '',
  uncategorised: false,
  favorite: false, rated: false, has_notes: false, has_triggers: false,
  meta_state: '', missing_preview: false, nsfw: '',
};

const state = {
  filters: { ...EMPTY_FILTERS },
  pageSize: 120,
  total: 0,                // rows matching the current filters
  libraryTotal: 0,         // rows in the library, for the "N of M" brand count
  detailId: null,          // model currently open in the detail panel
  baseModels: [],          // facet data the top-bar pickers read on open
  sorts: [],
  items: new Map(),        // absolute index -> model
  pending: new Set(),      // page numbers in flight
  columns: 1,
  offsetX: 0,              // horizontal centring offset for the grid
  rendered: new Map(),     // absolute index -> element
  bootstrap: null,
  currentJob: null,
  followConsole: true,
  view: 'gallery',
  categories: [],          // category tree for the cascade
  uncategorised: 0,        // models no collection has claimed
};

/* -------------------------------------------------------------- transport */

async function apiCall(path, options = {}) {
  const response = await fetch(path, {
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  let payload = null;
  try { payload = await response.json(); } catch { /* empty body */ }
  if (!response.ok) {
    const message = (payload && payload.error) || `HTTP ${response.status}`;
    throw new Error(message);
  }
  return payload;
}

const apiGet = (path) => apiCall(path);
const apiPost = (path, body) =>
  apiCall(path, { method: 'POST', body: JSON.stringify(body || {}) });

/* ------------------------------------------------------------------ toast */

function toast(message, kind = 'info', sticky = false) {
  const node = el('div', `toast ${kind}`);
  node.append(el('div', 'grow', message));
  const close = el('button', null, '✕');
  close.setAttribute('aria-label', 'Dismiss');
  close.onclick = () => node.remove();
  node.append(close);
  $('toasts').append(node);
  // Errors persist until dismissed; a failure that vanishes in four seconds is
  // a failure the user never read.
  if (!sticky && kind !== 'error') setTimeout(() => node.remove(), 4200);
}

/* ------------------------------------------------------------- formatting */

const fmtBytes = (n) => {
  if (!n) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  return `${(n / 1024 ** i).toFixed(i ? 1 : 0)} ${units[i]}`;
};

const fmtDuration = (seconds) => {
  if (seconds == null || !isFinite(seconds)) return '';
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
};

const fmtTime = (ts) => ts ? new Date(ts * 1000).toLocaleTimeString() : '';

/* ------------------------------------------------------------ data paging */

function queryString(page) {
  const params = new URLSearchParams();
  const f = state.filters;
  if (f.q) params.set('q', f.q);
  if (f.sort) params.set('sort', f.sort);
  if (f.base_model) params.set('base_model', f.base_model);
  if (f.creator) params.set('creator', f.creator);
  if (f.collection) params.set('collection', f.collection);
  if (f.uncategorised) {
    params.set('uncategorised', '1');
  } else {
    if (f.category) params.set('category', f.category);
    if (f.subcategory) params.set('subcategory', f.subcategory);
  }
  if (f.favorite) params.set('favorite', '1');
  if (f.rated) params.set('rated', '1');
  if (f.has_notes) params.set('has_notes', '1');
  if (f.has_triggers) params.set('has_triggers', '1');
  if (f.meta_state) params.set('meta_state', f.meta_state);
  if (f.missing_preview) params.set('missing_preview', '1');
  if (f.nsfw) params.set('nsfw', f.nsfw);
  params.set('page', String(page));
  params.set('page_size', String(state.pageSize));
  return params.toString();
}

async function loadPage(page) {
  if (state.pending.has(page)) return;
  state.pending.add(page);
  try {
    const data = await apiGet(`/api/models?${queryString(page)}`);
    state.total = data.total;
    const base = (data.page - 1) * data.page_size;
    data.items.forEach((item, offset) => state.items.set(base + offset, item));
    updateResultCount();
    layout();
  } catch (err) {
    toast(`Could not load models: ${err.message}`, 'error');
  } finally {
    state.pending.delete(page);
  }
}

function resetResults() {
  state.items.clear();
  state.pending.clear();
  state.rendered.forEach((node) => node.remove());
  state.rendered.clear();
  state.total = 0;
  $('scroller').scrollTop = 0;
  loadPage(1);
}

/* ------------------------------------------------------------ virtual grid */

function measureUsable() {
  const scroller = $('scroller');
  const styles = getComputedStyle(scroller);
  return scroller.clientWidth
    - parseFloat(styles.paddingLeft) - parseFloat(styles.paddingRight);
}

function layout() {
  const usable = measureUsable();
  // The gallery may be hidden (Manage view), or not yet laid out on first
  // paint — either way it measures 0 wide and a column count from that would
  // be wrong. Skip, and let the ResizeObserver in observeGridWidth() re-run
  // this the moment the element actually has a width.
  if (usable <= 0) { state.layoutDeferred = true; return; }
  state.layoutDeferred = false;
  state.columns = Math.max(1, Math.floor((usable + GAP) / (CARD_W + GAP)));
  // Fixed-width cards rarely tile a container exactly, which leaves a ragged
  // gutter on the right that reads as "empty grid". Centre the columns so any
  // leftover splits evenly to both sides instead.
  const contentWidth = state.columns * CARD_W + (state.columns - 1) * GAP;
  state.offsetX = Math.max(0, Math.round((usable - contentWidth) / 2));
  const rows = Math.ceil(state.total / state.columns);
  $('spacer').style.height = `${Math.max(0, rows * (CARD_H + GAP) - GAP)}px`;
  $('empty').hidden = state.total !== 0;
  render();
}

/** Re-lay-out whenever the grid's width actually changes.
 *
 * This is the single mechanism behind first paint, the sidebar collapsing, and
 * window resizing — all of them are "the scroller changed width". Relying on a
 * one-shot layout at startup meant a load that raced the stylesheet left the
 * gallery permanently empty.
 */
function observeGridWidth() {
  const scroller = $('scroller');
  if (!scroller || typeof ResizeObserver === 'undefined') return;
  let lastWidth = -1;
  const observer = new ResizeObserver(() => {
    const width = scroller.clientWidth;
    if (width <= 0) return;
    if (width === lastWidth && !state.layoutDeferred) return;
    lastWidth = width;
    // The column count changes with width, so every cached card position is
    // stale — drop them and rebuild.
    state.rendered.forEach((node) => node.remove());
    state.rendered.clear();
    layout();
  });
  observer.observe(scroller);
}

function render() {
  const scroller = $('scroller');
  const grid = $('grid');
  const rowHeight = CARD_H + GAP;
  const firstRow = Math.max(0, Math.floor(scroller.scrollTop / rowHeight) - OVERSCAN_ROWS);
  const visibleRows = Math.ceil(scroller.clientHeight / rowHeight) + OVERSCAN_ROWS * 2;

  const start = firstRow * state.columns;
  const end = Math.min(state.total, (firstRow + visibleRows) * state.columns);

  // Pull in any page covering the window that we do not already hold.
  for (let index = start; index < end; index += state.pageSize) {
    if (!state.items.has(index)) loadPage(Math.floor(index / state.pageSize) + 1);
  }
  if (end > start && !state.items.has(end - 1)) {
    loadPage(Math.floor((end - 1) / state.pageSize) + 1);
  }

  const needed = new Set();
  for (let index = start; index < end; index++) {
    needed.add(index);
    if (state.rendered.has(index)) continue;
    const item = state.items.get(index);
    if (!item) continue;
    const card = buildCard(item, index);
    grid.append(card);
    state.rendered.set(index, card);
  }

  // Recycle anything that scrolled out of the window.
  state.rendered.forEach((node, index) => {
    if (!needed.has(index)) {
      node.remove();
      state.rendered.delete(index);
    }
  });
}

let renderScheduled = false;

/** Coalesce render requests to one per frame.
 *
 * requestAnimationFrame is the right primitive while the tab is visible, but it
 * is not guaranteed to run when it is not — so pick the scheduler that will
 * actually fire rather than assuming rAF always does.
 */
function scheduleRender() {
  if (renderScheduled) return;
  renderScheduled = true;
  const run = () => { renderScheduled = false; render(); };
  if (document.visibilityState === 'hidden') setTimeout(run, 16);
  else requestAnimationFrame(run);
}

function positionOf(index) {
  const row = Math.floor(index / state.columns);
  const col = index % state.columns;
  return { top: row * (CARD_H + GAP), left: (state.offsetX || 0) + col * (CARD_W + GAP) };
}

/* Thumbnail URLs that have finished loading at least once. Only strings, and
 * capped, so a long session over a huge library cannot grow it without bound;
 * Set iteration order is insertion order, which makes eviction FIFO. */
const seenThumbs = new Set();
const SEEN_THUMBS_MAX = 5000;

function rememberThumb(src) {
  if (seenThumbs.has(src)) return;
  seenThumbs.add(src);
  if (seenThumbs.size > SEEN_THUMBS_MAX) seenThumbs.delete(seenThumbs.values().next().value);
}

function buildCard(item, index) {
  const { top, left } = positionOf(index);
  const card = el('article', 'card');
  card.style.transform = `translate(${left}px, ${top}px)`;
  card.tabIndex = 0;
  card.setAttribute('role', 'button');
  card.setAttribute('aria-label', `${item.name}. Open details.`);

  const thumb = el('div', 'card-thumb');
  if (item.preview) {
    const img = el('img');
    const src = `/media/${item.preview.split('/').map(encodeURIComponent).join('/')}`;
    img.alt = '';
    // No loading="lazy": the grid only builds the visible rows plus overscan,
    // and the overscan exists precisely so those images start early. Lazy
    // loading deferred them until they were nearly on screen — the late ones.
    img.decoding = 'async';
    // A card scrolled back into view is a rebuilt element, but its image is
    // already in the browser cache. Show it at once instead of fading in from
    // blank again, which is what made every revisit look like a reload.
    if (seenThumbs.has(src)) img.classList.add('loaded', 'instant');
    img.src = src;
    img.addEventListener('load', () => {
      img.classList.add('loaded');
      rememberThumb(src);
    }, { once: true });
    img.addEventListener('error', () => {
      img.remove();
      thumb.append(el('div', 'placeholder', 'unreadable'));
    }, { once: true });
    thumb.append(img);
  } else {
    thumb.append(el('div', 'placeholder', 'no preview'));
  }

  // Top-left: provider + base model. Kept to two so the corner stays readable.
  const topBadges = el('div', 'card-badges card-badges-top');
  if (item.provider) topBadges.append(el('span', `badge provider ${item.provider}`, item.provider));
  if (item.base_model) topBadges.append(el('span', 'badge', item.base_model));
  if (item.nsfw) topBadges.append(el('span', 'badge nsfw', 'NSFW'));
  thumb.append(topBadges);

  // Bottom-left: at-a-glance personal state — the indicators the flat rating
  // star made too easy to miss. Only shown when the model actually has them.
  const marks = el('div', 'card-marks');
  if (item.rating) {
    const r = el('span', 'mark mark-rating');
    r.title = `Rated ${item.rating}/5`;
    r.append(starSvg(), document.createTextNode(String(item.rating)));
    marks.append(r);
  }
  if ((item.user_tags || []).length) {
    const t = el('span', 'mark mark-tags', `🏷 ${item.user_tags.length}`);
    t.title = `${item.user_tags.length} custom tag(s)`;
    marks.append(t);
  }
  if (item.notes) {
    const n = el('span', 'mark mark-notes', '📝');
    n.title = 'Has notes';
    marks.append(n);
  }
  if ((item.personal_triggers || []).length) {
    const pt = el('span', 'mark mark-trig', `✦ ${item.personal_triggers.length}`);
    pt.title = `${item.personal_triggers.length} personal trigger(s)`;
    marks.append(pt);
  }
  if (item.image_count) {
    const g = el('span', 'mark mark-pics', `🖼 ${item.image_count}`);
    g.title = `${item.image_count} of your picture${item.image_count > 1 ? 's' : ''} used this LoRA`;
    marks.append(g);
  }
  if (item.meta_state !== 'complete') {
    const w = el('span', 'mark mark-warn', item.meta_state === 'missing' ? 'no meta' : 'partial');
    marks.append(w);
  }
  if (marks.childElementCount) thumb.append(marks);

  const fav = el('button', `card-fav${item.favorite ? ' on' : ''}`);
  fav.type = 'button';
  fav.setAttribute('aria-label', item.favorite ? 'Remove from favourites' : 'Add to favourites');
  fav.setAttribute('aria-pressed', String(!!item.favorite));
  fav.innerHTML = '<svg viewBox="0 0 24 24"><use href="#i-star"></use></svg>';
  fav.onclick = async (event) => {
    event.stopPropagation();
    await toggleFavourite(item, index, fav);
  };
  thumb.append(fav);

  const body = el('div', 'card-body');
  body.append(el('div', 'card-title', item.name));
  if (item.creator) {
    // A real button, not the whole card: clicking the artist name filters the
    // gallery to their other models without opening this one's detail view.
    const by = el('button', 'card-sub card-sub-creator', `by ${item.creator}`);
    by.type = 'button';
    by.title = `Show everything by ${item.creator}`;
    by.onclick = (event) => { event.stopPropagation(); applyCreatorFilter(item.creator); };
    body.append(by);
  }
  // Folder gives the organisational context the old cards had.
  if (item.folder) {
    const folder = el('div', 'card-folder', item.folder.split('/').slice(-2).join(' / '));
    folder.title = item.folder;
    body.append(folder);
  }

  const foot = el('div', 'card-foot');
  const trigCount = (item.trained_words || []).length + (item.personal_triggers || []).length;
  foot.append(el('span', 'card-foot-item', trigCount ? `${trigCount} triggers` : 'no triggers'));
  foot.append(el('span', 'card-foot-item', fmtBytes(item.size)));
  body.append(foot);

  card.append(thumb, body);
  const open = () => openDetail(item.id);
  card.onclick = open;
  // Hovering is the earliest honest signal that this card is about to be
  // opened, and it beats the click by a long way.
  card.onpointerenter = () => warmPalette(item.id, thumb.querySelector('img'));
  card.onkeydown = (event) => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
  };
  return card;
}

function starSvg() {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '11');
  svg.setAttribute('height', '11');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', '#i-star');
  svg.append(use);
  return svg;
}

async function toggleFavourite(item, index, button) {
  const next = !item.favorite;
  button.classList.toggle('on', next);
  button.setAttribute('aria-pressed', String(next));
  button.setAttribute('aria-label', next ? 'Remove from favourites' : 'Add to favourites');
  try {
    await apiPost(`/api/models/${item.id}/user`, { favorite: next });
    item.favorite = next;
    state.items.set(index, item);
  } catch (err) {
    button.classList.toggle('on', !next);       // roll the optimistic update back
    toast(`Could not save: ${err.message}`, 'error');
  }
}

/* ------------------------------------------------------ detail modal (3-col) */

let lastFocused = null;

async function openDetail(id) {
  state.detailId = id;          // so the tint can find this model's cached palette
  lastFocused = document.activeElement;
  $('modal-backdrop').hidden = false;
  $('detail-modal').hidden = false;
  $('dm-left').replaceChildren(el('p', 'muted', 'Loading…'));
  $('dm-middle').replaceChildren();
  $('dm-right').replaceChildren();
  $('modal-close').focus();
  document.body.classList.add('modal-open');

  try {
    const model = await apiGet(`/api/models/${id}`);
    renderDetail(model);
  } catch (err) {
    $('dm-left').replaceChildren(el('p', 'muted', `Could not load: ${err.message}`));
  }
}

function closeDetail() {
  $('detail-modal').hidden = true;
  $('modal-backdrop').hidden = true;
  document.body.classList.remove('modal-open');
  if (lastFocused && lastFocused.isConnected) lastFocused.focus();
}

function renderDetail(model) {
  $('detail-modal').setAttribute('aria-label', model.name);
  // Left column = a scrolling body + a genuinely fixed action footer that the
  // body scrolls under, so the three buttons never move.
  const body = el('div', 'dm-left-body');
  body.append(...detailLeft(model));
  $('dm-left').replaceChildren(body, detailActions(model));
  $('dm-middle').replaceChildren(...detailMiddle(model));
  $('dm-right').replaceChildren(...detailRight(model));
  body.scrollTop = 0;
}

/* --- shared bits --- */

function sectionTitle(text) {
  return el('h3', 'dm-section-title', text);
}

function copyChip(word) {
  const chip = el('button', 'chip copyable', word);
  chip.type = 'button';
  chip.title = 'Copy to clipboard';
  chip.onclick = async () => {
    try {
      await navigator.clipboard.writeText(word);
      toast(`Copied “${word}”`, 'ok');
    } catch { toast('Clipboard blocked by the browser', 'error'); }
  };
  return chip;
}

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    toast(`Copied ${label}`, 'ok');
  } catch { toast('Clipboard blocked by the browser', 'error'); }
}

/* --- tinting the detail view from its preview --- */

function rgbToHsl(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  const l = (max + min) / 2;
  if (max === min) return [0, 0, l];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h;
  if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) / 6;
  else if (max === g) h = ((b - r) / d + 2) / 6;
  else h = ((r - g) / d + 4) / 6;
  return [h, s, l];
}

/** The most *present* colour in an image, not the average — averaging any real
 *  picture returns mud.
 *
 *  Pixels are bucketed by hue and each bucket is weighted by saturation, so a
 *  small area of strong colour outranks a large flat wash. Near-black,
 *  near-white and near-grey pixels are dropped outright: they carry no usable
 *  hue and, being most of a typical image, would win on count alone.
 *  Returns null when there is nothing colourful enough to be worth using.
 */
function dominantColour(img) {
  const N = 40;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = N;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  let data;
  try {
    ctx.drawImage(img, 0, 0, N, N);
    data = ctx.getImageData(0, 0, N, N).data;
  } catch {
    return null;                    // tainted canvas; previews are same-origin
  }

  const buckets = new Map();
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 128) continue;
    const [h, s, l] = rgbToHsl(data[i], data[i + 1], data[i + 2]);
    if (l < 0.12 || l > 0.92 || s < 0.18) continue;
    const key = Math.round(h * 24);            // 15-degree buckets
    const acc = buckets.get(key) || { w: 0, h: 0, s: 0 };
    acc.w += s; acc.h += h * s; acc.s += s * s;
    buckets.set(key, acc);
  }

  // Rank the buckets and take two. The runner-up has to sit a reasonable
  // distance around the wheel from the winner, or a single gradient — which is
  // one hue smeared across several adjacent buckets — would supply both and the
  // "second" colour would be indistinguishable from the first.
  const ranked = [...buckets.entries()]
    .map(([key, acc]) => ({ key, w: acc.w, h: acc.h / acc.w, s: acc.s / acc.w }))
    .sort((a, b) => b.w - a.w);
  if (!ranked.length || ranked[0].w < 12) return null;   // too little colour

  const primary = ranked[0];
  const apart = (a, b) => {
    const d = Math.abs(a - b);
    return Math.min(d, 1 - d);                 // hue is a circle
  };
  const secondary = ranked.slice(1).find(
    (c) => c.w >= primary.w * 0.12 && apart(c.h, primary.h) > 0.08) || null;

  return {
    h: primary.h, s: primary.s,
    h2: secondary ? secondary.h : null,
    s2: secondary ? secondary.s : null,
  };
}

/** Push a preview's dominant hue into the detail modal.
 *
 *  Only surfaces move: the panel wash, its edge, and the section labels. Body
 *  text keeps its own token, because a hue taken from an arbitrary image is not
 *  something to bet legibility on. Saturation is clamped so a violently
 *  saturated preview cannot produce a garish panel, and the lightness stays
 *  fixed per theme so contrast is unchanged whatever hue arrives.
 */
/* Palette cache, keyed by model id.
 *
 *  Extraction costs ~1.4ms per image (measured, 40x40 sample). That is nothing
 *  once, and far too much in bulk: 45 visible cards is ~42ms, which blows a
 *  16.7ms frame, and the grid recycles cards continuously while scrolling. Over
 *  a whole library it is ~1.7s at 1200 models and ~7s at 5000 — a freeze, not a
 *  load.
 *
 *  So it is neither eager nor purely lazy. Hovering a card warms its palette
 *  during idle time, which is hundreds of milliseconds before the click that
 *  needs it, and the result is kept. Opening a card you never hovered still
 *  falls back to extracting from the full image on load. */
const paletteCache = new Map();

function warmPalette(id, img) {
  if (paletteCache.has(id) || !img || !img.complete || !img.naturalWidth) return;
  const run = () => {
    if (paletteCache.has(id)) return;
    const colour = dominantColour(img);
    // Cache the null too: an image with no usable colour should not be
    // re-examined every time the pointer crosses it.
    paletteCache.set(id, colour);
  };
  // Idle only, so warming can never compete with a scroll frame.
  if (typeof requestIdleCallback === 'function') requestIdleCallback(run, { timeout: 900 });
  else setTimeout(run, 0);
}

/** Paint a palette onto the open panel. Split from extraction so a cached one
 *  can be applied the instant the panel renders, rather than waiting on a
 *  network image — which is what made the colour visibly arrive late. */
function tintDetail(colour) {
  const modal = $('detail-modal');
  if (!modal) return;
  const clear = () => ['--dm-h', '--dm-s', '--dm-h2', '--dm-s2']
    .forEach((k) => modal.style.removeProperty(k));
  if (!colour) return clear();

  // Clamped hard on both sides. Below the floor the wash is invisible and the
  // panel may as well be neutral; above the ceiling a lurid preview would put
  // a fluorescent cast over the whole thing.
  const sat = (v) => `${Math.round(Math.min(0.72, Math.max(0.30, v)) * 100)}%`;
  modal.style.setProperty('--dm-h', String(Math.round(colour.h * 360)));
  modal.style.setProperty('--dm-s', sat(colour.s));

  // The accent hue drives the smaller elements — chips, trigger groups, the
  // rating stars. Falling back to the dominant hue rather than to neutral: a
  // single-colour image should still tint them, just without the contrast a
  // second hue would have given.
  modal.style.setProperty('--dm-h2',
    String(Math.round((colour.h2 ?? colour.h) * 360)));
  modal.style.setProperty('--dm-s2', sat(colour.s2 ?? colour.s));
}

/** Extract from a loaded image, cache it, and paint. */
function tintDetailFromImage(img) {
  const id = state.detailId;
  const cached = id != null ? paletteCache.get(id) : undefined;
  const colour = cached !== undefined ? cached : dominantColour(img);
  if (id != null && cached === undefined) paletteCache.set(id, colour);
  tintDetail(colour);
}

/** Full-size preview, in the page rather than a new tab.
 *
 *  A new window loses the app, the scroll position and the open model, and on
 *  a second monitor it opens somewhere you were not looking. This is one
 *  element, created on demand and reused, so it costs nothing until used.
 */
const genUrl = (rel, full) =>
  `/gen/${rel.split('/').map(encodeURIComponent).join('/')}${full ? '?full=1' : ''}`;

/** Every picture made with this LoRA, fetched once per open panel. The strip
 *  shows the newest few in the same order, so a strip index is a list index. */
async function allPictures(model) {
  if (!model._pictures) {
    try {
      const res = await apiGet(`/api/models/${model.id}/pictures?limit=1000`);
      model._pictures = res.images;
    } catch {
      // Still usable without the full list: step through the ones shown.
      return model.images || [];
    }
  }
  return model._pictures;
}

async function viewPictures(model, index) {
  try {
    const pics = await allPictures(model);
    openViewer(pics.map((pic) => ({ src: genUrl(pic.path, true), path: pic.path })), index, model);
  } catch (err) { toast(err.message, 'error'); }
}

/** Pictures you generated with this LoRA, newest first, from Forge's outputs.
 *  Thumbnails come from /gen/ (served small); a click opens the viewer. */
function yourPictures(model) {
  const ROW = 5;
  const strip = el('div', 'dm-pics');
  const more = model.image_count > ROW;
  model.images.slice(0, more ? ROW - 1 : ROW).forEach((pic, i) => {
    const thumb = el('button', 'dm-thumb dm-pic');
    thumb.type = 'button';
    thumb.title = pic.path.split('/').pop();
    const ti = el('img');
    ti.alt = '';
    ti.loading = 'lazy';
    ti.src = genUrl(pic.path, false);
    thumb.append(ti);
    thumb.onclick = () => viewPictures(model, i);
    strip.append(thumb);
  });
  if (more) {
    // The last place in the row opens the grid of every picture.
    const all = el('button', 'dm-thumb dm-pic dm-pics-all');
    all.type = 'button';
    all.title = `Show all ${model.image_count} pictures`;
    if (model.images[ROW - 1]) {
      const bg = el('img');
      bg.alt = '';
      bg.loading = 'lazy';
      bg.src = genUrl(model.images[ROW - 1].path, false);
      all.append(bg);
    }
    all.append(el('span', 'dm-pics-all-label', `Show all\n${model.image_count}`));
    all.onclick = () => openPictureGrid(model);
    strip.append(all);
  }
  return [sectionTitle(`Your pictures (${model.image_count})`), strip];
}

/* --- every picture of one LoRA, as a grid over the detail panel --- */

function openPictureGrid(model) {
  openGrid(`Your pictures with ${model.name} (${model.image_count})`,
    () => allPictures(model), (pics, i) => viewPictures(model, i));
}

/** A full-screen grid of pictures from the outputs folder. ``load`` returns
 *  them (``{path}`` each); ``pick(pics, index)`` runs when one is clicked. */
async function openGrid(titleText, load, pick) {
  let grid = $('pic-grid');
  if (!grid) {
    grid = el('div', 'pic-grid');
    grid.id = 'pic-grid';
    grid.setAttribute('role', 'dialog');
    grid.setAttribute('aria-modal', 'true');
    const head = el('div', 'pic-grid-head');
    const title = el('h2', 'pic-grid-title');
    title.id = 'pic-grid-title';
    const close = el('button', 'lightbox-close pic-grid-close', '✕');
    close.type = 'button';
    close.setAttribute('aria-label', 'Close');
    close.onclick = hidePictureGrid;
    head.append(title, close);
    const body = el('div', 'pic-grid-body');
    body.id = 'pic-grid-body';
    grid.append(head, body);
    grid.onclick = (event) => { if (event.target === grid) hidePictureGrid(); };
    document.body.append(grid);
  }
  $('pic-grid-title').textContent = titleText;
  const body = $('pic-grid-body');
  body.replaceChildren(el('p', 'muted', 'Loading…'));
  grid.hidden = false;
  document.addEventListener('keydown', pictureGridKeys, true);
  try {
    const pics = await load();
    body.replaceChildren(...pics.map((pic, i) => {
      const cell = el('button', 'pic-grid-cell');
      cell.type = 'button';
      cell.title = pic.path.split('/').pop();
      const img = el('img');
      img.alt = '';
      img.loading = 'lazy';
      img.decoding = 'async';
      img.src = genUrl(pic.path, false);
      cell.append(img);
      cell.onclick = () => pick(pics, i);
      return cell;
    }));
  } catch (err) {
    body.replaceChildren(el('p', 'muted', `Could not load: ${err.message}`));
  }
}

function hidePictureGrid() {
  const grid = $('pic-grid');
  if (grid) grid.hidden = true;
  document.removeEventListener('keydown', pictureGridKeys, true);
}

/** Escape closes the grid, but not while the viewer is open on top of it. */
function pictureGridKeys(event) {
  if (event.key !== 'Escape' || viewer.open) return;
  event.stopPropagation();
  hidePictureGrid();
}

/* --- full-size viewer: previous / next, zoom and pan, make cover ---
 *
 *  One element, created on demand and reused, so it costs nothing until used.
 *  Zoom is a CSS transform on the picture (wheel zooms around the pointer,
 *  drag pans, double-click toggles), so nothing is downloaded again. */
const viewer = { items: [], index: 0, model: null, open: false, scale: 1, x: 0, y: 0 };

function openLightbox(src) {
  openViewer([{ src }], 0, null);
}

/** ``options.info`` opens (or closes) the PNG Info panel along with it;
 *  left out, the panel stays as you last had it. */
function openViewer(items, index, model, options = {}) {
  const box = $('lightbox') || buildViewer();
  Object.assign(viewer, { items, model, open: true });
  if (options.info !== undefined) viewer.infoOpen = !!options.info;
  box.hidden = false;
  box.classList.toggle('single', items.length < 2);
  showViewerItem(index);
  document.addEventListener('keydown', lightboxKeys, true);
}

function buildViewer() {
  const box = el('div', 'lightbox');
  box.id = 'lightbox';
  const stage = el('div', 'lb-stage');
  const img = el('img');
  img.alt = '';
  img.id = 'lightbox-img';
  img.draggable = false;
  stage.append(img);

  const button = (cls, label, text, onclick) => {
    const b = el('button', cls, text);
    b.type = 'button';
    b.setAttribute('aria-label', label);
    b.title = label;
    b.onclick = (event) => { event.stopPropagation(); onclick(); };
    return b;
  };
  const prev = button('lb-nav lb-prev', 'Previous (←)', '‹', () => stepViewer(-1));
  const next = button('lb-nav lb-next', 'Next (→)', '›', () => stepViewer(1));
  const close = button('lightbox-close', 'Close (Esc)', '✕', hideLightbox);

  const bar = el('div', 'lb-bar');
  const count = el('span', 'lb-count');
  count.id = 'lb-count';
  const zoomOut = button('lb-btn', 'Zoom out (−)', '−', () => zoomViewer(1 / 1.4));
  const zoomLevel = button('lb-btn lb-zoom', 'Fit to screen (0)', '100%', resetZoom);
  zoomLevel.id = 'lb-zoom';
  const zoomIn = button('lb-btn', 'Zoom in (+)', '+', () => zoomViewer(1.4));
  const cover = button('lb-btn lb-cover', 'Use this picture as the LoRA’s cover', 'Make cover', makeCover);
  cover.id = 'lb-cover';
  const reuse = button('lb-btn lb-gen', 'Load this picture’s settings into Generate', 'Reuse settings', reuseSettings);
  const seed = button('lb-btn lb-gen', 'Put this picture’s seed into Generate', 'Reuse seed', reuseSeedHere);
  const input = button('lb-btn lb-gen', 'Use this picture as the img2img input', 'Use as input', () => {
    const item = viewer.items[viewer.index];
    leaveForGenerate();
    useAsInput(item.path);
  });
  const sendTo = (tool) => () => {
    const item = viewer.items[viewer.index];
    leaveForGenerate();
    useAsInput(item.path, tool);
  };
  const inpaint = button('lb-btn lb-gen', 'Paint over part of this picture and redraw it', 'Inpaint', sendTo('inpaint'));
  const upscale = button('lb-btn lb-gen', 'Make this picture bigger with an upscaler', 'Upscale', sendTo('upscale'));
  const full = button('lb-btn lb-gen', 'Open the original in a new tab', 'Full size',
    () => window.open(viewer.items[viewer.index].src, '_blank', 'noopener'));
  const folder = button('lb-btn lb-gen', 'Show it in Explorer', 'Show in folder',
    () => showInFolder(viewer.items[viewer.index].path));
  const info = button('lb-btn lb-gen', 'Show the settings saved in this picture (I)', 'PNG Info', toggleInfo);
  info.id = 'lb-info-btn';
  const sep = el('span', 'lb-sep');
  bar.append(count, zoomOut, zoomLevel, zoomIn, sep, reuse, seed, input, inpaint, upscale, full, folder, info, cover);

  // Filmstrip, as in a phone gallery: every picture as a small thumbnail,
  // the current one wider (its real shape) and kept in the middle.
  const strip = el('div', 'lb-strip');
  strip.id = 'lb-strip';
  strip.onclick = (event) => {
    event.stopPropagation();
    const cell = event.target.closest('.lb-film');
    if (cell) showViewerItem(Number(cell.dataset.i));
  };
  // A mouse wheel scrolls the strip sideways instead of zooming the picture.
  strip.addEventListener('wheel', (event) => {
    event.preventDefault();
    event.stopPropagation();
    strip.scrollLeft += event.deltaY + event.deltaX;
  }, { passive: false });

  const panel = el('aside', 'lb-info');
  panel.id = 'lb-info';
  panel.hidden = true;
  panel.onclick = (event) => event.stopPropagation();
  bar.onclick = (event) => event.stopPropagation();

  // Strip and bar stack in one bottom area; the picture is given whatever
  // height that takes (the bar wraps to two rows in a narrow window).
  const bottom = el('div', 'lb-bottom');
  bottom.id = 'lb-bottom';
  bottom.append(strip, bar);
  box.append(stage, prev, next, close, bottom, panel);
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(() => {
      box.style.paddingBottom = `${bottom.offsetHeight + 28}px`;
    }).observe(bottom);
  }
  // Clicking the backdrop closes; clicking the picture itself does not, so a
  // mis-aimed click while looking at detail does not throw you out.
  box.onclick = (event) => { if (event.target === box || event.target === stage) hideLightbox(); };

  stage.addEventListener('wheel', (event) => {
    event.preventDefault();
    zoomViewer(event.deltaY < 0 ? 1.2 : 1 / 1.2, event.clientX, event.clientY);
  }, { passive: false });
  img.addEventListener('dblclick', (event) => {
    if (viewer.scale > 1) resetZoom();
    else zoomViewer(2.5, event.clientX, event.clientY);
  });
  let drag = null;
  img.addEventListener('pointerdown', (event) => {
    if (viewer.scale <= 1) return;
    drag = { x: event.clientX - viewer.x, y: event.clientY - viewer.y };
    img.setPointerCapture(event.pointerId);
    img.classList.add('dragging');
  });
  img.addEventListener('pointermove', (event) => {
    if (!drag) return;
    viewer.x = event.clientX - drag.x;
    viewer.y = event.clientY - drag.y;
    applyZoom();
  });
  const endDrag = () => { drag = null; img.classList.remove('dragging'); };
  img.addEventListener('pointerup', endDrag);
  img.addEventListener('pointercancel', endDrag);

  document.body.append(box);
  return box;
}

function showViewerItem(index) {
  const n = viewer.items.length;
  viewer.index = ((index % n) + n) % n;
  const item = viewer.items[viewer.index];
  resetZoom();
  $('lightbox-img').src = item.src;
  $('lb-count').textContent = n > 1 ? `${viewer.index + 1} / ${n}` : '';
  paintFilmstrip();
  const cover = $('lb-cover');
  cover.hidden = !(viewer.model && item.path);
  cover.disabled = false;
  cover.textContent = 'Make cover';
  // Reuse / PNG Info need a picture from the outputs folder.
  $('lightbox').classList.toggle('has-info', !!item.path);
  paintInfoState();
  // Warm the neighbours so stepping through feels instant.
  if (n > 1) {
    [1, -1].forEach((d) => { new Image().src = viewer.items[(viewer.index + d + n) % n].src; });
  }
}

/** Build the strip once per list; after that a step only moves the marker. */
function paintFilmstrip() {
  const strip = $('lb-strip');
  const n = viewer.items.length;
  if (strip._items !== viewer.items) {
    strip._items = viewer.items;
    strip.replaceChildren();
    if (n > 1) {
      // Small cached thumbnails, loaded only as they scroll into the strip.
      const thumbOf = (it) => (it.path ? genUrl(it.path, false) : it.src);
      const frag = document.createDocumentFragment();
      viewer.items.forEach((it, i) => {
        const cell = el('button', 'lb-film');
        cell.type = 'button';
        cell.dataset.i = i;
        cell.setAttribute('aria-label', `Picture ${i + 1}`);
        const img = el('img');
        img.alt = '';
        img.loading = 'lazy';
        img.decoding = 'async';
        img.src = thumbOf(it);
        cell.append(img);
        frag.append(cell);
      });
      strip.append(frag);
    }
  }
  if (n < 2) return;
  const old = strip.querySelector('.lb-film.on');
  if (old) old.classList.remove('on');
  const cell = strip.children[viewer.index];
  cell.classList.add('on');
  // Centre it once its width has settled (the current one is wider).
  const centre = (smooth) => strip.scrollTo({
    left: cell.offsetLeft + cell.offsetWidth / 2 - strip.clientWidth / 2,
    behavior: smooth ? 'smooth' : 'auto',
  });
  centre(!!old);
  setTimeout(() => centre(true), 200);
}

function stepViewer(delta) {
  if (viewer.items.length > 1) showViewerItem(viewer.index + delta);
}

function zoomViewer(factor, cx, cy) {
  const img = $('lightbox-img');
  const next = Math.min(8, Math.max(1, viewer.scale * factor));
  if (next === viewer.scale) return;
  if (next === 1) { resetZoom(); return; }
  // Keep the point under the pointer (or the centre) where it is.
  const rect = img.getBoundingClientRect();
  const midX = rect.left + rect.width / 2;
  const midY = rect.top + rect.height / 2;
  const ratio = next / viewer.scale;
  viewer.x -= ((cx ?? midX) - midX) * (ratio - 1);
  viewer.y -= ((cy ?? midY) - midY) * (ratio - 1);
  viewer.scale = next;
  applyZoom();
}

function resetZoom() {
  Object.assign(viewer, { scale: 1, x: 0, y: 0 });
  applyZoom();
}

function applyZoom() {
  const img = $('lightbox-img');
  if (!img) return;
  img.style.transform = viewer.scale === 1 ? ''
    : `translate(${viewer.x}px, ${viewer.y}px) scale(${viewer.scale})`;
  img.classList.toggle('zoomed', viewer.scale > 1);
  $('lb-zoom').textContent = `${Math.round(viewer.scale * 100)}%`;
}

async function makeCover() {
  const item = viewer.items[viewer.index];
  const model = viewer.model;
  if (!model || !item.path) return;
  const cover = $('lb-cover');
  cover.disabled = true;
  try {
    const res = await apiPost(`/api/models/${model.id}/cover`, { path: item.path });
    cover.textContent = 'Cover set ✓';
    toast(`New cover set for ${model.name}. The old preview is kept.`, 'ok');
    if (res.model) {
      invalidateItem(model.id, (card) => Object.assign(card, res.model));
      paletteCache.delete(model.id);
      if (state.detailId === model.id && !$('detail-modal').hidden) {
        res.model._pictures = model._pictures;
        viewer.model = res.model;
        renderDetail(res.model);
      }
    }
  } catch (err) {
    cover.disabled = false;
    toast(err.message, 'error');
  }
}

/* --- a picture's saved settings, read on demand ---
 *
 *  Nothing is fetched until you ask: one small request per picture (the
 *  server reads only the PNG header), kept for the rest of the visit. */
const infoCache = new Map();

async function pictureInfo(path) {
  if (!infoCache.has(path)) {
    infoCache.set(path, apiPost('/api/pnginfo', { path }).catch((err) => {
      infoCache.delete(path);
      throw err;
    }));
  }
  return infoCache.get(path);
}

function toggleInfo() {
  const item = viewer.items[viewer.index];
  if (!item || !item.path) return;
  viewer.infoOpen = !viewer.infoOpen;
  paintInfoState();
}

/** Show the panel only when it is wanted and this picture has settings to read
 *  (a LoRA's downloaded preview does not). */
function paintInfoState() {
  const item = viewer.items[viewer.index];
  const show = !!(viewer.infoOpen && item && item.path);
  $('lb-info').hidden = !show;
  $('lightbox').classList.toggle('info-open', show);
  $('lb-info-btn').classList.toggle('on', show);
  if (show) paintInfo(item.path);
}

async function paintInfo(path) {
  const panel = $('lb-info');
  panel.replaceChildren(el('p', 'muted small', 'Reading…'));
  let info;
  try {
    info = await pictureInfo(path);
  } catch (err) {
    panel.replaceChildren(el('p', 'muted small', err.message));
    return;
  }
  if (viewer.items[viewer.index].path !== path) return;   // stepped on meanwhile
  if (!info.parsed) {
    panel.replaceChildren(el('p', 'muted small', 'No generation settings are saved in this picture.'));
    return;
  }
  const { parsed } = info;
  const block = (title, text) => {
    const wrap = el('section', 'lb-info-block');
    const head = el('div', 'lb-info-head');
    head.append(el('h4', null, title));
    const copy = el('button', 'lb-info-copy', 'Copy');
    copy.type = 'button';
    copy.onclick = () => copyText(text, title.toLowerCase());
    head.append(copy);
    wrap.append(head, el('p', 'lb-info-text', text));
    return wrap;
  };
  const parts = [block('Prompt', parsed.prompt)];
  if (parsed.negative_prompt) parts.push(block('Negative prompt', parsed.negative_prompt));
  if (info.loras.length) {
    const wrap = el('section', 'lb-info-block');
    wrap.append(el('h4', null, 'LoRAs'));
    info.loras.forEach((lora) => {
      const row = el('div', 'lb-info-lora');
      row.append(el('span', null,
        `${lora.model ? lora.model.name : lora.name} · ${lora.weight}${lora.model ? '' : ' · not in library'}`));
      if (lora.model) {
        const cover = el('button', 'lb-info-copy', 'Set as cover');
        cover.type = 'button';
        cover.title = `Use this picture as the cover of ${lora.model.name}`;
        cover.onclick = async () => {
          cover.disabled = true;
          await setCover(lora.model, path);
          cover.textContent = 'Cover set ✓';
        };
        row.append(cover);
      }
      wrap.append(row);
    });
    parts.push(wrap);
  }
  const table = el('dl', 'lb-info-params');
  Object.entries(parsed.params).forEach(([key, value]) => {
    table.append(el('dt', null, key), el('dd', null, String(value)));
  });
  const settings = el('section', 'lb-info-block');
  settings.append(el('h4', null, 'Settings'), table);
  parts.push(settings);
  panel.replaceChildren(...parts);
}

/** Close the viewer, grid and panel and go to Generate. */
function leaveForGenerate() {
  hideLightbox();
  hidePictureGrid();
  closeDetail();
  showView('generate');
}

async function reuseSeedHere() {
  const item = viewer.items[viewer.index];
  try {
    const info = await pictureInfo(item.path);
    const seed = info.parsed && info.parsed.params.Seed;
    if (!seed) { toast('No seed is saved in this picture', 'error'); return; }
    leaveForGenerate();
    reuseSeed(seed);
    toast(`Seed ${seed} loaded`, 'ok');
  } catch (err) { toast(err.message, 'error'); }
}

async function reuseSettings() {
  const item = viewer.items[viewer.index];
  if (!item || !item.path) return;
  try {
    const info = await pictureInfo(item.path);
    if (!info.parsed) { toast('No generation settings are saved in this picture', 'error'); return; }
    applyParsed(info);
    leaveForGenerate();
    toast('Settings loaded into Generate', 'ok');
  } catch (err) { toast(err.message, 'error'); }
}

function hideLightbox() {
  const box = $('lightbox');
  if (box) box.hidden = true;
  viewer.open = false;
  document.removeEventListener('keydown', lightboxKeys, true);
}

/** Keys while the viewer is open. Escape closes the picture without also
 *  closing the panel or grid underneath. */
function lightboxKeys(event) {
  const keys = {
    Escape: hideLightbox,
    ArrowLeft: () => stepViewer(-1),
    ArrowRight: () => stepViewer(1),
    '+': () => zoomViewer(1.4),
    '=': () => zoomViewer(1.4),
    '-': () => zoomViewer(1 / 1.4),
    0: resetZoom,
    i: toggleInfo,
    I: toggleInfo,
  };
  const action = keys[event.key];
  if (!action) return;
  event.preventDefault();
  event.stopPropagation();
  action();
}

/* --- left column: identity, image, actions --- */

function detailLeft(model) {
  const parts = [];
  parts.push(el('h2', 'dm-title', model.name));

  // Every version has its own card in the gallery, so there is nothing to
  // switch between here — just say which version you are looking at, and how
  // many others of the same model are sitting alongside it.
  const siblings = (model.versions || []).length - 1;
  if (model.version_name || siblings > 0) {
    const line = el('div', 'dm-version-static', model.version_name || 'This version');
    if (siblings > 0) {
      line.append(el('span', 'dm-version-count',
        `${siblings} other version${siblings > 1 ? 's' : ''} in your library`));
    }
    parts.push(line);
  }

  const media = el('div', 'dm-media');
  const mediaUrl = (rel, full) =>
    `/media/${rel.split('/').map(encodeURIComponent).join('/')}${full ? '?full=1' : ''}`;

  if (model.previews && model.previews.length) {
    // A tall, narrow image cannot fill a fixed-width frame, and the gap used to
    // be flat near-black down both sides. The same image, blurred and
    // over-scaled, fills it with the picture's own colour instead.
    const fill = el('div', 'dm-media-fill');
    const img = el('img');
    img.alt = '';
    img.loading = 'lazy';
    img.title = 'Open the full-size image';
    const show = (rel) => {
      const full = mediaUrl(rel, true);
      img.src = full;
      fill.style.backgroundImage = `url("${full}")`;
      img.onclick = () => openLightbox(full);
    };
    img.addEventListener('load', () => tintDetailFromImage(img));
    // Hovering the card usually warmed this already; using it now means the
    // panel opens in colour instead of changing colour a moment later.
    if (paletteCache.has(model.id)) tintDetail(paletteCache.get(model.id));
    show(model.previews[0]);
    media.append(fill, img);
    if (model.provider) {
      const badge = el('span', `dm-media-badge provider ${model.provider}`, model.provider);
      badge.title = `Metadata from ${model.provider}`;
      media.append(badge);
    }
    parts.push(media);

    // When a model ships several previews, offer the rest as a thumbnail strip.
    if (model.previews.length > 1) {
      const strip = el('div', 'dm-thumbs');
      model.previews.slice(0, 8).forEach((rel, i) => {
        const thumb = el('button', `dm-thumb${i === 0 ? ' on' : ''}`);
        thumb.type = 'button';
        thumb.setAttribute('aria-label', `Preview ${i + 1}`);
        const ti = el('img');
        ti.alt = '';
        ti.loading = 'lazy';
        ti.src = mediaUrl(rel, false);
        thumb.append(ti);
        thumb.onclick = () => {
          show(rel);
          [...strip.children].forEach((c) => c.classList.toggle('on', c === thumb));
        };
        strip.append(thumb);
      });
      parts.push(strip);
    }
  } else {
    media.append(el('div', 'placeholder', 'no preview'));
    parts.push(media);
  }

  if (model.image_count) parts.push(...yourPictures(model));

  // Details sit under the image (using the space the poster leaves) so the
  // middle column can give the description real room.
  parts.push(sectionTitle('Details'));
  const facts = el('div', 'dm-facts');
  const fact = (k, v) => {
    if (!v && v !== 0) return;
    const cell = el('div', 'dm-fact');
    cell.append(el('div', 'dm-fact-k', k), el('div', 'dm-fact-v', String(v)));
    return facts.append(cell);
  };
  fact('Creator', model.creator);
  fact('Base model', model.base_model);
  // Provider is a badge on the preview instead of a row here. It is one word
  // that never changes, and giving it a labelled cell of its own cost a whole
  // row of a panel that already needs scrolling.
  fact('Size', fmtBytes(model.size));
  fact('Metadata', model.meta_state);
  fact('Used', model.use_count ? `${model.use_count}×` : '');
  parts.push(facts);

  const paths = el('div', 'dm-paths');
  const pathRow = (label, value, action) => {
    if (!value) return;
    const row = el('div', 'dm-path-row');
    row.append(el('span', 'dm-fact-k', label));
    const val = el('span', 'dm-path-val', value);
    val.title = value;
    row.append(val);
    const btn = el('button', 'icon-btn', '');
    btn.type = 'button';
    btn.title = action.title;
    btn.innerHTML = action.icon;
    btn.onclick = action.run;
    row.append(btn);
    paths.append(row);
  };
  const COPY_ICON = '<svg viewBox="0 0 24 24" width="13" height="13"><use href="#i-copy"></use></svg>';
  const FOLDER_ICON = '<svg viewBox="0 0 24 24" width="14" height="14"><use href="#i-folder"></use></svg>';

  pathRow('File', model.filename, {
    title: 'Copy filename', icon: COPY_ICON,
    run: () => copyText(model.filename, 'filename'),
  });
  // Opening the folder is what you actually want from a path; copying it was
  // an extra step to get there.
  pathRow('Path', model.folder || '(library root)', {
    title: 'Show this model in your file manager', icon: FOLDER_ICON,
    run: async () => {
      try {
        await apiPost('/api/open-folder', { path: model.path });
      } catch (err) { toast(err.message, 'error'); }
    },
  });
  if (model.sha256) {
    pathRow('SHA-256', `${model.sha256.slice(0, 20)}…`, {
      title: 'Copy hash', icon: COPY_ICON,
      run: () => copyText(model.sha256, 'hash'),
    });
  }
  parts.push(paths);
  return parts;
}

/** The fixed action footer for the left column. */
function detailActions(model) {
  const actions = el('div', 'dm-actions');
  const weight = model.weight ?? model.preferred_weight ?? 1;
  const copyTag = el('button', 'btn primary block', 'Copy LoRA tag');
  copyTag.type = 'button';
  copyTag.onclick = () => copyText(`<lora:${model.filename.replace(/\.[^.]+$/, '')}:${weight}>`, 'LoRA tag');
  actions.append(copyTag);

  const make = el('button', 'btn block gen-only', 'Generate with this');
  make.type = 'button';
  make.title = 'Add this LoRA to the Generate page';
  make.onclick = () => {
    addLora(model);
    closeDetail();
    showView('generate');
  };
  actions.append(make);

  const trigs = [...(model.trained_words || []), ...(model.personal_triggers || [])];
  if (trigs.length) {
    const copyTrig = el('button', 'btn block', 'Copy all triggers');
    copyTrig.type = 'button';
    copyTrig.onclick = () => copyText(trigs.join(', '), 'triggers');
    actions.append(copyTrig);
  }

  const row = el('div', 'dm-action-row');
  if (model.page_url) {
    const arc = model.provider === 'arcenciel';
    const link = el('a', `btn view-on ${arc ? 'arcenciel' : 'civitai'}`, '');
    link.href = model.page_url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.append(document.createTextNode('View on '));
    link.append(el('strong', null, arc ? 'Arcenciel' : 'CivitAI'));
    row.append(link);
  }

  const del = el('button', 'btn danger', 'Delete');
  del.type = 'button';
  del.title = 'Delete this version and its files';
  del.onclick = () => deleteModel(model);
  row.append(del);
  actions.append(row);
  return actions;
}

/** Delete one version, spelling out exactly what will go. */
async function deleteModel(model) {
  const others = (model.versions || []).length - 1;
  const lines = [
    `Delete "${model.name}"?`, '',
    `This removes ${model.filename} and its metadata and preview files.`,
  ];
  if (others > 0) {
    lines.push('', `${others} other version(s) of this model stay untouched.`);
  } else {
    lines.push('', 'Its folder will be removed if nothing else is left in it.');
  }
  lines.push('', 'This cannot be undone.');
  if (!confirm(lines.join('\n'))) return;

  try {
    const res = await apiCall(`/api/models/${model.id}`, { method: 'DELETE' });
    closeDetail();
    toast(`Deleted ${res.removed.length} file(s)`
      + (res.folder_removed ? ' and its folder' : ''), 'ok');
    refreshFacets();
    resetResults();
  } catch (err) { toast(`Could not delete: ${err.message}`, 'error'); }
}

/* --- middle column: rating, collection cascade, description (roomy) --- */

function detailMiddle(model) {
  const parts = [];

  parts.push(sectionTitle('Personal rating'));
  parts.push(ratingStars(model));

  parts.push(sectionTitle('Collection'));
  parts.push(collectionCascade(model));

  parts.push(sectionTitle('Description'));
  if (model.description_html) {
    // Already reduced to a small allowlist server-side (sidecar.clean_html):
    // no scripts, no attributes but a scheme-checked href, unknown tags
    // dropped. Rendering it as markup is what keeps the author's headings,
    // lists and line breaks — flattened to one paragraph a long description is
    // barely readable.
    const body = el('div', 'dm-description dm-rich');
    body.innerHTML = model.description_html;
    parts.push(body);
  } else if (model.description) {
    parts.push(el('div', 'dm-description', model.description.slice(0, 8000)));
  } else {
    parts.push(el('p', 'muted small', '— No description —'));
  }

  if (model.duplicates && model.duplicates.length) {
    parts.push(sectionTitle(`Duplicates (${model.duplicates.length})`));
    const list = el('ul', 'dm-dup-list');
    model.duplicates.forEach((d) => list.append(el('li', 'muted small', d.path)));
    parts.push(list);
  }
  return parts;
}

function ratingStars(model) {
  const stars = el('div', 'dm-stars');
  stars.setAttribute('role', 'group');
  stars.setAttribute('aria-label', 'Rating');
  for (let value = 1; value <= 5; value++) {
    const star = el('button', `dm-star${model.rating >= value ? ' on' : ''}`);
    star.type = 'button';
    star.setAttribute('aria-label', `${value} star${value > 1 ? 's' : ''}`);
    star.innerHTML = '<svg viewBox="0 0 24 24"><use href="#i-star"></use></svg>';
    star.onclick = async () => {
      const next = model.rating === value ? 0 : value;
      try {
        await apiPost(`/api/models/${model.id}/user`, { rating: next });
        model.rating = next || null;
        [...stars.children].forEach((c, i) => c.classList.toggle('on', i < next));
        invalidateItem(model.id, (item) => { item.rating = next || null; });
      } catch (err) { toast(err.message, 'error'); }
    };
    stars.append(star);
  }
  return stars;
}

/* --- right column: tags, notes, triggers --- */

function detailRight(model) {
  const parts = [];

  if ((model.tags || []).length) {
    parts.push(sectionTitle(`Tags (${model.tags.length})`));
    // Capped height with a fade, and a real button to lift the cap. A faint
    // "scroll for more" line was too easy to miss — a button is unmissable and
    // saves the scrolling entirely.
    const wrap = el('div', 'dm-tags-wrap');
    const box = el('div', 'dm-tags-box');       // the fade anchors to this, so
    const chips = el('div', 'chips dm-tags-scroll');  // it can never cover the button
    // Tags are for finding things, so a click searches rather than copies.
    model.tags.forEach((t) => chips.append(searchChip(t)));
    box.append(chips);
    wrap.append(box);
    // Decide after layout whether the content actually overflows.
    requestAnimationFrame(() => {
      if (chips.scrollHeight <= chips.clientHeight + 2) return;
      wrap.classList.add('has-more');
      const more = el('button', 'dm-tags-more');
      more.type = 'button';
      const paint = () => {
        const open = wrap.classList.contains('expanded');
        more.textContent = open ? 'Show fewer' : `Show all ${model.tags.length} tags`;
        more.append(el('span', 'dm-tags-more-arrow', open ? '↑' : '↓'));
      };
      more.onclick = () => { wrap.classList.toggle('expanded'); paint(); };
      paint();
      wrap.append(more);
    });
    parts.push(wrap);
  }

  parts.push(sectionTitle('Notes'));
  const notes = el('textarea', 'dm-notes');
  notes.value = model.notes || '';
  notes.placeholder = 'Your notes about this model…';
  notes.setAttribute('aria-label', 'Personal notes');
  let saveTimer;
  notes.oninput = () => {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      try {
        await apiPost(`/api/models/${model.id}/user`, { notes: notes.value });
        model.notes = notes.value;
        invalidateItem(model.id, (item) => { item.notes = notes.value; });
      } catch (err) { toast(`Notes not saved: ${err.message}`, 'error'); }
    }, 600);
  };
  parts.push(notes);

  if ((model.trained_words || []).length) {
    parts.push(sectionTitle(`Official triggers (${model.trained_words.length})`));
    // A big trigger set is capped and scrolls in place, so "Your triggers"
    // below stays reachable without scrolling past dozens of chips.
    const chips = el('div', 'chips dm-trigger-scroll');
    model.trained_words.forEach((w) => chips.append(copyChip(w)));
    parts.push(chips);
  }

  parts.push(sectionTitle('Your triggers'));
  parts.push(triggerGroupEditor(model));
  return parts;
}

/** Personal triggers as one editable group (comma-separated), not a wall of
 *  individual chips. Stored as a single group element. */
function triggerGroupEditor(model) {
  const wrap = el('div', 'dm-group-editor');
  const area = el('textarea', 'dm-group-input');
  area.value = (model.personal_triggers || []).join(', ');
  area.placeholder = 'Your own trigger words, comma-separated…';
  area.setAttribute('aria-label', 'Your triggers');
  area.rows = 2;

  let saveTimer;
  const save = async () => {
    const text = area.value.trim();
    const value = text ? [text] : [];   // one group element
    try {
      await apiPost(`/api/models/${model.id}/user`, { personal_triggers: value });
      model.personal_triggers = value;
      invalidateItem(model.id, (item) => { item.personal_triggers = value; });
    } catch (err) { toast(`Not saved: ${err.message}`, 'error'); }
  };
  area.oninput = () => { clearTimeout(saveTimer); saveTimer = setTimeout(save, 600); };

  const copyBtn = el('button', 'btn tiny ghost', 'Copy');
  copyBtn.type = 'button';
  copyBtn.onclick = () => copyText(area.value.trim(), 'your triggers');
  const row = el('div', 'dm-group-row');
  row.append(copyBtn);

  wrap.append(area, row);
  return wrap;
}

/** A chip that runs its text as a gallery search on click. */
function searchChip(text) {
  const chip = el('button', 'chip searchable', text);
  chip.type = 'button';
  chip.title = `Search “${text}”`;
  chip.onclick = () => {
    $('search').value = text;
    syncSearchHint();
    state.filters.q = text;
    state.filters.creator = '';
    closeDetail();
    resetResults();
  };
  return chip;
}

/** Collection assignment as a Category → Sub-category cascade.
 *
 * Mirrors the sidebar filter and matches the mental model people actually
 * have: a broad category ("Anime") and an optional sub-category ("Fate")
 * rather than a single "Anime / Fate" string. Free typing creates a new
 * category or sub-category. A "move files" toggle turns the collection into a
 * real folder on disk.
 */
/** A dropdown you can type into.
 *
 *  A native <select> cannot be searched, and with dozens of sub-categories the
 *  list ran to the bottom of the window. This opens a capped, scrollable panel
 *  with the search box already focused, so the common case is "start typing".
 *
 *  Creating is offered only when nothing matches what was typed — a permanent
 *  "＋ New…" row in the list is one more thing to scroll past, and it invites a
 *  duplicate of something already there a few rows below.
 */
function searchPicker({ placeholder, emptyLabel, options, value, onPick, onCreate,
                       compact = false, title = '', allowEmpty = true }) {
  const wrap = el('div', `picker${compact ? ' picker-compact' : ''}`);
  const button = el('button', 'picker-button');
  button.type = 'button';
  if (title) button.title = title;
  const caret = el('span', 'picker-caret', '▾');
  const text = el('span', 'picker-value');
  button.append(text, caret);

  const panel = el('div', 'picker-panel');
  panel.hidden = true;
  const searchRow = el('div', 'picker-search');
  const search = el('input');
  search.type = 'text';
  search.placeholder = placeholder;
  search.autocomplete = 'off';
  searchRow.append(search);
  const list = el('div', 'picker-list');
  panel.append(searchRow, list);
  wrap.append(button, panel);

  let selected = value || '';
  const paintValue = () => { text.textContent = selected || emptyLabel; };
  paintValue();

  const close = () => {
    panel.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    document.removeEventListener('mousedown', onOutside, true);
  };
  const onOutside = (event) => { if (!wrap.contains(event.target)) close(); };

  const choose = (name) => { selected = name; paintValue(); close(); onPick(name); };

  const paintList = () => {
    const query = search.value.trim().toLowerCase();
    const matches = options().filter((o) => o.name.toLowerCase().includes(query));
    list.replaceChildren();

    // Sort has no "none" — every list is sorted somehow — and its empty label
    // is a real option's label, so offering both listed the same entry twice.
    if (allowEmpty && !query) {
      const none = el('button', `picker-item${selected ? '' : ' on'}`);
      none.type = 'button';
      none.append(el('span', 'picker-item-name', emptyLabel));
      none.onclick = () => choose('');
      list.append(none);
    }

    matches.forEach((o) => {
      const row = el('button', `picker-item${o.name === selected ? ' on' : ''}`);
      row.type = 'button';
      row.append(el('span', 'picker-item-name', o.name));
      if (o.count != null) row.append(el('span', 'picker-item-count', String(o.count)));
      row.onclick = () => choose(o.name);
      list.append(row);
    });

    const typed = search.value.trim();
    const exists = matches.some((o) => o.name.toLowerCase() === typed.toLowerCase());
    if (typed && !exists && onCreate) {
      const make = el('button', 'picker-item picker-create');
      make.type = 'button';
      make.append(el('span', 'picker-item-name', `Create “${typed}”`));
      make.onclick = () => choose(typed);
      list.append(make);
    }
    if (!list.childElementCount) {
      list.append(el('div', 'picker-empty', 'Nothing matches'));
    }
  };

  button.onclick = () => {
    if (button.disabled) return;
    if (!panel.hidden) return close();
    panel.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    search.value = '';
    paintList();
    search.focus();
    document.addEventListener('mousedown', onOutside, true);
  };
  search.oninput = paintList;
  search.onkeydown = (event) => {
    if (event.key === 'Escape') { event.stopPropagation(); close(); button.focus(); }
    if (event.key === 'Enter') {
      event.preventDefault();
      const first = list.querySelector('.picker-item');
      if (first) first.click();
    }
  };

  return {
    node: wrap,
    button,
    get value() { return selected; },
    set value(v) { selected = v || ''; paintValue(); },
    /* Greyed rather than removed, exactly as the old select was: the bar keeps
       its shape, and a control you can see but not use still says the concept
       exists. */
    set disabled(v) {
      button.disabled = !!v;
      wrap.classList.toggle('is-disabled', !!v);
      if (v) close();
    },
    get disabled() { return button.disabled; },
    set title(v) { button.title = v || ''; },
    setEmptyLabel(v) { emptyLabel = v; paintValue(); },
    refresh: paintList,
  };
}

function collectionCascade(model) {
  const wrap = el('div', 'dm-collection');
  const current = el('div', 'chips');

  const paintCurrent = () => {
    current.replaceChildren();
    if (!(model.collections || []).length) {
      current.append(el('span', 'muted small', 'Not in any collection.'));
    }
    (model.collections || []).forEach((c) => {
      const chip = el('span', 'chip');
      const label = el('button', 'chip-label', c.name);
      label.type = 'button';
      label.title = 'Filter the gallery by this collection';
      label.onclick = () => {
        const [cat, ...rest] = c.name.split(' / ');
        applyCategoryFilter(cat, rest.join(' / '));
        closeDetail();
      };
      const remove = el('button', 'chip-x', '×');
      remove.type = 'button';
      remove.setAttribute('aria-label', `Remove from ${c.name}`);
      remove.onclick = async () => {
        try {
          await apiPost(`/api/collections/${c.id}/members`, { file_ids: [model.id], add: false });
          model.collections = model.collections.filter((x) => x.id !== c.id);
          paintCurrent();
          refreshFacets();
          invalidateItem(model.id, () => {});
        } catch (err) { toast(err.message, 'error'); }
      };
      chip.append(label, remove);
      current.append(chip);
    });
  };
  paintCurrent();

  // Both pickers sit on one row. Stacked, each burned a full row of the panel
  // on a control as wide as the panel itself, for names rarely longer than a
  // word — which is the space that was going to waste.
  const row = el('div', 'dm-picker-row');

  const catField = el('div', 'dm-field');
  catField.append(el('label', 'field-label', 'Category'));
  const catPicker = searchPicker({
    placeholder: 'Search, or type a new name',
    emptyLabel: 'Choose a category',
    options: () => (state.categories || []).map((c) => ({ name: c.name, count: c.count })),
    onPick: () => { subPicker.value = ''; },
    onCreate: true,
  });
  catField.append(catPicker.node);

  const subField = el('div', 'dm-field');
  subField.append(el('label', 'field-label', 'Sub-category (optional)'));
  const subPicker = searchPicker({
    placeholder: 'Search, or type a new name',
    emptyLabel: 'None (top level)',
    options: () => {
      const cat = catPicker.value.toLowerCase();
      const found = (state.categories || []).find((c) => c.name.toLowerCase() === cat);
      return (found ? found.subcategories : []).map((sc) => ({ name: sc.name, count: sc.count }));
    },
    onPick: () => {},
    onCreate: true,
  });
  subField.append(subPicker.node);
  row.append(catField, subField);

  const currentCategory = () => catPicker.value.trim();
  const currentSub = () => subPicker.value.trim();

  // Default to the model's *deepest* existing collection, so both the category
  // and its sub-category show what it's actually filed under (a model in both
  // "Anime" and "Anime / Fate" should default to Anime → Fate, not Anime → None).
  const existing = (model.collections || [])
    .slice()
    .sort((a, b) => b.name.split(' / ').length - a.name.split(' / ').length)[0];
  if (existing) {
    const [cat, ...rest] = existing.name.split(' / ');
    catPicker.value = cat;
    subPicker.value = rest.join(' / ');
  }

  // Adding to a collection is the same act as filing it into that folder, so
  // there is no opt-in checkbox and no confirmation — the files always move.
  const addBtn = el('button', 'btn primary block', 'Add & move to collection');
  addBtn.type = 'button';
  addBtn.onclick = async () => {
    const cat = currentCategory();
    if (!cat) { toast('Pick or type a category first', 'error'); return; }
    const sub = currentSub();
    const name = sub ? `${cat} / ${sub}` : cat;
    if ((model.collections || []).some((c) => c.name.toLowerCase() === name.toLowerCase())) {
      toast('Already in that collection', 'ok');
      return;
    }
    try {
      const created = await apiPost('/api/collections', { name });
      const res = await apiPost(`/api/collections/${created.id}/members`,
        { file_ids: [model.id], add: true, move_files: true });
      model.collections = [...(model.collections || []), { id: created.id, name }];
      paintCurrent();
      await refreshFacets();
      catPicker.value = '';
      subPicker.value = '';
      invalidateItem(model.id, () => {});
      toast(res.job ? `Added to ${name}; moving files…` : `Added to ${name}`, 'ok');
    } catch (err) { toast(err.message, 'error'); }
  };

  wrap.append(current, row, addBtn);
  return wrap;
}

function invalidateItem(id, mutate) {
  state.items.forEach((item, index) => {
    if (item.id !== id) return;
    mutate(item);
    const node = state.rendered.get(index);
    if (node) { node.remove(); state.rendered.delete(index); }
  });
  render();
}

/* -------------------------------------------------------------- live feed */

function connectEvents() {
  const source = new EventSource('/events');
  // Tell the server this page is going away, so that closing the last tab
  // quits Atlas (and Forge) within seconds. A reload sends this too and simply
  // reconnects inside the server's grace period. sendBeacon is the one request
  // a closing page is allowed to finish.
  window.addEventListener('pagehide', () => navigator.sendBeacon('/api/bye'));

  source.addEventListener('open', () => setStatus('idle', 'Connected'));
  source.addEventListener('error', () => setStatus('err', 'Reconnecting…'));

  source.addEventListener('job', (event) => {
    const payload = JSON.parse(event.data);
    applyJobState(payload);
  });
  source.addEventListener('hello', (event) => applyJobState(JSON.parse(event.data)));
  source.addEventListener('stats', (event) => renderStats(JSON.parse(event.data)));
  source.addEventListener('log', (event) => appendLog(JSON.parse(event.data)));
  source.addEventListener('settings', () => refreshManage());
  source.addEventListener('collections', () => refreshFacets());
  source.addEventListener('model', () => { /* card already updated optimistically */ });
  source.addEventListener('generate', (event) => onGenerateEvent(JSON.parse(event.data)));
  source.addEventListener('forge', (event) => onForgeEvent(JSON.parse(event.data)));
  source.addEventListener('close', () => source.close());
}

function applyJobState(payload) {
  const job = payload.job || null;
  const jobs = payload.jobs || payload;
  const running = (jobs && jobs.running) || (job && job.status === 'running' ? job : null);
  state.currentJob = running;

  if (running) {
    setStatus('running', running.label);
    $('status-fill').style.width = `${running.percent}%`;
    const bits = [];
    if (running.total) bits.push(`${running.current}/${running.total}`);
    if (running.elapsed) bits.push(fmtDuration(running.elapsed));
    if (running.eta) bits.push(`~${fmtDuration(running.eta)} left`);
    $('status-meta').textContent = bits.join(' · ');
    $('status-cancel').hidden = false;
    $('status-cancel').onclick = () => apiPost(`/api/jobs/${running.id}/cancel`).catch(
      (err) => toast(err.message, 'error'));
  } else {
    // Leave the last message visible rather than snapping back to "Ready" —
    // the outcome of the job that just finished is the useful information.
    if (job && job.status !== 'running') {
      // It has just retired into history, so the panel is now a job behind.
      refreshHistory();
      const kind = job.status === 'error' ? 'err' : 'ok';
      setStatus(kind, `${job.label}: ${job.message || job.status}`);
      $('status-fill').style.width = job.status === 'done' ? '100%' : '0%';
      $('status-meta').textContent = job.elapsed ? fmtDuration(job.elapsed) : '';
      if (job.status === 'error') toast(`${job.label} failed: ${job.error}`, 'error', true);
      if (job.status === 'done') {
        refreshFacets();
        // A scan/sync can add or remove models, so reload the visible grid —
        // otherwise newly-detected models don't appear until a manual reload.
        if (['scan', 'quick-refresh', 'full-sync', 'ingest', 'resolve',
             'resolve-force', 'organise', 'adopt-folders', 'restore-backup',
             'rebuild-gallery', 'process-new', 'group-versions'].includes(job.kind)) {
          if (state.view === 'gallery') resetResults();
        }
      }
    }
    $('status-cancel').hidden = true;
  }

  if (state.view === 'manage') renderQueue(jobs);
}

/** Refresh "Recent" after a job finishes.
 *
 * The queue re-renders straight from the event payload, but history isn't in
 * it — and shouldn't be. A hash pass emits progress frames five times a
 * second, and hanging twenty retired job records off every one of those would
 * put far more on the wire than the panel is worth. A job only joins history
 * when it retires, so one fetch at that moment is all it takes. The server
 * retires before it emits, so the finished job is already in the response.
 */
async function refreshHistory() {
  if (state.view !== 'manage') return;
  try {
    const jobs = await apiGet('/api/jobs');
    renderHistory(jobs.history || []);
  } catch (err) {
    /* The next job to finish will bring it up to date. */
  }
}

function setStatus(kind, text) {
  const dot = $('status-dot');
  dot.className = `status-dot ${kind === 'idle' ? '' : kind}`;
  $('status-text').textContent = text;
}

function appendLog(entry) {
  const console = $('console');
  const line = el('div', entry.level || 'info', entry.line);
  console.append(line);
  while (console.childElementCount > 800) console.firstElementChild.remove();
  if (state.followConsole) console.scrollTop = console.scrollHeight;
}

/* ------------------------------------------------------------ stats & UI */

function renderStats(stats) {
  const list = $('stat-list');
  const rows = [
    ['Models', stats.total, ''],
    ['Size', fmtBytes(stats.total_bytes), ''],
    ['No metadata', stats.missing_metadata, stats.missing_metadata ? 'warn' : 'ok'],
    ['Partial', stats.partial_metadata, stats.partial_metadata ? 'warn' : 'ok'],
    ['No preview', stats.missing_preview, stats.missing_preview ? 'warn' : 'ok'],
    ['Unhashed', stats.unhashed, ''],
    ['Favourites', stats.favorites, ''],
    ['Duplicates', stats.duplicate_groups, stats.duplicate_groups ? 'warn' : 'ok'],
    ['Missing files', stats.missing_files, stats.missing_files ? 'warn' : ''],
  ];
  list.replaceChildren(...rows.map(([key, value, cls]) => {
    const li = el('li');
    li.append(el('span', 'k', key), el('span', `v ${cls}`.trim(), String(value)));
    return li;
  }));
  state.libraryTotal = stats.total;
  updateResultCount();
}

/** Every active filter, as a removable pill in the search bar.
 *
 *  One list, in the order the filters are applied, each with its own cross.
 *  Before this the state was scattered — category and sub-category in two
 *  dropdowns, creator hidden inside the search text, the booleans off in the
 *  sidebar — so nothing told you the full answer to "why am I only seeing
 *  these?", and undoing one meant remembering where it lived.
 */

function renderFilterPills() {
  const host = $('search-pills');
  if (!host) return;
  const f = state.filters;
  const pills = [];

  if (f.category) {
    pills.push({
      label: f.category === UNCATEGORISED ? 'Uncategorized' : f.category,
      kind: 'Category',
      clear: () => applyCategoryFilter('', ''),
    });
  }
  if (f.subcategory) {
    pills.push({
      label: f.subcategory, kind: 'Sub-category',
      clear: () => applyCategoryFilter(f.category, ''),
    });
  }
  if (f.creator) {
    pills.push({ label: f.creator, kind: 'Artist', clear: () => applyCreatorFilter('') });
  }
  // Deliberately only these three. The sidebar toggles and base-model filter
  // each have a visible control of their own that already shows they are on;
  // pilling them too said the same thing twice and, at three pills or more,
  // squeezed the search field down to a sliver.

  host.replaceChildren();
  host.hidden = pills.length === 0;
  pills.forEach((p) => {
    const pill = el('span', 'search-pill');
    pill.title = `${p.kind}: ${p.label}`;
    pill.append(el('span', 'search-pill-text', p.label));
    const x = el('button', 'search-pill-x', '×');
    x.type = 'button';
    x.setAttribute('aria-label', `Remove ${p.kind.toLowerCase()} filter ${p.label}`);
    x.onclick = (event) => { event.stopPropagation(); p.clear(); };
    pill.append(x);
    host.append(pill);
  });
  // The box shrinks as pills take room, so the placeholder has to give way or
  // it sits half-hidden behind them.
  $('search').placeholder = pills.length ? '' : 'Search models, tags, triggers…';
}

/** The brand carries the count for both states.
 *
 * There used to be a bar of its own under the top bar whose entire job was to
 * repeat a number the brand was already showing. Unfiltered it reads "107
 * models"; filtered it narrows to "24 of 107", which is the only case where
 * the result count said anything the brand did not.
 */
function updateResultCount() {
  const active = Object.entries(state.filters)
    .filter(([key, value]) => value && key !== 'sort').length;
  const total = state.libraryTotal;
  const shown = state.total;
  const label = (n) => `${n.toLocaleString()} model${n === 1 ? '' : 's'}`;
  reserveCountWidth(total || shown, label);
  $('brand-count').textContent = (active && total && shown !== total)
    ? `${shown.toLocaleString()} of ${label(total)}`
    : label(total || shown);
  renderFilterPills();
}

let countReserve = -1;

/** Hold the count at the width of the longest thing it can ever say.
 *
 * "107 models" and "4 of 107 models" are different widths, so ticking a
 * filter used to widen the brand — and the brand is one of the two flanks
 * balanceTopbar measures, so the spacer was recomputed and the whole row
 * resettled, visibly shrinking the search box. Reserving the space costs the
 * search box a few tens of pixels once, instead of moving it on every filter.
 *
 * Measured rather than guessed in `ch`, because only the digits are tabular —
 * "of" and "models" are not. Re-measured only when the library total changes.
 */
function reserveCountWidth(total, label) {
  if (total === countReserve || !total) return;
  countReserve = total;
  const node = $('brand-count');
  const style = getComputedStyle(node);
  const probe = document.createElement('span');
  probe.style.cssText = 'position:absolute;visibility:hidden;white-space:nowrap';
  probe.style.font = style.font;
  probe.style.fontFamily = style.fontFamily;
  probe.style.fontSize = style.fontSize;
  probe.style.fontWeight = style.fontWeight;
  probe.style.letterSpacing = style.letterSpacing;
  probe.style.fontVariantNumeric = style.fontVariantNumeric;
  // The widest form: the filtered count can have as many digits as the total.
  probe.textContent = `${total.toLocaleString()} of ${label(total)}`;
  document.body.append(probe);
  node.style.minWidth = `${Math.ceil(probe.getBoundingClientRect().width)}px`;
  probe.remove();
}

async function refreshFacets() {
  try {
    const data = await apiGet('/api/facets');
    state.baseModels = data.base_models || [];
    applyCategories(data.categories || [], data.uncategorised ?? 0);
    const stats = await apiGet('/api/stats');
    renderStats(stats);
  } catch { /* the strip already shows the connection state */ }
}

/** Populate the sidebar category cascade and remember the tree for the modal. */
/** The "no collection" choice is marked with a data attribute on its <option>,
 *  not a reserved value. Any string could legitimately be a category name, and
 *  a sentinel carrying an unusual character does not survive the DOM intact —
 *  so identity lives on the element, where nothing can collide with it. */
const UNCATEGORISED = 'uncategorised';

/* The four top-bar controls, as pickers rather than native selects.
   Built once, on first use, and mounted into the placeholder divs. Options are
   read through a callback each time a panel opens, so nothing has to be
   re-populated when the facets change — the old fillSelect/replaceChildren
   dance goes away with them. */
const topPick = {};

function buildTopbarPickers() {
  if (topPick.category) return;

  topPick.category = searchPicker({
    compact: true, title: 'Category',
    placeholder: 'Search categories…',
    emptyLabel: 'All categories',
    options: () => {
      const out = (state.categories || []).map((c) => ({ name: c.name, count: c.count }));
      // Last, and only when there is something in it: the pile you have not
      // filed yet is the one you actually want while organising.
      if (state.uncategorised) {
        out.push({ name: 'Uncategorized', count: state.uncategorised, value: UNCATEGORISED });
      }
      return out;
    },
    onPick: (name) => {
      state.filters.category = name === 'Uncategorized' ? UNCATEGORISED : name;
      state.filters.uncategorised = state.filters.category === UNCATEGORISED;
      state.filters.subcategory = '';
      state.filters.collection = '';
      topPick.subcategory.value = '';
      paintSubcategories();
      resetResults();
    },
  });
  $('filter-category').append(topPick.category.node);

  topPick.subcategory = searchPicker({
    compact: true, title: 'Sub-category',
    placeholder: 'Search sub-categories…',
    emptyLabel: 'All',
    options: () => {
      const found = (state.categories || [])
        .find((c) => c.name === state.filters.category);
      return (found ? found.subcategories : []).map((sc) => ({ name: sc.name, count: sc.count }));
    },
    onPick: (name) => { state.filters.subcategory = name; resetResults(); },
  });
  $('filter-subcategory').append(topPick.subcategory.node);

  topPick.base = searchPicker({
    compact: true, title: 'Base model',
    placeholder: 'Search base models…',
    emptyLabel: 'All base models',
    options: () => (state.baseModels || []).map((b) => ({ name: b.value, count: b.count })),
    onPick: (name) => { state.filters.base_model = name; resetResults(); },
  });
  $('filter-base').append(topPick.base.node);

  topPick.sort = searchPicker({
    compact: true, title: 'Sort', allowEmpty: false,
    placeholder: 'Search sorts…',
    emptyLabel: 'Name (A–Z)',
    options: () => (state.sorts || []).map((o) => ({ name: o.label, value: o.value })),
    onPick: (label) => {
      const found = (state.sorts || []).find((o) => o.label === label);
      state.filters.sort = found ? found.value : 'name';
      resetResults();
    },
  });
  $('topbar-sort-select').append(topPick.sort.node);
}

function applyCategories(categories, uncategorised = null) {
  state.categories = categories;
  if (uncategorised !== null) state.uncategorised = uncategorised;
  buildTopbarPickers();
  paintSubcategories();
}

/** Fill the sub-category select for the chosen category.
 *
 * The select is never hidden — it greys out instead, so the top bar keeps its
 * shape and you can see that sub-categories exist as a concept before you have
 * picked anything.
 */
function paintSubcategories() {
  if (!topPick.subcategory) return;
  const cat = state.filters.category;
  const found = (state.categories || []).find((c) => c.name === cat);
  const subs = found ? found.subcategories : [];
  const usable = !!cat && subs.length > 0;

  topPick.category.value = cat === UNCATEGORISED ? 'Uncategorized' : cat;
  topPick.subcategory.disabled = !usable;
  topPick.subcategory.title = !cat ? 'Pick a category first'
    : cat === UNCATEGORISED ? 'Models in no collection have no sub-categories'
    : usable ? 'Sub-category' : `"${cat}" has no sub-categories`;
  topPick.subcategory.setEmptyLabel(
    !cat ? 'All' : cat === UNCATEGORISED ? '—' : usable ? `All of ${cat}` : 'No sub-categories');
  if (!usable) topPick.subcategory.value = '';

  // Rename and delete target whatever is currently selected. "Uncategorized"
  // is a query, not a collection — there is nothing on disk to rename or delete.
  const real = !!cat && cat !== UNCATEGORISED;
  $('delete-category').disabled = !real;
  $('rename-category').disabled = !real;
}

/** Rename the selected category or sub-category, folder on disk included. */
async function renameSelectedCategory() {
  const cat = state.filters.category;
  if (!cat) return;
  const sub = state.filters.subcategory;
  const current = sub || cat;
  const full = sub ? `${cat} / ${sub}` : cat;
  const next = prompt(
    `New name for "${full}".\n\n` +
    `The folder on disk is renamed to match, and every model in it moves with ` +
    `it. Your ratings, notes and trigger words are untouched.`, current);
  if (next === null) return;
  const trimmed = next.trim();
  if (!trimmed || trimmed === current) return;
  try {
    const res = await apiPost('/api/collections/rename-by-name',
                              { name: full, new_name: trimmed });
    toast(`Renamed to "${res.new_name}" — moved ${res.models_moved} model folder(s)`,
          'ok');
    await refreshFacets();
    applyCategoryFilter(sub ? cat : trimmed, sub ? trimmed : '');
  } catch (err) { toast(`Could not rename: ${err.message}`, 'error'); }
}

/** Delete the selected category or sub-category. Files are kept and moved up. */
async function deleteSelectedCategory() {
  const cat = state.filters.category;
  if (!cat) return;
  const sub = state.filters.subcategory;
  const name = sub ? `${cat} / ${sub}` : cat;
  const destination = sub ? `the "${cat}" folder` : 'the library root';
  const nested = sub ? '' :
    '\nAny sub-categories under it are removed too, and their model folders move up.';
  if (!confirm(
      `Delete the collection "${name}"?\n${nested}\n` +
      `No model files are deleted — their folders move to ${destination}.\n\n` +
      `Continue?`)) return;
  try {
    const res = await apiPost('/api/collections/delete-by-name', { name });
    toast(`Deleted ${res.deleted_collections.length} collection(s); ` +
          `moved ${res.models_moved} model folder(s)`, 'ok');
    applyCategoryFilter('', '');
    await refreshFacets();
  } catch (err) { toast(`Could not delete: ${err.message}`, 'error'); }
}

/** Apply a category (and optional sub-category) filter from anywhere. */
function applyCategoryFilter(category, subcategory = '') {
  state.filters.collection = '';
  state.filters.category = category || '';
  state.filters.subcategory = subcategory || '';
  state.filters.uncategorised = state.filters.category === UNCATEGORISED;
  paintSubcategories();
  if (topPick.subcategory) topPick.subcategory.value = subcategory || '';
  resetResults();
}

/** Filter the gallery down to one artist's models, from a card or anywhere else.
 *  It used to sit in the search box as the literal text "artist: name". Now
 *  that every filter shows as a pill there is one consistent place to see and
 *  remove it, and the box goes back to being for typing. */
function applyCreatorFilter(creator) {
  $('search').value = '';
  syncSearchHint();
  state.filters.q = '';
  state.filters.creator = creator || '';
  resetResults();
}

/* --------------------------------------------------------------- manage */

function renderQueue(jobs) {
  const container = $('queue-list');
  const rows = [];
  if (jobs.running) rows.push(queueRow(jobs.running, true));
  (jobs.queued || []).forEach((job) => rows.push(queueRow(job, false)));
  container.replaceChildren(...(rows.length ? rows : [el('p', 'muted', 'Idle.')]));
}

function queueRow(job, running) {
  const row = el('div', 'queue-item');
  row.append(el('span', 'grow', job.label));
  if (running && job.total) {
    row.append(el('span', 'muted', `${job.percent}%`));
  } else if (!running) {
    row.append(el('span', 'muted', 'queued'));
  }
  const cancel = el('button', 'btn tiny ghost', running ? 'Cancel' : 'Remove');
  cancel.type = 'button';
  cancel.onclick = () => apiPost(`/api/jobs/${job.id}/cancel`).catch(
    (err) => toast(err.message, 'error'));
  row.append(cancel);
  return row;
}

function renderHistory(history) {
  $('history-list').replaceChildren(...history.map((job) => {
    const li = el('li');
    li.append(
      el('span', `status ${job.status}`, job.status === 'done' ? '✓' : job.status === 'error' ? '✕' : '–'),
      el('span', 'grow', job.label),
      el('span', 'muted', fmtDuration(job.elapsed) || fmtTime(job.ended_at)),
    );
    li.title = job.message || job.error || '';
    return li;
  }));
}

function renderActions(actions, groups) {
  state.actions = actions;
  state.actionGroups = groups || [];

  // Sidebar quick actions: a curated shortlist.
  const primary = ['full-sync', 'process-new', 'rebuild-gallery', 'quick-refresh'];
  $('action-stack').replaceChildren(...primary.map((id) => {
    const spec = actions.find((a) => a.id === id);
    if (!spec) return el('span');
    const button = el('button', `btn${spec.primary ? ' primary' : ''}`, spec.label);
    button.type = 'button';
    button.title = spec.help || spec.desc || '';
    button.onclick = () => runAction(id);
    return button;
  }));

  // Manage view: grouped, with descriptions.
  const container = $('manage-actions');
  container.replaceChildren();
  (groups || []).forEach((group) => {
    const inGroup = actions.filter((a) => a.group === group.id);
    if (!inGroup.length) return;
    container.append(el('h3', 'op-group-title', group.label));
    const grid = el('div', 'op-grid');
    inGroup.forEach((spec) => {
      const card = el('button', `op-card${spec.primary ? ' primary' : ''}`);
      card.type = 'button';
      // Hover shows the long plain-English explanation, not the short blurb
      // that is already printed on the card.
      card.title = spec.help || spec.desc || spec.label;
      card.onclick = () => runAction(spec.id);
      card.append(el('span', 'op-label', spec.label));
      if (spec.desc) card.append(el('span', 'op-desc', spec.desc));
      grid.append(card);
    });
    container.append(grid);
  });
}


async function runAction(id) {
  try {
    await apiPost(`/api/run/${id}`);
  } catch (err) {
    toast(`Could not start: ${err.message}`, 'error');
  }
}

function renderProviders(providers) {
  $('provider-list').replaceChildren(...providers.map((provider) => {
    const block = el('div', 'provider-block');

    const row = el('div', 'provider-row');
    const dot = el('span', 'provider-dot');
    dot.style.background = provider.accent;
    row.append(dot, el('span', null, provider.display_name));
    const pill = el('span', `pill${provider.configured ? ' on' : ''}`,
      provider.configured ? `key: ${provider.key_source}` : 'no key');
    row.append(pill);
    block.append(row);

    // A key from the environment wins on read, so editing here would be a lie.
    if (provider.key_source === 'env') {
      block.append(el('div', 'muted small',
        `Set by ATLAS_${provider.id.toUpperCase()}_API_KEY — unset it to edit here.`));
      return block;
    }

    const editRow = el('div', 'key-row');
    const input = el('input');
    input.type = 'password';
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.placeholder = provider.configured
      ? 'Paste a new key to replace…' : `Paste your ${provider.display_name} key…`;
    input.setAttribute('aria-label', `${provider.display_name} API key`);

    const save = el('button', 'btn tiny primary', provider.configured ? 'Replace' : 'Save');
    save.type = 'button';
    save.onclick = async () => {
      const key = input.value.trim();
      if (!key) { toast('Paste a key first', 'error'); return; }
      try {
        await apiPost(`/api/settings/key/${provider.id}`, { key });
        input.value = '';
        toast(`${provider.display_name} key saved`, 'ok');
        refreshManage();
      } catch (err) { toast(err.message, 'error'); }
    };
    editRow.append(input, save);

    if (provider.configured) {
      const clear = el('button', 'btn tiny ghost', 'Clear');
      clear.type = 'button';
      clear.onclick = async () => {
        if (!confirm(`Remove the saved ${provider.display_name} key?`)) return;
        try {
          await apiPost(`/api/settings/key/${provider.id}`, { key: '' });
          toast(`${provider.display_name} key removed`, 'ok');
          refreshManage();
        } catch (err) { toast(err.message, 'error'); }
      };
      editRow.append(clear);
    }
    block.append(editRow);
    return block;
  }));
}

/** Library-folder picker: browse or paste, preview, then confirm. */
function bindLibraryRoot() {
  const pathInput = $('root-path');
  const preview = $('root-preview');
  const apply = $('root-apply');

  const offer = (path, models, bytes) => {
    pathInput.value = path;
    preview.textContent = (models != null)
      ? `${models} model(s), ${fmtBytes(bytes || 0)} found here.`
      : 'Press "Use this folder" to switch.';
    apply.hidden = !path;
  };

  $('root-browse').onclick = async () => {
    try {
      const res = await apiPost('/api/settings/browse-root', {});
      if (res.path) offer(res.path, res.models, res.bytes);
      else toast('No folder chosen — you can paste a path instead', 'ok');
    } catch {
      toast('Folder picker unavailable — paste a path instead', 'ok');
      pathInput.focus();
    }
  };
  pathInput.oninput = () => {
    apply.hidden = !pathInput.value.trim();
    preview.textContent = '';
  };
  apply.onclick = async () => {
    const path = pathInput.value.trim();
    if (!path) return;
    if (!confirm(`Switch the library to:\n${path}\n\n` +
                 `The new folder gets its own index and is scanned fresh. ` +
                 `Nothing in either folder is moved or deleted.`)) return;
    try {
      await apiPost('/api/settings', { library_root: path });
      toast('Library folder changed — scanning…', 'ok');
      await apiPost('/api/run/quick-refresh');
      pathInput.value = '';
      apply.hidden = true;
      preview.textContent = '';
      refreshManage();
    } catch (err) { toast(err.message, 'error'); }
  };
}

function renderSettings(settings) {
  const editable = [
    ['hash_workers', 'Hash workers', 'number'],
    ['provider_rate_limit', 'Requests / second', 'number'],
    ['thumbnail_size', 'Thumbnail size (px)', 'number'],
    ['page_size', 'Page size', 'number'],
    ['default_weight', 'Default LoRA weight', 'number'],
  ];
  const nodes = editable.map(([key, label, type]) => {
    const wrap = el('div', 'setting');
    const id = `set-${key}`;
    const labelNode = el('label', null, label);
    labelNode.htmlFor = id;
    const input = el('input');
    input.id = id;
    input.type = type;
    input.step = 'any';
    input.value = settings[key] ?? '';
    input.onchange = async () => {
      try {
        await apiPost('/api/settings', { [key]: Number(input.value) });
        toast(`${label} saved`, 'ok');
      } catch (err) { toast(err.message, 'error'); }
    };
    wrap.append(labelNode, input);
    return wrap;
  });

  [['dry_run', 'Dry run (no writes)'], ['auto_scan_on_start', 'Scan on start'],
   ['open_browser', 'Open browser on launch'],
   ['forge_autostart', 'Start Forge with Atlas'],
   ['exit_with_browser', 'Quit when every tab is closed']].forEach(([key, label]) => {
    const wrap = el('div', 'setting');
    const checkbox = el('input');
    checkbox.type = 'checkbox';
    checkbox.checked = !!settings[key];
    checkbox.onchange = async () => {
      try { await apiPost('/api/settings', { [key]: checkbox.checked }); }
      catch (err) { toast(err.message, 'error'); }
    };
    const wrapper = el('label', 'check');
    wrapper.append(checkbox, document.createTextNode(' ' + label));
    wrap.append(wrapper);
    nodes.push(wrap);
  });

  nodes.push(modeSetting());
  $('settings-grid').replaceChildren(...nodes);
}

/** Gallery only, or gallery + generation through a WebUI. Switching to the
 *  latter takes a WebUI folder; its LoRA folder becomes the library. */
function modeSetting() {
  const mode = document.body.dataset.mode || 'webui';
  const wrap = el('div', 'setting setting-wide');
  wrap.append(el('label', null, 'How Atlas is used'));
  const row = el('div', 'row');
  const pick = el('select');
  [['webui', 'Gallery + image generation'], ['gallery', 'LoRA gallery only']].forEach(([v, t]) => {
    const o = el('option', null, t);
    o.value = v;
    o.selected = v === mode;
    pick.append(o);
  });
  const dir = el('input');
  dir.type = 'text';
  dir.placeholder = 'WebUI folder, e.g. E:\\SD\\forge-neo';
  dir.setAttribute('list', 'webui-found');
  const found = el('datalist');
  found.id = 'webui-found';
  const use = el('button', 'btn', 'Use this WebUI');
  use.type = 'button';
  const paint = () => {
    const web = pick.value === 'webui';
    dir.hidden = !web || mode === 'webui';
    use.hidden = dir.hidden;
  };
  pick.onchange = async () => {
    paint();
    if (pick.value === 'gallery') {
      try {
        await apiPost('/api/settings', { mode: 'gallery' });
        location.reload();
      } catch (err) { toast(err.message, 'error'); }
      return;
    }
    if (mode === 'webui') return;
    try {
      const res = await apiGet('/api/setup/webuis');
      found.replaceChildren(...res.webuis.map((w) => {
        const o = el('option');
        o.value = w.dir;
        o.label = `${w.kind}, ${w.models} LoRA(s)`;
        return o;
      }));
      if (!dir.value && res.webuis.length) dir.value = res.webuis[0].dir;
    } catch { /* typing the folder still works */ }
  };
  use.onclick = async () => {
    try {
      await apiPost('/api/setup/webui', { dir: dir.value.trim() });
      location.reload();
    } catch (err) { toast(err.message, 'error'); }
  };
  row.append(pick, dir, found, use);
  wrap.append(row);
  paint();
  return wrap;
}

async function refreshManage() {
  try {
    const [jobs, backups, settings] = await Promise.all([
      apiGet('/api/jobs'), apiGet('/api/backups'), apiGet('/api/settings'),
    ]);
    renderQueue(jobs);
    renderHistory(jobs.history || []);
    renderProviders(settings.providers);
    renderSettings(settings.settings);
    renderBackups(backups.backups);
    state.backupFolder = backups.folder || '';
    const bf = $('backup-folder-path');
    if (bf) bf.textContent = state.backupFolder || '—';
    // Read the live root from settings, not the cached bootstrap — it may have
    // been changed from this very panel.
    const root = $('settings-root');
    if (root) {
      root.textContent = settings.settings.library_root
        || (state.bootstrap && state.bootstrap.library_root) || '—';
    }
  } catch (err) {
    toast(`Manage view: ${err.message}`, 'error');
  }
}

function renderBackups(backups) {
  const list = $('backup-list');
  if (!backups.length) {
    list.replaceChildren(el('li', 'muted', 'No backups yet.'));
    return;
  }
  list.replaceChildren(...backups.map((entry) => {
    const li = el('li');
    const meta = el('div', 'grow');
    meta.append(el('div', null, entry.name));
    meta.append(el('div', 'muted small',
      `${fmtBytes(entry.bytes)} · ${new Date(entry.modified * 1000).toLocaleString()}`));
    li.append(meta);
    // Clicking "Use" loads it into the restore path field, so restore uses the
    // shared options below rather than a bare confirm().
    const use = el('button', 'btn tiny', 'Use');
    use.type = 'button';
    use.onclick = () => {
      $('backup-restore-path').value = entry.path;
      $('backup-restore-path').scrollIntoView({ behavior: 'smooth', block: 'center' });
      toast('Loaded into restore — set options and click Restore', 'ok');
    };
    li.append(use);
    return li;
  }));
}

async function doExportBackup() {
  try {
    await apiPost('/api/backups/export', {
      favourites_only: $('backup-favs').checked,
      include_previews: $('backup-previews').checked,
    });
    toast('Backup started', 'ok');
  } catch (err) { toast(err.message, 'error'); }
}

async function doRestoreBackup() {
  const path = $('backup-restore-path').value.trim();
  if (!path) { toast('Choose or paste a backup file first', 'error'); return; }
  const download = $('restore-download').checked;
  const warning = download
    ? '\n\nMissing models will be RE-DOWNLOADED from their provider. This can ' +
      'take a long time and use a lot of bandwidth.'
    : '\n\nOnly models already in your library are updated. Tick ' +
      '"Re-download missing models" to rebuild ones that are gone.';
  if (!confirm(`Restore from:\n${path}\n\nYour ratings, notes, tags, collections and ` +
               `folder layout are merged into the current library by file hash.` + warning)) return;
  try {
    await apiPost('/api/backups/restore', {
      path,
      restore_metadata: $('restore-metadata').checked,
      restore_previews: $('restore-previews').checked,
      download_missing: download,
    });
    toast(download ? 'Restore started — downloading missing models' : 'Restore started', 'ok');
  } catch (err) { toast(err.message, 'error'); }
}

async function pickBackupFile() {
  // The server can browse for a file via a native dialog if available;
  // otherwise fall back to manual path entry.
  try {
    const res = await apiPost('/api/backups/browse', {});
    if (res && res.path) $('backup-restore-path').value = res.path;
  } catch {
    toast('Type or paste the .llmb path in the box below', 'ok');
    $('backup-restore-path').focus();
  }
}

/* ------------------------------------------------------------------ views */

const VIEWS = ['gallery', 'generate', 'pnginfo', 'manage'];

function showView(name) {
  state.view = name;
  // The library filters (sidebar, search) mean nothing on Generate and PNG
  // Info; CSS hides them off this attribute.
  document.body.dataset.view = name;
  VIEWS.forEach((view) => {
    $(`view-${view}`).hidden = name !== view;
    const nav = $(`nav-${view}`);
    if (nav) nav.setAttribute('aria-pressed', String(name === view));
  });
  // PNG Info lives in the Generate menu.
  $('nav-generate').setAttribute('aria-pressed', String(name === 'generate' || name === 'pnginfo'));
  activateGenerate(name === 'generate');
  // The result bar exists only on the gallery, so the scroller's top inset
  // changes with the view.
  setChromeMetrics();
  if (name === 'manage') {
    refreshManage();
  } else if (name === 'gallery') {
    // Returning to the gallery: the grid may have been laid out while hidden
    // (width 0 → 1 column) if the sidebar was toggled on another view. Rebuild
    // from scratch now that it's visible and has a real width.
    state.rendered.forEach((node) => node.remove());
    state.rendered.clear();
    layout();
  }
}

/* ------------------------------------------------------------------ theme */

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem('atlas-theme', theme);
  const button = $('theme-toggle');
  button.setAttribute('aria-label', `Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`);
  button.querySelector('use').setAttribute('href', theme === 'dark' ? '#i-moon' : '#i-sun');
  // Hover direction and label contrast both depend on the theme, so a chosen
  // accent has to be recomputed rather than carried across unchanged.
  const accent = localStorage.getItem('atlas-accent');
  if (accent) applyAccent(accent);
}

/* ---------------------------------------------------------------- accent */

/* A dozen starting points, then a colour well for anything else. Kept to hues
   that stay legible as a button fill in both themes — nothing so dark it
   swallows its own label, nothing so pale it vanishes on white. */
const ACCENT_PRESETS = [
  ['Indigo', '#7c8cff'], ['Violet', '#a78bfa'], ['Fuchsia', '#e879f9'],
  ['Rose', '#fb7185'], ['Red', '#f87171'], ['Amber', '#fbbf24'],
  ['Lime', '#a3e635'], ['Emerald', '#34d399'], ['Teal', '#2dd4bf'],
  ['Sky', '#38bdf8'], ['Blue', '#60a5fa'], ['Slate', '#94a3b8'],
];

function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(hex).trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** WCAG relative luminance, used only to decide black-or-white label text. */
function luminance([r, g, b]) {
  const f = (c) => {
    c /= 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
}

const shift = (rgb, amount) => rgb.map(
  (c) => Math.round(amount > 0 ? c + (255 - c) * amount : c * (1 + amount)));

/** Re-derive every accent token from one colour.
 *
 *  Only the four --accent* tokens (plus the transparent surface's own) are
 *  touched: 31 rules already read them, so the button fills, focus rings,
 *  chips, pressed states and progress bar all follow without any rule knowing
 *  a colour was chosen. Passing null restores the stylesheet's own values.
 */
function applyAccent(hex) {
  const root = document.documentElement;
  const keys = ['--accent', '--accent-rgb', '--accent-hover', '--accent-soft',
                '--accent-text', '--glass-accent'];
  if (!hex) {
    keys.forEach((k) => root.style.removeProperty(k));
    localStorage.removeItem('atlas-accent');
    paintAccentSwatch(null);
    return;
  }
  const rgb = hexToRgb(hex);
  if (!rgb) return;
  const light = root.dataset.theme === 'light';
  // Hover moves away from the page: brighter on dark, deeper on light.
  const hover = shift(rgb, light ? -0.22 : 0.22);
  root.style.setProperty('--accent', `rgb(${rgb.join(',')})`);
  // Channels on their own, so the ambient wash can build the same hue at any
  // alpha — CSS cannot take rgb() apart again.
  root.style.setProperty('--accent-rgb', rgb.join(', '));
  root.style.setProperty('--accent-hover', `rgb(${hover.join(',')})`);
  root.style.setProperty('--accent-soft', `rgba(${rgb.join(',')}, ${light ? 0.13 : 0.16})`);
  // Label colour is measured, not guessed — amber and slate need opposite text.
  root.style.setProperty('--accent-text', luminance(rgb) > 0.45 ? '#0b0c0e' : '#ffffff');
  root.style.setProperty('--glass-accent', `rgba(${rgb.join(',')}, 0.80)`);
  localStorage.setItem('atlas-accent', hex);
  paintAccentSwatch(hex);
}

/** Let the open model's own artwork drive its buttons, not just its chips.
 *
 *  Off by default: it is a deliberate look, and with it on the primary button
 *  in the panel stops being the one colour it is everywhere else in the app.
 *  Independent of the surface — this is about colour, not translucency, so it
 *  works on solid too.
 */
function applyAdaptive(on) {
  document.documentElement.dataset.adaptive = on ? '1' : '0';
  localStorage.setItem('atlas-adaptive', on ? '1' : '0');
  const box = document.querySelector('#adaptive-check');
  if (box) box.checked = !!on;
}

function paintAccentSwatch(hex) {
  const dot = document.querySelector('#accent-toggle .accent-dot');
  if (dot) dot.style.background = hex || 'var(--accent)';
}

function accentMenu() {
  const wrap = $('accent-menu');
  if (!wrap) return;
  if (!wrap.hidden) { wrap.hidden = true; return; }
  wrap.replaceChildren();

  const grid = el('div', 'accent-grid');
  ACCENT_PRESETS.forEach(([name, hex]) => {
    const swatch = el('button', 'accent-swatch');
    swatch.type = 'button';
    swatch.title = name;
    swatch.setAttribute('aria-label', name);
    swatch.style.background = hex;
    swatch.onclick = () => { applyAccent(hex); wrap.hidden = true; };
    grid.append(swatch);
  });
  wrap.append(grid);

  const row = el('div', 'accent-row');
  const custom = el('input');
  custom.type = 'color';
  custom.value = localStorage.getItem('atlas-accent') || '#7c8cff';
  custom.title = 'Pick any colour';
  custom.oninput = () => applyAccent(custom.value);
  const reset = el('button', 'btn tiny ghost', 'Reset');
  reset.type = 'button';
  reset.onclick = () => { applyAccent(null); wrap.hidden = true; };
  row.append(custom, reset);
  wrap.append(row);

  const adaptive = el('label', 'check accent-adaptive');
  const box = el('input');
  box.type = 'checkbox';
  box.id = 'adaptive-check';
  box.checked = localStorage.getItem('atlas-adaptive') === '1';
  box.onchange = () => applyAdaptive(box.checked);
  adaptive.append(box, document.createTextNode('Adapt to cover art'));
  adaptive.title = "When a model is open, take its buttons from the preview's own colours";
  wrap.append(adaptive);

  wrap.hidden = false;
  const away = (event) => {
    if (!wrap.contains(event.target) && event.target.closest('#accent-toggle') === null) {
      wrap.hidden = true;
      document.removeEventListener('mousedown', away, true);
    }
  };
  document.addEventListener('mousedown', away, true);
}

/** Dark/light and solid/glass are independent axes.
 *
 *  `solid` is the default and is not a stripped-down glass: every rule in the
 *  Transparent block is scoped to [data-surface="glass"], so on solid none of
 *  them match and there is no backdrop to re-blur. Glass costs GPU work that a
 *  5000-model library may not want to spend, which is exactly why it is a
 *  choice rather than the only option.
 */
function applySurface(surface) {
  const glass = surface === 'glass';
  document.documentElement.dataset.surface = glass ? 'glass' : 'solid';
  localStorage.setItem('atlas-surface', glass ? 'glass' : 'solid');
  const button = $('surface-toggle');
  if (button) {
    button.setAttribute('aria-pressed', String(glass));
    button.title = glass
      ? 'Transparent — surfaces you can see through. Click for the lighter solid look.'
      : 'Solid surfaces — the lightest option. Click for transparent.';
    button.setAttribute('aria-label', glass ? 'Switch to solid surfaces' : 'Switch to transparent surfaces');
  }
  // The glass layout overlays the chrome, so the scroller's top inset only
  // applies on that surface — remeasure whenever it changes.
  setChromeMetrics();
  if (state.view === 'gallery') layout();
}

/* ------------------------------------------------------------------- init */

/** Keep the "/" hint out of the way once the box has something in it. */
function syncSearchHint() {
  $('search').closest('.search-wrap')
    .classList.toggle('has-text', $('search').value.length > 0);
}

/** The search box doubles as the artist filter: typed text is a normal
 *  search unless it starts with "artist:", in which case the rest of the
 *  text is an exact creator match instead — the same syntax the artist-name
 *  button on a card writes in for you. One field, one thing to clear. */
function parseSearchInput(raw) {
  const trimmed = (raw || '').trim();
  const match = /^artist:\s*(.+)$/i.exec(trimmed);
  return match ? { q: '', creator: match[1].trim() } : { q: trimmed, creator: '' };
}

/** The "Show only" checkboxes, described once.
 *
 * Three separate places need this same list — the change bindings, the
 * clear-all handler and the saved state — and they were drifting apart as
 * ids got added. A checkbox missing from one of those lists fails quietly:
 * it filters but never clears, or clears but never persists.
 */
const SHOW_ONLY = [
  { id: 'filter-fav', key: 'favorite' },
  { id: 'filter-rated', key: 'rated' },
  { id: 'filter-notes', key: 'has_notes' },
  { id: 'filter-triggers', key: 'has_triggers' },
  { id: 'filter-nometa', key: 'meta_state', transform: (on) => (on ? 'missing' : '') },
  { id: 'filter-nopreview', key: 'missing_preview' },
  { id: 'filter-sfw', key: 'nsfw', transform: (on) => (on ? 'hide' : '') },
].map((entry) => ({ transform: (on) => on, ...entry }));

const SHOW_ONLY_KEY = 'atlas-show-only';

/** Remember which of these are ticked, by id.
 *
 * Ids rather than a positional array, so adding or reordering a checkbox
 * later can't silently shift someone's saved "Hide NSFW" onto a different
 * filter — which is the one in this list you least want turning itself off.
 */
function saveShowOnly() {
  const on = SHOW_ONLY.filter(({ id }) => $(id).checked).map(({ id }) => id);
  try {
    localStorage.setItem(SHOW_ONLY_KEY, JSON.stringify(on));
  } catch (err) {
    /* Private mode, or the quota is full. Not worth interrupting anyone for. */
  }
}

function restoreShowOnly() {
  let saved = [];
  try {
    const raw = JSON.parse(localStorage.getItem(SHOW_ONLY_KEY) || '[]');
    if (Array.isArray(raw)) saved = raw;
  } catch (err) {
    /* Hand-edited or half-written value; fall back to everything off. */
  }
  SHOW_ONLY.forEach(({ id, key, transform }) => {
    const on = saved.includes(id);
    $(id).checked = on;
    state.filters[key] = transform(on);
  });
}

function bindFilters() {
  let debounce;
  $('search').addEventListener('input', (event) => {
    syncSearchHint();
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      const parsed = parseSearchInput(event.target.value);
      // "artist: name" is still accepted as typed input, but it turns into a
      // pill rather than staying in the box as text you would have to edit out.
      //
      // Only touch the artist filter when that syntax was actually used. This
      // used to assign it either way, so an artist set by clicking a card's
      // name was wiped by the next character typed into the box — the pill
      // vanished mid-search. Clearing it is the pill's cross, not this.
      if (parsed.creator) {
        event.target.value = '';
        syncSearchHint();
        state.filters.creator = parsed.creator;
      }
      state.filters.q = parsed.q;
      resetResults();
    }, 220);
  });

  // Sort now lives in the top bar.
  SHOW_ONLY.forEach(({ id, key, transform }) => {
    $(id).addEventListener('change', (event) => {
      state.filters[key] = transform(event.target.checked);
      saveShowOnly();
      resetResults();
    });
  });
}

/** Mark whether focus is currently being moved by keyboard.
 *
 * Only the checkbox focus ring reads this, and only because Chrome reports
 * :focus-visible on a checkbox for an ordinary mouse click. Capture phase, so
 * a handler calling stopPropagation cannot leave the flag stuck on.
 */
function trackKeyboardFocus() {
  const root = document.documentElement;
  addEventListener('keydown', (event) => {
    if (event.key === 'Tab') root.classList.add('kbd');
  }, true);
  addEventListener('pointerdown', () => root.classList.remove('kbd'), true);
}

function bindChrome() {
  trackKeyboardFocus();
  $('nav-gallery').onclick = () => showView('gallery');
  $('nav-manage').onclick = () => showView('manage');
  $('theme-toggle').onclick = () =>
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  $('accent-toggle').onclick = accentMenu;
  $('surface-toggle').onclick = () =>
    applySurface(document.documentElement.dataset.surface === 'glass' ? 'solid' : 'glass');

  $('modal-close').onclick = closeDetail;
  $('modal-backdrop').onclick = closeDetail;

  // Collapsible sidebar. Persisted so it stays how the user left it.
  // No manual re-layout here: the width animation drives the ResizeObserver,
  // which rebuilds the grid as the sidebar settles.
  const setSidebar = (open) => {
    document.body.classList.toggle('sidebar-collapsed', !open);
    $('sidebar-toggle').setAttribute('aria-pressed', String(open));
    localStorage.setItem('atlas-sidebar', open ? 'open' : 'collapsed');
  };
  $('sidebar-toggle').onclick = () =>
    setSidebar(document.body.classList.contains('sidebar-collapsed'));
  if (localStorage.getItem('atlas-sidebar') === 'collapsed') {
    document.body.classList.add('sidebar-collapsed');
    $('sidebar-toggle').setAttribute('aria-pressed', 'false');
  }

  $('console-clear').onclick = () => $('console').replaceChildren();
  $('console-follow').onchange = (event) => { state.followConsole = event.target.checked; };

  $('backup-export').onclick = doExportBackup;
  $('backup-restore-run').onclick = doRestoreBackup;
  $('backup-restore-pick').onclick = pickBackupFile;
  $('delete-category').onclick = deleteSelectedCategory;
  $('rename-category').onclick = renameSelectedCategory;
  $('backup-folder-open').onclick = async () => {
    try { await apiPost('/api/open-folder', { path: state.backupFolder }); }
    catch (err) { toast(err.message, 'error'); }
  };
  $('backup-folder-pick').onclick = async () => {
    try {
      const res = await apiPost('/api/backups/browse-folder', {});
      if (!res.path) return;
      await apiPost('/api/settings', { backup_folder: res.path });
      toast('Backup folder changed', 'ok');
      refreshManage();
    } catch (err) { toast(err.message, 'error'); }
  };

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !$('detail-modal').hidden) closeDetail();
    const typing = document.activeElement.tagName === 'INPUT'
      || document.activeElement.tagName === 'TEXTAREA';
    if (event.key === '/' && !typing) {
      event.preventDefault();
      $('search').focus();
    }
    if (event.key === '\\' && !typing) {
      event.preventDefault();
      $('sidebar-toggle').click();
    }
  });

  $('scroller').addEventListener('scroll', scheduleRender, { passive: true });

  // The page frame never scrolls: each view scrolls inside itself. But
  // scrollIntoView, focus() and find-in-page scroll *every* ancestor, the
  // overflow:hidden frame included, and then the top of the page is cut off
  // with no scrollbar to bring it back. Snap the frame straight back.
  const pin = (node) => node.addEventListener('scroll', () => {
    if (node.scrollTop || node.scrollLeft) { node.scrollTop = 0; node.scrollLeft = 0; }
  }, { passive: true });
  window.addEventListener('scroll', () => {
    if (window.scrollY || window.scrollX) window.scrollTo(0, 0);
  }, { passive: true });
  pin(document.body);
  pin(document.querySelector('.layout'));
  document.querySelectorAll('.layout > .content').forEach((view) => {
    if (view.id !== 'view-gallery') pin(view);          // their inner panes scroll instead
  });

  // A hidden tab does not run requestAnimationFrame at all. Without this the
  // pending flag would never clear and the grid would stay frozen even after
  // the tab came back — so re-arm and repaint on the way in.
  document.addEventListener('visibilitychange', () => {
    renderScheduled = false;
    if (document.visibilityState === 'visible') render();
  });

  // Width changes — window resize, sidebar toggle, first paint — are all
  // handled by the ResizeObserver rather than a separate resize listener.
  observeGridWidth();
  observeTopbarBalance();
}

/** Keep the search box centred in the whole top bar, not just in whatever
 *  room is left between the brand and the nav. The sidebar toggle + brand
 *  block is wider than the nav block on the other side, so without this the
 *  search box sits visibly right of true centre. A single measured spacer
 *  before the nav evens the two flanks out; `.topbar-centre` already centres
 *  its own contents, so once the flanks match, so does the search box. */
function balanceTopbar() {
  const spacer = $('topbar-edge-spacer');
  const topbar = document.querySelector('.topbar');
  const centre = document.querySelector('.topbar-centre');
  if (!spacer || !topbar || !centre) return;
  spacer.style.width = '0px';           // reset first — the diff below must
  const tb = topbar.getBoundingClientRect();  // measure the unpadded gap
  const c = centre.getBoundingClientRect();
  if (!tb.width || !c.width) return;
  const diff = (c.left - tb.left) - (tb.right - c.right);
  spacer.style.width = `${Math.max(0, Math.round(diff))}px`;
}

/** Publish the chrome's measured heights as CSS variables.
 *
 * The top bar and status strip are translucent and overlay the content so it
 * scrolls underneath them — that movement behind the blur is the whole point of
 * the material. Which means the scroller has to reserve their height as top
 * padding, and the bar wraps to two and three rows as the window narrows, so
 * the numbers cannot be hard-coded. The CSS carries fallbacks for the first
 * frame, before this has run.
 */
function setChromeMetrics() {
  const px = (el) => (el ? Math.round(el.getBoundingClientRect().height) : 0);
  const topbar = px(document.querySelector('.topbar'));
  const status = px(document.querySelector('.status-strip'));
  const root = document.documentElement.style;
  if (topbar) root.setProperty('--topbar-h', `${topbar}px`);
  if (topbar) root.setProperty('--chrome-h', `${topbar + status}px`);
}

/** Re-run the balance and the chrome measurements whenever the bar's width
 *  changes (window resize) or the brand's own width changes (the "N models"
 *  count grows a digit). */
function observeTopbarBalance() {
  if (typeof ResizeObserver === 'undefined') return;
  const observer = new ResizeObserver(() => { balanceTopbar(); setChromeMetrics(); });
  observer.observe(document.querySelector('.topbar'));
  observer.observe(document.querySelector('.status-strip'));
  observer.observe($('brand-count'));
}

async function init() {
  applyTheme(localStorage.getItem('atlas-theme')
    || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
  // Solid unless asked otherwise: the lighter surface is the one a large
  // library should get by default.
  applySurface(localStorage.getItem('atlas-surface') || 'solid');
  applyAccent(localStorage.getItem('atlas-accent'));
  applyAdaptive(localStorage.getItem('atlas-adaptive') === '1');

  // The launch URL carries the session token; the server has now set it as a
  // cookie, so drop it from the address bar before it gets copied anywhere.
  if (location.search.includes('k=')) {
    history.replaceState(null, '', location.pathname);
  }

  bindFilters();
  bindChrome();
  bindLibraryRoot();
  document.body.dataset.view = 'gallery';
  initGenerate({
    el, apiGet, apiPost, toast, searchPicker, openDetail, showView, copyText, fmtDuration,
    openViewer, openGrid,
    currentView: () => state.view,
    // A new cover from Generate: patch the cached card so the gallery shows it.
    modelChanged: (model) => invalidateItem(model.id, (item) => Object.assign(item, model)),
    defaultWeight: () => state.bootstrap && state.bootstrap.settings.default_weight,
  });
  // Before the first fetch, so the opening page of results already honours
  // them — restoring afterwards would flash the unfiltered library first,
  // which for "Hide NSFW" is exactly the wrong half-second.
  restoreShowOnly();

  try {
    const boot = await apiGet('/api/bootstrap');
    state.bootstrap = boot;
    // Gallery only: no Generate tab and no Forge indicator.
    document.body.dataset.mode = boot.mode || 'webui';
    if (boot.thumbnails === false) {
      // Easy to miss in the console, and it is the difference between ~20 KB
      // per card and several MB, so say it where the slowness is visible.
      toast('Thumbnails are off because Pillow is not installed, so full-size '
        + 'previews are loading. Run: pip install -r requirements.txt', 'warn', true);
    }
    state.pageSize = boot.settings.page_size || 120;
    state.filters.sort = boot.settings.default_sort || 'name';

    const SORT_LABELS = {
      name: 'Name (A–Z)', name_desc: 'Name (Z–A)', added: 'Recently added',
      oldest: 'Oldest first', size: 'Largest first', rating: 'Highest rated',
      used: 'Most used', base: 'Base model',
    };
    state.sorts = boot.sorts.map((k) => ({ value: k, label: SORT_LABELS[k] || k }));
    buildTopbarPickers();
    const chosen = state.sorts.find((o) => o.value === state.filters.sort);
    if (chosen) topPick.sort.value = chosen.label;

    renderStats(boot.stats);
    balanceTopbar();      // brand-count just got its first real text — settle once
    setChromeMetrics();   // and the bar's final height is now known
    renderActions(boot.actions, boot.action_groups);
    renderProviders(boot.providers);
    renderSettings(boot.settings);
    renderHistory(boot.history || []);
    state.baseModels = (boot.facets && boot.facets.base_models) || [];
    applyCategories(boot.facets.categories || [], boot.facets.uncategorised ?? 0);

    applyJobState({ jobs: boot.jobs });
    connectEvents();
    resetResults();
  } catch (err) {
    toast(`Startup failed: ${err.message}`, 'error', true);
    setStatus('err', err.message);
  }
}

init();
