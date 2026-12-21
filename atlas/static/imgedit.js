/* Painting on a picture, for img2img: a mask for inpaint, colours for sketch.
 *
 * Strokes are kept as point lists, not pixels, so undo is cheap however big
 * the picture is: the stroke layer is simply redrawn. The pictures sent to
 * Forge (the sketched picture, the black-and-white mask, the extended canvas)
 * are made from those strokes only when Generate is pressed.
 */

const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};

// Inpaint strokes are shown in this colour, half see-through; the mask
// itself is white on black whatever colour the stroke was shown in.
export const MASK_COLOUR = '#ff2d78';

/** Load a picture so it can be drawn on a canvas. */
export function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not load the picture.'));
    img.src = src;
  });
}

function canvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

/** Draw strokes onto a 2D context. ``mask``: every stroke in white. */
export function drawStrokes(g, strokes, mask = false) {
  for (const s of strokes) drawStroke(g, s, mask);
}

function drawStroke(g, s, mask = false, from = 0) {
  g.save();
  g.globalCompositeOperation = s.erase ? 'destination-out' : 'source-over';
  g.strokeStyle = g.fillStyle = mask ? '#fff' : s.color;
  g.lineWidth = s.size;
  g.lineCap = 'round';
  g.lineJoin = 'round';
  const p = s.points;
  if (p.length === 1) {
    g.beginPath();
    g.arc(p[0][0], p[0][1], s.size / 2, 0, Math.PI * 2);
    g.fill();
  } else {
    g.beginPath();
    const start = Math.max(0, from - 1);
    g.moveTo(p[start][0], p[start][1]);
    for (let i = start + 1; i < p.length; i += 1) g.lineTo(p[i][0], p[i][1]);
    g.stroke();
  }
  g.restore();
}

/** The strokes alone, on a transparent layer the size of the picture. */
function layer(w, h, strokes, mask) {
  const c = canvas(w, h);
  drawStrokes(c.getContext('2d'), strokes, mask);
  return c;
}

/** The picture with the sketch drawn on it. */
export function sketched(img, strokes) {
  const c = canvas(img.naturalWidth, img.naturalHeight);
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  g.drawImage(layer(c.width, c.height, strokes, false), 0, 0);
  return c;
}

/** White where the strokes are, black elsewhere. */
export function maskOf(img, strokes) {
  const c = canvas(img.naturalWidth, img.naturalHeight);
  const g = c.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(layer(c.width, c.height, strokes, true), 0, 0);
  return c;
}

/** An uploaded mask, stretched to the picture's size. */
export function fitted(mask, img) {
  const c = canvas(img.naturalWidth, img.naturalHeight);
  const g = c.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(mask, 0, 0, c.width, c.height);
  return c;
}

/** Room added around the picture, with the new size rounded up to a multiple of 8. */
export function extendSize(img, pad) {
  const p = { ...pad };
  const w = img.naturalWidth + p.left + p.right;
  const h = img.naturalHeight + p.top + p.bottom;
  const dw = (8 - (w % 8)) % 8;
  const dh = (8 - (h % 8)) % 8;
  if (p.right || !p.left) p.right += dw; else p.left += dw;
  if (p.bottom || !p.top) p.bottom += dh; else p.top += dh;
  return { pad: p, width: w + dw, height: h + dh };
}

/** Outpainting: a bigger canvas with the picture in it and its edges
 *  stretched into the new space (a rough start the model then redraws),
 *  and a mask over the new space reaching ``overlap`` px into the picture
 *  so the seam is redrawn too. */
export function extended(img, pad, overlap) {
  const { pad: p, width, height } = extendSize(img, pad);
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const pic = canvas(width, height);
  const g = pic.getContext('2d');
  g.imageSmoothingQuality = 'high';
  // Stretch the outermost pixels: sides first, then corners from the corners.
  if (p.left) g.drawImage(img, 0, 0, 1, h, 0, p.top, p.left, h);
  if (p.right) g.drawImage(img, w - 1, 0, 1, h, p.left + w, p.top, p.right, h);
  if (p.top) g.drawImage(img, 0, 0, w, 1, p.left, 0, w, p.top);
  if (p.bottom) g.drawImage(img, 0, h - 1, w, 1, p.left, p.top + h, w, p.bottom);
  const corner = (sx, sy, dx, dy, dw, dh) => { if (dw && dh) g.drawImage(img, sx, sy, 1, 1, dx, dy, dw, dh); };
  corner(0, 0, 0, 0, p.left, p.top);
  corner(w - 1, 0, p.left + w, 0, p.right, p.top);
  corner(0, h - 1, 0, p.top + h, p.left, p.bottom);
  corner(w - 1, h - 1, p.left + w, p.top + h, p.right, p.bottom);
  // Soften the stretched bands so they read as colour, not streaks.
  const soft = canvas(width, height);
  const sg = soft.getContext('2d');
  sg.filter = 'blur(24px)';
  sg.drawImage(pic, 0, 0);
  g.drawImage(soft, 0, 0);
  g.drawImage(img, p.left, p.top);

  const mask = canvas(width, height);
  const m = mask.getContext('2d');
  m.fillStyle = '#fff';
  m.fillRect(0, 0, width, height);
  m.fillStyle = '#000';
  const o = (side) => (p[side] ? overlap : 0);
  m.fillRect(p.left + o('left'), p.top + o('top'),
    Math.max(0, w - o('left') - o('right')), Math.max(0, h - o('top') - o('bottom')));
  return { picture: pic, mask, width, height };
}

/** A canvas as a PNG data URL, without blocking the page on big pictures. */
export function pngData(c) {
  return new Promise((resolve, reject) => {
    c.toBlob((blob) => {
      if (!blob) { reject(new Error('Could not encode the picture.')); return; }
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(blob);
    }, 'image/png');
  });
}

/** A small preview of what will be sent, for the starting-picture box. */
export function preview(target, img, strokes, mode, pad) {
  const max = 480;
  let { naturalWidth: w, naturalHeight: h } = img;
  let ox = 0;
  let oy = 0;
  if (mode === 'extend' && pad) {
    const size = extendSize(img, pad);
    ox = size.pad.left;
    oy = size.pad.top;
    w = size.width;
    h = size.height;
  }
  const scale = Math.min(1, max / Math.max(w, h));
  target.width = Math.round(w * scale);
  target.height = Math.round(h * scale);
  const g = target.getContext('2d');
  g.clearRect(0, 0, target.width, target.height);
  g.save();
  g.scale(scale, scale);
  if (mode === 'extend') {
    g.fillStyle = 'rgba(255,45,120,.28)';
    g.fillRect(0, 0, w, h);
  }
  g.drawImage(img, ox, oy);
  if (strokes.length && mode !== 'extend') {
    const l = layer(img.naturalWidth, img.naturalHeight, strokes, false);
    g.globalAlpha = mode === 'inpaint' ? 0.55 : 1;
    g.drawImage(l, 0, 0);
  }
  g.restore();
}

/* ------------------------------------------------------------- the editor */

const TITLES = {
  sketch: 'Sketch: draw on the picture',
  inpaint: 'Inpaint: paint over what to change',
  inpaint_sketch: 'Inpaint sketch: draw colours over what to change',
};

/** Open the full-screen editor. Resolves with the new strokes, or null if
 *  cancelled. ``mode`` is sketch, inpaint or inpaint_sketch. */
export function openEditor({ img, strokes, mode, brush }) {
  return new Promise((resolve) => {
    const W = img.naturalWidth;
    const H = img.naturalHeight;
    const list = strokes.map((s) => ({ ...s, points: s.points.slice() }));
    const redo = [];
    const tool = {
      erase: false,
      size: brush.size || Math.round(Math.max(W, H) / 40),
      color: mode === 'inpaint' ? MASK_COLOUR : (brush.color || '#ffffff'),
    };
    const view = { scale: 1, x: 0, y: 0 };

    const root = el('div', 'ed');
    root.tabIndex = -1;
    root.setAttribute('role', 'dialog');
    root.setAttribute('aria-label', TITLES[mode] || 'Edit picture');
    const stage = el('div', 'ed-stage');
    const wrap = el('div', 'ed-wrap');
    const base = canvas(W, H);
    base.getContext('2d').drawImage(img, 0, 0);
    const marks = canvas(W, H);
    marks.className = 'ed-marks';
    if (mode === 'inpaint') marks.style.opacity = '0.55';
    const mg = marks.getContext('2d');
    wrap.append(base, marks);
    const ring = el('div', 'ed-ring');
    stage.append(wrap, ring);

    // Toolbar
    const bar = el('div', 'ed-bar');
    const title = el('span', 'ed-title', TITLES[mode] || 'Edit');
    const btn = (label, hint, fn, cls = 'btn tiny') => {
      const b = el('button', cls, label);
      b.type = 'button';
      b.title = hint;
      b.onclick = fn;
      return b;
    };
    const brushBtn = btn('Brush', 'Brush (B)', () => setErase(false));
    const eraseBtn = btn('Eraser', 'Eraser (E)', () => setErase(true));
    const sizeIn = el('input');
    sizeIn.type = 'range';
    sizeIn.min = 2;
    sizeIn.max = Math.max(64, Math.round(Math.max(W, H) / 4));
    sizeIn.value = tool.size;
    sizeIn.title = 'Brush size ([ and ])';
    sizeIn.setAttribute('aria-label', 'Brush size');
    const sizeOut = el('span', 'ed-size', `${tool.size}px`);
    sizeIn.oninput = () => setSize(Number(sizeIn.value));
    const colour = el('input');
    colour.type = 'color';
    colour.value = tool.color;
    colour.title = 'Colour';
    colour.setAttribute('aria-label', 'Colour');
    colour.hidden = mode === 'inpaint';
    colour.oninput = () => { tool.color = colour.value; setErase(false); };
    const undoBtn = btn('Undo', 'Undo (Ctrl+Z)', () => undo());
    const redoBtn = btn('Redo', 'Redo (Ctrl+Y)', () => redoOne());
    const clearBtn = btn('Clear', 'Remove every stroke', () => {
      if (!list.length) return;
      redo.length = 0;
      list.length = 0;
      repaint();
    });
    const fitBtn = btn('Fit', 'Fit the picture to the window (0)', () => fit());
    const spacer = el('span', 'ed-spacer');
    const cancel = btn('Cancel', 'Close without keeping changes (Esc)', () => close(null), 'btn tiny ghost');
    const done = btn('Done', 'Keep these strokes (Enter)', () => close(list), 'btn tiny primary');
    bar.append(title, brushBtn, eraseBtn, sizeIn, sizeOut, colour, undoBtn, redoBtn, clearBtn,
      fitBtn, spacer, cancel, done);
    root.append(stage, bar);
    document.body.append(root);

    function setErase(on) {
      tool.erase = on;
      brushBtn.setAttribute('aria-pressed', String(!on));
      eraseBtn.setAttribute('aria-pressed', String(on));
    }
    function setSize(n) {
      tool.size = Math.max(1, Math.min(Number(sizeIn.max), Math.round(n)));
      sizeIn.value = tool.size;
      sizeOut.textContent = `${tool.size}px`;
      paintRing();
    }
    function repaint() {
      mg.clearRect(0, 0, W, H);
      drawStrokes(mg, list);
      undoBtn.disabled = !list.length;
      redoBtn.disabled = !redo.length;
      clearBtn.disabled = !list.length;
    }
    function undo() { if (list.length) { redo.push(list.pop()); repaint(); } }
    function redoOne() { if (redo.length) { list.push(redo.pop()); repaint(); } }

    function apply() {
      wrap.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.scale})`;
      paintRing();
    }
    function fit() {
      const r = stage.getBoundingClientRect();
      view.scale = Math.min((r.width - 32) / W, (r.height - 32) / H, 1);
      view.x = (r.width - W * view.scale) / 2;
      view.y = (r.height - H * view.scale) / 2;
      apply();
    }
    const at = (event) => {
      const r = wrap.getBoundingClientRect();
      return [(event.clientX - r.left) / view.scale, (event.clientY - r.top) / view.scale];
    };

    let last = null;
    function paintRing() {
      if (!last) { ring.hidden = true; return; }
      const d = tool.size * view.scale;
      const r = stage.getBoundingClientRect();
      ring.hidden = false;
      ring.style.width = ring.style.height = `${d}px`;
      ring.style.transform = `translate(${last.clientX - r.left - d / 2}px, ${last.clientY - r.top - d / 2}px)`;
    }

    // Draw with the left button; pan with the middle or right button, or Space + drag.
    let drawing = null;
    let panning = null;
    let space = false;
    stage.addEventListener('contextmenu', (e) => e.preventDefault());
    stage.addEventListener('pointerdown', (e) => {
      stage.setPointerCapture(e.pointerId);
      if (e.button === 1 || e.button === 2 || space) {
        panning = { x: e.clientX - view.x, y: e.clientY - view.y };
        stage.classList.add('panning');
        return;
      }
      if (e.button !== 0) return;
      drawing = { erase: tool.erase, size: tool.size, color: tool.color, points: [at(e)] };
      list.push(drawing);
      redo.length = 0;
      drawStroke(mg, drawing);
    });
    stage.addEventListener('pointermove', (e) => {
      last = e;
      paintRing();
      if (panning) {
        view.x = e.clientX - panning.x;
        view.y = e.clientY - panning.y;
        apply();
        return;
      }
      if (!drawing) return;
      const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
      const from = drawing.points.length;
      events.forEach((ev) => drawing.points.push(at(ev)));
      drawStroke(mg, drawing, false, from);
    });
    const end = () => {
      if (drawing) repaint();
      drawing = null;
      panning = null;
      stage.classList.remove('panning');
    };
    stage.addEventListener('pointerup', end);
    stage.addEventListener('pointercancel', end);
    stage.addEventListener('pointerleave', () => { last = null; paintRing(); });
    stage.addEventListener('wheel', (e) => {
      e.preventDefault();
      const r = stage.getBoundingClientRect();
      const px = e.clientX - r.left;
      const py = e.clientY - r.top;
      const next = Math.min(8, Math.max(0.05, view.scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      view.x = px - ((px - view.x) * next) / view.scale;
      view.y = py - ((py - view.y) * next) / view.scale;
      view.scale = next;
      apply();
    }, { passive: false });

    function onKey(e) {
      if (e.target instanceof HTMLInputElement && e.target.type !== 'range') return;
      const k = e.key;
      if (k === ' ') { space = true; stage.classList.add('can-pan'); e.preventDefault(); return; }
      if (k === 'Escape') close(null);
      else if (k === 'Enter') close(list);
      else if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'z') { if (e.shiftKey) redoOne(); else undo(); }
      else if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'y') redoOne();
      else if (k === '[') setSize(tool.size / 1.2);
      else if (k === ']') setSize(tool.size * 1.2 + 1);
      else if (k === 'b' || k === 'B') setErase(false);
      else if (k === 'e' || k === 'E') setErase(true);
      else if (k === '0') fit();
      else return;
      e.preventDefault();
      e.stopPropagation();
    }
    function onKeyUp(e) {
      if (e.key === ' ') { space = false; stage.classList.remove('can-pan'); }
    }
    document.addEventListener('keydown', onKey, true);
    document.addEventListener('keyup', onKeyUp, true);
    const onResize = () => fit();
    window.addEventListener('resize', onResize);

    function close(result) {
      document.removeEventListener('keydown', onKey, true);
      document.removeEventListener('keyup', onKeyUp, true);
      window.removeEventListener('resize', onResize);
      root.remove();
      brush.size = tool.size;
      if (mode !== 'inpaint') brush.color = tool.color;
      resolve(result);
    }

    setErase(false);
    repaint();
    fit();
    root.focus();
  });
}
