"""Interactive bounding-box annotation server for Gaga raw-mask generation.

Starts a local Flask server; VS Code's port-forwarding surfaces it in the
browser automatically. The user draws boxes per image, assigns them a class,
and the server writes Gaga-compatible uint8 mask PNGs to output_folder.

Public API (called by get_raw_mask.py --seg_method manual):
    from annotation_server import run_annotation_server
    run_annotation_server(image_pairs, class_names, output_folder, port=7860)

image_pairs: list of dicts with keys
    image_path    – absolute path to the source image
    mask_name     – output stem, e.g. "s0_tr_0000" (no extension)
    display_name  – label shown in the UI, e.g. "s0_tr | 0000"

Output mask format: uint8 grayscale PNG, pixel value = class_id + 1
(0 = background, same as all other Gaga raw-mask methods).
"""

from __future__ import annotations

import colorsys
import io
import json
import os
import threading
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

def _gen_class_colors(n: int) -> List[str]:
    """Return n visually distinct hex colour strings using golden-ratio hue steps."""
    colors: List[str] = []
    for i in range(max(n, 1)):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
        colors.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")
    return colors


# ---------------------------------------------------------------------------
# HTML / JS front-end (self-contained, no build step)
# ---------------------------------------------------------------------------

_HTML = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<title>Gaga · Bbox Annotator</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#12131a;color:#dde;font-family:'Segoe UI',system-ui,sans-serif;
     height:100vh;display:flex;flex-direction:column;overflow:hidden}
/* ── header ─────────────────────────────────────────────────────── */
header{background:#1a1d2e;padding:8px 16px;display:flex;align-items:center;
       gap:14px;border-bottom:1px solid #2a2d45;flex-shrink:0}
header h1{font-size:1rem;color:#e9456a;white-space:nowrap}
#prog-text{font-size:.82rem;color:#8090a0;white-space:nowrap}
#prog-wrap{flex:1;height:5px;background:#2a2d45;border-radius:3px;min-width:60px}
#prog-bar{height:100%;background:#e9456a;border-radius:3px;transition:width .3s}
#img-counter{font-size:.82rem;color:#8090a0;white-space:nowrap}
/* ── main layout ─────────────────────────────────────────────────── */
main{flex:1;display:flex;overflow:hidden}
/* ── sidebar (classes) ───────────────────────────────────────────── */
#sidebar{width:190px;background:#1a1d2e;padding:10px;overflow-y:auto;
         display:flex;flex-direction:column;gap:6px;border-right:1px solid #2a2d45;flex-shrink:0}
.sec-hdr{font-size:.7rem;text-transform:uppercase;letter-spacing:1px;color:#4a6070;margin-bottom:2px}
.cls-btn{padding:7px 10px;border:2px solid transparent;border-radius:6px;cursor:pointer;
         font-size:.82rem;text-align:left;background:#1e2238;color:#dde;
         transition:filter .12s,border-color .12s;display:flex;align-items:center;gap:7px}
.cls-btn:hover{filter:brightness(1.25)}
.cls-btn.active{border-color:#fff;filter:brightness(1.3)}
.swatch{width:11px;height:11px;border-radius:3px;flex-shrink:0}
/* ── canvas area ─────────────────────────────────────────────────── */
#canvas-area{flex:1;display:flex;align-items:center;justify-content:center;
             overflow:hidden;background:#0d0e14;position:relative}
#canvas-wrap{position:relative;display:inline-block;line-height:0}
#bg-img{display:block;max-width:100%;max-height:calc(100vh - 108px);
        image-rendering:auto;user-select:none;-webkit-user-drag:none}
#ann-canvas{position:absolute;top:0;left:0;pointer-events:none}
#draw-canvas{position:absolute;top:0;left:0;cursor:crosshair}
#img-label{position:absolute;top:8px;left:50%;transform:translateX(-50%);
           background:rgba(0,0,0,.7);padding:3px 12px;border-radius:12px;
           font-size:.78rem;color:#90c8f8;pointer-events:none;white-space:nowrap}
/* ── right panel (box list) ──────────────────────────────────────── */
#box-panel{width:190px;background:#1a1d2e;padding:10px;overflow-y:auto;
           border-left:1px solid #2a2d45;flex-shrink:0}
.box-item{background:#1e2238;border-radius:5px;padding:5px 8px;margin-bottom:4px;
          font-size:.8rem;display:flex;justify-content:space-between;align-items:center;
          cursor:pointer;border:1px solid transparent}
.box-item:hover{border-color:#4a5060}
.box-item.sel{border-color:#fff}
.box-del{color:#e9456a;cursor:pointer;padding:0 4px;font-weight:700;font-size:.9rem}
/* ── footer ──────────────────────────────────────────────────────── */
footer{background:#1a1d2e;padding:8px 16px;display:flex;align-items:center;
       gap:10px;border-top:1px solid #2a2d45;flex-shrink:0}
button{padding:7px 16px;border:none;border-radius:6px;cursor:pointer;
       font-size:.88rem;font-weight:500;transition:filter .12s}
button:hover{filter:brightness(1.15)}
button:disabled{opacity:.35;cursor:not-allowed}
#btn-prev{background:#1e2238;color:#dde}
#btn-clear{background:#2e1010;color:#e9456a}
#btn-skip{background:#222;color:#808080}
#btn-save{background:#e9456a;color:#fff}
#status{font-size:.84rem;color:#40c080;min-width:130px}
#shortcuts{font-size:.72rem;color:#405060;margin-left:auto;text-align:right}
</style>
</head><body>

<header>
  <h1>Gaga · Bbox Annotator</h1>
  <span id="prog-text">0 / 0</span>
  <div id="prog-wrap"><div id="prog-bar" style="width:0%"></div></div>
  <span id="img-counter">— / —</span>
</header>

<main>
  <div id="sidebar">
    <div class="sec-hdr">Classes</div>
    <div id="cls-list"></div>
  </div>

  <div id="canvas-area">
    <div id="canvas-wrap">
      <img id="bg-img" src="" alt="loading…" draggable="false">
      <canvas id="ann-canvas"></canvas>
      <canvas id="draw-canvas"></canvas>
    </div>
    <div id="img-label"></div>
  </div>

  <div id="box-panel">
    <div class="sec-hdr">Boxes (<span id="box-count">0</span>)</div>
    <div id="box-list"></div>
  </div>
</main>

<footer>
  <button id="btn-prev"  onclick="prevImg()">← Prev</button>
  <button id="btn-clear" onclick="clearAll()">Clear</button>
  <span id="status"></span>
  <button id="btn-skip" onclick="skipImg()">Skip</button>
  <button id="btn-save" onclick="saveNext()">Save &amp; Next →</button>
  <span id="shortcuts">1–9 select class &nbsp;·&nbsp; Del delete box &nbsp;·&nbsp; Enter save</span>
</footer>

<script>
// ── injected by server ────────────────────────────────────────────────────
const COLORS      = INJECT_COLORS;
const CLASS_NAMES = INJECT_NAMES;

// ── state ─────────────────────────────────────────────────────────────────
let images      = [];   // [{id, name, done}]
let curIdx      = 0;
let boxes       = [];   // [{classId, x1, y1, x2, y2}]  image-pixel coords
let activeCls   = 0;
let selBox      = -1;
let drawing     = false;
let dragStart   = null;
let dragCur     = null;

// ── init ──────────────────────────────────────────────────────────────────
async function init() {
  const d = await fetch('/api/init').then(r => r.json());
  images = d.images;
  buildClassButtons();
  const first = images.findIndex(i => !i.done);
  await loadImg(first >= 0 ? first : 0);
  updateProg();
}

function buildClassButtons() {
  const el = document.getElementById('cls-list');
  el.innerHTML = '';
  CLASS_NAMES.forEach((name, i) => {
    const b = document.createElement('button');
    b.className = 'cls-btn' + (i === activeCls ? ' active' : '');
    b.id = `cls-${i}`;
    b.onclick = () => setCls(i);
    b.innerHTML = `<span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>${name}`;
    el.appendChild(b);
  });
}

function setCls(i) {
  activeCls = i;
  document.querySelectorAll('.cls-btn').forEach((b, j) => b.classList.toggle('active', j === i));
}

// ── image loading ─────────────────────────────────────────────────────────
async function loadImg(idx) {
  if (idx < 0 || idx >= images.length) return;
  curIdx = idx;
  const img = images[idx];
  document.getElementById('img-label').textContent   = img.name;
  document.getElementById('img-counter').textContent = `${idx + 1} / ${images.length}`;

  // Load image (wait for naturalWidth/Height to be set)
  const el = document.getElementById('bg-img');
  await new Promise((res, rej) => {
    el.onload  = res;
    el.onerror = rej;
    el.src = `/api/image/${img.id}?t=${Date.now()}`;
  });

  // Size canvases to match the rendered (CSS) dimensions
  resizeCanvases();

  // Load saved boxes (JSON sidecar) if they exist
  const bd = await fetch(`/api/boxes/${img.id}`).then(r => r.json());
  boxes  = bd.boxes || [];
  selBox = -1;
  refreshBoxPanel();
  redraw();
  setStatus('');
}

function resizeCanvases() {
  const el = document.getElementById('bg-img');
  const w  = el.offsetWidth;
  const h  = el.offsetHeight;
  ['ann-canvas', 'draw-canvas'].forEach(id => {
    const c = document.getElementById(id);
    c.width  = w; c.height  = h;
    c.style.width = w + 'px'; c.style.height = h + 'px';
  });
}

// ── scale helpers ─────────────────────────────────────────────────────────
function imgToCvs(x, y) {
  const el = document.getElementById('bg-img');
  return { x: x * el.offsetWidth  / el.naturalWidth,
           y: y * el.offsetHeight / el.naturalHeight };
}
function cvsToImg(x, y) {
  const el = document.getElementById('bg-img');
  return { x: x / el.offsetWidth  * el.naturalWidth,
           y: y / el.offsetHeight * el.naturalHeight };
}
function cvsPos(e) {
  const r = document.getElementById('draw-canvas').getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

// ── mouse drawing ─────────────────────────────────────────────────────────
document.getElementById('draw-canvas').addEventListener('mousedown', e => {
  if (e.button !== 0) return;
  const pos    = cvsPos(e);
  const imgPos = cvsToImg(pos.x, pos.y);

  // Click existing box to select it
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    if (imgPos.x >= b.x1 && imgPos.x <= b.x2 && imgPos.y >= b.y1 && imgPos.y <= b.y2) {
      selBox = i; refreshBoxPanel(); redraw(); return;
    }
  }
  // Start new box
  selBox = -1;
  drawing   = true;
  dragStart = pos;
  dragCur   = pos;
});

document.getElementById('draw-canvas').addEventListener('mousemove', e => {
  if (!drawing) return;
  dragCur = cvsPos(e);
  drawInProgress();
});

document.getElementById('draw-canvas').addEventListener('mouseup', e => {
  if (!drawing) return;
  drawing = false;
  const end = cvsPos(e);
  const s   = cvsToImg(dragStart.x, dragStart.y);
  const en  = cvsToImg(end.x,       end.y);
  const x1  = Math.round(Math.min(s.x, en.x));
  const y1  = Math.round(Math.min(s.y, en.y));
  const x2  = Math.round(Math.max(s.x, en.x));
  const y2  = Math.round(Math.max(s.y, en.y));
  const bg  = document.getElementById('bg-img');
  if (x2 - x1 > 5 && y2 - y1 > 5) {
    boxes.push({
      classId: activeCls,
      x1: Math.max(0, x1),          y1: Math.max(0, y1),
      x2: Math.min(bg.naturalWidth, x2), y2: Math.min(bg.naturalHeight, y2),
    });
    selBox = boxes.length - 1;
    refreshBoxPanel();
  }
  dragStart = null; dragCur = null;
  redraw();
});

// Clear in-progress canvas on mouseup outside the canvas
window.addEventListener('mouseup', () => {
  if (!drawing) return;
  drawing = false; dragStart = null; dragCur = null;
  document.getElementById('draw-canvas').getContext('2d')
          .clearRect(0, 0, 99999, 99999);
  redraw();
});

// ── render ────────────────────────────────────────────────────────────────
function drawInProgress() {
  const c   = document.getElementById('draw-canvas');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!drawing || !dragStart || !dragCur) return;
  const col = COLORS[activeCls % COLORS.length];
  const x = Math.min(dragStart.x, dragCur.x);
  const y = Math.min(dragStart.y, dragCur.y);
  const w = Math.abs(dragCur.x - dragStart.x);
  const h = Math.abs(dragCur.y - dragStart.y);
  ctx.fillStyle   = col + '30';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = col;
  ctx.lineWidth   = 2;
  ctx.setLineDash([5, 3]);
  ctx.strokeRect(x, y, w, h);
}

function redraw() {
  const c   = document.getElementById('ann-canvas');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  // clear in-progress canvas too (if not currently drawing)
  if (!drawing) {
    const dc = document.getElementById('draw-canvas');
    dc.getContext('2d').clearRect(0, 0, dc.width, dc.height);
  }
  boxes.forEach((b, i) => {
    const col = COLORS[b.classId % COLORS.length];
    const p   = imgToCvs(b.x1, b.y1);
    const q   = imgToCvs(b.x2, b.y2);
    const w   = q.x - p.x, h = q.y - p.y;
    ctx.fillStyle   = col + '28';
    ctx.fillRect(p.x, p.y, w, h);
    ctx.strokeStyle = col;
    ctx.lineWidth   = i === selBox ? 2.5 : 1.8;
    ctx.setLineDash(i === selBox ? [6, 3] : []);
    ctx.strokeRect(p.x, p.y, w, h);
    // Label badge
    const label = CLASS_NAMES[b.classId] || `cls${b.classId}`;
    const fs    = Math.max(10, Math.min(13, h / 5));
    ctx.font      = `600 ${fs}px sans-serif`;
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = col + 'cc';
    ctx.fillRect(p.x, p.y, tw + 8, fs + 6);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, p.x + 4, p.y + fs + 1);
  });
}

// ── box panel ─────────────────────────────────────────────────────────────
function refreshBoxPanel() {
  const el = document.getElementById('box-list');
  document.getElementById('box-count').textContent = boxes.length;
  el.innerHTML = '';
  boxes.forEach((b, i) => {
    const col  = COLORS[b.classId % COLORS.length];
    const name = CLASS_NAMES[b.classId] || `cls${b.classId}`;
    const item = document.createElement('div');
    item.className = 'box-item' + (i === selBox ? ' sel' : '');
    item.innerHTML = `<span style="color:${col};font-weight:600">${name}</span>`
                   + `<span class="box-del" data-i="${i}">✕</span>`;
    item.onclick = e => {
      if (e.target.classList.contains('box-del')) return;
      selBox = i; refreshBoxPanel(); redraw();
    };
    item.querySelector('.box-del').onclick = () => delBox(i);
    el.appendChild(item);
  });
}

// ── actions ───────────────────────────────────────────────────────────────
function delBox(i) {
  boxes.splice(i, 1);
  if (selBox >= boxes.length) selBox = boxes.length - 1;
  refreshBoxPanel(); redraw();
}
function clearAll() { boxes = []; selBox = -1; refreshBoxPanel(); redraw(); }

async function saveNext() {
  const img = images[curIdx];
  const bg  = document.getElementById('bg-img');
  await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id: img.id, boxes,
                           width: bg.naturalWidth, height: bg.naturalHeight }),
  });
  images[curIdx].done = true;
  updateProg();
  const nxt = nextUndone(curIdx + 1);
  if (nxt === -1) { setStatus('✅  All images annotated!'); }
  else            { await loadImg(nxt); }
}

async function skipImg() {
  const img = images[curIdx];
  const bg  = document.getElementById('bg-img');
  await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id: img.id, boxes: [],
                           width: bg.naturalWidth, height: bg.naturalHeight }),
  });
  images[curIdx].done = true;
  updateProg();
  const nxt = nextUndone(curIdx + 1);
  if (nxt !== -1) await loadImg(nxt);
  else setStatus('✅  All images annotated!');
}

function prevImg() { if (curIdx > 0) loadImg(curIdx - 1); }

function nextUndone(from) {
  for (let i = from; i < images.length; i++) if (!images[i].done) return i;
  for (let i = 0;    i < from;          i++) if (!images[i].done) return i;
  return -1;
}

function updateProg() {
  const done = images.filter(i => i.done).length;
  const pct  = images.length ? (done / images.length * 100) : 0;
  document.getElementById('prog-text').textContent = `${done} / ${images.length}`;
  document.getElementById('prog-bar').style.width  = pct + '%';
}

function setStatus(msg) { document.getElementById('status').textContent = msg; }

// ── keyboard shortcuts ────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key >= '1' && e.key <= '9') { setCls(+e.key - 1); return; }
  if (e.key === '0')                { setCls(9);           return; }
  if (e.key === 'Enter')            { saveNext();          return; }
  if (e.key === 'ArrowLeft')        { prevImg();           return; }
  if (e.key === 'ArrowRight')       { const n = nextUndone(curIdx + 1); if (n !== -1) loadImg(n); return; }
  if ((e.key === 'Delete' || e.key === 'Backspace') && selBox >= 0) { delBox(selBox); return; }
});

// Refit canvases if the window is resized
window.addEventListener('resize', () => { resizeCanvases(); redraw(); });

init();
</script>
</body></html>
"""


# ---------------------------------------------------------------------------
# Flask server
# ---------------------------------------------------------------------------

def run_annotation_server(
    image_pairs: List[Dict],
    class_names: List[str],
    output_folder: str,
    annotations_folder: Optional[str] = None,
    port: int = 7860,
) -> None:
    """Launch the annotation server and block until the user presses Ctrl-C.

    Args:
        image_pairs        : list of {image_path, mask_name, display_name}
        class_names        : ordered list of part names (matches classes.txt)
        output_folder      : where raw_manual_mask PNGs are written
        annotations_folder : where JSON box-list sidecars are stored
                             (defaults to output_folder/_annotations_json)
        port               : local port (VS Code will auto-forward this)
    """
    try:
        from flask import Flask, jsonify, request, send_file
    except ImportError as exc:
        raise ImportError(
            "Flask is required for manual annotation mode.\n"
            "  pip install flask\n"
        ) from exc

    if not class_names:
        class_names = ["object"]

    if annotations_folder is None:
        annotations_folder = os.path.join(output_folder, "_annotations_json")
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(annotations_folder, exist_ok=True)

    # Build image registry: id → metadata dict
    registry: Dict[str, Dict] = {}
    for i, pair in enumerate(image_pairs):
        iid       = str(i)
        mask_path = os.path.join(output_folder, pair["mask_name"] + ".png")
        ann_path  = os.path.join(annotations_folder, pair["mask_name"] + ".json")
        registry[iid] = {
            "id":           iid,
            "image_path":   pair["image_path"],
            "mask_name":    pair["mask_name"],
            "display_name": pair.get("display_name", pair["mask_name"]),
            "mask_path":    mask_path,
            "ann_path":     ann_path,
            "done":         os.path.exists(mask_path),
        }

    # Inject colours and class names into the HTML
    colors  = _gen_class_colors(len(class_names))
    html    = (_HTML
               .replace("INJECT_COLORS", json.dumps(colors))
               .replace("INJECT_NAMES",  json.dumps(class_names)))

    app = Flask(__name__)
    app.config["SECRET_KEY"] = "gaga-annotator"

    @app.route("/")
    def index():
        return html

    @app.route("/api/init")
    def api_init():
        images_list = [
            {"id": v["id"], "name": v["display_name"], "done": v["done"]}
            for v in registry.values()
        ]
        return jsonify({"images": images_list, "class_names": class_names})

    @app.route("/api/image/<iid>")
    def api_image(iid):
        if iid not in registry:
            return "Not found", 404
        path = registry[iid]["image_path"]
        # Convert RGBA → RGB on-the-fly so the browser always gets a clean PNG
        img_np = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img_np is None:
            return "Cannot read image", 500
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        elif img_np.shape[2] == 4:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_BGRA2BGR)
        _, buf = cv2.imencode(".png", img_np)
        return send_file(
            io.BytesIO(buf.tobytes()),
            mimetype="image/png",
            as_attachment=False,
        )

    @app.route("/api/boxes/<iid>")
    def api_boxes(iid):
        if iid not in registry:
            return jsonify({"boxes": []})
        ann_path = registry[iid]["ann_path"]
        if os.path.exists(ann_path):
            with open(ann_path, encoding="utf-8") as f:
                return jsonify(json.load(f))
        return jsonify({"boxes": []})

    @app.route("/api/save", methods=["POST"])
    def api_save():
        data = request.get_json()
        iid  = str(data["id"])
        if iid not in registry:
            return jsonify({"error": "unknown id"}), 404

        entry  = registry[iid]
        boxes  = data.get("boxes", [])
        width  = int(data["width"])
        height = int(data["height"])

        # Persist box list as JSON sidecar (enables re-editing)
        with open(entry["ann_path"], "w", encoding="utf-8") as f:
            json.dump({"boxes": boxes}, f)

        # Build uint8 mask PNG: pixel value = class_id + 1 (0 = background).
        # Later boxes overwrite earlier ones (same behaviour as LocateAnything).
        mask = np.zeros((height, width), dtype=np.uint8)
        for box in boxes:
            cls = int(box["classId"])
            x1  = max(0,      int(round(box["x1"])))
            y1  = max(0,      int(round(box["y1"])))
            x2  = min(width,  int(round(box["x2"])))
            y2  = min(height, int(round(box["y2"])))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = cls + 1

        cv2.imwrite(entry["mask_path"], mask)
        entry["done"] = True

        done_count = sum(1 for v in registry.values() if v["done"])
        total      = len(registry)
        if done_count == total:
            print(f"\n  ✅  All {total} images annotated. You can close the browser and press Ctrl-C.")
        return jsonify({"ok": True, "done": done_count, "total": total})

    @app.route("/api/status")
    def api_status():
        done  = sum(1 for v in registry.values() if v["done"])
        total = len(registry)
        return jsonify({"done": done, "total": total, "complete": done == total})

    url = f"http://localhost:{port}"
    done_pre = sum(1 for v in registry.values() if v["done"])
    total    = len(registry)

    print()
    print("  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │  Gaga Bbox Annotator  →  {url:<32}│")
    print(f"  │  {done_pre}/{total} images already annotated                          │")
    print("  │  VS Code will auto-forward this port to your browser.   │")
    print("  │  Press Ctrl-C when finished.                            │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()

    # Attempt to open browser after a short delay (works locally, silent otherwise)
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
