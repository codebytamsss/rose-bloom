const DEFAULT_PYTHON_CODE = `import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# --- 1. Generate 3D Rose Petal & Stem/Leaf Particle Strands ---
rng = np.random.default_rng(42)

# Rose surface parameterized by (theta, t) -> mapped to 3D bloom
n_strands = 420
pts_per_strand = 36
theta = np.linspace(0, 6 * np.pi, n_strands)[:, None]
t = np.linspace(0.05, 1.0, pts_per_strand)[None, :]

# Petal ruffle & cup profile
petal_wave = 1.0 + 0.22 * np.sin(5 * theta + 3.0 * t)
radius = (0.15 + 1.15 * t) * petal_wave
z_cup = (
    0.55 * (t**1.6)
    - 0.35 * np.cos(2.5 * theta) * (t**1.2)
    + 0.08 * np.sin(7 * theta * t)
)

x_rose = radius * np.cos(theta)
y_rose = radius * np.sin(theta)
z_rose = z_cup + 0.45

# Add fine organic jitter along each strand
x_rose += rng.normal(0, 0.025, x_rose.shape)
y_rose += rng.normal(0, 0.025, y_rose.shape)
z_rose += rng.normal(0, 0.025, z_rose.shape)

# Color gradient from deep rose/magenta inside to soft pink/white tips
tone = np.clip(0.55 * t + 0.45 * (0.5 + 0.5 * np.sin(theta * 2 + t * 4)), 0, 1)
rose_colors = np.zeros((n_strands, pts_per_strand, 3))
rose_colors[..., 0] = 0.85 + 0.15 * tone          # R
rose_colors[..., 1] = 0.22 + 0.68 * (tone**1.5)  # G
rose_colors[..., 2] = 0.48 + 0.48 * (tone**1.3)  # B

# Stem (curved downward along z from z=0.45 to z=-1.35)
n_stem = 180
s_t = np.linspace(0, 1, n_stem)
stem_x = 0.06 * np.sin(2.5 * s_t) + rng.normal(0, 0.015, n_stem)
stem_y = 0.05 * np.cos(2.0 * s_t) + rng.normal(0, 0.015, n_stem)
stem_z = 0.45 - 1.80 * s_t


# Two leaves branching off the stem
def make_leaf(z_attach, side=1.0, scale=0.55):
    u = np.linspace(0, 1, 24)[:, None]
    v = np.linspace(-1, 1, 18)[None, :]
    lx = side * scale * (1.3 * u)
    ly = scale * 0.55 * np.sin(np.pi * u) * v
    lz = z_attach - 0.35 * (u**1.3) + 0.08 * (v**2) * u
    return lx.ravel(), ly.ravel(), lz.ravel()


leaf1_x, leaf1_y, leaf1_z = make_leaf(-0.35, side=1.0, scale=0.55)
leaf2_x, leaf2_y, leaf2_z = make_leaf(-0.68, side=-1.0, scale=0.50)

stem_leaf_x = np.concatenate([stem_x, leaf1_x, leaf2_x])
stem_leaf_y = np.concatenate([stem_y, leaf1_y, leaf2_y])
stem_leaf_z = np.concatenate([stem_z, leaf1_z, leaf2_z])
stem_colors = np.tile([0.22, 0.78, 0.55], (len(stem_leaf_x), 1))

# --- 2. Stage Definitions (normalized progress p in [0, 1]) ---
LOVE_PHRASES = [
    ("I love you", "English"),
    ("मैं तुमसे प्यार करता हूँ", "Hindi"),
    ("நான் உன்னை காதலிக்கிறேன்", "Tamil"),
    ("사랑해", "Korean"),
    ("أحبك", "Arabic"),
    ("Je t'aime", "French"),
]


def smoothstep(edge0, edge1, x):
    val = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return val * val * (3 - 2 * val)


# --- 3. Figure Setup ---
plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(6.5, 11.5), dpi=120)
fig.patch.set_facecolor("#070709")
ax.set_facecolor("#070709")
ax.set_aspect("equal")
ax.set_xlim(-1.6, 1.6)
ax.set_ylim(-2.1, 1.7)
ax.axis("off")

rose_scatter = ax.scatter([], [], s=3.2, alpha=0.85, linewidths=0)
stem_scatter = ax.scatter([], [], s=3.5, alpha=0.85, linewidths=0)

stage_label = ax.text(
    0.5, 0.94, "", transform=ax.transAxes, ha="center", va="center",
    fontsize=11, color="#f48fb1", family="monospace"
)
phrase_text = ax.text(
    0.5, 0.52, "", transform=ax.transAxes, ha="center", va="center",
    fontsize=24, fontweight="bold", color="#ffffff", alpha=0.0
)
lang_text = ax.text(
    0.5, 0.46, "", transform=ax.transAxes, ha="center", va="center",
    fontsize=11, color="#f8bbd0", alpha=0.0
)
closing_quote = ax.text(
    0.5, 0.22,
    "Love has no language,\\nyet every language knows how to express it.",
    transform=ax.transAxes, ha="center", va="center",
    fontsize=12, style="italic", color="#fce4ec", alpha=0.0
)
fade_overlay = plt.Rectangle(
    (0, 0), 1, 1, transform=ax.transAxes,
    facecolor="#070709", alpha=0.0, zorder=10
)
ax.add_patch(fade_overlay)


def project(x, y, z, yaw=0.45, pitch=0.32, scale=1.0, center_z=0.0):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    x1 = cy * x - sy * y
    y1 = sy * x + cy * y
    z1 = z - center_z
    y2 = cp * y1 - sp * z1
    z2 = sp * y1 + cp * z1
    persp = 1.0 / (1.0 - 0.14 * y2)
    return x1 * persp * scale, z2 * persp * scale


def update(frame_idx, total_frames=360):
    p = float(frame_idx) / float(total_frames - 1)

    form_rose = float(smoothstep(0.0, 0.18, p))
    show_stem = float(smoothstep(0.15, 0.32, p))
    bloom_open = float(smoothstep(0.32, 0.58, p) - 0.25 * smoothstep(0.76, 0.90, p))

    zoom_in = float(smoothstep(0.54, 0.66, p) * (1.0 - smoothstep(0.74, 0.85, p)))
    cam_scale = float(1.15 * (1.0 + 1.35 * zoom_in))
    focus_z = float(0.45 * zoom_in)
    yaw = float(0.4 + 1.4 * p)

    init_x = 0.25 * np.cos(np.arange(x_rose.size).reshape(x_rose.shape))
    init_y = 0.25 * np.sin(np.arange(y_rose.size).reshape(y_rose.shape))
    init_z = np.linspace(-0.2, 0.4, z_rose.size).reshape(z_rose.shape)

    radial_expand = 1.0 + 0.42 * float(np.clip(bloom_open, 0.0, 1.2)) * (t**0.7)
    rx = (init_x * (1.0 - form_rose) + x_rose * form_rose) * radial_expand
    ry = (init_y * (1.0 - form_rose) + y_rose * form_rose) * radial_expand
    rz = init_z * (1.0 - form_rose) + (
        z_rose + 0.18 * float(np.clip(bloom_open, 0.0, 1.0))
    ) * form_rose

    px, py = project(
        rx.ravel(), ry.ravel(), rz.ravel(),
        yaw=yaw, scale=cam_scale, center_z=focus_z
    )
    rose_scatter.set_offsets(np.column_stack([px, py]))
    rose_scatter.set_color(rose_colors.reshape(-1, 3))
    rose_scatter.set_alpha(0.35 + 0.55 * form_rose)

    sx, sy = project(
        stem_leaf_x, stem_leaf_y, stem_leaf_z,
        yaw=yaw, scale=cam_scale, center_z=focus_z
    )
    stem_scatter.set_offsets(np.column_stack([sx, sy]))
    stem_scatter.set_color(stem_colors)
    stem_scatter.set_alpha(0.85 * show_stem)

    if p < 0.18:
        stage_label.set_text("[ stage 1/6 · forming rose cluster ]")
    elif p < 0.32:
        stage_label.set_text("[ stage 2/6 · stem & leaves ]")
    elif p < 0.55:
        stage_label.set_text("[ stage 3/6 · blooming strands ]")
    elif p < 0.78:
        stage_label.set_text("[ stage 4-5/6 · petal detail & languages ]")
    else:
        stage_label.set_text("[ stage 6/6 · closing ]")

    if 0.56 <= p <= 0.77:
        sub = (p - 0.56) / 0.21
        idx = min(int(sub * len(LOVE_PHRASES)), len(LOVE_PHRASES) - 1)
        word, lang = LOVE_PHRASES[idx]
        pulse = float(np.sin(np.pi * ((sub * len(LOVE_PHRASES)) % 1.0)) ** 0.5)
        phrase_text.set_text(word)
        lang_text.set_text(lang)
        phrase_text.set_alpha(0.9 * pulse)
        lang_text.set_alpha(0.85 * pulse)
    else:
        phrase_text.set_alpha(0.0)
        lang_text.set_alpha(0.0)

    quote_alpha = float(
        smoothstep(0.78, 0.88, p) * (1.0 - 0.4 * smoothstep(0.92, 1.0, p))
    )
    closing_quote.set_alpha(quote_alpha)
    fade_overlay.set_alpha(0.65 * float(smoothstep(0.90, 1.0, p)))

    return (
        rose_scatter, stem_scatter, stage_label,
        phrase_text, lang_text, closing_quote, fade_overlay
    )


if __name__ == "__main__":
    anim = FuncAnimation(fig, update, frames=360, interval=40, blit=True)

    # Uncomment to export MP4 (requires ffmpeg installed on your system):
    # writer = FFMpegWriter(fps=24, bitrate=2400)
    # anim.save("rose_bloom_output.mp4", writer=writer)

    plt.tight_layout()
    plt.show()
`;

// --- Seeded PRNG & Gaussian ---
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createNormalGenerator(seed) {
  const rand = mulberry32(seed);
  let spare = null;
  return function nextNormal(mean = 0, std = 1) {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = rand();
    v = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mean + std * mag * Math.cos(2.0 * Math.PI * v);
  };
}

function linspace(start, stop, num) {
  if (num <= 1) return [start];
  const out = new Float64Array(num);
  const step = (stop - start) / (num - 1);
  for (let i = 0; i < num; i++) out[i] = start + step * i;
  return out;
}

function clip(val, lo, hi) {
  return val < lo ? lo : val > hi ? hi : val;
}

function smoothstep(edge0, edge1, x) {
  const denom = Math.max(edge1 - edge0, 1e-6);
  const t = clip((x - edge0) / denom, 0.0, 1.0);
  return t * t * (3 - 2 * t);
}

// --- Parse Parameters from Python Code Editor ---
const COLOR_BUCKETS = 96;

function parsePythonConfig(source) {
  const config = {
    nStrands: 420,
    ptsPerStrand: 36,
    totalFrames: 360,
    intervalMs: 40,
    bgColor: "#070709",
    phrases: [
      ["I love you", "English"],
      ["मैं तुमसे प्यार करता हूँ", "Hindi"],
      ["நான் உன்னை காதலிக்கிறேன்", "Tamil"],
      ["사랑해", "Korean"],
      ["أحبك", "Arabic"],
      ["Je t'aime", "French"],
    ],
    closingQuote: "Love has no language,\nyet every language knows how to express it.",
    stageLabels: [
      "[ stage 1/6 · forming rose cluster ]",
      "[ stage 2/6 · stem & leaves ]",
      "[ stage 3/6 · blooming strands ]",
      "[ stage 4-5/6 · petal detail & languages ]",
      "[ stage 6/6 · closing ]",
    ],
  };

  const strandsMatch = source.match(/n_strands\s*=\s*(\d+)/);
  if (strandsMatch) {
    config.nStrands = clip(parseInt(strandsMatch[1], 10), 40, 1200);
  }

  const ptsMatch = source.match(/pts_per_strand\s*=\s*(\d+)/);
  if (ptsMatch) {
    config.ptsPerStrand = clip(parseInt(ptsMatch[1], 10), 8, 100);
  }

  const framesMatch =
    source.match(/FuncAnimation\([\s\S]*?frames\s*=\s*(\d+)/) ||
    source.match(/total_frames\s*=\s*(\d+)/);
  if (framesMatch) {
    config.totalFrames = clip(parseInt(framesMatch[1], 10), 60, 1800);
  }

  const intervalMatch = source.match(/interval\s*=\s*(\d+)/);
  if (intervalMatch) {
    config.intervalMs = clip(parseInt(intervalMatch[1], 10), 10, 200);
  }

  const bgMatch = source.match(/set_facecolor\(\s*["'](#[0-9a-fA-F]{6})["']\s*\)/);
  if (bgMatch) {
    config.bgColor = bgMatch[1];
  }

  // Parse LOVE_PHRASES list
  const phrasesBlock = source.match(/LOVE_PHRASES\s*=\s*\[([\s\S]*?)\]/);
  if (phrasesBlock) {
    const tuples = [];
    const tupleRe = /\(\s*(["'])((?:\\.|(?!\1).)*)\1\s*,\s*(["'])((?:\\.|(?!\3).)*)\3\s*\)/g;
    let m;
    while ((m = tupleRe.exec(phrasesBlock[1])) !== null) {
      tuples.push([m[2], m[4]]);
    }
    if (tuples.length > 0) {
      config.phrases = tuples;
    }
  }

  // Parse closing_quote text
  const quoteBlock = source.match(/closing_quote\s*=\s*ax\.text\([\s\S]*?,\s*\n\s*(["'])([\s\S]*?)\1\s*,/);
  if (quoteBlock) {
    config.closingQuote = quoteBlock[2].replace(/\\n/g, "\n");
  }

  // Parse stage labels if customized
  const stageRe = /stage_label\.set_text\(\s*(["'])((?:\\.|(?!\1).)*)\1\s*\)/g;
  const labels = [];
  let sm;
  while ((sm = stageRe.exec(source)) !== null) {
    labels.push(sm[2]);
  }
  if (labels.length === 5) {
    config.stageLabels = labels;
  }

  return config;
}

// --- Geometry Builder ---
function buildRoseGeometry(config) {
  const rngNormal = createNormalGenerator(42);
  const { nStrands, ptsPerStrand } = config;
  const totalRose = nStrands * ptsPerStrand;

  const theta = linspace(0, 6 * Math.PI, nStrands);
  const t = linspace(0.05, 1.0, ptsPerStrand);

  const xRose = new Float32Array(totalRose);
  const yRose = new Float32Array(totalRose);
  const zRose = new Float32Array(totalRose);
  const initX = new Float32Array(totalRose);
  const initY = new Float32Array(totalRose);
  const initZ = new Float32Array(totalRose);
  const tPow07 = new Float32Array(totalRose);
  const bucketIndex = new Uint8Array(totalRose);

  const bucketColors = new Array(COLOR_BUCKETS);
  const bucketSprites = new Array(COLOR_BUCKETS);
  const hasDom = typeof document !== "undefined";

  function makeDotSprite(colorStr) {
    if (!hasDom) return null;
    const c = document.createElement("canvas");
    c.width = 16;
    c.height = 16;
    const cctx = c.getContext("2d");
    cctx.fillStyle = colorStr;
    cctx.beginPath();
    cctx.arc(8, 8, 6.8, 0, Math.PI * 2);
    cctx.fill();
    return c;
  }

  for (let b = 0; b < COLOR_BUCKETS; b++) {
    const tone = b / (COLOR_BUCKETS - 1);
    const r = Math.round((0.85 + 0.15 * tone) * 255);
    const g = Math.round((0.22 + 0.68 * Math.pow(tone, 1.5)) * 255);
    const bl = Math.round((0.48 + 0.48 * Math.pow(tone, 1.3)) * 255);
    bucketColors[b] = `rgb(${r},${g},${bl})`;
    bucketSprites[b] = makeDotSprite(bucketColors[b]);
  }
  const stemColor = "rgb(56,199,140)";
  const stemSprite = makeDotSprite(stemColor);

  let idx = 0;
  for (let i = 0; i < nStrands; i++) {
    const th = theta[i];
    const cosTh = Math.cos(th);
    const sinTh = Math.sin(th);
    const cos25Th = Math.cos(2.5 * th);

    for (let j = 0; j < ptsPerStrand; j++) {
      const tv = t[j];
      const petalWave = 1.0 + 0.22 * Math.sin(5 * th + 3.0 * tv);
      const radius = (0.15 + 1.15 * tv) * petalWave;
      const zCup =
        0.55 * Math.pow(tv, 1.6) -
        0.35 * cos25Th * Math.pow(tv, 1.2) +
        0.08 * Math.sin(7 * th * tv);

      xRose[idx] = radius * cosTh + rngNormal(0, 0.025);
      yRose[idx] = radius * sinTh + rngNormal(0, 0.025);
      zRose[idx] = zCup + 0.45 + rngNormal(0, 0.025);

      initX[idx] = 0.25 * Math.cos(idx);
      initY[idx] = 0.25 * Math.sin(idx);
      initZ[idx] = -0.2 + (0.6 * idx) / Math.max(totalRose - 1, 1);

      tPow07[idx] = Math.pow(tv, 0.7);

      const tone = clip(
        0.55 * tv + 0.45 * (0.5 + 0.5 * Math.sin(th * 2 + tv * 4)),
        0,
        1
      );
      bucketIndex[idx] = Math.min(
        COLOR_BUCKETS - 1,
        Math.floor(tone * (COLOR_BUCKETS - 1))
      );

      idx++;
    }
  }

  // Stem & Leaves
  const nStem = 180;
  const sT = linspace(0, 1, nStem);
  const stemXList = [];
  const stemYList = [];
  const stemZList = [];

  for (let i = 0; i < nStem; i++) {
    const st = sT[i];
    stemXList.push(0.06 * Math.sin(2.5 * st) + rngNormal(0, 0.015));
    stemYList.push(0.05 * Math.cos(2.0 * st) + rngNormal(0, 0.015));
    stemZList.push(0.45 - 1.80 * st);
  }

  function addLeaf(zAttach, side, scale) {
    const uArr = linspace(0, 1, 24);
    const vArr = linspace(-1, 1, 18);
    for (let i = 0; i < uArr.length; i++) {
      const u = uArr[i];
      const sinPiU = Math.sin(Math.PI * u);
      const u13 = Math.pow(u, 1.3);
      for (let j = 0; j < vArr.length; j++) {
        const v = vArr[j];
        stemXList.push(side * scale * (1.3 * u));
        stemYList.push(scale * 0.55 * sinPiU * v);
        stemZList.push(zAttach - 0.35 * u13 + 0.08 * (v * v) * u);
      }
    }
  }

  addLeaf(-0.35, 1.0, 0.55);
  addLeaf(-0.68, -1.0, 0.50);

  return {
    totalRose,
    xRose,
    yRose,
    zRose,
    initX,
    initY,
    initZ,
    tPow07,
    bucketIndex,
    bucketColors,
    bucketSprites,
    totalStem: stemXList.length,
    stemX: Float32Array.from(stemXList),
    stemY: Float32Array.from(stemYList),
    stemZ: Float32Array.from(stemZList),
    stemColor,
    stemSprite,
  };
}

// --- Syntax Highlighter ---
function highlightPython(code) {
  const escaped = code
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  const tokenRe =
    /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(import|from|as|def|return|if|elif|else|for|in|and|or|not|True|False|None)\b|\b(np|plt|FuncAnimation|FFMpegWriter|float|int|len|min|max|print)\b|\b(\d+(?:\.\d+)?)\b/g;

  return escaped.replace(tokenRe, (match, comment, str, kw, builtin, num) => {
    if (comment) return `<span class="tok-comment">${comment}</span>`;
    if (str) return `<span class="tok-string">${str}</span>`;
    if (kw) return `<span class="tok-keyword">${kw}</span>`;
    if (builtin) return `<span class="tok-builtin">${builtin}</span>`;
    if (num) return `<span class="tok-number">${num}</span>`;
    return match;
  });
}

// --- App State & DOM ---
const canvas = document.getElementById("rose-canvas");
const ctx = canvas.getContext("2d", { alpha: false });
const canvasFrame = document.getElementById("canvas-frame");

const editor = document.getElementById("code-editor");
const highlightInner = document.getElementById("code-highlight-inner");
const lineNumbersEl = document.getElementById("line-numbers");
const particleStatsEl = document.getElementById("particle-stats");

const btnRunTop = document.getElementById("btn-run-top");
const btnPlayPause = document.getElementById("btn-play-pause");
const btnReplay = document.getElementById("btn-replay");
const scrubber = document.getElementById("timeline-scrubber");
const frameReadout = document.getElementById("frame-readout");
const speedSelect = document.getElementById("speed-select");
const liveIndicator = document.getElementById("live-indicator");
const consoleStatus = document.getElementById("console-status");

const btnCopyCode = document.getElementById("btn-copy-code");
const btnDownloadPy = document.getElementById("btn-download-py");
const btnResetCode = document.getElementById("btn-reset-code");

const btnGiftMode = document.getElementById("btn-gift-mode");
const btnFullscreenStage = document.getElementById("btn-fullscreen-stage");
const btnExitGift = document.getElementById("btn-exit-gift");
const btnGiftPlayPause = document.getElementById("btn-gift-playpause");
const btnGiftReplay = document.getElementById("btn-gift-replay");
const btnGiftReplayMini = document.getElementById("btn-gift-replay-mini");
const giftBanner = document.getElementById("gift-banner");
const giftToPill = document.getElementById("gift-to-pill");
const giftEndControls = document.getElementById("gift-end-controls");
const giftCornerBar = document.getElementById("gift-corner-bar");

const btnShareGift = document.getElementById("btn-share-gift");
const shareModal = document.getElementById("share-modal");
const btnCloseModal = document.getElementById("btn-close-modal");
const giftToInput = document.getElementById("gift-to-input");
const giftQuoteInput = document.getElementById("gift-quote-input");
const giftUrlOutput = document.getElementById("gift-url-output");
const btnCopyGiftUrl = document.getElementById("btn-copy-gift-url");
const btnOpenGiftPreview = document.getElementById("btn-open-gift-preview");

let currentConfig = parsePythonConfig(DEFAULT_PYTHON_CODE);
let geometry = buildRoseGeometry(currentConfig);
let isPlaying = false;
let progress = 0; // normalized [0, 1]
let lastTimestamp = null;
let speed = 1.0;
let isGiftMode = false;
let recipientName = "";

// --- Editor Sync ---
function syncEditorView() {
  const code = editor.value;
  highlightInner.innerHTML = highlightPython(code) + "\n";

  const lines = code.split("\n").length;
  let numsHtml = "";
  for (let i = 1; i <= lines; i++) {
    numsHtml += `<span>${i}</span>`;
  }
  lineNumbersEl.innerHTML = numsHtml;
}

editor.addEventListener("input", syncEditorView);
editor.addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    const start = editor.selectionStart;
    const end = editor.selectionEnd;
    editor.value =
      editor.value.substring(0, start) + "    " + editor.value.substring(end);
    editor.selectionStart = editor.selectionEnd = start + 4;
    syncEditorView();
  }
});

// --- Canvas Sizing ---
function resizeCanvas() {
  const rect = canvasFrame.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
}

window.addEventListener("resize", () => {
  resizeCanvas();
  renderFrame(progress);
});

if (typeof ResizeObserver !== "undefined") {
  const ro = new ResizeObserver(() => {
    resizeCanvas();
    renderFrame(progress);
  });
  ro.observe(canvasFrame);
}

// --- Core Render Frame (matches matplotlib FuncAnimation math) ---
function renderFrame(p) {
  resizeCanvas();
  const w = canvas.width;
  const h = canvas.height;
  if (w === 0 || h === 0) return;

  // Background
  ctx.fillStyle = currentConfig.bgColor || "#070709";
  ctx.fillRect(0, 0, w, h);

  // Matplotlib equal-aspect axes layout inside (6.5, 11.5) figure:
  // xlim = [-1.6, 1.6] (3.2), ylim = [-2.1, 1.7] (3.8)
  const axW = w * 0.94;
  const axH = axW * (3.8 / 3.2);
  const axLeft = (w - axW) * 0.5;
  const axTop = (h - axH) * 0.5;
  const axBottom = axTop + axH;

  const toScreenX = (px) => axLeft + ((px + 1.6) / 3.2) * axW;
  const toScreenY = (py) => axBottom - ((py + 2.1) / 3.8) * axH;
  const axesY = (yNorm) => axBottom - yNorm * axH;

  // Stage progress variables
  const formRose = smoothstep(0.0, 0.18, p);
  const showStem = smoothstep(0.15, 0.32, p);
  const bloomOpen =
    smoothstep(0.32, 0.58, p) - 0.25 * smoothstep(0.76, 0.90, p);

  const zoomIn =
    smoothstep(0.54, 0.66, p) * (1.0 - smoothstep(0.74, 0.85, p));
  const camScale = 1.15 * (1.0 + 1.35 * zoomIn);
  const focusZ = 0.45 * zoomIn;
  const yaw = 0.4 + 1.4 * p;
  const pitch = 0.32;

  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  const uiScale = w / 780;
  const roseDiam = Math.max(2.2, 3.36 * uiScale);
  const roseHalf = roseDiam * 0.5;
  const stemDiam = Math.max(2.3, 3.52 * uiScale);
  const stemHalf = stemDiam * 0.5;

  // Clip scatter plot to matplotlib axes bounds [-1.6, 1.6] x [-2.1, 1.7]
  ctx.save();
  ctx.beginPath();
  ctx.rect(axLeft, axTop, axW, axH);
  ctx.clip();

  // 1. Draw Rose Particle Strands in exact strand array order
  const bloomClamped = clip(bloomOpen, 0.0, 1.2);
  const bloomZClamped = clip(bloomOpen, 0.0, 1.0);
  const oneMinusForm = 1.0 - formRose;

  ctx.save();
  ctx.globalAlpha = 0.35 + 0.55 * formRose;
  for (let i = 0; i < geometry.totalRose; i++) {
    const radialExpand = 1.0 + 0.42 * bloomClamped * geometry.tPow07[i];
    const rx =
      (geometry.initX[i] * oneMinusForm + geometry.xRose[i] * formRose) *
      radialExpand;
    const ry =
      (geometry.initY[i] * oneMinusForm + geometry.yRose[i] * formRose) *
      radialExpand;
    const rz =
      geometry.initZ[i] * oneMinusForm +
      (geometry.zRose[i] + 0.18 * bloomZClamped) * formRose;

    const x1 = cy * rx - sy * ry;
    const y1 = sy * rx + cy * ry;
    const z1 = rz - focusZ;
    const y2 = cp * y1 - sp * z1;
    const z2 = sp * y1 + cp * z1;
    const persp = 1.0 / Math.max(0.1, 1.0 - 0.14 * y2);

    const sx = toScreenX(x1 * persp * camScale);
    const syPx = toScreenY(z2 * persp * camScale);

    ctx.drawImage(
      geometry.bucketSprites[geometry.bucketIndex[i]],
      sx - roseHalf,
      syPx - roseHalf,
      roseDiam,
      roseDiam
    );
  }
  ctx.restore();

  // 2. Draw Stem & Leaves
  if (showStem > 0.005) {
    ctx.save();
    ctx.globalAlpha = 0.85 * showStem;
    for (let i = 0; i < geometry.totalStem; i++) {
      const x = geometry.stemX[i];
      const y = geometry.stemY[i];
      const z = geometry.stemZ[i];

      const x1 = cy * x - sy * y;
      const y1 = sy * x + cy * y;
      const z1 = z - focusZ;
      const y2 = cp * y1 - sp * z1;
      const z2 = sp * y1 + cp * z1;
      const persp = 1.0 / Math.max(0.1, 1.0 - 0.14 * y2);

      const sx = toScreenX(x1 * persp * camScale);
      const syPx = toScreenY(z2 * persp * camScale);
      ctx.drawImage(
        geometry.stemSprite,
        sx - stemHalf,
        syPx - stemHalf,
        stemDiam,
        stemDiam
      );
    }
    ctx.restore();
  }

  ctx.restore(); // end axes clip

  // 3. Stage Label (top)
  let stageText = currentConfig.stageLabels[4];
  if (p < 0.18) stageText = currentConfig.stageLabels[0];
  else if (p < 0.32) stageText = currentConfig.stageLabels[1];
  else if (p < 0.55) stageText = currentConfig.stageLabels[2];
  else if (p < 0.78) stageText = currentConfig.stageLabels[3];

  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#f48fb1";
  ctx.font = `${(18.3 * uiScale).toFixed(1)}px "JetBrains Mono", monospace`;
  ctx.fillText(stageText, axLeft + axW * 0.5, axesY(0.94));
  ctx.restore();

  // 4. Multi-language "I love you" Phrases (Stage 4-5)
  if (p >= 0.56 && p <= 0.77) {
    const phrases = currentConfig.phrases;
    const sub = (p - 0.56) / 0.21;
    const idx = Math.min(Math.floor(sub * phrases.length), phrases.length - 1);
    const [word, lang] = phrases[idx];
    const frac = (sub * phrases.length) % 1.0;
    const pulse = Math.pow(Math.max(0, Math.sin(Math.PI * frac)), 0.5);

    ctx.save();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.globalAlpha = 0.9 * pulse;
    ctx.fillStyle = "#ffffff";
    ctx.font = `700 ${(40 * uiScale).toFixed(1)}px "Inter", "Noto Sans", "Noto Sans Devanagari", "Noto Sans Tamil", "Noto Sans KR", "Noto Sans Arabic", sans-serif`;
    ctx.fillText(word, axLeft + axW * 0.5, axesY(0.52));

    ctx.globalAlpha = 0.85 * pulse;
    ctx.fillStyle = "#f8bbd0";
    ctx.font = `400 ${(18.3 * uiScale).toFixed(1)}px "Inter", "Noto Sans", sans-serif`;
    ctx.fillText(lang, axLeft + axW * 0.5, axesY(0.46));
    ctx.restore();
  }

  // 5. Closing Quote (Stage 6)
  const quoteAlpha =
    smoothstep(0.78, 0.88, p) * (1.0 - 0.4 * smoothstep(0.92, 1.0, p));
  if (quoteAlpha > 0.005) {
    const lines = currentConfig.closingQuote.split("\n");
    const fontSize = 20 * uiScale;
    const lineHeight = fontSize * 1.4;
    const startY = axesY(0.22) - ((lines.length - 1) * lineHeight) / 2;

    ctx.save();
    ctx.globalAlpha = quoteAlpha;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#fce4ec";
    ctx.font = `italic 400 ${fontSize.toFixed(1)}px "Inter", "Noto Sans", sans-serif`;
    for (let i = 0; i < lines.length; i++) {
      ctx.fillText(lines[i], axLeft + axW * 0.5, startY + i * lineHeight);
    }
    ctx.restore();
  }

  // 6. Final Soft Fade Overlay (matches matplotlib fade_overlay over axes)
  const fadeAlpha = 0.65 * smoothstep(0.90, 1.0, p);
  if (fadeAlpha > 0.002) {
    ctx.save();
    ctx.globalAlpha = fadeAlpha;
    ctx.fillStyle = currentConfig.bgColor || "#070709";
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
  }

  // Update UI scrubber & readout
  const maxFrame = currentConfig.totalFrames - 1;
  const currentFrame = Math.round(p * maxFrame);
  scrubber.max = String(maxFrame);
  scrubber.value = String(currentFrame);
  frameReadout.textContent = `${currentFrame} / ${currentConfig.totalFrames}`;
}

// --- Animation Loop ---
function tick(timestamp) {
  if (!isPlaying) return;
  if (lastTimestamp === null) lastTimestamp = timestamp;
  const dt = Math.min(timestamp - lastTimestamp, 100);
  lastTimestamp = timestamp;

  const totalDurationMs =
    (currentConfig.totalFrames - 1) * currentConfig.intervalMs;
  progress += (dt * speed) / Math.max(totalDurationMs, 1000);

  if (progress >= 1.0) {
    progress = 1.0;
    renderFrame(progress);
    pauseAnimation();
    if (isGiftMode) {
      giftEndControls.classList.remove("hidden");
    }
    const durationSec = (
      ((currentConfig.totalFrames - 1) * currentConfig.intervalMs) /
      1000
    ).toFixed(1);
    consoleStatus.innerHTML =
      `Completed <strong>${currentConfig.totalFrames} frames</strong> (${durationSec}s). Click <strong>Run Code</strong> or <strong>↻</strong> to replay.`;
    return;
  }

  renderFrame(progress);
  requestAnimationFrame(tick);
}

function startAnimation(fromStart = false) {
  if (fromStart) {
    progress = 0;
  } else if (progress >= 1.0) {
    progress = 0;
  }
  giftEndControls.classList.add("hidden");
  isPlaying = true;
  lastTimestamp = null;
  btnPlayPause.textContent = "⏸";
  btnGiftPlayPause.textContent = "⏸";
  liveIndicator.classList.add("running");
  requestAnimationFrame(tick);
}

function pauseAnimation() {
  isPlaying = false;
  lastTimestamp = null;
  btnPlayPause.textContent = "▶";
  btnGiftPlayPause.textContent = "▶";
  liveIndicator.classList.remove("running");
}

function runCodeFromEditor() {
  try {
    currentConfig = parsePythonConfig(editor.value);
    geometry = buildRoseGeometry(currentConfig);

    const totalParticles = geometry.totalRose + geometry.totalStem;
    particleStatsEl.textContent = `${totalParticles.toLocaleString()} particles · ${currentConfig.totalFrames} frames`;
    consoleStatus.className = "console-line";
    consoleStatus.innerHTML =
      `Running <strong>rose_bloom.py</strong> — ${geometry.totalRose.toLocaleString()} petal particles + ${geometry.totalStem.toLocaleString()} stem/leaf particles (${currentConfig.totalFrames} frames).`;

    startAnimation(true);
  } catch (err) {
    consoleStatus.className = "console-line error";
    consoleStatus.textContent = `Error: ${err.message}`;
  }
}

// --- Gift Mode ---
function setGiftMode(enabled, customTo = "", customQuote = "") {
  isGiftMode = enabled;
  document.body.classList.toggle("gift-mode", enabled);
  giftCornerBar.classList.toggle("hidden", !enabled);

  if (customTo) {
    recipientName = customTo;
  }

  if (enabled && recipientName.trim()) {
    giftToPill.textContent = `For ${recipientName.trim()}`;
    giftBanner.classList.remove("hidden");
  } else {
    giftBanner.classList.add("hidden");
  }

  if (customQuote && customQuote.trim()) {
    currentConfig.closingQuote = customQuote.trim();
  }

  resizeCanvas();
  renderFrame(progress);
}

// --- Event Listeners ---
btnRunTop.addEventListener("click", runCodeFromEditor);

btnPlayPause.addEventListener("click", () => {
  if (isPlaying) pauseAnimation();
  else startAnimation(false);
});

btnGiftPlayPause.addEventListener("click", () => {
  if (isPlaying) pauseAnimation();
  else startAnimation(false);
});

btnReplay.addEventListener("click", () => startAnimation(true));
btnGiftReplay.addEventListener("click", () => startAnimation(true));
btnGiftReplayMini.addEventListener("click", () => startAnimation(true));

scrubber.addEventListener("input", () => {
  pauseAnimation();
  const maxFrame = Math.max(currentConfig.totalFrames - 1, 1);
  progress = parseInt(scrubber.value, 10) / maxFrame;
  renderFrame(progress);
});

document.querySelectorAll(".stage-ticks span").forEach((el) => {
  el.addEventListener("click", () => {
    const frameTarget = parseInt(el.dataset.stage, 10) || 0;
    progress = clip(frameTarget / 359, 0, 1);
    renderFrame(progress);
  });
});

speedSelect.addEventListener("change", () => {
  speed = parseFloat(speedSelect.value) || 1.0;
});

btnCopyCode.addEventListener("click", async () => {
  await navigator.clipboard.writeText(editor.value);
  btnCopyCode.textContent = "Copied!";
  setTimeout(() => (btnCopyCode.textContent = "Copy"), 1500);
});

btnDownloadPy.addEventListener("click", () => {
  const blob = new Blob([editor.value], { type: "text/x-python" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "rose_bloom.py";
  a.click();
  URL.revokeObjectURL(url);
});

btnResetCode.addEventListener("click", () => {
  editor.value = DEFAULT_PYTHON_CODE;
  syncEditorView();
  runCodeFromEditor();
});

btnGiftMode.addEventListener("click", () => {
  setGiftMode(true);
  startAnimation(true);
});

btnFullscreenStage.addEventListener("click", () => {
  setGiftMode(true);
  if (!isPlaying) startAnimation(progress >= 1);
});

btnExitGift.addEventListener("click", () => {
  setGiftMode(false);
});

// Share Modal
function buildGiftLink() {
  const base = `${window.location.origin}${window.location.pathname}`;
  const params = new URLSearchParams();
  params.set("gift", "1");
  const toVal = giftToInput.value.trim();
  const qVal = giftQuoteInput.value.trim();
  if (toVal) params.set("to", toVal);
  if (qVal) params.set("quote", qVal);
  return `${base}?${params.toString()}`;
}

function updateGiftLinkInput() {
  giftUrlOutput.value = buildGiftLink();
}

btnShareGift.addEventListener("click", () => {
  updateGiftLinkInput();
  shareModal.classList.remove("hidden");
});

btnCloseModal.addEventListener("click", () => {
  shareModal.classList.add("hidden");
});

shareModal.addEventListener("click", (e) => {
  if (e.target === shareModal) shareModal.classList.add("hidden");
});

giftToInput.addEventListener("input", updateGiftLinkInput);
giftQuoteInput.addEventListener("input", updateGiftLinkInput);

btnCopyGiftUrl.addEventListener("click", async () => {
  await navigator.clipboard.writeText(giftUrlOutput.value);
  btnCopyGiftUrl.textContent = "Copied!";
  setTimeout(() => (btnCopyGiftUrl.textContent = "Copy"), 1600);
});

btnOpenGiftPreview.addEventListener("click", () => {
  shareModal.classList.add("hidden");
  const toVal = giftToInput.value.trim();
  const qVal = giftQuoteInput.value.trim();
  setGiftMode(true, toVal, qVal);
  startAnimation(true);
});

// --- Initialization ---
function init() {
  editor.value = DEFAULT_PYTHON_CODE;
  syncEditorView();

  const params = new URLSearchParams(window.location.search);
  const giftParam = params.get("gift");
  const toParam = params.get("to") || "";
  const quoteParam = params.get("quote") || "";

  if (giftParam === "1" || toParam) {
    setGiftMode(true, toParam, quoteParam);
    startAnimation(true);
  } else {
    resizeCanvas();
    // Auto-start gently so the visitor immediately sees the bloom in action
    runCodeFromEditor();
  }
}

init();
