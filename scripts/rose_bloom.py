import numpy as np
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
    "Love has no language,\nyet every language knows how to express it.",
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
