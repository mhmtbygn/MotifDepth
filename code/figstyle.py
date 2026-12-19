"""Shared visual language for the MotifDepth figures (Nature-Neuroscience-like:
lavender section bands, flat pastel panels, schematic channel layouts, chord diagrams)."""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path
from PIL import Image

import os as _os

# palette taken from the reference plates, made slightly more vivid and flat
BAND = "#A9ACD6"        # lavender section band
BAND_TXT = "#1F1F3A"
PEACH = "#F3D2C1"; BEIGE = "#EADFC8"; GREEN = "#D5E8CC"; BLUE = "#CFE4F1"; LAV = "#E2E2F0"
CHEVRON = "#B9B8DC"
PINK = "#E8638A"; ROSE = "#F4A3A0"; SALMON = "#F6B49A"
SKY = "#4FB3E8"; ICE = "#A7D8F2"; NAVY = "#2E4A9A"; CYAN = "#7FDDEB"
GREY = "#8C8C8C"; DGREY = "#3A3A3A"; LGREY = "#C9C9C9"
BROWN = "#8E5B2E"
RED = "#C8161D"; ORANGE = "#F39A1E"; YELLOW = "#F6DC3C"
TEAL = "#14989A"; MAG = "#D65DB1"; GRN = "#5DBB46"; PURP = "#8E7CC3"
SYS_A = "#2E6FD8"      # system A (reference)
SYS_B = "#E0452B"      # system B (sign-flipped)
OURS = "#7B2D8E"       # MotifDepth highlight (purple, not used by any categorical palette)
MODULE_COLS = [TEAL, PINK, RED, ORANGE, GRN, SKY, PURP, "#C9A227"]

def setup():
    mpl.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "regular",
        "axes.titlelocation": "left", "mathtext.fontset": "dejavusans"})

def letter(ax, s, dx=-0.08, dy=1.02, size=10):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=size, fontweight="bold", va="bottom", ha="left")

def fig_letter(fig, x, y, s, size=10):
    fig.text(x, y, s, fontsize=size, fontweight="bold", va="top", ha="left")

def band(fig, x, y, w, h, title, subtitle=None, color=BAND):
    ax = fig.add_axes([x, y, w, h]); ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=color, lw=0))
    if subtitle:
        ax.text(0.5, 0.66, title, ha="center", va="center", fontsize=8, color=BAND_TXT)
        ax.text(0.5, 0.28, subtitle, ha="center", va="center", fontsize=6.8, color=BAND_TXT)
    else:
        ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=8, color=BAND_TXT)
    return ax

def panel_bg(fig, x, y, w, h, color, header=None, header_h=0.22):
    ax = fig.add_axes([x, y, w, h]); ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=color, lw=0, zorder=0))
    if header:
        ax.add_patch(Rectangle((0, 1 - header_h), 1, header_h, transform=ax.transAxes, color=_darker(color, 0.06), lw=0, zorder=0))
        ax.text(0.5, 1 - header_h / 2, header, ha="center", va="center", fontsize=7, transform=ax.transAxes, color="#1E1E1E")
    return ax

def _darker(c, f):
    r, g, b = mpl.colors.to_rgb(c); return (max(r - f, 0), max(g - f, 0), max(b - f, 0))

def chevron(fig, xc, y, w=0.12, h=0.028, color=CHEVRON):
    ax = fig.add_axes([xc - w / 2, y, w, h]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(Polygon([[0, 1], [1, 1], [0.5, 0]], closed=True, color=color, lw=0))
    return ax

def load_brain():
    """Schematic elliptical layout region for channel diagrams (no anatomical image). Returns (None, mask)."""
    H, W = 600, 800
    yy, xx = np.mgrid[0:H, 0:W]
    mask = ((xx - W / 2) / (W / 2 - 20)) ** 2 + ((yy - H / 2) / (H / 2 - 20)) ** 2 <= 1
    return None, mask

def brain_ax(ax, alpha=1.0, crop=True):
    im, mask = load_brain()
    ys, xs = np.where(mask)
    ax.set_xlim(xs.min() - 10, xs.max() + 10); ax.set_ylim(ys.max() + 10, ys.min() - 10)
    ax.set_axis_off(); ax.set_aspect("equal")
    return im, mask

def brain_positions(n, rng, margin=40, mask=None, minsep=None):
    if mask is None: _, mask = load_brain()
    from scipy.ndimage import binary_erosion
    inner = binary_erosion(mask, iterations=margin)
    ys, xs = np.where(inner)
    pts = []
    minsep = minsep or np.sqrt(inner.sum() / n) * 0.62
    tries = 0
    while len(pts) < n and tries < 200000:
        k = rng.integers(len(xs)); p = np.array([xs[k], ys[k]], float)
        if all(np.hypot(*(p - q)) > minsep for q in pts): pts.append(p)
        tries += 1
    return np.array(pts)

def node(ax, x, y, r, fc, ec=DGREY, lw=0.6, z=5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))

def arc(ax, x0, x1, y, h, color, lw=1.2, up=True, z=3, ls="-"):
    """Semicircle-like Bezier arc between (x0,y) and (x1,y)."""
    s = 1 if up else -1
    verts = [(x0, y), (x0, y + s * h), (x1, y + s * h), (x1, y)]
    ax.add_patch(PathPatch(Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]), fc="none", ec=color, lw=lw, zorder=z, ls=ls))

def chord(ax, a0, a1, r, color, lw, alpha=0.9, z=2):
    p0 = np.array([np.cos(a0), np.sin(a0)]) * r; p1 = np.array([np.cos(a1), np.sin(a1)]) * r
    d = abs(((a1 - a0 + np.pi) % (2 * np.pi)) - np.pi)
    c = (p0 + p1) / 2 * (0.15 + 0.55 * (1 - d / np.pi))
    path = Path([p0, c, p1], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    ax.add_patch(PathPatch(path, fc="none", ec=color, lw=lw, alpha=alpha, zorder=z, capstyle="round"))
