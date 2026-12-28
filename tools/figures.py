"""Draw the figures of the paper.

    python tools/figures.py [RESULTS_DIR]

RESULTS_DIR is pugan/results by default. The files are saved in figs/, or in the folder of the paper
when it exists."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "pugan/results"
PAPER = ROOT / "IEEE_ACCESS_PUGAN"
OUT = (PAPER if PAPER.exists() else ROOT) / "figs"
EXAMPLE = "WhatsApp_Image_2026-04-23_at_19.09.28_4"   # the photo of Table 1
ARMS = {"flux_ctx": "F-C", "flux_ctxq": "F-CQ", "gemini_ctx": "G-C", "gemini_ctxq": "G-CQ"}
INK, MUTED = "#1a1a1a", "#555555"
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7.5, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=300)
    plt.close(fig)


def pipeline():
    W, H = 7.16, 2.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    bw, bh, step = 1.2, 0.78, 1.46
    x = [0.06 + i * step for i in range(5)]
    top, low = 1.92, 0.72

    def box(x0, y0, title, body, fill="#f3f3f1", w=bw, h=bh):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=fill, edgecolor=MUTED, linewidth=0.7))
        ax.text(x0 + w / 2, y0 + h - 0.13, title, ha="center", va="center", weight="bold", fontsize=7.5)
        ax.text(x0 + w / 2, y0 + (h - 0.2) / 2, body, ha="center", va="center", fontsize=6.6, linespacing=1.25)

    def arrow(points):
        px, py = zip(*points)
        ax.plot(px[:-1], py[:-1], color=INK, lw=0.9, solid_joinstyle="round")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))

    blue = "#e3effd"
    box(x[0], top, "Real photographs", "220 pugs\n200 Stanford Dogs\n20 original (Amora)")
    box(x[1], top, "Annotation", "Qwen2.5-VL-7B\ncaption and\n10 further fields")
    box(x[2], top, "Prompts", "C: caption\nCQ: caption, fields,\nphotographic quality")
    box(x[3], top, "Generators", "FLUX.1-dev (local)\nGemini 3.1 Flash\nImage (API)")
    box(x[4], top, "Synthetic images", "880, paired\nF-C, F-CQ, G-C, G-CQ\n220 per arm")
    box(x[4], low, "Format matching", "pixel size and JPEG\ntables of the paired\nphotograph", blue)
    box(x[3], low, "Normalisation", "512 × 512 crop, JPEG\nat one quality\nper pair", blue)
    box(x[2], low, "Probe and detectors", "file-level probe\nCNN and CLIP probe,\none per arm")
    box(x[1], low, "Analysis", "paired bootstrap\ncross-generalisation\ncompliance, Grad-CAM")
    ax.add_patch(FancyBboxPatch((x[0], 0.08), x[4] + bw - x[0], 0.32, facecolor=blue, edgecolor=MUTED,
                                boxstyle="round,pad=0,rounding_size=0.05", linewidth=0.7))
    ax.text(W / 2, 0.24, "Pair-preserving split: five folds fixed before generation. "
            "A photograph and its four synthetic counterparts share a fold.",
            ha="center", va="center", fontsize=6.9)

    mid = top + bh / 2
    for i in range(4):
        arrow([(x[i] + bw, mid), (x[i + 1], mid)])
    arrow([(x[4] + bw / 2, top), (x[4] + bw / 2, low + bh)])
    for i in (4, 3, 2):
        arrow([(x[i], low + bh / 2), (x[i - 1] + bw, low + bh / 2)])
    gutter = (top + low + bh) / 2
    arrow([(x[0] + 0.8, top), (x[0] + 0.8, gutter), (x[3] + bw / 2, gutter), (x[3] + bw / 2, low + bh)])
    ax.text(x[1] + bw / 2, gutter + 0.08, "photographs skip format matching", ha="center", va="center",
            fontsize=6.3, color=MUTED)
    arrow([(x[0] + 0.4, top), (x[0] + 0.4, 0.40)])
    arrow([(x[2] + bw / 2, 0.40), (x[2] + bw / 2, low)])
    save(fig, "pipeline")


def example():
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.62))
    fig.subplots_adjust(0.003, 0.005, 0.997, 0.88, wspace=0.03)
    for ax, (arm, title) in zip(axes, {"real": "Photograph", **ARMS}.items()):
        ax.imshow(Image.open(ROOT / f"pugan/normalized_v2/{arm}/{EXAMPLE}.jpg"))
        ax.set_title(title, fontsize=8, pad=3)
        ax.axis("off")
    save(fig, "example_pair")


def cross():
    d = pd.read_csv(RESULTS / "cross_generalisation_folds.csv").groupby(["train_arm", "test_arm"]).auc
    mean, sd = (s.unstack().loc[list(ARMS), list(ARMS)].values for s in (d.mean(), d.std()))
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    fig.subplots_adjust(0.16, 0.03, 0.99, 0.84)
    ax.pcolormesh(mean, cmap=BLUES, vmin=0.65, vmax=1.0, edgecolor="white", linewidth=2)
    ax.invert_yaxis()
    for i in range(4):
        for j in range(4):
            c = "white" if mean[i, j] > 0.84 else INK
            ax.text(j + 0.5, i + 0.43, f"{mean[i, j]:.3f}", ha="center", va="center", color=c, fontsize=9)
            ax.text(j + 0.5, i + 0.70, f"± {sd[i, j]:.3f}", ha="center", va="center", color=c, fontsize=6.8)
    ax.set_xticks(np.arange(4) + 0.5, ARMS.values())
    ax.set_yticks(np.arange(4) + 0.5, ARMS.values())
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Tested on", labelpad=4)
    ax.set_ylabel("Trained on", labelpad=4)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    save(fig, "cross_generalisation")


def gradcam():
    maps = np.load(RESULTS / "gradcam_mean_maps.npz")
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.35))
    fig.subplots_adjust(0.045, 0.02, 0.90, 0.93, wspace=0.05, hspace=0.05)
    for j, (arm, title) in enumerate(ARMS.items()):
        for i, kind in enumerate(["real", "fake"]):
            ax, m = axes[i, j], maps[f"{arm}__{kind}"]
            im = ax.imshow(m, cmap=BLUES, vmin=0, vmax=1)
            s = len(m)
            ax.add_patch(Rectangle((s / 4, s / 4), s / 2, s / 2, fill=False, ec="white", lw=2.4))
            ax.add_patch(Rectangle((s / 4, s / 4), s / 2, s / 2, fill=False, ec=INK, lw=0.9, ls="--"))
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set(color="#bbbbbb", linewidth=0.6)
            if i == 0:
                ax.set_title(title, fontsize=8, pad=4)
            if j == 0:
                ax.set_ylabel(["Real", "Synthetic"][i], fontsize=8, labelpad=4)
    cb = fig.colorbar(im, cax=fig.add_axes([0.915, 0.12, 0.014, 0.71]))
    cb.set_label("Mean activation", fontsize=7.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7)
    save(fig, "gradcam_mean")


if __name__ == "__main__":
    for draw in (pipeline, example, cross, gradcam):
        draw()
    print("Figures written to", OUT)
