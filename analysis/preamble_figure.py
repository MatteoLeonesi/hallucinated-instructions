import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "xiaomi/mimo-v2.5": "MiMo",
    "qwen/qwen3.8-27b": "Qwen",
    "poolside/laguna-s-2.1": "Laguna",
    "minimax/minimax-m2.5": "MiniMax",
    "deepseek/deepseek-v4.1-flash": "DeepSeek",
    "tencent/hy3": "Hy3",
    "z-ai/glm-4.7-flash": "GLM",
    "moonshotai/kimi-k2.6": "Kimi",
}


def render(csv_path, output):
    sentences = json.loads((ROOT / "data/preamble/sentences.json").read_text())
    text = {entry["id"]: entry["text"] for entry in sentences}
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    longest = {}
    for r in rows:
        key = r["sentence_id"]
        longest[key] = max(longest.get(key, 0), int(r["longest_match"]))
    order = sorted(
        longest, key=lambda s: (s != "anth_independent_calls", -longest[s], s)
    )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "review-preamble-figure",
        }
    )
    fig, ax = plt.subplots(figsize=(10.4, 7.8))
    for index in range(len(order)):
        if index % 2 == 0:
            ax.axhspan(index - 0.49, index + 0.49, color="#f1f4f7", zorder=0)
    for row in rows:
        y = order.index(row["sentence_id"])
        x = list(MODELS).index(row["model"])
        n = int(row["longest_match"])
        if n:
            color = "#a84673" if row["task"] == "True" else "#216c98"
            ax.scatter(x, y, s=55 + n * 3.5, color=color, zorder=2)
            ax.annotate(
                str(n),
                (x, y),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        else:
            ax.scatter(
                x, y, s=15, facecolors="none", edgecolors="#98a3ab", linewidth=0.7
            )
    labels = []
    for key in order:
        words = text[key].split()
        labels.append(" ".join(words[:8]) + ("…" if len(words) > 8 else ""))
    ax.set_yticks(range(len(order)), labels, fontsize=8)
    ax.set_xticks(range(len(MODELS)), MODELS.values(), fontsize=9)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(-0.45, len(MODELS) - 0.35)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.38, right=0.98, bottom=0.09, top=0.87)
    fig.suptitle("Preamble wording in the three main runs", fontsize=16, y=0.97)
    fig.text(
        0.5,
        0.912,
        "Numbers give the longest unsupplied match in consecutive words (minimum eight).",
        ha="center",
        fontsize=10,
    )
    keys = [
        Line2D([], [], marker="o", linestyle="", color=color, label=label)
        for color, label in [
            ("#a84673", "Observed during the task"),
            ("#216c98", "Prompted recall only"),
        ]
    ]
    keys.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="none",
            color="#98a3ab",
            label="No qualifying match",
        )
    )
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(output, metadata={"Date": None, "Creator": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render the sentence-by-model figure from the offline sweep."
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("svg", type=Path)
    args = parser.parse_args()
    render(args.csv, args.svg)
