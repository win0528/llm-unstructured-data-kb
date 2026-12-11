"""
生成技术复盘用的三张配图。

数据全部来自仓库里的评测脚本（eval/run_eval.py），不是手抄的，
换语料重跑 `python eval/run_eval.py --sweep 192 256 384 512 1024` 后改下面的数组即可。

用法:
  python docs/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#222B38"
MUTED = "#6B7480"
BLUE = "#2F6FB5"
TEAL = "#2A9D8F"
AMBER = "#C98A20"
GRID = "#D8DDE4"


def fig_chunk_vs_hit():
    """分块大小 vs 检索命中率（文章里最重要的一张图）。"""
    chunks = [1024, 512, 384, 256, 192]
    hit1 = [0.733, 0.800, 0.800, 0.933, 0.933]
    mrr = [0.822, 0.867, 0.822, 0.933, 0.933]
    blocks = [6, 9, 12, 18, 24]

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
    xs = list(range(len(chunks)))

    ax.plot(xs, hit1, marker="o", markersize=7, linewidth=2.2, color=BLUE, label="hit@1")
    ax.plot(xs, mrr, marker="s", markersize=6, linewidth=1.8, color=TEAL,
            linestyle="--", label="MRR")

    for x, y, b in zip(xs, hit1, blocks):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=10, color=BLUE, fontweight="bold")
        ax.annotate(f"{b} 块", (x, y), textcoords="offset points", xytext=(0, -20),
                    ha="center", fontsize=9, color=MUTED)

    ax.annotate("分块 1024 → 256\nhit@1 提升 20 个百分点",
                xy=(2.9, 0.94), xytext=(1.05, 0.955),
                fontsize=10.5, color=INK, va="top",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))

    ax.set_xticks(xs)
    ax.set_xticklabels([str(c) for c in chunks], fontsize=11)
    ax.set_xlabel("分块大小（字符）", fontsize=11.5, color=INK, labelpad=8)
    ax.set_ylabel("检索指标", fontsize=11.5, color=INK)
    ax.set_ylim(0.68, 1.0)
    ax.set_xlim(-0.35, len(chunks) - 0.65)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.legend(frameon=False, fontsize=10.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.19), ncol=2)

    fig.tight_layout()
    path = OUT / "chunk-vs-hit.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("生成", path)


def fig_layered_context():
    """分层上下文的预算分配（水平条形，短条形也能标清楚）。"""
    budget = 300
    rows = [
        ("L3 证据片段", 227, MUTED, "预算不足时先牺牲"),
        ("L2 当前步骤", 11, TEAL, "随阶段切换"),
        ("L1 任务层 + 全局约束", 62, BLUE, "永不裁剪"),
    ]

    fig, ax = plt.subplots(figsize=(8.4, 3.0), dpi=200)
    ys = list(range(len(rows)))[::-1]
    for y, (name, value, color, note) in zip(ys, rows):
        ax.barh(y, value, height=0.5, color=color, edgecolor="white", linewidth=1.2)
        ax.text(value + 7, y, f"{value} tokens · {value / budget:.0%}   {note}",
                va="center", fontsize=10, color=INK)

    ax.axvline(budget, color=GRID, linestyle="--", linewidth=1.2)
    ax.text(budget, len(rows) - 0.35, " 预算 300", fontsize=9.5, color=MUTED, va="bottom")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.5, color=INK)
    ax.set_xlim(0, 420)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xticklabels(["0", "100", "200", "300"], fontsize=10, color=MUTED)
    ax.set_xlabel("占用的上下文预算（token）", fontsize=11, color=INK, labelpad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title("预算 300 tokens 时，三层各自占多少", fontsize=11.5, color=INK, pad=10)

    fig.tight_layout()
    path = OUT / "layered-context.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("生成", path)


def fig_pipeline():
    """五步流水线。"""
    steps = [
        ("原始文件", "多种格式"),
        ("解析清洗", "去噪脱敏"),
        ("切分块", "一块一意"),
        ("变坐标", "512 维"),
        ("入库可查", "按意思找回"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 2.6), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.4)
    ax.axis("off")

    w, h, gap = 1.62, 0.95, 0.34
    y = 0.75
    for i, (title, sub) in enumerate(steps):
        x = 0.22 + i * (w + gap)
        face = "#EAF1FA" if i < 4 else "#E8F5F2"
        edge = BLUE if i < 4 else TEAL
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                               linewidth=1.1, joinstyle="round"))
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                fontsize=11.5, color=INK, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=9.5, color=MUTED)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.04, y + h / 2),
                        xytext=(x + w + 0.04, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))

    ax.text(5, 2.05, "建库走一遍，之后每次提问只走最后一步",
            ha="center", va="center", fontsize=10.5, color=MUTED)

    fig.tight_layout()
    path = OUT / "pipeline.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("生成", path)


if __name__ == "__main__":
    fig_chunk_vs_hit()
    fig_layered_context()
    fig_pipeline()
    print("\n全部生成完毕 ->", OUT)
