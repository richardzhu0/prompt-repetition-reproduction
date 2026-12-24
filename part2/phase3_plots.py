"""
Part 2, Phase 3: figures from the saved Phase 3 results (no model, no API calls).

Reads results/phase3_open_qwen2.5-3b_n20_intervention_summary.json (3b) and
results/phase3_open_qwen2.5-3b_n20_attention.npz (3a), writes PNGs to results/figures/,
and prints the per-head numbers for the key layer (Ambiguity #26).

  python3.13 phase3_plots.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
FIG_DIR = RESULTS / "figures"
PREFIX = "phase3_open_qwen2.5-3b_n20"
KEY_LAYER = 31  # most answer -> target (copy 2) attention in the head-averaged curves; chosen after looking (#26)

# Reference palette (dataviz skill, light mode); categorical slots in fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#8a8a8a"  # neutral reference marks (not a series hue)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.dpi": 200,
    "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK,
})


def title(fig, main, sub):
    fig.text(0.012, 0.975, main, fontsize=11.5, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.925, sub, fontsize=8.5, color=INK2, va="top")


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Saved figures/{name}")


def mean_ci(x):
    """Mean over questions and 95% CI (normal approximation), per layer. x: [questions, layers]."""
    m = x.mean(0)
    h = 1.96 * x.std(0, ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def end_labels(ax, items, x_end, min_gap):
    """Direct labels at line ends, nudged apart, each with a short key mark. items: (y, text, colour, style)."""
    items = sorted(items, key=lambda it: it[0])
    placed = []
    for y, text, col, ls in items:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.plot([x_end + 0.5, x_end + 1.4], [y, y], color=col, ls=ls, lw=1.6, clip_on=False)  # key mark
        ax.text(x_end + 1.7, y, text, va="center", fontsize=8.5, color=INK)


# ── Figure 1: intervention (3b) ────────────────────────────────────────────────
def fig_intervention():
    s = json.loads((RESULTS / f"{PREFIX}_intervention_summary.json").read_text())
    acc, share = s["accuracy"], s["share_of_gain_removed"]
    rows = [("C0", "C0  one copy (baseline)", GRAY),
            ("C2", "C2  two copies", GRAY),
            ("C2-block-all", "Copy 2 can't see copy 1", BLUE),
            ("C2-block-q1", "…can't see copy 1's question", BLUE),
            ("C2-block-n1", "…can't see copy 1's names (control)", ORANGE),
            ("C2-block-random", "…can't see 9 random name tokens (control)", ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.08})
    y = np.arange(len(rows))[::-1]
    for yi, (key, label, col) in zip(y, rows):
        r = acc[key]
        a.plot(r["ci95"], [yi, yi], color=col, lw=2, solid_capstyle="round")
        a.plot(r["accuracy"], yi, "o", ms=7, color=col, mec="white", mew=1.5, zorder=3)
        a.text(r["ci95"][1] + 0.015, yi, f"{r['accuracy']:.1%}", va="center", fontsize=8.5, color=INK)
    a.set_yticks(y, [lab for _, lab, _ in rows], fontsize=8.5, color=INK)
    a.set_xlim(0, 0.8)
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a.set_xlabel("Accuracy, 300 questions (dot) with 95% CI")
    a.grid(axis="y", visible=False)

    kinds = rows[2:]
    for yi, (key, label, col) in zip(y[2:], kinds):
        sh = share[key]
        b.plot(sh["ci95"], [yi, yi], color=col, lw=2, solid_capstyle="round")
        b.plot(sh["share_of_gain_removed"], yi, "o", ms=7, color=col, mec="white", mew=1.5, zorder=3)
        b.text(sh["ci95"][1] + 0.03, yi, f"{sh['share_of_gain_removed']:.0%}", va="center", fontsize=8.5,
               color=INK)
    for cut, txt in [(0.25, "25%: partial"), (0.75, "75%: back to baseline")]:
        b.axvline(cut, color=AXIS, lw=0.9, ls=(0, (3, 3)), zorder=1)
        b.text(cut, y[0] + 0.3, txt, ha="center", va="bottom", fontsize=7.5, color=INK2)
    b.set_ylim(a.get_ylim())
    b.set_yticks([])
    b.set_xlim(0, 1.25)
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    b.set_xlabel("Share of the repetition gain removed, (C2 − blocked) / (C2 − C0), 95% bootstrap CI")
    b.grid(axis="y", visible=False)
    b.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=7, label=l) for c, l in
                        [(GRAY, "Reference"), (BLUE, "Blocks copy 1's question"), (ORANGE, "Control block")]],
               loc="upper left", bbox_to_anchor=(0.005, 0.89), ncol=3, frameon=False, fontsize=8.5)
    title(fig, "Blocking Copy 1's Question Removes the Whole Gain",
          "Qwen2.5-3B-Instruct, 20 names, 10th name. Copy 2 = the second names-and-question block; "
          "the answer still sees everything.")
    fig.subplots_adjust(top=0.74)
    save(fig, "phase3b_intervention.png")


# ── Attention figures (3a) ─────────────────────────────────────────────────────
def load_att():
    d = np.load(RESULTS / f"{PREFIX}_attention.npz")
    return d, d["C2_correct"].astype(bool)


def heads(d, key):
    return d[key].mean(-1)  # average over heads -> [questions, layers]


def line(ax, x, arr, col, ls="-", band=True):
    m, lo, hi = mean_ci(arr)
    ax.plot(x, m, color=col, ls=ls)
    if band:
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
    return m


def fig_answer_segments(d, ok):
    L = d["C2/answer_to_N1"].shape[1]
    x = np.arange(L)
    fig, ax = plt.subplots(figsize=(8, 4))
    ends = []
    for key, lab, col in [("N1", "Copy 1 names", BLUE), ("N2", "Copy 2 names", ORANGE),
                          ("Q1", "Copy 1 question", AQUA), ("Q2", "Copy 2 question", YELLOW)]:
        m = line(ax, x, heads(d, f"C2/answer_to_{key}"), col)
        ends.append((m[-1], lab, col, "-"))
    m0 = line(ax, x, heads(d, "C0/answer_to_N1"), GRAY, ls=(0, (4, 2)), band=False)
    ends.append((m0[-1], "C0 names (its only list)", GRAY, (0, (4, 2))))
    end_labels(ax, ends, L - 1, 0.035)
    ax.set_xlim(0, L - 1)
    ax.set_ylim(0, None)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Share of the answer position's attention")
    title(fig, "The Answer Position Reads Both Copies",
          "C2 prompts, 300 questions, mean over 16 heads with 95% CI. The rest of the attention goes to the system "
          "prompt and chat template (about 46% and 22%).")
    fig.subplots_adjust(top=0.84)
    save(fig, "phase3a_answer_attention_by_segment.png")


def fig_target_to_q1(d, ok):
    """Copy-2 names -> copy 1's question, from the per-name re-measurement (Ambiguity #28, item 3).
    Compares the 10th name with its neighbours, since attention to the question depends on list position."""
    e = np.load(RESULTS / f"{PREFIX}_extra_name_attention.npz")
    x = e["name_to_q1"].mean(2)  # average over heads -> [questions, layers, 20 names]
    t10 = x[:, :, 9]
    nb = (x[:, :, 8] + x[:, :, 10]) / 2
    L = x.shape[1]
    lay = np.arange(L)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.5})
    mt = line(a, lay, t10, BLUE)
    mn = line(a, lay, nb, ORANGE)
    end_labels(a, [(mt[-1], "10th name", BLUE, "-"), (mn[-1], "9th & 11th", ORANGE, "-")],
               L - 1, 0.006)
    a.set_xlim(0, L - 1)
    a.set_ylim(0, None)
    a.set_xlabel("Layer")
    a.set_ylabel("Attention to copy 1's question, per name token")
    a.set_title("By Layer: Target vs Neighbours", fontsize=9, color=INK, loc="left")

    prof = x.mean(1)  # [questions, 20]: average over layers
    m, lo, hi = mean_ci(prof)
    pos = np.arange(1, prof.shape[1] + 1)
    b.plot(pos, m, color=GRAY, lw=1.6, zorder=2)
    b.fill_between(pos, lo, hi, color=GRAY, alpha=0.15, lw=0)
    b.plot(pos, m, "o", ms=4.5, color=GRAY, mec="white", mew=1, zorder=3)
    b.plot([10], [m[9]], "o", ms=8, color=BLUE, mec="white", mew=1.5, zorder=4)
    b.annotate("10th name", (10, m[9]), xytext=(10, m[9] + 0.012), ha="center", fontsize=8.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
    b.set_xticks([1, 5, 10, 15, 20])
    b.set_xlim(0.5, 20.5)
    b.set_ylim(0, None)
    b.set_xlabel("Name position in copy 2's list")
    b.set_ylabel("Average over all layers")
    b.set_title("By List Position", fontsize=9, color=INK, loc="left")
    b.grid(axis="x", visible=False)
    title(fig, "The Target Name Attends Slightly More to Copy 1's Question",
          "C2 prompts, 300 questions, mean over 16 heads with 95% CI. Attention to the question depends on list "
          "position (right), so the target is compared with its neighbours (left).")
    fig.subplots_adjust(top=0.79)
    save(fig, "phase3a_target_name_to_question.png")


def fig_answer_to_target(d, ok):
    a2, a1, c0 = heads(d, "C2/answer_to_target_N2"), heads(d, "C2/answer_to_target_N1"), heads(
        d, "C0/answer_to_target_N1")
    L = a2.shape[1]
    x = np.arange(L)
    fig, ax = plt.subplots(figsize=(8, 4))
    # the lines end together near zero, so a legend replaces end labels here
    line(ax, x, a2[ok], BLUE)
    line(ax, x, a2[~ok], ORANGE)
    line(ax, x, a1, AQUA)
    line(ax, x, c0, GRAY, ls=(0, (4, 2)), band=False)
    ax.legend(ax.get_lines(), [f"Target in copy 2, answered correctly (n={ok.sum()})",
                               f"Target in copy 2, answered wrong (n={(~ok).sum()})",
                               "Target in copy 1, all questions", "C0: target in its one list, all questions"],
              frameon=False, fontsize=8.5, loc="upper left")
    ax.set_xlim(0, L - 1)
    ax.set_ylim(0, None)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Answer position's attention to the 10th name")
    title(fig, "Late Layers Read the Target Name from Copy 2",
          "C2 prompts unless marked, 300 questions, mean over 16 heads with 95% CI.")
    fig.subplots_adjust(top=0.84)
    save(fig, "phase3a_answer_to_target_name.png")


def fig_heads(d, ok):
    a2 = d["C2/answer_to_target_N2"][:, KEY_LAYER]  # [questions, heads]
    gap = (d["C2/target_N2_to_Q1"] - d["C2/other_names_N2_to_Q1"])[:, KEY_LAYER]
    H = a2.shape[1]
    h = np.arange(H)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.25})
    w = 0.38
    a.bar(h - w / 2 - 0.02, a2[ok].mean(0), w, color=BLUE, label=f"Answered correctly (n={ok.sum()})")
    a.bar(h + w / 2 + 0.02, a2[~ok].mean(0), w, color=ORANGE, label=f"Answered wrong (n={(~ok).sum()})")
    a.set_xticks(h)
    a.set_xlabel("Head")
    a.set_ylabel("Answer → 10th name in copy 2")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.grid(axis="x", visible=False)
    a.set_title("Answer Position → Target Name in Copy 2", fontsize=9, color=INK, loc="left")
    m, lo, hi = mean_ci(gap)
    b.bar(h, m, 0.7, color=BLUE)
    b.errorbar(h, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=0)
    b.axhline(0, color=AXIS, lw=0.9)
    b.set_xticks(h)
    b.set_xlabel("Head")
    b.set_ylabel("Target minus other names")
    b.grid(axis="x", visible=False)
    b.set_title("Copy 2 Name → Copy 1's Question: 10th Minus Others", fontsize=9, color=INK, loc="left")
    title(fig, f"Layer {KEY_LAYER}, Head by Head",
          f"C2 prompts, 300 questions. Layer {KEY_LAYER} was picked after seeing the head-averaged curves "
          "(Ambiguity #26). Right: mean with 95% CI.")
    fig.subplots_adjust(top=0.78)
    save(fig, f"phase3a_layer{KEY_LAYER}_heads.png")

    print(f"\nLayer {KEY_LAYER}, per head (C2, 300 questions):")
    print("  head  answer->target(copy 2): correct  wrong | target-minus-others -> Q1 (95% CI)")
    for i in h:
        print(f"  {i:>4}  {a2[ok, i].mean():>26.3f} {a2[~ok, i].mean():>6.3f} | {m[i]:>8.3f} "
              f"({lo[i]:.3f} to {hi[i]:.3f})")


def main():
    fig_intervention()
    d, ok = load_att()
    fig_answer_segments(d, ok)
    fig_target_to_q1(d, ok)
    fig_answer_to_target(d, ok)
    fig_heads(d, ok)


if __name__ == "__main__":
    main()
