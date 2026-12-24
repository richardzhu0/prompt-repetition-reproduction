"""
Part 2, Phase 5: extra report figures from saved results (no model, no API calls).

  phase1_gemini_controls.png        Phase 1, C0-C7 on gemini-3.6-flash, both thinking settings
  phase2_open_model_grid.png        Phase 2, C0-C7 on Qwen2.5-1.5B/3B x 50/20 names
  phase3_followups_gain_removed.png Phase 3 follow-ups, share of the repetition gain removed

Same style as phase3_plots.py.

  python3.13 phase5_plots.py
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from phase3_plots import BLUE, ORANGE, AQUA, GRAY, INK, INK2, title, save  # also applies the rcParams

RESULTS = Path(__file__).resolve().parent / "results"
CONDS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
SHAPE = {"C0": "NQ", "C1": "QN", "C2": "NQNQ", "C3": "QNQN", "C4": "NQF", "C5": "FNQ", "C6": "NQQ", "C7": "NQN"}
MEANING = {"C0": "baseline", "C1": "question first", "C2": "whole query twice", "C3": "question first, twice",
           "C4": "query + filler", "C5": "filler + query", "C6": "question repeated", "C7": "names repeated"}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(name):
    return json.loads((RESULTS / name).read_text())


# ── Phase 1: Gemini controls ───────────────────────────────────────────────────
def fig_phase1():
    runs = [("Minimal Thinking", load("ni_controls_minimal_summary.json")),
            ("Default Thinking (as in Part 1)", load("ni_controls_summary.json"))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(CONDS))[::-1]
    for ax, (name, s) in zip(axes, runs):
        c0 = s["conditions"]["C0"]["accuracy"]
        ax.axvline(c0 * 100, color=GRAY, ls="--", lw=0.9)
        for yi, c in zip(y, CONDS):
            k, n = s["conditions"][c]["correct"], s["conditions"][c]["n"]
            lo, hi = wilson(k, n)
            col = GRAY if c in ("C0", "C2") else BLUE
            ax.plot([lo * 100, hi * 100], [yi, yi], color=col, lw=2.4, solid_capstyle="round")
            ax.plot(k / n * 100, yi, "o", color=col, ms=7, mec="white", mew=1.5, zorder=3)
            ax.text(min(hi * 100, 100) + 1.2, yi, f"{k}/{n}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(40, 108)
        ax.set_xticks(range(40, 101, 10))
        ax.set_xticklabels([f"{t}%" for t in range(40, 101, 10)])
        ax.set_title(name, loc="left", fontsize=9.5, color=INK, pad=6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Accuracy, 75 questions (dot) with 95% CI")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{c}  {SHAPE[c]}  {MEANING[c]}" for c in CONDS])
    handles = [Line2D([], [], marker="o", ls="", color=GRAY, ms=7, label="Reference (C0, C2)"),
               Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="Control condition"),
               Line2D([], [], ls="--", color=GRAY, lw=0.9, label="C0 accuracy")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.885), ncol=3, frameon=False, fontsize=8.5)
    title(fig, "Question-First and Repeated Names Match Full Repetition",
          "gemini-3.6-flash, NameIndex (50 names, 25th name), the 75 Part 1 questions. N = names, Q = question, F = filler.")
    fig.subplots_adjust(top=0.74)
    save(fig, "phase1_gemini_controls.png")


# ── Phase 2: open-model grid ───────────────────────────────────────────────────
def fig_phase2():
    cells = [("Qwen2.5-1.5B, 50 Names", "open_qwen2.5-1.5b_summary.json"),
             ("Qwen2.5-3B, 50 Names", "open_qwen2.5-3b_summary.json"),
             ("Qwen2.5-1.5B, 20 Names", "open_qwen2.5-1.5b_n20_summary.json"),
             ("Qwen2.5-3B, 20 Names", "open_qwen2.5-3b_n20_summary.json")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharey=True, gridspec_kw={"hspace": 0.55, "wspace": 0.08})
    x = np.arange(len(CONDS))
    for ax, (name, f) in zip(axes.flat, cells):
        s = load(f)
        for xi, c in zip(x, CONDS):
            k, n = s["conditions"][c]["correct"], s["conditions"][c]["n"]
            col = GRAY if c == "C0" else (BLUE if c == "C2" else "#9cc3ef")
            ax.bar(xi, k / n * 100, width=0.72, color=col, edgecolor="white", linewidth=1)
            ax.text(xi, k / n * 100 + 1.5, f"{k / n * 100:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        m = s["main_test"]
        ax.set_title(f"{name}   C2 vs C0: p = {m['p_raw']:.2g}", loc="left", fontsize=9, color=INK, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n{SHAPE[c]}" for c in CONDS], fontsize=7.5)
        ax.set_ylim(0, 75)
        ax.set_yticks(range(0, 76, 25))
        ax.set_yticklabels([f"{t}%" for t in range(0, 76, 25)])
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy, 300 questions")
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRAY, label="C0 baseline"),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, label="C2 whole query twice"),
               plt.Rectangle((0, 0), 1, 1, color="#9cc3ef", label="Other conditions")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.905), ncol=3, frameon=False, fontsize=8.5)
    title(fig, "Only Qwen2.5-3B with 20 Names Shows a Large Gain",
          "Greedy decoding, 300 questions per cell. 50 names asks for the 25th name, 20 names for the 10th. p = exact McNemar, the planned test.")
    fig.subplots_adjust(top=0.8)
    save(fig, "phase2_open_model_grid.png")


# ── Phase 3 follow-ups: share of the gain removed ──────────────────────────────
def fig_followups():
    iv = load("phase3_open_qwen2.5-3b_n20_intervention_summary.json")["share_of_gain_removed"]
    rf = load("phase3_open_qwen2.5-3b_n20_random_followup_summary.json")["share_of_gain_removed"]
    ex = load("phase3_open_qwen2.5-3b_n20_extra_summary.json")["accuracy"]

    def from_iv(k):
        return iv[k]["share_of_gain_removed"], iv[k]["ci95"]

    def from_rf(k):
        return rf[k]["share_of_gain_removed"], rf[k]["ci95"]

    def from_ex(k):
        return ex[k]["share_of_gain_removed"], ex[k]["share_ci95"]

    rows = [("Copy 1's question, from all of copy 2 (planned)", from_iv("C2-block-q1"), BLUE),
            ("Copy 1's question, from copy 2's names only", from_ex("C2-block-q1-from-n2"), BLUE),
            ("Copy 1's question, from copy 2's question only", from_ex("C2-block-q1-from-q2"), BLUE),
            ("9 random list tokens (planned)", from_iv("C2-block-random"), ORANGE),
            ("9 random list tokens, second seed", from_rf("C2-block-random-seed2"), ORANGE),
            ("9 random list tokens, far from the target", from_rf("C2-block-random-far"), ORANGE),
            ("One run of 9 list tokens", from_ex("C2-block-contiguous"), ORANGE),
            ("All of copy 1's names (planned)", from_iv("C2-block-n1"), ORANGE),
            ("Layer 31 heads 7, 8, 12, 15 off", from_ex("C2-ablate-target-heads"), AQUA),
            ("Layer 31 control heads 0, 1, 2, 11 off", from_ex("C2-ablate-control-heads"), AQUA)]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(rows))[::-1]
    for yi, (label, (m, ci), col) in zip(y, rows):
        ax.plot([ci[0] * 100, ci[1] * 100], [yi, yi], color=col, lw=2.4, solid_capstyle="round")
        ax.plot(m * 100, yi, "o", color=col, ms=7, mec="white", mew=1.5, zorder=3)
        ax.text(ci[1] * 100 + 2, yi, f"{m * 100:.0f}%", va="center", fontsize=8.5, color=INK)
    for v, t in ((25, "25%: partial"), (75, "75%: back to baseline")):
        ax.axvline(v, color="#c2c2c2", ls="--", lw=0.9)
        ax.text(v, len(rows) - 0.35, t, ha="center", fontsize=7.5, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.axvline(0, color="#c2c2c2", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-20, 125)
    ax.set_xticks(range(-20, 121, 20))
    ax.set_xticklabels([f"{t}%" for t in range(-20, 121, 20)])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of the repetition gain removed, (C2 − version) / (C2 − C0), 95% bootstrap CI")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="Hides copy 1's question"),
               Line2D([], [], marker="o", ls="", color=ORANGE, ms=7, label="Hides copy 1's list tokens"),
               Line2D([], [], marker="o", ls="", color=AQUA, ms=7, label="Switches off heads")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.9), ncol=3, frameon=False, fontsize=8.5)
    title(fig, "Hiding Copy 1's Question Removes the Most Gain",
          "Qwen2.5-3B-Instruct, 20 names, 300 questions. Every version except the planned three was chosen after the first results.")
    fig.subplots_adjust(top=0.78)
    save(fig, "phase3_followups_gain_removed.png")


if __name__ == "__main__":
    fig_phase1()
    fig_phase2()
    fig_followups()
