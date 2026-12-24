"""
Part 2, Phase 3 follow-up: why did the block-random control remove so much of the repetition gain?
Decided after seeing the 3b results (Ambiguity #27), so everything here is reported as a follow-up.

In 3b, hiding 9 random copy-1 list tokens from copy 2 (C2-block-random) dropped accuracy from 62.3% to 26.3%,
72% of the gain. Two explanations: the random tokens often fell near the 10th name (collateral damage), or
copy 2 is hurt by any holes in copy 1 (general fragility).

Part A, --part-a (no model): from the saved 3b results,
  1. which names the hidden tokens fell on, and whether any fell near the target (8th-12th name);
  2. among questions C2 got right, did "near" questions lose more under block-random (Fisher exact)?
  3. where block-random's wrong answers land, against where the hidden tokens were.
Part B, --part-b (model): two new versions on the C2 prompts, same number of hidden tokens as copy 1's question:
  random-seed2 = same rule as C2-block-random, new random draw;
  random-far   = random tokens only from names far from the target (not touching the 8th-12th name).

A list token is attributed to the name it is part of; a separator (", ") is attributed to the two names
beside it. A token is "near" if any name it is attributed to is the 8th-12th name.

Run with python3.13 from any folder:
  python3.13 phase3_random_followup.py --part-a
  python3.13 phase3_random_followup.py --part-b            (add --limit 3 --model qwen1.5b for a code test)
  python3.13 phase3_random_followup.py --analyze-b
No API calls.
"""
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

PART2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART2_DIR))

import attention_analysis as aa  # Phase 3 code, not modified
import open_model_repro as omr

import torch

NEAR = range(8, 13)          # 8th-12th name: within 2 places of the 10th, as in the Phase 2 position check
NEW_KINDS = ["random-seed2", "random-far"]
SEED_STREAM = {"random-seed2": 2, "random-far": 3}  # np.random.default_rng([2026, stream, question_id])


# ── Which name each copy-1 list token belongs to ───────────────────────────────
def token_names(tok, p: dict) -> dict:
    """Map each copy-1 list-token index to the 1-based name numbers it is attributed to."""
    seg = aa.build_seg(tok, p, "C2")
    messages = [{"role": "system", "content": omr.SYSTEM_PROMPT}, {"role": "user", "content": p["prompts"]["C2"]}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    names = omr.list_names(p["prompts"]["C0"])
    n1_start = text.index(p["prompts"]["C2"]) + len(omr.NAMES_HEADER)  # copy 1's list starts here
    bounds, cur = [], n1_start
    for name in names:
        bounds.append((cur, cur + len(name)))
        cur += len(name) + 2  # ", "
    out = {}
    for i in seg["list_tokens"]["N1"]:
        a, b = offsets[i]
        piece = text[a:b]
        c = a + (len(piece) - len(piece.lstrip())) if piece.strip() else a
        inside = [k + 1 for k, (s, e) in enumerate(bounds) if s <= c < e]
        if inside:
            out[i] = inside
        else:  # separator: the names before and after it
            before = [k + 1 for k, (s, e) in enumerate(bounds) if e <= c]
            after = [k + 1 for k, (s, e) in enumerate(bounds) if s > c]
            out[i] = ([before[-1]] if before else []) + ([after[0]] if after else [])
    return {"seg": seg, "names": names, "token_names": out}


def is_near(name_numbers: list) -> bool:
    return any(n in NEAR for n in name_numbers)


def answer_position(names: list, answer: str):
    hits = [i + 1 for i, n in enumerate(names) if n.lower() == answer.lower()]
    return min(hits, key=lambda x: abs(x - omr.TASK["position"])) if hits else None


# ── Part A ──────────────────────────────────────────────────────────────────────
def part_a(tok, prompts: list, phase2: dict):
    from scipy.stats import fisher_exact, spearmanr
    res = {r["question_id"]: r for r in json.loads(aa.out_path("intervention_results", "").read_text())}
    rows, mismatched_draws = [], 0
    for p in prompts:
        q = p["question_id"]
        info = token_names(tok, p)
        hidden = res[q]["conditions"]["C2-block-random"]["hidden_copy1_tokens"]
        # the saved draw must be the one aa.build_block makes now (same seed rule)
        redo = sorted(set(aa.build_block(info["seg"], "random", q).nonzero()[:, 1].tolist()))
        mismatched_draws += redo != hidden
        hit_names = sorted({n for i in hidden for n in info["token_names"][i]})
        r = res[q]["conditions"]["C2-block-random"]
        rows.append({"question_id": q, "near": any(is_near(info["token_names"][i]) for i in hidden),
                     "n_near_tokens": sum(is_near(info["token_names"][i]) for i in hidden),
                     "names_touched": hit_names,
                     "before": sum(1 for n in hit_names if n < omr.TASK["position"]),
                     "after": sum(1 for n in hit_names if n > omr.TASK["position"]),
                     "c2_correct": phase2[q]["conditions"]["C2"]["correct"], "random_correct": r["correct"],
                     "answer_position": answer_position(info["names"], r["answer"])})
    print(f"Saved block-random draws reproduced by the current code: {len(rows) - mismatched_draws}/{len(rows)}")

    n_near = sum(r["near"] for r in rows)
    print(f"\n1. Where the 9 hidden tokens fell ({len(rows)} questions)")
    print(f"   at least one hidden token near the 10th name (8th-12th): {n_near} questions; far only: "
          f"{len(rows) - n_near}")
    counts = np.bincount([r["n_near_tokens"] for r in rows])
    print("   near tokens per question: " + ", ".join(f"{k}: {c}" for k, c in enumerate(counts) if c))
    touched_target = sum(omr.TASK["position"] in r["names_touched"] for r in rows)
    print(f"   touching the 10th name itself (only its separators can be drawn): {touched_target}")

    print("\n2. Among questions C2 got right: lost under block-random, near vs far")
    sub = [r for r in rows if r["c2_correct"]]
    table = []
    for lab, grp in [("near", [r for r in sub if r["near"]]), ("far only", [r for r in sub if not r["near"]])]:
        lost = sum(not r["random_correct"] for r in grp)
        table.append([lost, len(grp) - lost])
        print(f"   {lab:<9} {lost:>3} lost of {len(grp):>3} ({lost / len(grp):.0%})" if grp else f"   {lab}: none")
    odds, p_fisher = fisher_exact(table)
    print(f"   Fisher exact, two-sided: p = {p_fisher:.3g} (odds ratio {odds:.2f})")
    by_count = {}
    for r in sub:
        by_count.setdefault(min(r["n_near_tokens"], 3), []).append(not r["random_correct"])
    print("   loss rate by number of near tokens: " + ", ".join(
        f"{'3+' if k == 3 else k}: {np.mean(v):.0%} (n={len(v)})" for k, v in sorted(by_count.items())))

    print("\n3. Where block-random's wrong answers land")
    wrong = [r for r in rows if not r["random_correct"]]
    pos = [r for r in wrong if r["answer_position"] is not None]
    offs = np.array([r["answer_position"] - omr.TASK["position"] for r in pos])
    print(f"   {len(wrong)} wrong; {len(pos)} are names from the list. Offset from the 10th: " +
          ", ".join(f"{o:+d}: {int((offs == o).sum())}" for o in sorted(set(offs.tolist())) if abs(o) <= 4) +
          f", further: {int((abs(offs) > 4).sum())}")
    tilt = np.array([r["before"] - r["after"] for r in pos])
    rho, p_rho = spearmanr(tilt, offs)
    print(f"   offset vs (names hit before the 10th minus after): Spearman rho = {rho:.2f}, p = {p_rho:.3g}")
    for lab, m in [("more hit before", tilt > 0), ("balanced", tilt == 0), ("more hit after", tilt < 0)]:
        if m.any():
            print(f"     {lab:<16} n={int(m.sum()):>3}  mean offset {offs[m].mean():+.2f}  "
                  f"answers later than 10th: {int((offs[m] > 0).sum())}, earlier: {int((offs[m] < 0).sum())}")
    summary = {"rows": rows, "fisher": {"table_lost_kept_near_far": table, "p": p_fisher, "odds_ratio": odds},
               "spearman_offset_vs_tilt": {"rho": rho, "p": p_rho}, "draws_reproduced": len(rows) - mismatched_draws}
    omr.save_json(followup_path("part_a"), summary)
    print(f"\n   Saved {followup_path('part_a').name}")


# ── Part B ──────────────────────────────────────────────────────────────────────
def followup_path(name: str, tag: str = "") -> Path:
    return omr.RESULTS_DIR / f"phase3_{omr.file_prefix()}{tag}_random_followup_{name}.json"


def build_new_block(info: dict, kind: str, question_id: int) -> torch.Tensor:
    seg = info["seg"]
    L = len(seg["ids"])
    target = set(seg["target"]["N1"])
    if kind == "random-seed2":
        candidates = sorted(set(seg["list_tokens"]["N1"]) - target)
    elif kind == "random-far":
        candidates = sorted(i for i in seg["list_tokens"]["N1"]
                            if i not in target and not is_near(info["token_names"][i]))
    else:
        raise ValueError(kind)
    k = len(aa.idx(seg, "Q1"))
    rng = np.random.default_rng([aa.RANDOM_SEED, SEED_STREAM[kind], question_id])
    cols = sorted(rng.choice(candidates, size=k, replace=False).tolist())
    block = torch.zeros(L, L, dtype=torch.bool)
    block[np.ix_(aa.idx(seg, "N2", "Q2"), cols)] = True
    return block


def part_b(tok, model, gen_config, device, prompts: list, tag: str) -> list:
    path = followup_path("results", tag)
    results = json.loads(path.read_text()) if path.exists() else []
    done = {r["question_id"] for r in results}
    start, n_new = time.time(), 0
    for p in prompts:
        if p["question_id"] in done:
            continue
        info = token_names(tok, p)
        rec = {"question_id": p["question_id"], "correct_answer": p["correct_answer"], "conditions": {}}
        print(f"  Question {p['question_id'] + 1}/{len(prompts)}:", end=" ", flush=True)
        for kind in NEW_KINDS:
            block = build_new_block(info, kind, p["question_id"])
            r = aa.score(tok, aa.greedy_masked(model, gen_config, device, info["seg"]["ids"], block),
                         p["correct_answer"])
            hidden = sorted(set(block.nonzero()[:, 1].tolist()))
            r["hidden_copy1_tokens"] = hidden
            r["n_near_tokens"] = sum(is_near(info["token_names"][i]) for i in hidden)
            rec["conditions"][f"C2-block-{kind}"] = r
            print(f"{kind}{'✓' if r['correct'] else '✗'}", end=" ", flush=True)
        n_new += 1
        print(f"({(time.time() - start) / n_new:.1f} s/question)")
        results.append(rec)
        omr.save_json(path, results)
    return results


def analyze_b(results: list, phase2: dict, tag: str):
    from statsmodels.stats.multitest import multipletests
    results = sorted(results, key=lambda r: r["question_id"])
    qids = [r["question_id"] for r in results]
    n = len(results)
    orig = {r["question_id"]: r for r in json.loads(aa.out_path("intervention_results", tag).read_text())}
    correct = {"C0": [phase2[q]["conditions"]["C0"]["correct"] for q in qids],
               "C2": [phase2[q]["conditions"]["C2"]["correct"] for q in qids],
               "C2-block-random": [orig[q]["conditions"]["C2-block-random"]["correct"] for q in qids],
               "C2-block-q1": [orig[q]["conditions"]["C2-block-q1"]["correct"] for q in qids]}
    for kind in NEW_KINDS:
        correct[f"C2-block-{kind}"] = [r["conditions"][f"C2-block-{kind}"]["correct"] for r in results]
    near_far = sum(r["conditions"]["C2-block-random-far"]["n_near_tokens"] for r in results)
    print(f"\n══ Phase 3 follow-up: {omr.MODEL_NAME}, {omr.TASK['keep']} names, {n} questions ══")
    print(f"  (check: near tokens hidden by random-far in total = {near_far}, must be 0)")
    rng = np.random.default_rng(aa.RANDOM_SEED)
    c0, c2 = np.array(correct["C0"], float), np.array(correct["C2"], float)
    idx_boot = [rng.integers(0, n, n) for _ in range(10000)]
    table, share = {}, {}
    for c, v in correct.items():
        k = sum(v)
        lo, hi = aa.wilson(k, n)
        table[c] = {"correct": k, "accuracy": k / n, "ci95": [lo, hi]}
        line = f"  {c:<22}{k:>4}/{n} ({k / n:6.1%})  95% CI {lo:5.1%}-{hi:5.1%}"
        if c.startswith("C2-block"):
            b = np.array(v, float)
            point = (c2.mean() - b.mean()) / (c2.mean() - c0.mean())
            boots = [(c2[i].mean() - b[i].mean()) / (c2[i].mean() - c0[i].mean()) for i in idx_boot
                     if c2[i].mean() > c0[i].mean()]
            blo, bhi = np.percentile(boots, [2.5, 97.5])
            share[c] = {"share_of_gain_removed": point, "ci95": [float(blo), float(bhi)]}
            line += f"   gain removed {point:4.0%} (CI {blo:.0%} to {bhi:.0%})"
        new = " (new)" if c in (f"C2-block-{k}" for k in NEW_KINDS) else ""
        print(line + new)
    tests = []
    for kind in NEW_KINDS:
        name = f"C2-block-{kind}"
        for ref in ("C2", "C2-block-random"):
            tests.append(dict(a=name, b=ref, **omr.ec.mcnemar_pair(correct[name], correct[ref])))
    reject, p_holm, _, _ = multipletests([t["p_raw"] for t in tests], alpha=omr.ALPHA, method="holm")
    print(f"\n  McNemar (exact, two-sided), Holm across these {len(tests)} follow-up comparisons, alpha = {omr.ALPHA}")
    for t, ph, rj in zip(tests, p_holm, reject):
        t["p_holm"], t["significant_holm"] = float(ph), bool(rj)
        print(f"  {t['a']:<21} vs {t['b']:<16} a only {t['a_only_correct']:>4}  b only {t['b_only_correct']:>4}  "
              f"p raw {t['p_raw']:.4g}  p Holm {t['p_holm']:.4g} {'*' if rj else ''}")

    s2 = table["C2-block-random-seed2"]["accuracy"] - table["C2-block-random"]["accuracy"]
    far = share["C2-block-random-far"]["share_of_gain_removed"]
    print("\n  Decision rules (fixed before running, Ambiguity #27):")
    print(f"  seed 2 vs original random: {s2:+.1%} -> "
          f"{'stable (within 10 points)' if abs(s2) <= 0.10 else 'NOT stable (more than 10 points apart)'}")
    verdict = ("damage came mostly from hiding tokens near the target" if far < 0.25 else
               "copy 2 is hurt by holes anywhere in copy 1" if far >= 0.50 else "mixed")
    print(f"  random-far removes {far:.0%} of the gain -> {verdict}")
    summary = {"n_questions": n, "accuracy": table, "share_of_gain_removed": share, "tests": tests,
               "seed2_minus_original": s2, "random_far_verdict": verdict, "near_tokens_in_random_far": near_far}
    omr.save_json(followup_path("summary", tag), summary)
    print(f"\n  Saved {followup_path('summary', tag).name}")


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part-a", action="store_true", help="analysis of the saved block-random results")
    parser.add_argument("--part-b", action="store_true", help="run random-seed2 and random-far")
    parser.add_argument("--analyze-b", action="store_true", help="Part B statistics from saved results")
    parser.add_argument("--limit", type=int, default=aa.N_QUESTIONS)
    parser.add_argument("--model", choices=sorted(omr.MODELS), default="qwen3b")
    args = parser.parse_args()
    omr.select(args.model, 20)
    limit = max(1, min(args.limit, aa.N_QUESTIONS))
    tag = "" if limit == aa.N_QUESTIONS else f"_test{limit}"
    prompts, phase2 = aa.load_phase2(limit)

    if args.part_a:
        from transformers import AutoTokenizer
        part_a(AutoTokenizer.from_pretrained(omr.MODEL_DIR), prompts, phase2)
    if args.analyze_b:
        analyze_b(json.loads(followup_path("results", tag).read_text()), phase2, tag)
    if args.part_b:
        print(f"=== PART 2 PHASE 3 FOLLOW-UP: {omr.MODEL_NAME}, 20 names, {limit} questions ===")
        t0 = time.time()
        tok, model, gen_config, device = omr.load_model(omr.MODEL_DIR)
        print(f"Loaded in {time.time() - t0:.0f} s on {device}")
        print(omr.mps_memory_line(device, "after loading"))
        part_b(tok, model, gen_config, device, prompts, tag)
        if tag == "":
            analyze_b(json.loads(followup_path("results", tag).read_text()), phase2, tag)
        print(omr.mps_memory_line(device, "at the end"))
        print("\n=== DONE ===")


if __name__ == "__main__":
    main()
