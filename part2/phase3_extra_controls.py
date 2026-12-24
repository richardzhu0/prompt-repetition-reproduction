"""
Part 2, Phase 3 extra controls (decided after the 3b results and the random follow-up; Ambiguity #28).
Qwen2.5-3B-Instruct, 20 names, the same 300 questions, prompts, decoding and scoring as Phases 2-3.

1. Contiguous control (--blocks): hide ONE contiguous run of copy-1 list tokens from copy 2, as many tokens as
   copy 1's question has (same shape as block-Q1). Never the target name's tokens. Start drawn with
   np.random.default_rng([2026, 4, question_id]).
2. Which part of copy 2 needs the question (--blocks): hide copy 1's question only from copy 2's names (N2 rows),
   or only from copy 2's question (Q2 rows).
3. Neighbour comparison for 3a (--name-attention): attention from each copy-2 name to copy 1's question, for all
   20 names, so the 10th name can be compared with the 9th and 11th instead of all other names.
4. Head ablation (--heads): zero the output of heads 7, 8, 12, 15 in layer 31 (the heads that read the target from
   copy 2 in 3a), or of 4 control heads from the same layer, on C2 and on C0. Zeroed = their slice of the input to
   o_proj is set to 0 for every token, during the prompt and generation.

Run with python3.13 from any folder:
  python3.13 phase3_extra_controls.py --check           (no-op checks on 3 questions)
  python3.13 phase3_extra_controls.py --blocks --heads --name-attention
  python3.13 phase3_extra_controls.py --analyze
Add --limit N for a short test. No API calls.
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

KEY_LAYER = 31
TARGET_HEADS = [7, 8, 12, 15]
BLOCK_VERSIONS = ["C2-block-contiguous", "C2-block-q1-from-n2", "C2-block-q1-from-q2"]
HEAD_VERSIONS = ["C2-ablate-target-heads", "C2-ablate-control-heads",
                 "C0-ablate-target-heads", "C0-ablate-control-heads"]


def control_heads(n_heads: int) -> list:
    rest = [h for h in range(n_heads) if h not in TARGET_HEADS]
    return sorted(np.random.default_rng([aa.RANDOM_SEED, 5]).choice(rest, size=4, replace=False).tolist())


def path(name: str, tag: str, ext: str = "json") -> Path:
    return omr.RESULTS_DIR / f"phase3_{omr.file_prefix()}{tag}_extra_{name}.{ext}"


# ── Blocks (items 1 and 2) ─────────────────────────────────────────────────────
def build_extra_block(seg: dict, version: str, question_id: int) -> torch.Tensor:
    L = len(seg["ids"])
    block = torch.zeros(L, L, dtype=torch.bool)
    q1 = aa.idx(seg, "Q1")
    if version == "C2-block-contiguous":
        k = len(q1)
        lt = sorted(seg["list_tokens"]["N1"])
        target = set(seg["target"]["N1"])
        starts = [i for i in range(len(lt) - k + 1)
                  if lt[i + k - 1] - lt[i] == k - 1 and not target & set(lt[i:i + k])]
        s = int(np.random.default_rng([aa.RANDOM_SEED, 4, question_id]).choice(starts))
        block[np.ix_(aa.idx(seg, "N2", "Q2"), lt[s:s + k])] = True
    elif version == "C2-block-q1-from-n2":
        block[np.ix_(aa.idx(seg, "N2"), q1)] = True
    elif version == "C2-block-q1-from-q2":
        block[np.ix_(aa.idx(seg, "Q2"), q1)] = True
    else:
        raise ValueError(version)
    return block


# ── Head ablation (item 4) ─────────────────────────────────────────────────────
class HeadAblation:
    """Zero chosen heads' outputs in one layer, via a pre-hook on o_proj."""

    def __init__(self, model, layer: int, heads: list):
        attn = model.model.layers[layer].self_attn
        self.dim = attn.head_dim
        self.heads = heads
        self.handle = attn.o_proj.register_forward_pre_hook(self.hook)

    def hook(self, module, args):
        x = args[0].clone()
        for h in self.heads:
            x[..., h * self.dim:(h + 1) * self.dim] = 0
        return (x,) + tuple(args[1:])

    def remove(self):
        self.handle.remove()


def ablated_generate(model, gen_config, device, ids: list, heads: list) -> list:
    abl = HeadAblation(model, KEY_LAYER, heads)
    try:
        return aa.greedy_masked(model, gen_config, device, ids, torch.zeros(len(ids), len(ids), dtype=torch.bool))
    finally:
        abl.remove()


# ── Generation runs ────────────────────────────────────────────────────────────
def run(tok, model, gen_config, device, prompts, versions, tag) -> list:
    p_out = path("results", tag)
    results = json.loads(p_out.read_text()) if p_out.exists() else []
    by_q = {r["question_id"]: r for r in results}
    ctrl = control_heads(model.config.num_attention_heads)
    start, n_new = time.time(), 0
    for p in prompts:
        rec = by_q.setdefault(p["question_id"], {"question_id": p["question_id"],
                                                 "correct_answer": p["correct_answer"], "conditions": {}})
        todo = [v for v in versions if v not in rec["conditions"]]
        if not todo:
            continue
        segs = {c: aa.build_seg(tok, p, c) for c in ("C0", "C2")}
        print(f"  Question {p['question_id'] + 1}/{len(prompts)}:", end=" ", flush=True)
        for v in todo:
            cid = v[:2]
            seg = segs[cid]
            if "ablate" in v:
                heads = TARGET_HEADS if "target" in v else ctrl
                new = ablated_generate(model, gen_config, device, seg["ids"], heads)
                extra = {"layer": KEY_LAYER, "heads": heads}
            else:
                block = build_extra_block(seg, v, p["question_id"])
                new = aa.greedy_masked(model, gen_config, device, seg["ids"], block)
                extra = {"hidden_copy1_tokens": sorted(set(block.nonzero()[:, 1].tolist())),
                         "blocked_rows": sorted(set(block.nonzero()[:, 0].tolist()))}
            r = aa.score(tok, new, p["correct_answer"])
            r.update(extra)
            rec["conditions"][v] = r
            print(f"{v.replace('C2-', '').replace('C0-', 'C0:')}{'✓' if r['correct'] else '✗'}", end=" ", flush=True)
        n_new += 1
        print(f"({(time.time() - start) / n_new:.1f} s/question)")
        omr.save_json(p_out, sorted(by_q.values(), key=lambda r: r["question_id"]))
    return sorted(by_q.values(), key=lambda r: r["question_id"])


# ── Per-name attention (item 3) ────────────────────────────────────────────────
def name_tokens_copy2(tok, p: dict, seg: dict) -> list:
    """Token indices of each name in copy 2's list (name characters only, not separators)."""
    messages = [{"role": "system", "content": omr.SYSTEM_PROMPT}, {"role": "user", "content": p["prompts"]["C2"]}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    query = p["prompts"]["C0"]
    names = omr.list_names(query)
    start = text.index(p["prompts"]["C2"]) + len(query) + 1 + len(omr.NAMES_HEADER)
    out, cur = [], start
    for name in names:
        s, e = cur, cur + len(name)
        toks = []
        for i in seg["list_tokens"]["N2"]:
            a, b = offsets[i]
            piece = text[a:b]
            c = a + (len(piece) - len(piece.lstrip())) if piece.strip() else a
            if s <= c < e:
                toks.append(i)
        out.append(toks)
        cur = e + 2
    assert out[omr.TASK["position"] - 1] == seg["target"]["N2"], "target tokens disagree with Phase 3 segments"
    return out


@torch.inference_mode()
def name_attention(tok, model, device, prompts, phase2, tag):
    per_q = []
    for n, p in enumerate(prompts, 1):
        seg = aa.build_seg(tok, p, "C2")
        names = name_tokens_copy2(tok, p, seg)
        q1 = aa.idx(seg, "Q1")
        out = model(input_ids=torch.tensor([seg["ids"]], device=device), output_attentions=True, logits_to_keep=1)
        att = torch.stack([a[0] for a in out.attentions]).float().cpu().numpy()  # [layers, heads, L, L]
        to_q1 = att[:, :, :, q1].sum(-1)  # [layers, heads, L]
        per_q.append(np.stack([to_q1[:, :, t].mean(-1) for t in names], -1).astype(np.float32))
        if n % 50 == 0 or n == len(prompts):
            print(f"  {n}/{len(prompts)} questions", flush=True)
    qids = [p["question_id"] for p in prompts]
    np.savez_compressed(path("name_attention", tag, "npz"), name_to_q1=np.stack(per_q),
                        question_id=np.array(qids),
                        C2_correct=np.array([phase2[q]["conditions"]["C2"]["correct"] for q in qids]))
    print(f"  Saved {path('name_attention', tag, 'npz').name}: [questions, layers, heads, 20 names]")


# ── Analysis ───────────────────────────────────────────────────────────────────
def share_removed(c2, c0, b, idx_boot):
    point = (c2.mean() - b.mean()) / (c2.mean() - c0.mean())
    boots = [(c2[i].mean() - b[i].mean()) / (c2[i].mean() - c0[i].mean()) for i in idx_boot
             if c2[i].mean() > c0[i].mean()]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), [float(lo), float(hi)]


def analyze(phase2, tag):
    from statsmodels.stats.multitest import multipletests
    from scipy.stats import wilcoxon, mannwhitneyu
    out = {}
    res = json.loads(path("results", tag).read_text())
    qids = [r["question_id"] for r in res]
    n = len(res)
    orig = {r["question_id"]: r for r in json.loads(aa.out_path("intervention_results", "").read_text())}
    correct = {"C0": [phase2[q]["conditions"]["C0"]["correct"] for q in qids],
               "C2": [phase2[q]["conditions"]["C2"]["correct"] for q in qids],
               "C2-block-q1": [orig[q]["conditions"]["C2-block-q1"]["correct"] for q in qids]}
    for v in BLOCK_VERSIONS + HEAD_VERSIONS:
        if all(v in r["conditions"] for r in res):
            correct[v] = [r["conditions"][v]["correct"] for r in res]
    c0, c2 = np.array(correct["C0"], float), np.array(correct["C2"], float)
    rng = np.random.default_rng(aa.RANDOM_SEED)
    idx_boot = [rng.integers(0, n, n) for _ in range(10000)]
    print(f"\n══ Phase 3 extra controls: {omr.MODEL_NAME}, 20 names, {n} questions ══")
    ctrl = control_heads(16)
    print(f"  Layer {KEY_LAYER}: target heads {TARGET_HEADS}, control heads {ctrl}")
    table = {}
    for c, v in correct.items():
        k = sum(v)
        lo, hi = aa.wilson(k, n)
        line = f"  {c:<26}{k:>4}/{n} ({k / n:6.1%})  95% CI {lo:5.1%}-{hi:5.1%}"
        table[c] = {"correct": k, "accuracy": k / n, "ci95": [lo, hi]}
        if c.startswith("C2-"):
            pt, ci = share_removed(c2, c0, np.array(v, float), idx_boot)
            table[c]["share_of_gain_removed"], table[c]["share_ci95"] = pt, ci
            line += f"   gain removed {pt:5.0%} (CI {ci[0]:.0%} to {ci[1]:.0%})"
        print(line)

    pairs = [("C2-block-contiguous", "C2"), ("C2-block-contiguous", "C2-block-q1"),
             ("C2-block-q1-from-n2", "C2"), ("C2-block-q1-from-n2", "C2-block-q1"),
             ("C2-block-q1-from-q2", "C2"), ("C2-block-q1-from-q2", "C2-block-q1"),
             ("C2-ablate-target-heads", "C2"), ("C2-ablate-control-heads", "C2"),
             ("C2-ablate-target-heads", "C2-ablate-control-heads"),
             ("C0-ablate-target-heads", "C0"), ("C0-ablate-control-heads", "C0")]
    tests = [dict(a=a, b=b, **omr.ec.mcnemar_pair(correct[a], correct[b])) for a, b in pairs
             if a in correct and b in correct]
    if tests:
        reject, p_holm, _, _ = multipletests([t["p_raw"] for t in tests], alpha=omr.ALPHA, method="holm")
        print(f"\n  McNemar (exact, two-sided), Holm across these {len(tests)} comparisons, alpha = {omr.ALPHA}")
        for t, ph, rj in zip(tests, p_holm, reject):
            t["p_holm"], t["significant_holm"] = float(ph), bool(rj)
            print(f"  {t['a']:<24} vs {t['b']:<24} a only {t['a_only_correct']:>4}  b only {t['b_only_correct']:>4}  "
                  f"p raw {t['p_raw']:.3g}  p Holm {t['p_holm']:.3g} {'*' if rj else ''}")

    print("\n  Decision rules (fixed before running, Ambiguity #28):")
    sh = lambda c: table[c]["share_of_gain_removed"]
    if "C2-block-contiguous" in table:
        s = sh("C2-block-contiguous")
        v = ("the question's effect is specific" if s < 0.25 else
             "any solid block of copy 1 hurts" if s >= 0.50 else "mixed")
        print(f"  1. contiguous removes {s:.0%} -> {v}")
        out["contiguous_verdict"] = v
    if "C2-block-q1-from-n2" in table:
        a, b = sh("C2-block-q1-from-n2"), sh("C2-block-q1-from-q2")
        if a >= 0.75 and b < 0.25:
            v = "copy 2's names need the question (the paper's mechanism)"
        elif b >= 0.75 and a < 0.25:
            v = "copy 2's question needs copy 1's question (not the paper's mechanism)"
        else:
            v = "both parts matter or neither alone does (mixed)"
        print(f"  2. from names only {a:.0%}, from question only {b:.0%} -> {v}")
        out["which_part_verdict"] = v
    if "C2-ablate-target-heads" in table:
        a, b = sh("C2-ablate-target-heads"), sh("C2-ablate-control-heads")
        if a >= 0.50 and b < 0.25:
            v = "the four heads are needed for the gain"
        elif a < 0.25:
            v = "the four heads are not needed for the gain"
        else:
            v = "mixed"
        print(f"  4. ablating target heads removes {a:.0%}, control heads {b:.0%} -> {v}")
        out["heads_verdict"] = v

    npz = path("name_attention", tag, "npz")
    if npz.exists():
        d = np.load(npz)
        x = d["name_to_q1"].mean(2)  # average over heads -> [questions, layers, 20]
        ok = d["C2_correct"].astype(bool)
        t10 = x[:, :, 9]
        nb = (x[:, :, 8] + x[:, :, 10]) / 2
        print("\n  3. Copy-2 name -> copy 1's question, per name token, mean over heads")
        prof = x.mean((0, 1))
        print("     by name position (all layers): " + " ".join(f"{i + 1}:{v:.3f}" for i, v in enumerate(prof)))
        res3 = {}
        for lab, sl in [("all layers", slice(0, 36)), ("layers 24-35", slice(24, 36))]:
            a, b = t10[:, sl].mean(1), nb[:, sl].mean(1)
            p_w = wilcoxon(a, b).pvalue
            p_m = mannwhitneyu((a - b)[ok], (a - b)[~ok]).pvalue
            print(f"     {lab:<13} 10th {a.mean():.4f} vs mean of 9th and 11th {b.mean():.4f}  (Wilcoxon p = {p_w:.3g}); "
                  f"10th minus neighbours, correct {np.mean((a - b)[ok]):+.4f} vs wrong {np.mean((a - b)[~ok]):+.4f} "
                  f"(Mann-Whitney p = {p_m:.3g})")
            res3[lab] = {"target": float(a.mean()), "neighbours": float(b.mean()), "wilcoxon_p": float(p_w),
                         "diff_correct": float(np.mean((a - b)[ok])), "diff_wrong": float(np.mean((a - b)[~ok])),
                         "mannwhitney_p": float(p_m)}
        layer_gap = (t10 - nb).mean(0)
        print("     layers where the 10th name exceeds its neighbours most: "
              + ", ".join(f"{int(l)} ({layer_gap[l]:+.4f})" for l in np.argsort(layer_gap)[::-1][:5]))
        out["name_attention"] = res3
        out["name_profile_all_layers"] = prof.tolist()
    out.update({"n_questions": n, "accuracy": table, "tests": tests, "target_heads": TARGET_HEADS,
                "control_heads": ctrl, "layer": KEY_LAYER})
    omr.save_json(path("summary", tag), out)
    print(f"\n  Saved {path('summary', tag).name}")


# ── Checks ─────────────────────────────────────────────────────────────────────
def check(tok, model, gen_config, device, prompts, phase2):
    """No-op checks: ablating no heads reproduces Phase 2; the hook really zeroes; blocks have the intended shape."""
    ok = True
    for p in prompts:
        for cid in ("C0", "C2"):
            seg = aa.build_seg(tok, p, cid)
            same = ablated_generate(model, gen_config, device, seg["ids"], []) == \
                phase2[p["question_id"]]["conditions"][cid]["new_token_ids"]
            ok &= same
            print(f"  Q{p['question_id']} {cid}: hook with no heads reproduces Phase 2: {same}")
    seg = aa.build_seg(tok, prompts[0], "C2")
    captured = {}
    attn = model.model.layers[KEY_LAYER].self_attn
    abl = HeadAblation(model, KEY_LAYER, TARGET_HEADS)
    def capture(module, args):  # returns None, so the input is left unchanged
        captured["x"] = args[0].detach().cpu()
    h2 = attn.o_proj.register_forward_pre_hook(capture)
    with torch.inference_mode():
        model(input_ids=torch.tensor([seg["ids"]], device=device), logits_to_keep=1)
    h2.remove()
    abl.remove()
    x = captured["x"][0]
    zero = all(float(x[:, h * attn.head_dim:(h + 1) * attn.head_dim].abs().max()) == 0 for h in TARGET_HEADS)
    other = float(x[:, 0:attn.head_dim].abs().max())
    print(f"  o_proj input: target-head slices all zero: {zero}; head 0 slice max |x| = {other:.3g} (should be > 0)")
    ok &= zero and other > 0
    for v in BLOCK_VERSIONS:
        b = build_extra_block(seg, v, prompts[0]["question_id"])
        cols = sorted(set(b.nonzero()[:, 1].tolist()))
        rows = sorted(set(b.nonzero()[:, 0].tolist()))
        row_seg = sorted({seg["labels"][i] for i in rows})
        print(f"  {v:<22} hides {len(cols)} tokens {[tok.decode(seg['ids'][i]) for i in cols]} from {row_seg}")
    print(f"  Control heads: {control_heads(model.config.num_attention_heads)}")
    print(f"\nCHECKS {'PASSED' if ok else 'FAILED'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--blocks", action="store_true")
    parser.add_argument("--heads", action="store_true")
    parser.add_argument("--name-attention", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--limit", type=int, default=aa.N_QUESTIONS)
    args = parser.parse_args()
    omr.select("qwen3b", 20)
    limit = max(1, min(args.limit, aa.N_QUESTIONS))
    tag = "" if limit == aa.N_QUESTIONS else f"_test{limit}"
    prompts, phase2 = aa.load_phase2(limit)
    if args.check or args.blocks or args.heads or args.name_attention:
        print(f"=== PART 2 PHASE 3 EXTRA CONTROLS: {omr.MODEL_NAME}, 20 names, {limit} questions ===")
        t0 = time.time()
        tok, model, gen_config, device = omr.load_model(omr.MODEL_DIR)
        print(f"Loaded in {time.time() - t0:.0f} s on {device}")
        print(omr.mps_memory_line(device, "after loading"))
        if args.check and not check(tok, model, gen_config, device, prompts[:3], phase2):
            sys.exit("Checks failed; nothing else run.")
        versions = (BLOCK_VERSIONS if args.blocks else []) + (HEAD_VERSIONS if args.heads else [])
        if versions:
            run(tok, model, gen_config, device, prompts, versions, tag)
        if args.name_attention:
            name_attention(tok, model, device, prompts, phase2, tag)
        print(omr.mps_memory_line(device, "at the end"))
    if args.analyze or (not args.check and tag == ""):
        analyze(phase2, tag)
    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
