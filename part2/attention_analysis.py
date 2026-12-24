"""
Part 2, Phase 3: look inside the model (Qwen2.5-3B-Instruct, 20-name NameIndex, the Phase 2 setting
with a clear repetition gain: C0 12.7% -> C2 62.3%).

Prompts, model loading, decoding settings and scoring all come from open_model_repro.py (Phase 2),
and the prompts are read from the saved Phase 2 prompts file, so they are byte-identical.

Token segments of a prompt (Ambiguity #24):
  prefix = system prompt and "<|im_start|>user\n";  N1, Q1 = copy 1;  N2, Q2 = copy 2;
  suffix = "<|im_end|>\n<|im_start|>assistant\n". A token belongs to the segment that holds its first
  non-space character, so the merged token "?\n" between the copies belongs to Q1.

Step 0, --validate (must pass before any result counts):
  1. Determinism: C0 twice on 20 questions with the standard generate(); token ids must match.
  2. The custom-mask decoding loop with nothing blocked must reproduce Phase 2's C2 outputs token for token.
  3. The blocking code applied to 1x prompts (C0) must block nothing and reproduce Phase 2's C0 outputs.
3b, --intervene: C2 prompts with copy-2 tokens (N2, Q2) blocked from attending to part of copy 1:
  all = N1 + Q1 (the brief's test), q1 = Q1, n1 = N1 (CONTROL), random = as many random copy-1 name tokens
  as Q1 has, never copy 1's target name, fixed seed (CONTROL). The suffix and the answer still see everything.
3a, --attention: attention weights (standard causal mask) for C2 and C0, all layers and heads.

Run with the Python PyCharm uses for this project (python3.13), from any folder:
  python3.13 attention_analysis.py --validate
  python3.13 attention_analysis.py --intervene
  python3.13 attention_analysis.py --attention
Add --limit N for a short test and --model qwen1.5b for the 1.5B model (code tests only).
No API calls.
"""
import sys
import json
import time
import argparse
import datetime
from pathlib import Path

import numpy as np

PART2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART2_DIR))

import open_model_repro as omr  # also makes the frozen experimentsOriginal/experiment.py importable
from experiment import extract_nameindex_answer, check_answer

import torch
from transformers import DynamicCache

N_QUESTIONS = 300
DETERMINISM_N = 20
RANDOM_SEED = 2026  # block-random positions: np.random.default_rng(RANDOM_SEED + question_id)
BLOCK_KINDS = ["all", "q1", "n1", "random"]
NEG = torch.finfo(torch.float32).min  # the value transformers' eager mask uses for blocked positions


# ── Files ───────────────────────────────────────────────────────────────────────
def phase2_path(kind: str) -> Path:
    return omr.RESULTS_DIR / f"{omr.file_prefix()}_{kind}.json"


def out_path(name: str, tag: str, ext: str = "json") -> Path:
    return omr.RESULTS_DIR / f"phase3_{omr.file_prefix()}{tag}_{name}.{ext}"


def load_phase2(limit: int) -> tuple:
    prompts = json.loads(phase2_path("prompts").read_text())[:limit]
    results = {r["question_id"]: r for r in json.loads(phase2_path("results").read_text())}
    return prompts, results


# ── Token segments ──────────────────────────────────────────────────────────────
def segments(tok, prompt: str, pattern: str, query: str) -> dict:
    """Label every token of the chat-formatted prompt and find the target-name tokens."""
    messages = [{"role": "system", "content": omr.SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc.input_ids, enc.offset_mapping
    assert ids == omr.chat_input_ids(tok, prompt)[0].tolist()  # same tokens the model saw in Phase 2

    n_text, q_text = query.rsplit("\n", 1)
    names = omr.list_names(query)
    pos = omr.TASK["position"]
    # character range of the target name inside an N block
    name_start = len(omr.NAMES_HEADER) + len(", ".join(names[:pos - 1])) + (2 if pos > 1 else 0)
    name_end = name_start + len(names[pos - 1])
    list_start = len(omr.NAMES_HEADER)

    p0 = text.index(prompt)
    spans = []  # (label, start, end_including_join_newline)
    cursor, counts = p0, {}
    for letter in pattern:
        counts[letter] = counts.get(letter, 0) + 1
        block = n_text if letter == "N" else q_text
        spans.append((f"{letter}{counts[letter]}", cursor, cursor + len(block) + 1))
        cursor += len(block) + 1
    prompt_end = p0 + len(prompt)

    labels, target = [], {"N1": [], "N2": []}
    list_tokens = {"N1": [], "N2": []}
    straddling = []
    for i, (a, b) in enumerate(offsets):
        piece = text[a:b]
        c = a + (len(piece) - len(piece.lstrip())) if piece.strip() else a  # first non-space character
        if c < p0:
            label = "prefix"
        elif c >= prompt_end:
            label = "suffix"
        else:
            label = next(lab for lab, s, e in spans if s <= c < e)
        labels.append(label)
        if label in ("N1", "N2"):
            s = next(s for lab, s, e in spans if lab == label)
            if c - s >= list_start:
                list_tokens[label].append(i)
            if name_start <= c - s < name_end:
                target[label].append(i)
        # report tokens whose characters fall in two different segments (besides a joining newline)
        if label not in ("prefix", "suffix") and piece.strip():
            end_c = a + len(piece.rstrip()) - 1
            end_label = next((lab for lab, s, e in spans if s <= end_c < e), None)
            if end_label != label:
                straddling.append((i, piece))
    return {"ids": ids, "labels": labels, "target": target, "list_tokens": list_tokens, "straddling": straddling}


def idx(seg: dict, *names) -> list:
    return [i for i, lab in enumerate(seg["labels"]) if lab in names]


def build_block(seg: dict, kind: str, question_id: int) -> torch.Tensor:
    """Boolean [L, L]: True where a copy-2 token (row) may NOT attend to a copy-1 token (column)."""
    L = len(seg["ids"])
    block = torch.zeros(L, L, dtype=torch.bool)
    rows = idx(seg, "N2", "Q2")
    if kind == "none" or not rows:
        return block
    if kind == "all":
        cols = idx(seg, "N1", "Q1")
    elif kind == "q1":
        cols = idx(seg, "Q1")
    elif kind == "n1":
        cols = idx(seg, "N1")
    elif kind == "random":
        candidates = sorted(set(seg["list_tokens"]["N1"]) - set(seg["target"]["N1"]))
        k = len(idx(seg, "Q1"))
        rng = np.random.default_rng(RANDOM_SEED + question_id)
        cols = sorted(rng.choice(candidates, size=k, replace=False).tolist())
    else:
        raise ValueError(kind)
    block[np.ix_(rows, cols)] = True
    return block


# ── Decoding with a custom mask ─────────────────────────────────────────────────
@torch.inference_mode()
def greedy_masked(model, gen_config, device, ids: list, block: torch.Tensor) -> list:
    """Greedy decoding that mirrors generate(): prefill, then one token at a time with a KV cache,
    logits of the last position only, argmax in float32. The prompt uses the custom 4D mask
    (causal minus `block`); generated tokens attend to everything before them."""
    L = len(ids)
    allowed = torch.tril(torch.ones(L, L, dtype=torch.bool)) & ~block
    mask = torch.zeros(1, 1, L, L, dtype=torch.float32)
    mask.masked_fill_(~allowed, NEG)
    eos = gen_config.eos_token_id if isinstance(gen_config.eos_token_id, list) else [gen_config.eos_token_id]
    cache = DynamicCache(config=model.config)
    out = model(input_ids=torch.tensor([ids], device=device), attention_mask=mask.to(device),
                position_ids=torch.arange(L, device=device).unsqueeze(0), cache=cache, use_cache=True,
                logits_to_keep=1)
    new = []
    for _ in range(gen_config.max_new_tokens):
        nxt = int(out.logits[:, -1].to(torch.float32).argmax(dim=-1))
        new.append(nxt)
        if nxt in eos:
            break
        t = L + len(new)
        step_mask = torch.zeros(1, 1, 1, t, dtype=torch.float32, device=device)
        out = model(input_ids=torch.tensor([[nxt]], device=device), attention_mask=step_mask,
                    position_ids=torch.tensor([[t - 1]], device=device), cache=cache, use_cache=True,
                    logits_to_keep=1)
    return new


def score(tok, new_ids: list, correct_answer: str) -> dict:
    text = tok.decode(new_ids, skip_special_tokens=True).strip()
    raw = text if text else "BLOCKED"
    answer = extract_nameindex_answer(raw)
    return {"raw": raw, "answer": answer, "correct": check_answer(answer, correct_answer, is_nameindex=True),
            "new_token_ids": new_ids}


# ── Step 0: validation ──────────────────────────────────────────────────────────
def validate(tok, model, gen_config, device, prompts: list, phase2: dict, tag: str) -> bool:
    report = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "model": omr.MODEL_NAME, "task": omr.TASK, "n_questions": len(prompts)}

    # Segment check on question 0, printed so it can be inspected
    p = prompts[0]
    seg = build_seg(tok, p, "C2")
    print("\nToken segments, question 0, C2:")
    for name in ["prefix", "N1", "Q1", "N2", "Q2", "suffix"]:
        ii = idx(seg, name)
        print(f"  {name:<7}{len(ii):>4} tokens  first {tok.decode(seg['ids'][ii[0]])!r:<14} "
              f"last {tok.decode(seg['ids'][ii[-1]])!r}")
    for c in ("N1", "N2"):
        print(f"  target name in {c}: {[tok.decode(seg['ids'][i]) for i in seg['target'][c]]}")
    print(f"  Q1 tokens: {[tok.decode(seg['ids'][i]) for i in idx(seg, 'Q1')]}")
    for kind in BLOCK_KINDS:
        b = build_block(seg, kind, p["question_id"])
        cols = sorted(set(b.nonzero()[:, 1].tolist()))
        print(f"  block {kind:<7}: {int(b.sum()):>6} blocked pairs, {len(cols)} copy-1 tokens hidden from copy 2")
    straddle_all = {}
    for p in prompts:
        for cid in ("C0", "C2"):
            s = build_seg(tok, p, cid)
            if s["straddling"]:
                straddle_all[f"{p['question_id']}-{cid}"] = s["straddling"]
    print(f"  Tokens spanning two segments, all questions: {sum(len(v) for v in straddle_all.values())}")
    report["straddling_tokens"] = {k: v for k, v in list(straddle_all.items())[:20]}

    # 1. Determinism of the standard path
    print(f"\n1. Determinism: C0 twice on {min(DETERMINISM_N, len(prompts))} questions (standard generate)")
    det = []
    for p in prompts[:DETERMINISM_N]:
        a = omr.generate(tok, model, gen_config, device, p["prompts"]["C0"])["new_token_ids"]
        b = omr.generate(tok, model, gen_config, device, p["prompts"]["C0"])["new_token_ids"]
        det.append({"question_id": p["question_id"], "identical": a == b,
                    "matches_phase2": a == phase2[p["question_id"]]["conditions"]["C0"]["new_token_ids"]})
    det_ok = all(d["identical"] for d in det)
    print(f"   {sum(d['identical'] for d in det)}/{len(det)} identical between the two passes; "
          f"{sum(d['matches_phase2'] for d in det)}/{len(det)} identical to Phase 2")
    report["determinism"] = det

    # 2. Custom-mask loop, nothing blocked, C2
    print(f"\n2. Custom-mask loop, nothing blocked, C2 on {len(prompts)} questions")
    nomask = check_against_phase2(tok, model, gen_config, device, prompts, phase2, "C2", "none")
    report["c2_unblocked"] = nomask

    # 3. Blocking code on 1x prompts, C0
    print(f"\n3. Blocking code ('all') applied to 1x prompts, C0 on {len(prompts)} questions")
    onex = check_against_phase2(tok, model, gen_config, device, prompts, phase2, "C0", "all")
    report["c0_with_block_code"] = onex

    # 4. The block really removes attention: blocked pairs get exactly zero weight in every layer and head
    print(f"\n4. Blocks take effect: attention weights under each block, first {min(5, len(prompts))} questions")
    effect = block_effect_check(tok, model, device, prompts[:5])
    report["block_effect"] = effect

    passed = (det_ok and nomask["all_identical"] and onex["all_identical"] and onex["blocked_pairs_total"] == 0
              and effect["all_zero"])
    report["passed"] = passed
    omr.save_json(out_path("validation", tag), report)
    print(f"\nVALIDATION {'PASSED' if passed else 'FAILED'}. Saved {out_path('validation', tag).name}")
    return passed


@torch.inference_mode()
def block_effect_check(tok, model, device, prompts: list) -> dict:
    out = {"max_weight_on_blocked_pairs": {}, "max_row_sum_error": 0.0}
    for p in prompts:
        seg = build_seg(tok, p, "C2")
        L = len(seg["ids"])
        for kind in BLOCK_KINDS:
            block = build_block(seg, kind, p["question_id"])
            allowed = torch.tril(torch.ones(L, L, dtype=torch.bool)) & ~block
            mask = torch.zeros(1, 1, L, L, dtype=torch.float32).masked_fill_(~allowed, NEG)
            res = model(input_ids=torch.tensor([seg["ids"]], device=device), attention_mask=mask.to(device),
                        output_attentions=True, logits_to_keep=1)
            att = torch.stack([a[0] for a in res.attentions]).float().cpu()  # [layers, heads, L, L]
            on_blocked = float(att[:, :, block].max()) if block.any() else 0.0
            row_err = float((att.sum(-1) - 1).abs().max())
            out["max_weight_on_blocked_pairs"][kind] = max(out["max_weight_on_blocked_pairs"].get(kind, 0.0),
                                                            on_blocked)
            out["max_row_sum_error"] = max(out["max_row_sum_error"], row_err)
    out["all_zero"] = all(v == 0.0 for v in out["max_weight_on_blocked_pairs"].values())
    for kind, v in out["max_weight_on_blocked_pairs"].items():
        print(f"   block {kind:<7}: largest attention weight on a blocked pair = {v:.3g}")
    print(f"   largest deviation of an attention row from summing to 1: {out['max_row_sum_error']:.2g}")
    return out


def build_seg(tok, p: dict, cid: str) -> dict:
    return segments(tok, p["prompts"][cid], ec_pattern(cid), p["prompts"]["C0"])


def ec_pattern(cid: str) -> str:
    return omr.CONDITIONS[cid]


def check_against_phase2(tok, model, gen_config, device, prompts, phase2, cid, kind) -> dict:
    mismatches, blocked_total, start = [], 0, time.time()
    for n, p in enumerate(prompts, 1):
        seg = build_seg(tok, p, cid)
        block = build_block(seg, kind, p["question_id"])
        blocked_total += int(block.sum())
        new = greedy_masked(model, gen_config, device, seg["ids"], block)
        if new != phase2[p["question_id"]]["conditions"][cid]["new_token_ids"]:
            mismatches.append(p["question_id"])
        if n % 25 == 0 or n == len(prompts):
            print(f"   {n}/{len(prompts)} done, {len(mismatches)} mismatches, "
                  f"{(time.time() - start) / n:.2f} s/question", flush=True)
    print(f"   {len(prompts) - len(mismatches)}/{len(prompts)} identical to Phase 2 token for token; "
          f"blocked pairs in total: {blocked_total}")
    return {"n": len(prompts), "mismatched_question_ids": mismatches, "all_identical": not mismatches,
            "blocked_pairs_total": blocked_total}


# ── 3b: intervention ────────────────────────────────────────────────────────────
def intervene(tok, model, gen_config, device, prompts: list, phase2: dict, tag: str):
    path = out_path("intervention_results", tag)
    results = json.loads(path.read_text()) if path.exists() else []
    done = {r["question_id"] for r in results}
    start, n_new = time.time(), 0
    for p in prompts:
        if p["question_id"] in done:
            continue
        seg = build_seg(tok, p, "C2")
        rec = {"question_id": p["question_id"], "correct_answer": p["correct_answer"], "conditions": {}}
        print(f"  Question {p['question_id'] + 1}/{len(prompts)}:", end=" ", flush=True)
        for kind in BLOCK_KINDS:
            block = build_block(seg, kind, p["question_id"])
            r = score(tok, greedy_masked(model, gen_config, device, seg["ids"], block), p["correct_answer"])
            r["hidden_copy1_tokens"] = sorted(set(block.nonzero()[:, 1].tolist()))
            rec["conditions"][f"C2-block-{kind}"] = r
            print(f"{kind}{'✓' if r['correct'] else '✗'}", end=" ", flush=True)
        n_new += 1
        print(f"({(time.time() - start) / n_new:.1f} s/question)")
        results.append(rec)
        omr.save_json(path, results)
    return results


def analyze_intervention(results: list, phase2: dict, tag: str):
    from statsmodels.stats.multitest import multipletests
    results = sorted(results, key=lambda r: r["question_id"])
    qids = [r["question_id"] for r in results]
    n = len(results)
    correct = {"C0": [phase2[q]["conditions"]["C0"]["correct"] for q in qids],
               "C2": [phase2[q]["conditions"]["C2"]["correct"] for q in qids]}
    for kind in BLOCK_KINDS:
        correct[f"C2-block-{kind}"] = [r["conditions"][f"C2-block-{kind}"]["correct"] for r in results]
    print(f"\n══ Phase 3b: {omr.MODEL_NAME}, {omr.TASK['keep']} names, {n} questions ══")
    table = {}
    for c, v in correct.items():
        k = sum(v)
        lo, hi = wilson(k, n)
        table[c] = {"correct": k, "n": n, "accuracy": k / n, "ci95": [lo, hi]}
        role = " (CONTROL)" if c in ("C2-block-n1", "C2-block-random") else ""
        print(f"  {c:<18}{k:>4}/{n} ({k / n:6.1%})  95% CI {lo:5.1%}-{hi:5.1%}{role}")

    rng = np.random.default_rng(RANDOM_SEED)
    c0, c2 = np.array(correct["C0"], float), np.array(correct["C2"], float)
    tests, share = [], {}
    for kind in BLOCK_KINDS:
        name = f"C2-block-{kind}"
        b = np.array(correct[name], float)
        for ref in ("C2", "C0"):
            tests.append(dict(a=name, b=ref, **omr.ec.mcnemar_pair(correct[name], correct[ref])))
        gain = c2.mean() - c0.mean()
        point = (c2.mean() - b.mean()) / gain if gain else float("nan")
        boots = []
        for _ in range(10000):
            i = rng.integers(0, n, n)
            g = c2[i].mean() - c0[i].mean()
            if g > 0:
                boots.append((c2[i].mean() - b[i].mean()) / g)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        label = "falls back to roughly baseline" if point >= 0.75 else ("partial" if point >= 0.25 else "no effect")
        share[name] = {"share_of_gain_removed": point, "ci95": [float(lo), float(hi)], "label": label}
    reject, p_holm, _, _ = multipletests([t["p_raw"] for t in tests], alpha=omr.ALPHA, method="holm")
    print(f"\n  McNemar (exact, two-sided), Holm across {len(tests)} comparisons, alpha = {omr.ALPHA}")
    for t, ph, rj in zip(tests, p_holm, reject):
        t["p_holm"], t["significant_holm"] = float(ph), bool(rj)
        print(f"  {t['a']:<18} vs {t['b']:<3} a only {t['a_only_correct']:>4}  b only {t['b_only_correct']:>4}  "
              f"p raw {t['p_raw']:.4g}  p Holm {t['p_holm']:.4g} {'*' if rj else ''}")
    print("\n  Share of the repetition gain removed, (C2 - blocked) / (C2 - C0), paired bootstrap 95% CI:")
    for name, s in share.items():
        print(f"  {name:<18}{s['share_of_gain_removed']:>7.0%}  CI {s['ci95'][0]:.0%} to {s['ci95'][1]:.0%}  "
              f"-> {s['label']}")
    summary = {"n_questions": n, "accuracy": table, "tests": tests, "share_of_gain_removed": share,
               "cutoffs": {"falls_back": 0.75, "partial": 0.25}, "random_seed": RANDOM_SEED}
    omr.save_json(out_path("intervention_summary", tag), summary)
    print(f"\n  Saved {out_path('intervention_summary', tag).name}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return centre - half, centre + half


# ── 3a: attention ───────────────────────────────────────────────────────────────
@torch.inference_mode()
def attention_record(model, device, seg: dict) -> dict:
    """Attention of the standard (causal) forward pass, per layer and head."""
    ids = torch.tensor([seg["ids"]], device=device)
    out = model(input_ids=ids, output_attentions=True, logits_to_keep=1)
    att = torch.stack([a[0] for a in out.attentions]).float().cpu().numpy()  # [layers, heads, L, L]
    L = att.shape[-1]
    ans = L - 1
    rec = {}
    for name in ["prefix", "N1", "Q1", "N2", "Q2", "suffix"]:
        cols = idx(seg, name)
        rec[f"answer_to_{name}"] = att[:, :, ans, cols].sum(-1) if cols else np.zeros(att.shape[:2])
    q1 = idx(seg, "Q1")
    for copy in ("N1", "N2"):
        tgt = seg["target"][copy]
        rec[f"answer_to_target_{copy}"] = att[:, :, ans, tgt].sum(-1) if tgt else np.zeros(att.shape[:2])
    tgt2 = seg["target"]["N2"]
    others2 = sorted(set(seg["list_tokens"]["N2"]) - set(tgt2))
    if tgt2:
        rec["target_N2_to_Q1"] = att[:, :, tgt2][:, :, :, q1].sum(-1).mean(-1)
        rec["other_names_N2_to_Q1"] = att[:, :, others2][:, :, :, q1].sum(-1).mean(-1)
    return rec


def attention(tok, model, device, prompts: list, phase2: dict, tag: str):
    arrays, meta = {}, []
    for n, p in enumerate(prompts, 1):
        for cid in ("C2", "C0"):
            rec = attention_record(model, device, build_seg(tok, p, cid))
            for k, v in rec.items():
                arrays.setdefault(f"{cid}/{k}", []).append(v)
        meta.append({"question_id": p["question_id"],
                     "C2_correct": phase2[p["question_id"]]["conditions"]["C2"]["correct"],
                     "C0_correct": phase2[p["question_id"]]["conditions"]["C0"]["correct"]})
        if n % 25 == 0 or n == len(prompts):
            print(f"  {n}/{len(prompts)} questions", flush=True)
    path = out_path("attention", tag, "npz")
    np.savez_compressed(path, **{k: np.stack(v) for k, v in arrays.items()},
                        question_id=np.array([m["question_id"] for m in meta]),
                        C2_correct=np.array([m["C2_correct"] for m in meta]),
                        C0_correct=np.array([m["C0_correct"] for m in meta]))
    print(f"  Saved {path.name}: arrays are [questions, layers, heads] (attention mass, summed over key tokens)")


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validate", action="store_true", help="Step 0 checks")
    parser.add_argument("--intervene", action="store_true", help="3b: blocked conditions")
    parser.add_argument("--analyze-intervention", action="store_true", help="3b statistics from saved results")
    parser.add_argument("--attention", action="store_true", help="3a: attention measurements")
    parser.add_argument("--limit", type=int, default=N_QUESTIONS, help="number of questions (test if < 300)")
    parser.add_argument("--model", choices=sorted(omr.MODELS), default="qwen3b")
    parser.add_argument("--names", type=int, choices=sorted(omr.TASKS), default=20)
    args = parser.parse_args()
    omr.select(args.model, args.names)
    limit = max(1, min(args.limit, N_QUESTIONS))
    tag = "" if limit == N_QUESTIONS else f"_test{limit}"
    prompts, phase2 = load_phase2(limit)

    if args.analyze_intervention:
        analyze_intervention(json.loads(out_path("intervention_results", tag).read_text()), phase2, tag)
        return

    print(f"=== PART 2 PHASE 3: {omr.MODEL_NAME}, {omr.TASK['keep']} names, {limit} questions ===")
    t0 = time.time()
    tok, model, gen_config, device = omr.load_model(omr.MODEL_DIR)
    print(f"Loaded in {time.time() - t0:.0f} s on {device}")
    print(omr.mps_memory_line(device, "after loading"))

    if args.validate:
        validate(tok, model, gen_config, device, prompts, phase2, tag)
    if args.intervene:
        if not json.loads(out_path("validation", "").read_text()).get("passed") and tag == "":
            sys.exit("Validation has not passed for the full set; run --validate first.")
        results = intervene(tok, model, gen_config, device, prompts, phase2, tag)
        analyze_intervention(results, phase2, tag)
    if args.attention:
        attention(tok, model, device, prompts, phase2, tag)
    print(omr.mps_memory_line(device, "at the end"))
    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
