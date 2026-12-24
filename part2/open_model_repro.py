"""
Part 2, Phase 2: does prompt repetition help a small open model? (NameIndex, local, greedy)

Model: Qwen2.5-1.5B-Instruct (--model qwen1.5b, default) or Qwen2.5-3B-Instruct (--model qwen3b),
loaded from a local folder, float32, eager attention, on Apple MPS.
Same 8 conditions as Phase 1 (experiment_controls.py):
  C0 NQ, C1 QN, C2 NQNQ, C3 QNQN, C4 NQF, C5 FNQ, C6 NQQ, C7 NQN
Questions: the first 300 NameIndex questions from the frozen load_nameindex() (seed 42).
  --names 50 (default): the paper's task, 50 names, "What's the 25th name?". The first 75 are
                        exactly the Part 1 / Phase 1 questions, and C0/C2 are checked byte-identical.
  --names 20:           the same 300 lists cut to their first 20 names, "What's the 10th name?"
                        (Ambiguity #22). Result files get "_n20" after the model name.

How prompts reach the model (for the write-up): the Part 1 system prompt goes in the system
message, the condition's prompt goes in the user message, and Qwen's own chat template is
applied with the assistant turn opened (add_generation_prompt=True).

Decoding: truly greedy (Ambiguity #19): do_sample=False, repetition_penalty=1.0, no top-k/top-p,
up to 30 new tokens, one prompt at a time (no padding).
Filler for C4/C5: same source text and rules as Phase 1, matched with Qwen's own tokenizer
(Ambiguity #21).
Main test (go/stop for Phase 3, Ambiguity #20): C2 vs C0, exact McNemar, p < 0.1, and a gain of at
least 5 percentage points counted in whole questions (15 of 300).
The other conditions are secondary: the same 13-comparison Holm family as Phase 1.

Answer extraction and scoring: the frozen experiment.extract_nameindex_answer() and check_answer().

Run with the Python PyCharm uses for this project (python3.13), from any folder:
  python3.13 open_model_repro.py --screen              quick screen: C0 and C2 only, first 50 questions
  python3.13 open_model_repro.py --limit 5             smoke test: 5 questions x 8 conditions
  python3.13 open_model_repro.py --determinism-check   C0 twice on 20 questions; outputs must match
  python3.13 open_model_repro.py                       full run: 300 x 8 = 2,400 generations, resumable
  python3.13 open_model_repro.py --analyze             statistics only, from the saved results file
Add --model qwen3b and/or --names 20 to any of these.
No API calls are made for generation (the frozen experiment.py still creates its Gemini client on import).
"""
import re
import math
import sys
import json
import time
import argparse
import datetime
from pathlib import Path

PART2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART2_DIR))

# Importing experiment_controls also makes the frozen experimentsOriginal/experiment.py importable.
import experiment_controls as ec
from experiment import load_nameindex, extract_nameindex_answer, check_answer, build_repetition_prompt

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

# Local models (both SHA-256 checked against Hugging Face). --model picks one; the tag names the result files.
MODELS = {
    "qwen1.5b": {"dir": Path.home() / "models" / "Qwen2.5-1.5B-Instruct-ms",
                 "name": "Qwen2.5-1.5B-Instruct", "tag": "qwen2.5-1.5b"},
    "qwen3b": {"dir": Path.home() / "models" / "Qwen2.5-3B-Instruct-ms",
               "name": "Qwen2.5-3B-Instruct", "tag": "qwen2.5-3b"},
}
# List lengths: how many names to keep and which position to ask for (Ambiguity #22).
TASKS = {
    50: {"keep": 50, "position": 25, "question": "What's the 25th name?", "tag": ""},
    20: {"keep": 20, "position": 10, "question": "What's the 10th name?", "tag": "_n20"},
}
NAMES_HEADER = "Here's a list of names:\n"

# Set in main() by select()
MODEL_DIR = MODEL_NAME = MODEL_TAG = None
TASK = None

N_QUESTIONS = 300
N_PART1 = 75
SCREEN_N = 50
SCREEN_CONDITIONS = ["C0", "C2"]
DETERMINISM_N = 20
MAX_NEW_TOKENS = 30
ALPHA = 0.1
MIN_GAIN = 0.05  # stop rule: C2 must beat C0 by at least 5 percentage points (Ambiguity #20)

SYSTEM_PROMPT = ec.NAMEINDEX_SYSTEM  # identical to the frozen call_model() NameIndex system prompt
CONDITIONS = ec.CONDITIONS
RESULTS_DIR = ec.RESULTS_DIR

PROMPT_FORMAT_NOTE = ("System prompt in the system message, condition prompt in the user message, "
                      "Qwen chat template applied with add_generation_prompt=True.")


def select(model_key: str, n_names: int):
    global MODEL_DIR, MODEL_NAME, MODEL_TAG, TASK
    m = MODELS[model_key]
    MODEL_DIR, MODEL_NAME, MODEL_TAG = m["dir"], m["name"], m["tag"]
    TASK = TASKS[n_names]


def file_prefix() -> str:
    return f"open_{MODEL_TAG}{TASK['tag']}"


# ── Questions ───────────────────────────────────────────────────────────────────
def list_names(query: str) -> list:
    return query.split("\n")[1].split(", ")


def load_questions(n: int) -> list:
    """The frozen NameIndex questions, cut to TASK['keep'] names when the task is shorter."""
    samples = load_nameindex(n_samples=N_QUESTIONS)[:n]
    if TASK["keep"] == 50:
        return samples
    out = []
    for s in samples:
        names = list_names(s["question"])[:TASK["keep"]]
        out.append({
            "question": f"{NAMES_HEADER}{', '.join(names)}\n{TASK['question']}",
            "answer": names[TASK["position"] - 1],
        })
    return out


def duplicate_target_ids(samples: list) -> list:
    return [i for i, s in enumerate(samples) if list_names(s["question"]).count(s["answer"]) > 1]


# ── Model ───────────────────────────────────────────────────────────────────────
def load_model(model_dir: Path):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,          # exact comparisons in Phase 3; default "auto" would load bfloat16
        attn_implementation="eager",  # same attention code path as Phase 3
    ).to(device)
    model.eval()
    # A fresh config, so none of the model's sampling defaults (temperature 0.7, top_p 0.8, top_k 20,
    # repetition_penalty 1.05-1.1 in its generation_config.json) can leak in (Ambiguity #19).
    gen_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        repetition_penalty=1.0,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )
    return tok, model, gen_config, device


def chat_input_ids(tok, prompt: str) -> torch.Tensor:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


@torch.inference_mode()
def generate(tok, model, gen_config, device, prompt: str) -> dict:
    input_ids = chat_input_ids(tok, prompt).to(device)
    attention_mask = torch.ones_like(input_ids)
    out = model.generate(input_ids=input_ids, attention_mask=attention_mask, generation_config=gen_config)
    new_ids = out[0, input_ids.shape[1]:].tolist()
    eos = gen_config.eos_token_id if isinstance(gen_config.eos_token_id, list) else [gen_config.eos_token_id]
    text = tok.decode(new_ids, skip_special_tokens=True).strip()
    return {
        "raw": text if text else "BLOCKED",  # same convention as the frozen call_model()
        "new_token_ids": new_ids,
        "n_new_tokens": len(new_ids),
        "stopped_at_eos": bool(new_ids) and new_ids[-1] in eos,
        "prompt_tokens": input_ids.shape[1],
    }


def mps_memory_line(device: str, when: str) -> str:
    if device != "mps":
        return f"Memory ({when}): not on MPS"
    gb = 2 ** 30
    return (f"MPS memory {when}: {torch.mps.current_allocated_memory() / gb:.1f} GB allocated, "
            f"{torch.mps.driver_allocated_memory() / gb:.1f} GB held by the driver, "
            f"recommended limit {torch.mps.recommended_max_memory() / gb:.1f} GB")


# ── Prompts ─────────────────────────────────────────────────────────────────────
def qwen_token_count(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False).input_ids)


def filler_matching_qwen(tok, target_tokens: int) -> tuple:
    """Same rule as Phase 1: shortest word prefix of the filler whose token count is closest to the target."""
    words = ec.FILLER_WORDS

    def tokens_for(k):
        return qwen_token_count(tok, " ".join(words[:k]))

    if tokens_for(len(words)) < target_tokens:
        raise ValueError(f"Filler too short: need {target_tokens} tokens, have {tokens_for(len(words))}.")
    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi) // 2
        if tokens_for(mid) >= target_tokens:
            hi = mid
        else:
            lo = mid + 1
    k = lo
    if k > 1 and abs(tokens_for(k - 1) - target_tokens) <= abs(tokens_for(k) - target_tokens):
        k -= 1
    return " ".join(words[:k]), k, tokens_for(k)


def build_prompts(query: str, filler: str) -> dict:
    """Phase 1 blocks (N, Q, F) joined with a single newline, for either list length."""
    n, q = query.rsplit("\n", 1)
    if q != TASK["question"] or not n.startswith(NAMES_HEADER) or len(list_names(query)) != TASK["keep"]:
        raise ValueError(f"Unexpected NameIndex format: {query[:80]!r} ... {query[-40:]!r}")
    blocks = {"N": n, "Q": q, "F": filler}
    prompts = {cid: "\n".join(blocks[c] for c in pattern) for cid, pattern in CONDITIONS.items()}
    assert prompts["C0"] == query
    assert prompts["C2"] == build_repetition_prompt(query)  # the frozen Part 1 repetition rule
    if TASK["keep"] == 50:
        assert prompts == ec.build_prompts(query, filler)  # identical to the Phase 1 prompt builder
    return prompts


def prepare(tok, samples: list) -> list:
    name_vocab = set()
    for s in load_nameindex(n_samples=N_QUESTIONS):
        name_vocab |= {w.lower() for w in re.findall(r"[A-Za-z]+", s["question"].split("\n")[1])}
    ec.check_filler(name_vocab)
    prepared = []
    for i, s in enumerate(samples):
        query_tokens = qwen_token_count(tok, s["question"])
        filler, filler_words, filler_tokens = filler_matching_qwen(tok, query_tokens)
        prepared.append({
            "question_id": i,
            "correct_answer": s["answer"],
            "query_tokens": query_tokens,
            "filler_words": filler_words,
            "filler_tokens": filler_tokens,
            "prompts": build_prompts(s["question"], filler),
        })
    return prepared


# ── Files ───────────────────────────────────────────────────────────────────────
def results_path(tag: str) -> Path:
    return RESULTS_DIR / f"{file_prefix()}{tag}_results.json"


def load_results(tag: str) -> list:
    path = results_path(tag)
    return json.loads(path.read_text()) if path.exists() else []


def save_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def run_info(gen_config, device) -> dict:
    return {
        "model": MODEL_NAME, "model_dir": str(MODEL_DIR), "device": device, "dtype": "float32",
        "attn_implementation": "eager", "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "generation": {"do_sample": gen_config.do_sample, "num_beams": gen_config.num_beams,
                       "max_new_tokens": gen_config.max_new_tokens,
                       "repetition_penalty": gen_config.repetition_penalty},
        "system_prompt": SYSTEM_PROMPT, "prompt_format": PROMPT_FORMAT_NOTE,
        "task": {"names": TASK["keep"], "position": TASK["position"], "question": TASK["question"]},
    }


# ── Running ─────────────────────────────────────────────────────────────────────
def run(tok, model, gen_config, device, prepared: list, dup_ids: list, tag: str, conditions: list) -> list:
    results = load_results(tag)
    done = {r["question_id"] for r in results}
    if done:
        print(f"Resuming: {len(done)} questions already saved in {results_path(tag).name}.")
    start = time.time()
    n_new = 0
    for p in prepared:
        if p["question_id"] in done:
            continue
        print(f"  Question {p['question_id'] + 1}/{len(prepared)}:", end=" ", flush=True)
        record = {
            "question_id": p["question_id"],
            "correct_answer": p["correct_answer"],
            "duplicate_target": p["question_id"] in dup_ids,
            "query_tokens": p["query_tokens"],
            "filler_words": p["filler_words"],
            "filler_tokens": p["filler_tokens"],
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "conditions": {},
        }
        for cid in conditions:
            g = generate(tok, model, gen_config, device, p["prompts"][cid])
            answer = extract_nameindex_answer(g["raw"])
            correct = check_answer(answer, p["correct_answer"], is_nameindex=True)
            record["conditions"][cid] = {"answer": answer, "correct": correct, **g}
            print(f"{cid}{'✓' if correct else '✗'}", end=" ", flush=True)
        n_new += 1
        rate = (time.time() - start) / n_new
        print(f"(answer '{p['correct_answer']}', {rate:.1f} s/question)")
        results.append(record)
        save_json(results_path(tag), results)
    return results


def determinism_check(tok, model, gen_config, device, prepared: list):
    print(f"\nDeterminism check: C0 twice on the first {len(prepared)} questions.")
    runs = []
    for r in range(2):
        runs.append([generate(tok, model, gen_config, device, p["prompts"]["C0"])["new_token_ids"]
                     for p in prepared])
        print(f"  pass {r + 1} done")
    mismatches = [p["question_id"] for p, a, b in zip(prepared, *runs) if a != b]
    report = {"n": len(prepared), "mismatched_question_ids": mismatches, "identical": not mismatches,
              **run_info(gen_config, device)}
    save_json(RESULTS_DIR / f"{file_prefix()}_determinism.json", report)
    print(f"  {'IDENTICAL' if not mismatches else 'MISMATCH'}: "
          f"{len(prepared) - len(mismatches)}/{len(prepared)} generations identical (token by token).")


# ── Analysis ────────────────────────────────────────────────────────────────────
def answer_positions(results: list, cid: str) -> list:
    """List position of each answer (closest occurrence to the target), or None if it is not a list name."""
    prompts = json.loads((RESULTS_DIR / f"{file_prefix()}{results_tag_for_prompts}_prompts.json").read_text())
    names_by_q = {p["question_id"]: list_names(p["prompts"]["C0"]) for p in prompts}
    out = []
    for r in results:
        names = names_by_q[r["question_id"]]
        a = r["conditions"][cid]["answer"].lower()
        pos = [i + 1 for i, n in enumerate(names) if n.lower() == a]
        out.append(min(pos, key=lambda x: abs(x - TASK["position"])) if pos else None)
    return out


results_tag_for_prompts = ""  # set in main(); the prompts file shares the results file's tag


def position_line(results: list, cid: str) -> str:
    pos = answer_positions(results, cid)
    listed = [x for x in pos if x is not None]
    near = sum(abs(x - TASK["position"]) <= 2 for x in listed)
    return (f"{cid}: {len(listed)}/{len(pos)} answers are list names; "
            f"{near} within 2 places of position {TASK['position']}")


def screen_report(results: list, tag: str):
    n = len(results)
    if n == 0:
        print("No screen results.")
        return
    c0 = [r["conditions"]["C0"]["correct"] for r in results]
    c2 = [r["conditions"]["C2"]["correct"] for r in results]
    t = ec.mcnemar_pair(c2, c0)
    print(f"\n══ Screen: {MODEL_NAME}, {TASK['keep']} names, position {TASK['position']}, "
          f"C0 and C2 on {n} questions ══")
    print(f"C0 NQ    {sum(c0):>3}/{n} ({sum(c0) / n:6.1%})")
    print(f"C2 NQNQ  {sum(c2):>3}/{n} ({sum(c2) / n:6.1%})")
    print(f"C2 only correct {t['a_only_correct']}, C0 only correct {t['b_only_correct']}, "
          f"exact McNemar p = {t['p_raw']:.4g}")
    print(position_line(results, "C0"))
    print(position_line(results, "C2"))
    print("This is a screen to decide whether the full run is worth doing, not the Phase 2 decision.")
    save_json(RESULTS_DIR / f"{file_prefix()}{tag}_summary.json",
              {"n_questions": n, "task": TASK, "C0_correct": sum(c0), "C2_correct": sum(c2), "mcnemar": t})


def accuracy_table(results: list, label: str) -> dict:
    n = len(results)
    print(f"\n{label}: {n} questions")
    print(f"{'ID':<4}{'prompt':<7}{'accuracy':>16}{'NONE':>6}{'BLOCKED':>9}{'hit 30-token cap':>18}")
    table = {}
    for cid, pattern in CONDITIONS.items():
        cs = [r["conditions"][cid] for r in results]
        k = sum(c["correct"] for c in cs)
        table[cid] = {"prompt": pattern, "correct": k, "n": n, "accuracy": k / n,
                      "none": sum(c["answer"] == "NONE" for c in cs),
                      "blocked": sum(c["raw"] == "BLOCKED" for c in cs),
                      "hit_token_cap": sum(not c["stopped_at_eos"] for c in cs)}
        t = table[cid]
        print(f"{cid:<4}{pattern:<7}{k:>6}/{n} ({k / n:6.1%}){t['none']:>6}{t['blocked']:>9}{t['hit_token_cap']:>18}")
    return table


def analyze(results: list, dup_ids: list, tag: str, info: dict | None = None) -> dict:
    from statsmodels.stats.multitest import multipletests

    results = sorted((r for r in results if len(r["conditions"]) == len(CONDITIONS)),
                     key=lambda r: r["question_id"])
    n = len(results)
    if n == 0:
        print("No complete results to analyze.")
        return {}
    correct = {cid: [r["conditions"][cid]["correct"] for r in results] for cid in CONDITIONS}

    print(f"\n══ Phase 2: {MODEL_NAME}, greedy, NameIndex, {TASK['keep']} names, "
          f"position {TASK['position']} ══")
    table = accuracy_table(results, "All questions")
    part1 = [r for r in results if r["question_id"] < N_PART1]
    part1_label = (f"Part 1 questions only (ids 0-{N_PART1 - 1})" if TASK["keep"] == 50
                   else f"First {N_PART1} questions (cut from the Part 1 lists)")
    table_part1 = accuracy_table(part1, part1_label) if part1 and n > len(part1) else None

    # Main test: C2 vs C0 (one planned test, no correction)
    main = dict(a="C2", b="C0", **ec.mcnemar_pair(correct["C2"], correct["C0"]))
    main["gain"] = table["C2"]["accuracy"] - table["C0"]["accuracy"]
    # Compare whole questions, not floats: 18/300 - 3/300 is 0.04999... in floating point.
    main["gain_questions"] = table["C2"]["correct"] - table["C0"]["correct"]
    main["min_gain_questions"] = math.ceil(round(MIN_GAIN * n, 9))
    main["clear_gain"] = main["p_raw"] < ALPHA and main["gain_questions"] >= main["min_gain_questions"]
    print(f"\nMain test, C2 NQNQ vs C0 NQ (exact McNemar, two-sided): gain {main['gain']:+.1%}, "
          f"C2 only {main['a_only_correct']}, C0 only {main['b_only_correct']}, p = {main['p_raw']:.4g}")
    print(f"Stop rule (p < {ALPHA} and gain >= {MIN_GAIN:.0%} = {main['min_gain_questions']} questions; "
          f"gain here {main['gain_questions']} questions): "
          f"{'CLEAR GAIN, Phase 3 can use this model' if main['clear_gain'] else 'NO CLEAR GAIN, stop / try another model'}")
    if n < N_QUESTIONS:
        print(f"  (only {n} questions: smoke-test numbers, not a decision)")

    # Secondary: the Phase 1 family of 13 comparisons, Holm-corrected
    tests = [dict(a=a, b=b, **ec.mcnemar_pair(correct[a], correct[b])) for a, b in ec.comparisons()]
    reject, p_holm, _, _ = multipletests([t["p_raw"] for t in tests], alpha=ALPHA, method="holm")
    print(f"\nSecondary: McNemar (exact, two-sided), Holm across {len(tests)} comparisons, alpha = {ALPHA}")
    print(f"{'comparison':<22}{'diff':>8}{'a only':>8}{'b only':>8}{'p raw':>10}{'p Holm':>10}  sig")
    for t, ph, rj in zip(tests, p_holm, reject):
        t["p_holm"], t["significant_holm"] = float(ph), bool(rj)
        t["accuracy_diff"] = table[t["a"]]["accuracy"] - table[t["b"]]["accuracy"]
        label = f"{t['a']} {CONDITIONS[t['a']]} vs {t['b']} {CONDITIONS[t['b']]}"
        print(f"{label:<22}{t['accuracy_diff']:>+8.1%}{t['a_only_correct']:>8}{t['b_only_correct']:>8}"
              f"{t['p_raw']:>10.4f}{t['p_holm']:>10.4f}  {'*' if rj else ''}")

    print("\nWhere the answers come from:")
    for cid in CONDITIONS:
        print("  " + position_line(results, cid))

    dup_in_run = [i for i in dup_ids if i <= max(r["question_id"] for r in results)]
    print(f"\nQuestions where the target name appears more than once (Ambiguity #14): {dup_in_run}")

    summary = {"n_questions": n, "task": TASK, "alpha": ALPHA, "min_gain": MIN_GAIN, "run_info": info,
               "conditions": table, "conditions_part1_questions": table_part1,
               "main_test": main, "secondary_comparisons": tests,
               "duplicate_target_question_ids": dup_in_run}
    out = RESULTS_DIR / f"{file_prefix()}{tag}_summary.json"
    save_json(out, summary)
    print(f"Saved {out}")
    return summary


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    global results_tag_for_prompts
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=N_QUESTIONS, help="number of questions (smoke test if < 300)")
    parser.add_argument("--screen", action="store_true", help=f"C0 and C2 only on the first {SCREEN_N} questions")
    parser.add_argument("--determinism-check", action="store_true", help=f"C0 twice on {DETERMINISM_N} questions")
    parser.add_argument("--analyze", action="store_true", help="statistics only, from saved results")
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen1.5b", help="which local model")
    parser.add_argument("--names", type=int, choices=sorted(TASKS), default=50, help="list length (Ambiguity #22)")
    args = parser.parse_args()
    select(args.model, args.names)

    if args.screen:
        limit, tag, conditions = SCREEN_N, f"_screen{SCREEN_N}", SCREEN_CONDITIONS
    else:
        limit = max(1, min(args.limit, N_QUESTIONS))
        tag, conditions = ("" if limit == N_QUESTIONS else f"_smoke{limit}"), list(CONDITIONS)
    results_tag_for_prompts = tag
    samples = load_questions(limit)
    dup_ids = duplicate_target_ids(samples)

    if args.analyze:
        if args.screen:
            screen_report(load_results(tag), tag)
        else:
            analyze(load_results(tag), dup_ids, tag)
        return

    print(f"=== PART 2 PHASE 2: {MODEL_NAME} (local, greedy), {TASK['keep']} names, "
          f"\"{TASK['question']}\" ===")
    t0 = time.time()
    tok, model, gen_config, device = load_model(MODEL_DIR)
    info = run_info(gen_config, device)
    print(f"Loaded in {time.time() - t0:.0f} s on {device}: float32, eager attention, "
          f"torch {info['torch']}, transformers {info['transformers']}")
    print(mps_memory_line(device, "after loading"))

    if args.determinism_check:
        prepared = prepare(tok, load_questions(DETERMINISM_N))
        determinism_check(tok, model, gen_config, device, prepared)
        return

    prepared = prepare(tok, samples)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(RESULTS_DIR / f"{file_prefix()}{tag}_prompts.json", prepared)
    diffs = [p["filler_tokens"] - p["query_tokens"] for p in prepared]
    print(f"Prepared {limit} questions x {len(conditions)} conditions. "
          f"Filler match (filler - query, Qwen tokens): min {min(diffs):+d}, max {max(diffs):+d}")
    print(f"Duplicate-target questions in this set (Ambiguity #14): {dup_ids}")
    print("\nExact model input for question 0, C0 (chat template applied):")
    print(tok.decode(chat_input_ids(tok, prepared[0]["prompts"]["C0"])[0]))

    print(f"\nRunning {limit * len(conditions)} generations (minus any already saved)...")
    results = run(tok, model, gen_config, device, prepared, dup_ids, tag, conditions)
    print(mps_memory_line(device, "after generation"))
    if args.screen:
        screen_report(results, tag)
    else:
        analyze(results, dup_ids, tag, info)
    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
