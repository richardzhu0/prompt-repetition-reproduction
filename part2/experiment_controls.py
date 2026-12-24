"""
Part 2, Phase 1: behavioural controls on gemini-3.6-flash (NameIndex, same 75 questions).

Blocks:
  N = name-list block   "Here's a list of names:\n<50 names>"
  Q = question          "What's the 25th name?"
  F = neutral filler, matched by the API token counter to one copy of the query (N + Q)
Blocks are joined with a single "\n", as in Part 1 (Ambiguity #2).

  C0  NQ    baseline (exactly the Part 1 prompt)
  C1  QN    question first, 1x
  C2  NQNQ  repetition (exactly the Part 1 repetition prompt)
  C3  QNQN  question first, repeated
  C4  NQF   query + filler
  C5  FNQ   filler + query
  C6  NQQ   repeat the question only
  C7  NQN   repeat the name list only

Same model, system prompt, max tokens, temperature and answer extraction as Part 1.

Two thinking settings (Ambiguity #18):
  --thinking default   as-is: every call goes through the frozen experiment.call_model(), which sets no
                       thinking config, so gemini-3.6-flash thinks at its default level ("medium"),
                       capped by max_output_tokens = 200. Matches Part 1 exactly.
  --thinking minimal   call_model_minimal() below: the same request as call_model() plus
                       thinking_level = MINIMAL ("near-off" in Google's docs, not zero). Closest to the
                       paper's non-reasoning setting. Results go to files ending in "_minimal".

This file lives in part2/ and imports the frozen Phase 3 experiment.py from experimentsOriginal/.

Run from the part2/ folder with the Python PyCharm uses for this project (python3.13):
  python3.13 experiment_controls.py --dry-run     no generation calls: builds prompts, counts tokens, saves them
  python3.13 experiment_controls.py --limit 2     smoke test: 2 questions x 8 conditions = 16 calls, separate file
  python3.13 experiment_controls.py               full run: 75 x 8 = 600 calls, resumable if interrupted
  python3.13 experiment_controls.py --analyze     statistics only, from the saved results file
Add --thinking minimal to any of these for the minimal-thinking run (default: --thinking default).
"""
import os
import re
import sys
import json
import time
import hashlib
import inspect
import argparse
import datetime
from pathlib import Path

# The frozen Part 1 code lives in experimentsOriginal/; make it importable from part2/.
PART1_CODE_DIR = Path(__file__).resolve().parent.parent / "experimentsOriginal"
sys.path.insert(0, str(PART1_CODE_DIR))

import experiment
from experiment import (
    load_nameindex, extract_nameindex_answer, check_answer, call_model,
    build_repetition_prompt,
)
from google.genai import types

MODEL = "gemini-3.6-flash"
experiment.MODEL = MODEL

N_QUESTIONS = 75
QUESTION_TEXT = "What's the 25th name?"
ALPHA = 0.1  # same threshold as the paper and Part 1 (applied to Holm-corrected p)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TOKEN_CACHE_PATH = RESULTS_DIR / f"token_cache_{MODEL}.json"

# Paid-tier Standard prices for gemini-3.6-flash, USD per 1M tokens (ai.google.dev/gemini-api/docs/pricing,
# checked 2026-12-11). Output price includes thinking tokens. Prices double on 2027-01-01.
PRICE_CHANGE_DATE = datetime.date(2027, 1, 1)
PRICES_BEFORE = {"input": 0.75, "output": 3.75}
PRICES_AFTER = {"input": 1.50, "output": 7.50}

# Part 1 noise floor: three baseline runs of the same 75 prompts on gemini-3.6-flash (Ambiguity #12)
PART1_BASELINE_RUNS = [54, 50, 51]
PART1_REPETITION_RUNS = [73, 74, 73]

CONDITIONS = {
    "C0": "NQ",
    "C1": "QN",
    "C2": "NQNQ",
    "C3": "QNQN",
    "C4": "NQF",
    "C5": "FNQ",
    "C6": "NQQ",
    "C7": "NQN",
}

# Neutral filler: weather and the water cycle. No people's names, no digits, no counting or
# ordering words. check_filler() enforces this before anything runs.
FILLER_TEXT = """Clouds form when warm air rises and cools. As the air climbs, the water vapour it carries condenses onto tiny particles of dust, salt and smoke, and these droplets gather into the soft shapes we see drifting overhead. Some clouds are thin and wispy, stretched across the sky by strong winds at high altitude. Others are thick and heavy, piling upward on summer afternoons until their tops flatten against the stable air above. The colour of a cloud depends on how much light passes through it. Thin clouds look bright because sunlight scatters evenly through them, while dense clouds look grey or dark because little light reaches their base.

Rain begins when droplets inside a cloud collide and merge. A droplet that grows large enough can no longer be held up by rising air, so it falls. In colder clouds, ice crystals grow at the expense of nearby droplets, and these crystals may melt on the way down or reach the ground as snow. Drizzle comes from shallow clouds with small drops, while heavy showers come from tall clouds with strong updrafts. The smell that often follows a summer storm comes partly from oils released by plants and partly from compounds stirred up from dry soil.

Water that reaches the ground takes many paths. Some soaks into the soil and is drawn up by roots. Some runs across the surface into streams, which join rivers, which carry the water back toward the sea. Some sinks deep into the earth and moves slowly through cracks and pores in rock, sometimes for centuries, before it emerges again at a spring. Lakes and wetlands act as resting places along the way, holding water through dry seasons and releasing it gradually.

Sunlight drives the whole cycle. It warms the surface of oceans, lakes and leaves, and water escapes into the air as vapour. Plants add to this by releasing moisture through small pores on their leaves, a process that can cool a forest noticeably on a hot day. Winds then carry the moist air across land and sea, sometimes over great distances, until it rises again over mountains or along the edge of a cooler air mass. There it cools, condenses and forms new clouds, and the cycle continues.

Weather forecasters study these movements closely. They watch how pressure changes across a region, how temperature shifts with height, and how much moisture the air holds. Satellites photograph cloud patterns from above, and radar reveals where rain is falling and how fast it moves. Even with these tools, the atmosphere remains difficult to predict far ahead, because small differences in early conditions can grow into large differences later on.

Gardeners and farmers pay attention to the same signs in simpler ways. A ring around the moon, a sudden drop in wind, or the scent of damp earth can hint that rain is coming. Swallows flying low over a field may be chasing insects that have sunk closer to the ground in humid air. These old observations are not always reliable, but many of them reflect real changes in the air that people noticed long before instruments could measure them.

Fog is simply a cloud that touches the ground. It often forms on clear, calm nights when the land cools quickly and the air just above it chills until its moisture condenses. By mid morning the sun usually warms the ground again, and the fog thins and lifts away."""
FILLER_WORDS = FILLER_TEXT.split()  # filler is used as a single paragraph, cut at a word boundary

COUNTING_WORDS = {
    "first", "second", "third", "fourth", "fifth", "last", "next", "previous", "count", "counting",
    "counted", "number", "numbers", "list", "lists", "index", "order", "position", "sequence", "name",
    "names", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twenty",
    "fifty", "hundred", "dozen", "single", "double", "pair", "half",
}


# ── Token-usage capture ─────────────────────────────────────────────────────────
# experiment.call_model() returns only (text, latency). To log token usage without changing it,
# wrap the client's generate_content so the last response's usage_metadata is recorded.
_LAST_USAGE = {}
_original_generate = experiment.client.models.generate_content


def _generate_and_record(*args, **kwargs):
    response = _original_generate(*args, **kwargs)
    usage = getattr(response, "usage_metadata", None)
    _LAST_USAGE.clear()
    if usage is not None:
        _LAST_USAGE.update(
            prompt=usage.prompt_token_count,
            output=usage.candidates_token_count,
            thoughts=usage.thoughts_token_count,
            total=usage.total_token_count,
        )
    return response


experiment.client.models.generate_content = _generate_and_record


# ── Minimal-thinking call ───────────────────────────────────────────────────────
# A copy of the frozen experiment.call_model() for NameIndex (same system prompt, temperature,
# max_output_tokens, retries and BLOCKED/ERROR handling), with one addition: thinking_level = MINIMAL.
# call_model() cannot take a thinking setting and experiment.py is frozen, so it is repeated here.
NAMEINDEX_SYSTEM = "Output only the name. No explanation, no punctuation, no list number, no position, just the name."
NAMEINDEX_MAX_TOKENS = 200
# Guard: stop if the frozen call_model() ever differs from these copied settings.
_frozen_source = inspect.getsource(experiment.call_model)
assert f'"{NAMEINDEX_SYSTEM}"' in _frozen_source and "200 if is_nameindex" in _frozen_source \
    and "temperature=0" in _frozen_source, "call_model_minimal() no longer matches experiment.call_model()"


def call_model_minimal(prompt: str) -> tuple:
    for attempt in range(3):
        try:
            start = time.time()
            response = experiment.client.models.generate_content(  # patched above, so usage is recorded
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=NAMEINDEX_MAX_TOKENS,
                    system_instruction=NAMEINDEX_SYSTEM,
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
                )
            )
            latency = time.time() - start
            try:
                text = response.text.strip()
                if not text:
                    text = "BLOCKED"
            except Exception:
                text = "BLOCKED"
            return text, latency
        except Exception:
            time.sleep(5)
    return "ERROR", 0.0


def generate(prompt: str, thinking: str) -> tuple:
    if thinking == "minimal":
        return call_model_minimal(prompt)
    return call_model(prompt, is_nameindex=True)


# ── Token counting (cached on disk so re-runs make no extra count calls) ─────────
_token_cache = None


def _load_token_cache() -> dict:
    global _token_cache
    if _token_cache is None:
        _token_cache = json.loads(TOKEN_CACHE_PATH.read_text()) if TOKEN_CACHE_PATH.exists() else {}
    return _token_cache


def count_tokens(text: str) -> int:
    cache = _load_token_cache()
    key = hashlib.sha1(f"{MODEL}\n{text}".encode()).hexdigest()
    if key not in cache:
        for attempt in range(3):
            try:
                cache[key] = experiment.client.models.count_tokens(model=MODEL, contents=text).total_tokens
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        TOKEN_CACHE_PATH.write_text(json.dumps(cache))
    return cache[key]


# ── Filler ──────────────────────────────────────────────────────────────────────
def check_filler(name_vocabulary: set):
    if re.search(r"\d", FILLER_TEXT):
        raise ValueError("Filler contains a digit.")
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", FILLER_TEXT)}
    clashes = words & (name_vocabulary | COUNTING_WORDS)
    if clashes:
        raise ValueError(f"Filler contains name or counting words: {sorted(clashes)}")


def filler_matching(target_tokens: int) -> tuple:
    """Shortest word prefix of the filler whose token count is closest to target_tokens."""
    def tokens_for(k):
        return count_tokens(" ".join(FILLER_WORDS[:k]))

    if tokens_for(len(FILLER_WORDS)) < target_tokens:
        raise ValueError(f"Filler too short: need {target_tokens} tokens, have {tokens_for(len(FILLER_WORDS))}.")
    lo, hi = 1, len(FILLER_WORDS)
    while lo < hi:  # smallest k with tokens_for(k) >= target
        mid = (lo + hi) // 2
        if tokens_for(mid) >= target_tokens:
            hi = mid
        else:
            lo = mid + 1
    k = lo
    if k > 1 and abs(tokens_for(k - 1) - target_tokens) <= abs(tokens_for(k) - target_tokens):
        k -= 1
    return " ".join(FILLER_WORDS[:k]), k, tokens_for(k)


# ── Prompt building ─────────────────────────────────────────────────────────────
def split_query(query: str) -> tuple:
    names_block, question = query.rsplit("\n", 1)
    if question != QUESTION_TEXT or not names_block.startswith("Here's a list of names:\n"):
        raise ValueError(f"Unexpected NameIndex format: {query[:80]!r} ... {query[-40:]!r}")
    return names_block, question


def build_prompts(query: str, filler: str) -> dict:
    n, q = split_query(query)
    blocks = {"N": n, "Q": q, "F": filler}
    prompts = {cid: "\n".join(blocks[c] for c in pattern) for cid, pattern in CONDITIONS.items()}
    # C0 and C2 must be byte-identical to the Part 1 prompts
    assert prompts["C0"] == query
    assert prompts["C2"] == build_repetition_prompt(query)
    return prompts


def duplicate_target_ids(samples: list) -> list:
    ids = []
    for i, s in enumerate(samples):
        names = split_query(s["question"])[0].split("\n", 1)[1].split(", ")
        if names.count(s["answer"]) > 1:
            ids.append(i)
    return ids


def prepare(samples: list) -> list:
    """Build all prompts. Uses the token counter (cached)."""
    name_vocab = set()
    for s in load_nameindex(n_samples=300):
        name_vocab |= {w.lower() for w in re.findall(r"[A-Za-z]+", s["question"].split("\n")[1])}
    check_filler(name_vocab)

    prepared = []
    for i, s in enumerate(samples):
        query_tokens = count_tokens(s["question"])
        filler, filler_words, filler_tokens = filler_matching(query_tokens)
        prepared.append({
            "question_id": i,
            "correct_answer": s["answer"],
            "query_tokens": query_tokens,
            "filler_words": filler_words,
            "filler_tokens": filler_tokens,
            "prompts": build_prompts(s["question"], filler),
        })
        print(f"  prepared question {i + 1}/{len(samples)}: query {query_tokens} tokens, "
              f"filler {filler_words} words / {filler_tokens} tokens", flush=True)
    return prepared


def save_prompt_files(prepared: list, tag: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"ni_controls{tag}_prompts.json").write_text(json.dumps(prepared, indent=2, ensure_ascii=False))
    lines = [
        f"Filler log for experiment_controls.py ({MODEL})",
        "Source text (used as one paragraph, cut at a word boundary to match the query's token count):",
        "",
        FILLER_TEXT,
        "",
        "question_id\tquery_tokens\tfiller_words\tfiller_tokens\tdifference",
    ]
    for p in prepared:
        lines.append(f"{p['question_id']}\t{p['query_tokens']}\t{p['filler_words']}\t{p['filler_tokens']}\t"
                     f"{p['filler_tokens'] - p['query_tokens']:+d}")
    (RESULTS_DIR / f"ni_controls{tag}_filler_log.txt").write_text("\n".join(lines) + "\n")


def show_example(p: dict):
    print("\nExample prompts for question 0 (name list and filler abbreviated here; full text in the prompts file):")
    names_block = split_query(p["prompts"]["C0"])[0]
    filler = " ".join(FILLER_WORDS[:p["filler_words"]])
    for cid, prompt in p["prompts"].items():
        shown = prompt.replace(names_block, "Here's a list of names:\n<50 names>")
        shown = shown.replace(filler, f"<filler: {p['filler_words']} words, {p['filler_tokens']} tokens>")
        print(f"\n--- {cid} {CONDITIONS[cid]} ---\n{shown}")


def estimate_input_tokens(prepared: list) -> int:
    q_tokens = count_tokens(QUESTION_TEXT)
    total = 0
    for p in prepared:
        t, f = p["query_tokens"], p["filler_tokens"]
        n = t - q_tokens
        total += t + t + 2 * t + 2 * t + (t + f) + (f + t) + (t + q_tokens) + (t + n)
    return total


# ── Running ─────────────────────────────────────────────────────────────────────
def results_path(tag: str) -> Path:
    return RESULTS_DIR / f"ni_controls{tag}_results.json"


def load_results(tag: str) -> list:
    path = results_path(tag)
    return json.loads(path.read_text()) if path.exists() else []


def save_results(results: list, tag: str):
    path = results_path(tag)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    tmp.replace(path)


def run(prepared: list, dup_ids: list, tag: str, thinking: str) -> list:
    results = load_results(tag)
    done = {r["question_id"] for r in results}
    if done:
        print(f"Resuming: {len(done)} questions already saved in {results_path(tag).name}.")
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
            "thinking": thinking,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "conditions": {},
        }
        # All 8 conditions for one question are run back to back, so any drift over the day
        # affects every condition equally.
        for cid, prompt in p["prompts"].items():
            _LAST_USAGE.clear()
            raw, _latency = generate(prompt, thinking)  # latency ignored (VPN, Ambiguity #10)
            answer = extract_nameindex_answer(raw)
            correct = check_answer(answer, p["correct_answer"], is_nameindex=True)
            record["conditions"][cid] = {
                "raw": raw,
                "answer": answer,
                "correct": correct,
                "usage": dict(_LAST_USAGE) or None,
            }
            print(f"{cid}{'✓' if correct else '✗'}", end=" ", flush=True)
        print(f"(answer '{p['correct_answer']}')")
        results.append(record)
        save_results(results, tag)
    return results


# ── Analysis ────────────────────────────────────────────────────────────────────
def mcnemar_pair(a: list, b: list) -> dict:
    from statsmodels.stats.contingency_tables import mcnemar
    both = sum(x and y for x, y in zip(a, b))
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    neither = sum(not x and not y for x, y in zip(a, b))
    p = mcnemar([[both, a_only], [b_only, neither]], exact=True).pvalue
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_raw": float(p)}


def comparisons() -> list:
    pairs = [(cid, "C0") for cid in CONDITIONS if cid != "C0"]
    pairs += [(cid, "C2") for cid in CONDITIONS if cid not in ("C0", "C2")]  # C2 vs C0 already counted
    return pairs


def usage_cost(results: list) -> dict:
    totals = {"calls": 0, "calls_with_usage": 0, "prompt": 0, "output": 0, "thoughts": 0}
    for r in results:
        for c in r["conditions"].values():
            totals["calls"] += 1
            u = c.get("usage")
            if u:
                totals["calls_with_usage"] += 1
                totals["prompt"] += u.get("prompt") or 0
                totals["output"] += u.get("output") or 0
                totals["thoughts"] += u.get("thoughts") or 0
    prices = PRICES_BEFORE if datetime.date.today() < PRICE_CHANGE_DATE else PRICES_AFTER
    totals["usd"] = (totals["prompt"] * prices["input"]
                     + (totals["output"] + totals["thoughts"]) * prices["output"]) / 1e6
    totals["prices_used"] = prices
    return totals


def analyze(results: list, dup_ids: list, tag: str, thinking: str) -> dict:
    from statsmodels.stats.multitest import multipletests

    results = sorted((r for r in results if len(r["conditions"]) == len(CONDITIONS)),
                     key=lambda r: r["question_id"])
    n = len(results)
    if n == 0:
        print("No complete results to analyze.")
        return {}
    correct = {cid: [r["conditions"][cid]["correct"] for r in results] for cid in CONDITIONS}

    print(f"\n══ Phase 1 controls: {MODEL}, thinking {thinking}, NameIndex, {n} questions ══\n")
    print(f"{'ID':<4}{'prompt':<7}{'accuracy':>16}{'NONE':>6}{'ERROR':>7}{'BLOCKED':>9}")
    per_condition = {}
    for cid, pattern in CONDITIONS.items():
        k = sum(correct[cid])
        answers = [r["conditions"][cid]["answer"] for r in results]
        raws = [r["conditions"][cid]["raw"] for r in results]
        per_condition[cid] = {
            "prompt": pattern, "correct": k, "n": n, "accuracy": k / n,
            "none": answers.count("NONE"), "error": raws.count("ERROR"), "blocked": raws.count("BLOCKED"),
        }
        pc = per_condition[cid]
        print(f"{cid:<4}{pattern:<7}{k:>6}/{n} ({k / n:6.1%}){pc['none']:>6}{pc['error']:>7}{pc['blocked']:>9}")

    print(f"\nNoise floor (Part 1, same 75 prompts, 3 runs, default thinking): baseline {PART1_BASELINE_RUNS} "
          f"correct, repetition {PART1_REPETITION_RUNS} correct.")
    if thinking == "minimal":
        print("  Those runs used default thinking, so this floor is only a rough guide for the minimal run.")

    pairs = comparisons()
    tests = [dict(a=a, b=b, **mcnemar_pair(correct[a], correct[b])) for a, b in pairs]
    reject, p_holm, _, _ = multipletests([t["p_raw"] for t in tests], alpha=ALPHA, method="holm")
    print(f"\nMcNemar (exact, two-sided), Holm correction across {len(tests)} comparisons, alpha = {ALPHA}")
    print(f"{'comparison':<22}{'diff':>8}{'a only':>8}{'b only':>8}{'p raw':>10}{'p Holm':>10}  sig")
    for t, ph, rj in zip(tests, p_holm, reject):
        t["p_holm"] = float(ph)
        t["significant_holm"] = bool(rj)
        t["accuracy_diff"] = per_condition[t["a"]]["accuracy"] - per_condition[t["b"]]["accuracy"]
        label = f"{t['a']} {CONDITIONS[t['a']]} vs {t['b']} {CONDITIONS[t['b']]}"
        print(f"{label:<22}{t['accuracy_diff']:>+8.1%}{t['a_only_correct']:>8}{t['b_only_correct']:>8}"
              f"{t['p_raw']:>10.4f}{t['p_holm']:>10.4f}  {'*' if rj else ''}")

    dup_in_run = [i for i in dup_ids if i < (max(r["question_id"] for r in results) + 1)]
    print(f"\nQuestions where the target name appears more than once in the list (Ambiguity #14): {dup_in_run}")

    cost = usage_cost(results)
    print(f"\nToken usage: {cost['calls_with_usage']}/{cost['calls']} calls reported usage. "
          f"Input {cost['prompt']:,}, output {cost['output']:,}, thinking {cost['thoughts']:,}.")
    print(f"Cost at ${cost['prices_used']['input']}/${cost['prices_used']['output']} per 1M tokens: "
          f"${cost['usd']:.2f} USD")

    print("""
How to read this (predictions if the causal-attention explanation is right):
  C1 QN   close to C2   supports it: putting the question first fixes the 'blind read' without repetition.
  C3 QNQN close to C1   supports it: once the question comes first, repetition has nothing left to fix.
                        C3 well above C1 means repetition helps for some other reason too.
  C4 NQF  close to C2   contradicts it: the gain comes from extra tokens, not from seeing the prompt twice.
  C5 FNQ                position control for C4; should be near C0 as well.
  C6 NQQ  near C0       the question already sees every name, so repeating it adds nothing.
  C7 NQN  near C2       the second name list can see the question; this is the part that needs a second look.
  Differences within the Part 1 noise floor (about 4 questions for the baseline) are not meaningful.""")

    summary = {
        "model": MODEL, "thinking": thinking, "n_questions": n, "alpha": ALPHA, "correction": "holm",
        "conditions": per_condition, "comparisons": tests,
        "duplicate_target_question_ids": dup_in_run, "usage": cost,
        "part1_noise_floor": {"baseline_correct": PART1_BASELINE_RUNS, "repetition_correct": PART1_REPETITION_RUNS},
    }
    (RESULTS_DIR / f"ni_controls{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {RESULTS_DIR / f'ni_controls{tag}_summary.json'}")
    return summary


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="build prompts and count tokens; no generation calls")
    parser.add_argument("--limit", type=int, default=N_QUESTIONS, help="number of questions (smoke test if < 75)")
    parser.add_argument("--analyze", action="store_true", help="statistics only, from saved results")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--thinking", choices=["default", "minimal"], default="default",
                        help="default = as-is, like Part 1; minimal = thinking_level MINIMAL (Ambiguity #18)")
    args = parser.parse_args()

    limit = max(1, min(args.limit, N_QUESTIONS))
    prompt_tag = "" if limit == N_QUESTIONS else f"_smoke{limit}"  # prompts are the same for both settings
    tag = prompt_tag + ("_minimal" if args.thinking == "minimal" else "")
    samples = load_nameindex(n_samples=N_QUESTIONS)[:limit]  # identical to the Part 1 questions
    dup_ids = duplicate_target_ids(samples)

    if args.analyze:
        analyze(load_results(tag), dup_ids, tag, args.thinking)
        return

    print(f"=== PART 2 PHASE 1: CONTROLS ({MODEL}, thinking {args.thinking}) ===\n")
    print(f"Preparing {limit} questions x {len(CONDITIONS)} conditions...")
    prepared = prepare(samples)
    save_prompt_files(prepared, prompt_tag)
    show_example(prepared[0])

    n_calls = limit * len(CONDITIONS) - len(load_results(tag)) * len(CONDITIONS)
    est_in = estimate_input_tokens(prepared)
    prices = PRICES_BEFORE if datetime.date.today() < PRICE_CHANGE_DATE else PRICES_AFTER
    diffs = [p["filler_tokens"] - p["query_tokens"] for p in prepared]
    print(f"\nFiller token match (filler - query): min {min(diffs):+d}, max {max(diffs):+d}")
    print(f"Generation calls still to make: {n_calls}")
    print(f"Estimated input tokens (all {limit * len(CONDITIONS)} calls, excluding the system prompt): {est_in:,} "
          f"= ${est_in * prices['input'] / 1e6:.2f} USD at ${prices['input']}/1M.")
    print("Output and thinking tokens are unknown until the smoke test; check its usage report.")
    print(f"Results file: {results_path(tag).name}")
    print(f"Prompts and filler log saved in {RESULTS_DIR}")

    if args.dry_run or n_calls == 0:
        if n_calls == 0:
            analyze(load_results(tag), dup_ids, tag, args.thinking)
        return

    if not args.yes:
        reply = input(f"\nMake {n_calls} generation calls to {MODEL} (thinking {args.thinking})? [y/N] ").strip().lower()
        if reply != "y":
            print("Stopped. No generation calls made.")
            return

    print(f"\nRunning {n_calls} calls...")
    results = run(prepared, dup_ids, tag, args.thinking)
    analyze(results, dup_ids, tag, args.thinking)
    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
