# Ambiguities Log

## Ambiguity #1 — McNemar test directionality
**Paper says:** "statistically significant win (p < 0.1)"
**Problem:** Doesn't say one-sided or two-sided.
**My decision:** Two-sided, because they count both wins and losses separately.

## Ambiguity #2 — Separator between repetitions
**Paper says:** template is <QUERY><QUERY>
**Problem:** Example in A.4 shows visual spacing between repetitions. Is it \n or \n\n or nothing?
**My decision:** Single newline \n between the two copies.

## Ambiguity #3 — How reasoning was disabled
**Paper says:** "asking the models not to reason"
**Problem:** No system prompt or instruction text given.
**My decision:** Add "Do not explain your reasoning." to system prompt, plus the answer format instruction shown in A.4.

## Ambiguity #4 — Answer extraction
**Paper says:** format is "The answer is <ANSWER>"
**Problem:** Models don't always comply. No fallback described.
**My decision:** Regex for "The answer is ([A-D])" first, then scan for last standalone A/B/C/D. Log fallback rate.

## Ambiguity #5 — Dataset splits and sample counts
**Paper says:** nothing about which split or how many samples.
**My decision:** Use test splits. Cap at 200 samples per benchmark to control cost.

## Ambiguity #6 — Options-first format
**Paper says:** answer options appear before the question in options-first condition.
**Problem:** Exact format not shown.
**My decision:** <OPTIONS>\n<QUESTION>

## Ambiguity #7 — Temperature
**Paper says:** nothing.
**My decision:** Temperature 0 (greedy decoding) for reproducibility.

## Ambiguity #8 — Paired observations
**Paper says:** uses McNemar test (which requires paired data).
**My decision:** Run each question through both baseline and repetition. Same question = one pair.

## Ambiguity #9: Model version changes
Paper used gemini-2.0-flash (Feb 2025). Model retired by August 2026. Reproduction uses gemini-2.5-flash, the current successor. This is itself a stress test of whether the effect persists across model generations.

## Ambiguity #10: Latency issues
Latency measurements unreliable due to VPN and geographic distance from API servers. 

## Ambiguity #11: Multiple comparisons inflation
The paper did not explicitly mention whether the tests were all done at once or considered independently. As a result, it's unsure whether running the Bonferroni correction would be appropriate.

---
# Part 2: Mechanism

## Ambiguity #12: Gemini is not deterministic at temperature 0
**Observation:** The three Part 1 runs of gemini-3.6-flash on the same 75 NameIndex prompts gave baseline 54, 50 and 51 correct (72.0%, 66.7%, 68.0%). 29 of 75 baseline answers changed between run 1 and run 2. Repetition was stable (73, 74, 73 correct; 3 answers changed).
**Problem:** A condition that differs from C0 by 3 or 4 questions is within run-to-run noise for the baseline.
**My decision:** Re-run C0 on the same day as the Phase 1 controls (as planned) and report the Part 1 three-run spread (50 to 54 correct) as the noise floor beside every Phase 1 result.

## Ambiguity #13: The original paper already has a padding control
**Paper says:** Padding = `<QUERY>` + "Ignore these periods (they are irrelevant) and answer the above question:" + periods to LEN(QUERY) (Appendix A.4). It "does not improve performance" (Section 2). Results appear only as bars in Figures 2 and 3, on Feb/Mar 2025 models, with no test statistics.
**Problem:** C4 (NQF: query + length-matched filler) overlaps with it. The paper's filler is periods with an explicit "ignore" instruction, matched by character count, so it is a weak control: periods are easy to skip and carry almost no content for the model to process.
**My decision:** Keep C4 as a stronger version (neutral prose, no "ignore" instruction, matched by the API token counter) and say in the write-up that it extends the paper's Padding control rather than being new.

## Ambiguity #14: Duplicate target names in NameIndex
**Observation:** `load_nameindex` samples names with replacement from 40 x 40 = 1,600 combinations. In 3 of the 75 questions the 25th name also appears elsewhere in the list (12 of the first 300). The neighbours (24th, 26th) never equal the target in the first 300.
**Problem:** Exact-match scoring cannot tell "found position 25" from "found the same name at another position" in those 3 questions.
**My decision:** Keep the Part 1 scoring unchanged so results stay comparable, and list those question ids in the Phase 1 output.

## Ambiguity #15: Exact wording of the reordered and partial prompts
**Problem:** The Part 1 prompt is one string. C1, C3, C6 and C7 need it split into parts, and the brief does not say how the parts are joined.
**My decision:** Split the Part 1 query at its last newline into N = "Here's a list of names:\n<50 names>" and Q = "What's the 25th name?". Every condition joins these blocks with a single "\n", as in Part 1 (Ambiguity #2). No words are added or reworded, so C1 (QN) reads "What's the 25th name?\nHere's a list of names:\n<50 names>" and ends on the list. C0 and C2 are checked to be byte-identical to the Part 1 prompts.

## Ambiguity #16: Building and matching the filler
**Problem:** The brief asks for neutral filler matched by the API token counter, but not what text, or what "matched" means exactly.
**My decision:** Use a fixed passage about weather and the water cycle, with no digits, no people's names and no counting words (checked in code against every name in the first 300 NameIndex lists). For each question, take the shortest word prefix whose `count_tokens` total is closest to the token count of one copy of the query (N + Q), so C4 (NQF) is about as long as C2 (NQNQ). The filler is used as one paragraph. Counting is done on the standalone text, so the full prompt can differ by a token or two at the joins; the real prompt token count of every call is logged from the API's usage data.

## Ambiguity #17: Multiple-comparison family and threshold
**Problem:** The brief asks for Holm correction but not which tests form the family or what threshold to use.
**My decision:** One family of 13 McNemar tests: C1 to C7 against C0 (7), and C1, C3 to C7 against C2 (6; C2 vs C0 is not counted twice). Exact two-sided McNemar as in Part 1. A comparison is called significant when its Holm-corrected p < 0.1, the paper's threshold. Raw and corrected p-values are both reported.

## Ambiguity #18: gemini-3.6-flash thinks by default, and Part 1 never turned it off
**Observation:** The Phase 1 smoke test (16 calls) logged the API's usage data for the first time. Every call used 188 to 192 thinking tokens before a 2-token answer. Google's docs say gemini-3.6-flash thinks at "medium" by default and that thinking tokens count against `max_output_tokens`. `experiment.py` sets no thinking config and caps output at 200 tokens, so every Part 1 NameIndex call on this model was reasoning, close to the cap. One smoke-test baseline answer ('Charles Wilson\n    18. Patricia', 196 tokens in total) looks like a count through the list that ran out of room.
**Problem:** The paper's claim is about non-reasoning models. Part 1 measured "thinking capped at about 190 tokens", and some baseline errors may come from thinking being cut off rather than from the causal "blind read". This mixes a second effect into the mechanism test. The other Gemini 3.x runs in Part 1 probably had the same setting (not checked).
**My decision:** Run Phase 1 twice on the same 75 questions and 8 conditions: (a) as-is, through the frozen `call_model()`, to tie back to Part 1; (b) `thinking_level = MINIMAL`, through `call_model_minimal()` in `part2/experiment_controls.py`, a copy of `call_model()` with only the thinking setting added (the script checks the copied settings against the frozen source). Google describes MINIMAL as "near-off", not zero, so (b) is the closest available match to the paper's setting, not an exact one. Thinking tokens are logged for every call in both runs. The Part 1 report's "non-reasoning" framing needs a caveat.

## Ambiguity #19: Qwen's default generation settings are not greedy
**Observation:** The brief asks for greedy decoding. Qwen2.5-1.5B-Instruct's `generation_config.json` sets `do_sample: true`, temperature 0.7, top_p 0.8, top_k 20 and `repetition_penalty: 1.1`. In transformers the repetition penalty applies to every token already in the input, including the prompt, so it pushes the model away from any name that appears in the list, and more strongly when the list is repeated.
**Problem:** Left in place, sampling would make runs non-repeatable, and the penalty would bias the answer against exactly the tokens being tested, by different amounts per condition.
**My decision:** `part2/open_model_repro.py` builds a fresh `GenerationConfig` (do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=30, the model's own EOS/pad ids), so none of the defaults can leak in. The settings used are saved in each summary file.

## Ambiguity #20: What counts as a "clear repetition gain" for the Phase 2 stop rule
**Problem:** The brief says to stop if there is "no clear repetition gain" but gives no threshold.
**My decision:** Fixed before running: C2 (NQNQ) must beat C0 (NQ) on the 300 questions with exact two-sided McNemar p < 0.1 (the paper's threshold; one planned test, so no correction) and by at least 5 percentage points (15 questions). A model that is near 0% at C0 also counts as a stop, since repetition then has nothing to fix. The other six conditions are secondary and use the Phase 1 Holm family of 13 comparisons.

## Ambiguity #21: Filler length on Qwen
**Problem:** Phase 1 matched the filler with Gemini's token counter. Qwen uses a different tokenizer, and Gemini counts exist only for the 75 Part 1 questions.
**My decision:** Use the same filler text and matching rule, but count with Qwen's own tokenizer, so C4/C5 are length-matched for the model actually being tested. The C4/C5 filler for the first 75 questions can therefore differ from Phase 1 by a few words. All other prompts are byte-identical to Phase 1.

## Ambiguity #22: A shorter NameIndex for the small open models
**Observation:** On the paper's task (50 names, "What's the 25th name?"), both local models were at the floor over 300 questions. Qwen2.5-1.5B: C0 1.7%, C2 1.0%, answers spread across the list like guesses. Qwen2.5-3B: C0 1.0%, C2 6.0% (p = 0.0007, a gain of exactly the 15-question minimum), with 54 C0 answers that dropped the space in the name. A model that rarely gets the answer right leaves too few correct answers for Phase 3.
**Problem:** Phase 3 needs a model where repetition clearly helps from a usable baseline. The brief allows one fallback model; both tried models are at the floor on the paper's task.
**My decision:** Add a 20-name version: the same 300 lists cut to their first 20 names, asking "What's the 10th name?". Nothing else in the wording changes. This departs from the paper's task, so the write-up reports it as a variant and keeps the 50-name results for both models (the 1.5B null, the 3B floor-level gain). Start with Qwen2.5-1.5B, using a screen first (C0 and C2 only, first 50 questions) before the full 300 x 8 run. A C0 accuracy of roughly 30-75% is the user's rough expectation of a usable baseline, not a decision rule. The Phase 2 decision rule (#20) is unchanged. Duplicate targets are recounted for the cut lists, and the C4/C5 filler is re-matched to the shorter query (#21).

## Ambiguity #23: First-name-only answers when the prompt ends on the list
**Observation:** In the Qwen2.5-3B 20-name run, 108 of 300 C1 (QN) answers were a first name only (e.g. 'Lisa'), and 37 of those match the target's first name. Other conditions almost never do this. Separately, some answers drop the space in a name ('JoshuaMiller'): 36 at C0, 24 at C3.
**Problem:** Exact-match scoring counts all of these as wrong, so C1's 25.0% partly measures answer format, not position finding. A first name alone cannot be credited, because first names repeat within a list.
**My decision:** Keep the frozen Part 1 scoring as the main result. In the write-up, report C1's upper bound (at most 37% even if every matching first name were counted, still well below C2's 62.3%) and the space-insensitive scores as a sensitivity check.

## Ambiguity #24: What "copy 2" is, what stays visible to it, and how blocks are chosen (Phase 3b)
**Problem:** The brief says to block copy 2 from attending to copy 1 "so copy 2 behaves like an independent single copy", but not where the copies start and end in tokens, what else copy 2 may see, or how to build controls.
**My decision:** Tokens are labelled from the chat-formatted prompt: prefix (system prompt and "<|im_start|>user\n"), N1, Q1, N2, Q2, suffix ("<|im_end|>\n<|im_start|>assistant\n"). A token belongs to the segment holding its first non-space character, so the merged token "?\n" between the copies belongs to Q1. Only copy-2 tokens (N2, Q2) are blocked, and only from copy-1 tokens; copy 2 still sees the prefix and itself, and the suffix and generated answer see everything. Token positions are not changed. Four blocked versions: all (N1 + Q1, the brief's test), q1 (Q1 only), n1 (N1 only, control) and random (as many copy-1 name tokens as Q1 has, drawn with np.random.default_rng(2026 + question_id), never copy 1's target name, control). Blocked scores use transformers' own value for masked positions (the float32 minimum).

## Ambiguity #25: What counts as "accuracy falls back to roughly baseline"
**Problem:** The brief predicts that blocking makes accuracy fall back to roughly baseline but gives no threshold, and a non-significant difference from C0 cannot show that two accuracies are equal.
**My decision:** Fixed before running: share of the repetition gain removed = (C2 - blocked) / (C2 - C0), with a paired bootstrap 95% CI (10,000 resamples). At least 75% removed = falls back to roughly baseline, 25-75% = partial, under 25% = no effect, judged on the point estimate and reported with its CI. Also exact McNemar for each blocked version against C2 and against C0 (8 tests, Holm, alpha 0.1).

## Ambiguity #26: Averaging attention over heads (Phase 3a)
**Problem:** The brief asks for attention mass per layer, but each layer has 16 heads that can behave very differently; an average can hide a few heads that do the work.
**My decision:** Plot head-averaged curves as planned, but save every measure per layer and per head (arrays of questions x layers x heads), and show a per-head breakdown for one key layer as a check. The key layer is chosen from the head-averaged curves after they are made, and the write-up says so.

## Ambiguity #27: Follow-up on the block-random control (decided after seeing the 3b results)
**Observation:** C2-block-random hid 9 random copy-1 list tokens from copy 2 and removed 72% of the repetition gain (26.3% accuracy), far more than a control was expected to. It could be collateral damage (tokens near the 10th name) or general fragility (any holes in copy 1 hurt).
**Problem:** The 3b design cannot tell these apart, and the follow-up was chosen after seeing the result, so it is not part of the planned analysis.
**My decision:** Run it and label it as a follow-up. "Near" = a token of the 8th-12th name (within 2 places of the 10th, as in the Phase 2 position check); a separator ", " counts for the names on both sides. The random draw picks list tokens, so separators can be drawn too (3b's "random name tokens" means copy-1 list tokens, never the target name's own tokens). Part A uses the saved results only: near vs far loss rate among questions C2 got right (Fisher exact), and where wrong answers land. Part B adds two versions on all 300 C2 prompts, each hiding as many tokens as copy 1's question has: random-seed2 (same rule, np.random.default_rng([2026, 2, question_id]), so no draw repeats 3b's seeds 2026 + question_id) and random-far (only tokens not near the 10th name, default_rng([2026, 3, question_id])). Exact McNemar of each against C2 and against the original block-random, Holm across these 4 tests. Decision rules fixed before running: seed 2 within 10 points of 26.3% = stable; random-far removing under 25% of the gain = damage was mostly near the target; 50% or more = copy 2 is hurt by holes anywhere; in between = mixed.

## Ambiguity #28: Extra Phase 3 controls (decided after the 3b results and the random follow-up)
**Problem:** Phase 3 left three open questions: the random controls are scattered while copy 1's question is one contiguous block; the paper's story is specifically that copy 2's names gain by seeing the question, but block-Q1 hid it from all of copy 2; and the 3a attention results could be causal or merely follow the answer. All extra checks were chosen after seeing results, so they are reported as follow-ups.
**My decision:** Run four checks on the same 300 C2 prompts (and C0 for item 4), Holm across their 11 McNemar tests, alpha 0.1, with rules fixed before running. (1) Contiguous control: hide one contiguous run of copy-1 list tokens from copy 2, as many as copy 1's question has, never touching the target name's tokens, start drawn with np.random.default_rng([2026, 4, question_id]). Removes under 25% of the gain = the question's effect is specific; 50% or more = any solid block hurts; between = mixed. (2) Hide copy 1's question only from copy 2's names, or only from copy 2's question. Names-only removing at least 75% and question-only under 25% = the paper's mechanism; the reverse = not the paper's mechanism; otherwise mixed. (3) Re-measure attention from each copy-2 name to copy 1's question for all 20 names and compare the 10th with the average of the 9th and 11th (paired Wilcoxon), removing the distance confound; descriptive, no threshold. (4) Zero-ablate heads 7, 8, 12, 15 of layer 31 (the target-reading heads from 3a; the layer was chosen after looking) by zeroing their slice of the o_proj input for every token; control = 4 other heads of layer 31 drawn with np.random.default_rng([2026, 5]). Run on C2 and C0. Target heads removing at least 50% of the gain while control heads remove under 25% = the heads are needed for the gain; target heads under 25% = not needed; otherwise mixed. Zero ablation (not mean ablation) was chosen for simplicity; it can also disrupt the model in ways unrelated to the heads' normal role, which the control heads check for.
