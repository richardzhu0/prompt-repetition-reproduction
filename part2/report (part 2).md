# Prompt Repetition Reproduction, Part 2: Mechanism

## Abstract

Part 1 of this reproduction confirmed that repeating a prompt verbatim improves NameIndex accuracy on current Gemini models. Part 2 wishes to understand and test why. Leviathan, Kalman, and Matias (arXiv:2512.14982) attribute the gain in accuracy to causal attention: tokens in the first copy of a prompt cannot see the tokens that follow them, but tokens in the second copy can see the entire first copy. The paper states this explanation but does not test it. Part 2 tests this attribution in three steps: behavioural controls on gemini-3.6-flash, a reproduction of the effect on small open-weight models, and an attention analysis with a mask intervention on Qwen2.5-3B-Instruct.

The results support the paper’s explanation, with qualifications. On gemini-3.6-flash with thinking set to minimal, placing the question before the name list (75/75) or repeating only the name list (75/75) matched full repetition (75/75), while length-matched filler placed after the query matched the baseline (67/75). On Qwen2.5-3B-Instruct, a shortened 20-name version of NameIndex rose from 12.67% to 62.33% under repetition. Blocking the second copy from attending to the first copy’s question removed the entire gain and returned an accuracy of 11.67%. As well, blocking only the second copy’s names from it removed 91% of the gain. However, hiding 9 random tokens of the first copy’s name list from the second copy also removed about 70% of the gain, so a large part of the effect of any 9-token block, including the question block, appears to be general disruption rather than the loss of the question itself. On the paper’s own 50-name task, repetition gave no gain on Qwen2.5-1.5B-Instruct (1.67% to 1.00%) and a small gain on Qwen2.5-3B-Instruct (1.00% to 6.00%).

## 1 What The Paper Claims About Why It Works

The paper’s explanation is architectural. In a causal language model a token can attend only to the tokens before it. As a result, in a prompt of the form `<names><question>`, the names are read before the model knows what will be asked about them. When the prompt is repeated, every token of the second copy can attend to every token of the first copy, including the question, so the second reading of the names occurs with the question already in context. The paper presents this as the reason repetition helps, but does not measure attention or intervene on it (analyzing attention patterns and reordering the prompt are listed as future directions). The only control in the paper is a padding condition, in which the second copy is replaced with periods and an instruction to ignore them, which the paper reports does not improve accuracy.

If the causal-attention explanation is correct, three things should be expected. First, putting the question before the name list should recover most of the gain without any repetition, since the names would then be read with the question in context. Second, adding the same number of neutral tokens without repeating anything should not help. Third, preventing the second copy from attending to the first copy should remove the gain. Part 2 tests the first two on Gemini and on open models, and the third on an open model where attention can be read and changed directly.
### 1.1 Prior Work

Before running any experiments, the original paper and five related papers were checked for whether they had already run these controls. Table 1 summarizes what each tested.

| Paper | What it tested | Evidence about mechanism |
|---|---|---|
| Leviathan, Kalman, and Matias 2025 (the original) | Whole prompt 2×, verbose 2×, 3×; seven API models; seven benchmarks including NameIndex | None. Padding control (periods, matched by characters) reported as bars only |
| Widjaja et al. 2026, PARTREP | Repeating selected high-loss prompt tokens; Qwen2.5-3B, Llama-3.2-3B, Gemma | None. Mechanism assumed; no attention analysis or masking |
| Ok and Lee 2026, “Lost in the Prompt Order” | Prompt order and option repetition on multiple-choice tasks; 21 decoder-only models | Masking option-to-context attention drops accuracy (69.3 to 42.5); Flan-T5 shows a much smaller order effect |
| Xu et al. 2024, Re2 | Question read twice (“Read the question again:”); reasoning datasets | Observational only: attention heatmap averaged over all layers and heads |
| Springer et al. 2024, Echo embeddings | Whole input 2×, pooling the second copy; embeddings only | Synthetic sentences show second-copy early tokens carry later information; no masking of copy 2 from copy 1 |
| Shaier et al. 2024 | Question only, repeated 1×, 3×, 5× after the context; reading comprehension | None. No significant change |

*Table 1. What the original paper and five related papers tested.*

The closest prior work is Ok and Lee (2026), who showed that masking attention from answer options to the context lowers multiple-choice accuracy and that an encoder-decoder model is much less sensitive to prompt order. However, none of these papers block one copy of a repeated prompt from the other, and none compares such a block against size-matched controls. The filler conditions in Part 2 are an extension of the paper’s padding control. They use neutral prose instead of periods, carry no instruction to ignore it, and are matched by token count instead of character count (Ambiguity #13).
## 2 What I Did

### 2.1 Conditions

The Part 1 NameIndex prompt was split at its last newline into two different blocks: N, the line “Here’s a list of names:” followed by the list, and Q, the question “What’s the 25th name?”. The original prompt is therefore N followed by Q, a data-first order. Eight conditions were built by joining N, Q, and a filler block F with a single newline, the same separator Part 1 used. No other words were added and none were reworded, and C0 and C2 were checked to be byte-identical to the Part 1 baseline and repetition prompts.

| ID | Prompt | What it tests |
|---|---|---|
| C0 | NQ | Baseline, re-run on the same day as the other conditions |
| C1 | QN | Question first, one copy. If causal attention is the cause, this should recover most of the gain |
| C2 | NQNQ | Whole query twice; replicates the Part 1 repetition result |
| C3 | QNQN | Question first, repeated. Does repetition add anything once the question already comes first? |
| C4 | NQF | Query followed by length-matched neutral filler. Is the gain just extra tokens? |
| C5 | FNQ | Filler before the query; position control for C4 |
| C6 | NQQ | Repeat the question only |
| C7 | NQN | Repeat the name list only, so the second list follows the question |

*Table 2. The eight conditions. N = the header line and name list, Q = the question, F = length-matched neutral filler.*

The filler is a fixed passage about weather and the water cycle, with no digits, no personal names, and no counting words. For each question, the passage was cut to the word count whose token count is closest to one copy of the query, so that C4 and C5 are about as long as C2. On Gemini the count came from the API’s token counter; on the open models it came from the model’s own tokenizer.
### 2.2 Gemini Setup

The Gemini experiments used the same 75 NameIndex questions, the same system prompt, and the same answer extraction as Part 1, on gemini-3.6-flash at temperature 0. A first smoke test logged the API’s token usage for the first time and showed that gemini-3.6-flash thinks by default: every call used 188 to 192 thinking tokens before a two-token answer, against the 200-token output cap set in Part 1’s frozen experiment code (Ambiguity #18). Part 1’s gemini-3.6-flash results were therefore produced with thinking on and close to its cap. All eight conditions were consequently run twice: once with the settings unchanged, tying it back to Part 1, and once with thinking set to MINIMAL, which is the closest available setting to the paper’s non-reasoning condition. It should be noted that it’s not an exact match as Google describes MINIMAL as near-off rather than zero.

Gemini is not fully deterministic at temperature 0. The three Part 1 baseline runs on these 75 questions gave 54, 50, and 51 correct answers, so a difference of three or four questions from C0 is within run-to-run noise.

### 2.3 Open-Model Setup

The open-model experiments used Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct, both run locally on an Apple M3 Pro through PyTorch’s MPS backend in float32. Both models’ files were checked against their SHA-256 hashes on Hugging Face. The system prompt was placed in the system message and condition prompt in the user message, with the Qwen chat template applied. Decoding was greedy with at most 30 new tokens. Qwen’s shipped generation settings sample at temperature 0.7 and apply a repetition penalty of 1.1 to every token already in the input, which would push the model away from any name in the list, and more strongly when the list is repeated; a fresh configuration was therefore built so that none of these defaults could apply (Ambiguity #19). The NameIndex generator was extended to 300 questions, the first 75 of which are the Part 1 questions.

Before running, I implemented a criterion for a clear gain: repetition counts as a clear gain only if C2 beats C0 with exact McNemar p < 0.1 and by at least 5 percentage points (15 of 300 questions). A model near 0% at C0 was not to be used for the later analysis either, whatever its gain, since it leaves too few correct answers to study. Both models were close to zero on the paper’s 50-name task (Section 4.1), so a shorter variant was added: the same 300 lists cut to their first 20 names, asking for the 10th name, with nothing else in the wording changed. This variant differs from the paper’s task and is reported as such.
### 2.4 Attention Analysis and Intervention

The attention analysis used Qwen2.5-3B-Instruct on the 20-name task, the only setting with a clear repetition gain. The model was loaded with eager attention so that attention weights are returned. Each C2 prompt, after the chat template, was split into labelled token segments: a prefix (the system prompt and the start of the user turn, 30 tokens), copy 1 (N1, the header and list, 67 to 69 tokens depending on the names; and Q1, the question, 9 tokens), copy 2 (N2 and Q2, the same again), and a suffix (5 tokens) whose last token is where the answer is generated.

“Blocking” means that chosen copy-2 tokens receive zero attention weight on chosen copy-1 tokens, implemented with a custom four-dimensional attention mask. Copy 2 can still see the prefix and itself, the suffix and the generated answer can still see everything, and token positions are unchanged. Each blocked version is summarized by the share of the repetition gain it removes, (C2 − blocked) / (C2 − C0), with a paired bootstrap 95% confidence interval from 10,000 resamples. Fixed cut-offs prior to running determined that at least 75% removed counts as falling back to roughly baseline, 25% to 75% as partial, and under 25% as no effect.
### 2.5 Statistics

All accuracy comparisons use the exact two-sided McNemar test, as in Part 1, with the paper’s threshold of α = 0.1. Part 1 applied a Holm-Bonferroni correction only as a final check across all its tests (Section 5.9). Part 2 applies it within each planned family of tests and reports both raw and corrected p-values (Ambiguity #17). The families are: 13 tests per Gemini thinking setting (each condition against C0 (7), and each against C2 (6)); for each open-model cell, one planned C2 versus C0 test, plus the same 13 as secondary tests; 8 planned tests for the blocking experiment; and 4 and 11 tests for the two follow-up experiments. Comparisons outside these families, and all attention statistics, are exploratory and reported with raw p-values only. Accuracy confidence intervals are Wilson intervals. In the McNemar results, b counts questions that only the reference (C0 or C2) answered correctly, and c counts questions that only the condition or version compared against it answered correctly. Tables 10 and 12 also compare versions with each other, so they define their own columns.

### 2.6 Latency

Latency was not measured in Part 2. Part 1 found no measurable latency penalty from repetition, but its timings included network round-trip time and provider-side queuing, which makes them a noisy measure.

## 3 Behavioural Controls on Gemini

### 3.1 Minimal Thinking

| Condition | Accuracy | NONE | vs C0: b / c | p (raw) | p (Holm) | vs C2: b / c | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| C0 NQ | 89.33% (67/75) | 0 |  |  |  |  |  |  |
| C1 QN | 100.00% (75/75) | 0 | 0 / 8 | 0.0078 | 0.0859 | 0 / 0 | 1 | 1 |
| C2 NQNQ | 100.00% (75/75) | 0 | 0 / 8 | 0.0078 | 0.0859 |  |  |  |
| C3 QNQN | 100.00% (75/75) | 0 | 0 / 8 | 0.0078 | 0.0859 | 0 / 0 | 1 | 1 |
| C4 NQF | 89.33% (67/75) | 0 | 0 / 0 | 1 | 1 | 8 / 0 | 0.0078 | 0.0859 |
| C5 FNQ | 73.33% (55/75) | 0 | 13 / 1 | 0.0018 | 0.0220 | 20 / 0 | 1.91×10⁻⁶ | 2.48×10⁻⁵ |
| C6 NQQ | 90.67% (68/75) | 0 | 0 / 1 | 1 | 1 | 7 / 0 | 0.0156 | 0.0938 |
| C7 NQN | 100.00% (75/75) | 0 | 0 / 8 | 0.0078 | 0.0859 | 0 / 0 | 1 | 1 |

*Table 3. gemini-3.6-flash with thinking set to minimal, 75 questions. NONE is the number of failed extractions. Holm correction is applied across the 13 tests in this table.*

With thinking set to minimal, the baseline is already high at 89.33%, which leaves only eight questions for any condition to fix. C1, C2, C3, and C7 each fix all eight and lose none (b = 0, c = 8), giving p = 0.0078 raw and 0.0859 after correction, significant at α = 0.1 but close to the threshold. Placing the question first (C1) is therefore as good as full repetition, as the causal-attention explanation predicts. The filler condition C4 produced exactly the same set of correct answers as C0, with no discordant questions, so extra prompt length alone did nothing. Putting the filler first (C5) lowered accuracy to 73.33% (b = 13, c = 1, Holm p = 0.0220), so filler placed before the query hurt rather than helped. Repeating only the question (C6) was no better than C0, while repeating only the names after the question (C7) matched C2. The part of the prompt that needs a second look is the data, read after the question.

No condition produced a failed extraction, an API error, or a blocked response, and no answer leaked past the name into the rest of the list.

### 3.2 Default Thinking

| Condition | Accuracy | NONE | vs C0: b / c | p (raw) | p (Holm) | vs C2: b / c | p (raw) | p (Holm) |
|---|---|---|--------------|---|---|---|---|---|
| C0 NQ | 70.67% (53/75) | 0 |              |  |  |  |  |  |
| C1 QN | 93.33% (70/75) | 0 | 5 / 22       | 0.0015 | 0.0151 | 5 / 3 | 0.7266 | 1 |
| C2 NQNQ | 96.00% (72/75) | 0 | 3 / 22       | 1.57×10⁻⁴ | 0.0017 |  |  |  |
| C3 QNQN | 96.00% (72/75) | 0 | 2 / 21       | 6.60×10⁻⁵ | 7.93×10⁻⁴ | 3 / 3 | 1 | 1 |
| C4 NQF | 89.33% (67/75) | 0 | 4 / 18       | 0.0043 | 0.0376 | 8 / 3 | 0.2266 | 1 |
| C5 FNQ | 80.00% (60/75) | 0 | 8 / 15       | 0.2100 | 1 | 15 / 3 | 0.0075 | 0.0528 |
| C6 NQQ | 80.00% (60/75) | 0 | 10 / 17      | 0.2478 | 1 | 14 / 2 | 0.0042 | 0.0376 |
| C7 NQN | 97.33% (73/75) | 0 | 1 / 21       | 1.10×10⁻⁵ | 1.43×10⁻⁴ | 2 / 3 | 1 | 1 |

*Table 4. gemini-3.6-flash with the thinking setting unchanged from Part 1, 75 questions. Holm correction is applied across the 13 tests in this table.*

With thinking left at its default, the baseline falls to 70.67%, within the Part 1 range (66.67% to 72.00%), and the repetition-type conditions again recover most of the gap: C1 93.33%, C2 96.00%, C3 96.00%, and C7 97.33%, none of which differs significantly from C2. The difference from the minimal setting is the filler. C4 rose to 89.33% (b = 4, c = 18, Holm p = 0.0376) and was not significantly below C2 (Holm p = 1). Under this setting, part of the gain is available from extra tokens alone, which the causal-attention explanation does not predict. C5 and C6 sat between the baseline and repetition and were significantly below C2.

The thinking setting also changes the shape of the failures. Under default thinking, 13 of the 75 C0 answers leaked into the next list item (for example, a name followed by “22. Paul”), compared with 0 under minimal thinking, and the C0 failures fell from 22 to 8. Every call under default thinking used a median of 190 or 191 thinking tokens against the 200-token cap. This is consistent with some Part 1 baseline failures coming from thinking that ran out of room, rather than only from a blind first read of the list, but this was not tested directly. The minimal-thinking run is the cleaner test of the paper’s claim and is the one Part 2 relies on.

![Figure 1](results/figures/phase1_gemini_controls.png)

*Figure 1. Accuracy on 75 NameIndex questions for each condition, under both thinking settings, with 95% Wilson confidence intervals. The dashed line marks C0. N = names, Q = question, F = filler.*

## 4 Reproducing the Effect on Open Models

### 4.1 The Paper’s 50-Name Task

| Condition | 1.5B accuracy | 1.5B vs C0: b / c | p (raw) | p (Holm) | 3B accuracy | 3B vs C0: b / c | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| C0 NQ | 1.67% (5/300) |  |  |  | 1.00% (3/300) |  |  |  |
| C1 QN | 3.00% (9/300) | 4 / 8 | 0.3877 | 1 | 2.00% (6/300) | 2 / 5 | 0.4531 | 1 |
| C2 NQNQ | 1.00% (3/300) | 4 / 2 | 0.6875 | 1 | 6.00% (18/300) | 2 / 17 | 7.29×10⁻⁴ | 0.0095 |
| C3 QNQN | 1.67% (5/300) | 3 / 3 | 1 | 1 | 1.00% (3/300) | 3 / 3 | 1 | 1 |
| C4 NQF | 2.67% (8/300) | 5 / 8 | 0.5811 | 1 | 3.00% (9/300) | 1 / 7 | 0.0703 | 0.5085 |
| C5 FNQ | 3.33% (10/300) | 0 / 5 | 0.0625 | 0.8125 | 1.67% (5/300) | 2 / 4 | 0.6875 | 1 |
| C6 NQQ | 3.33% (10/300) | 0 / 5 | 0.0625 | 0.8125 | 3.00% (9/300) | 1 / 7 | 0.0703 | 0.5085 |
| C7 NQN | 1.33% (4/300) | 5 / 4 | 1 | 1 | 2.00% (6/300) | 1 / 4 | 0.3750 | 1 |

*Table 5. Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct on the paper’s task (50 names, 25th name), 300 questions. b = questions only C0 answered correctly; c = questions only the row’s condition answered correctly. Holm correction is applied within each model across 13 tests; the tests against C2 are in Appendix A.*

Both models are at the floor on the paper’s task. On Qwen2.5-1.5B-Instruct, repetition gave no gain: C2 scored 1.00% against C0’s 1.67% (b = 4, c = 2, p = 0.6875), and no condition differed from C0 after correction. Its wrong answers were spread over much of the list but not evenly: 230 of the 295 wrong C0 answers (78%) came from before the 25th name, against about 49% if the model were guessing uniformly, so it tends to pick a name too early in the list. On Qwen2.5-3B-Instruct, C2 rose from 1.00% to 6.00% (b = 2, c = 17, p = 7.29×10⁻⁴), which meets the gain criterion from Section 2.3 by exactly its 15-question minimum. However, its baseline is near 0%, which rules it out under the same criterion. In addition, 54 of the 300 C0 answers were a single word with the space between first and last name dropped (even so, scoring without spaces would raise C0 only from 3 to 5). Neither result was used for the attention analysis.

### 4.2 The 20-Name Variant

| Condition | 1.5B accuracy | 1.5B vs C0: b / c | p (raw) | p (Holm) | 3B accuracy | 3B vs C0: b / c | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| C0 NQ | 5.67% (17/300) |  |  |  | 12.67% (38/300) |  |  |  |
| C1 QN | 9.00% (27/300) | 8 / 18 | 0.0755 | 0.7552 | 25.00% (75/300) | 24 / 61 | 7.40×10⁻⁵ | 2.96×10⁻⁴ |
| C2 NQNQ | 4.00% (12/300) | 9 / 4 | 0.2668 | 1 | 62.33% (187/300) | 2 / 151 | 2.06×10⁻⁴² | 2.48×10⁻⁴¹ |
| C3 QNQN | 5.00% (15/300) | 12 / 10 | 0.8318 | 1 | 33.00% (99/300) | 17 / 78 | 1.64×10⁻¹⁰ | 8.21×10⁻¹⁰ |
| C4 NQF | 4.33% (13/300) | 13 / 9 | 0.5235 | 1 | 15.67% (47/300) | 10 / 19 | 0.1360 | 0.4081 |
| C5 FNQ | 5.67% (17/300) | 8 / 8 | 1 | 1 | 16.00% (48/300) | 17 / 27 | 0.1742 | 0.4081 |
| C6 NQQ | 4.33% (13/300) | 7 / 3 | 0.3438 | 1 | 10.67% (32/300) | 20 / 14 | 0.3915 | 0.4081 |
| C7 NQN | 1.67% (5/300) | 14 / 2 | 0.0042 | 0.0544 | 36.33% (109/300) | 9 / 80 | 2.31×10⁻¹⁵ | 1.38×10⁻¹⁴ |

*Table 6. Both models on the 20-name variant (10th name), 300 questions. Columns as in Table 5.*

Shortening the list to 20 names gave Qwen2.5-3B-Instruct a usable baseline and a large repetition gain: C0 12.67%, C2 62.33% (b = 2, c = 151, p = 2.06×10⁻⁴²). On Qwen2.5-1.5B-Instruct the shorter list still gave no gain (5.67% to 4.00%, p = 0.2668), and repeating only the names (C7) lowered accuracy to 1.67% (Holm p = 0.0544). The smaller model is not used further.

On Qwen2.5-3B-Instruct, the controls follow the same direction as on Gemini but do not reach it. Question-first (C1, 25.00%), question-first repeated (C3, 33.00%), and names repeated (C7, 36.33%) all beat C0 significantly, but all three stay far below C2 (Holm p < 1.00×10⁻¹⁵ in each case). The filler conditions (C4 15.67%, C5 16.00%) and question repetition (C6 10.67%) did not differ from C0. On this model, reading the names after the question accounts for only part of the gain: C1 recovers 25% of it and C7 recovers 48%. The first prediction in Section 1, that putting the question first would recover most of the gain, therefore held on Gemini but not here. Full repetition adds a further benefit that C1, C3, and C7 do not capture, and these experiments alone do not identify its cause.

Two scoring details affect these numbers slightly. When the prompt ends on the list (C1), the 3B model often answered with a first name only: 108 of 300 C1 answers, 37 of which match the target’s first name. A first name alone cannot be credited because first names repeat within a list, but even crediting all 37 would raise C1 only to 37.33%, which is still well below C2. Some answers also dropped the space between names (36 at C0); scoring without spaces moves C0 from 12.67% to 14.00% and C2 from 62.33% to 63.33%. The main results use Part 1’s exact-match scoring method unchanged.

![Figure 2](results/figures/phase2_open_model_grid.png)

*Figure 2. Accuracy for all eight conditions in each of the four open-model settings, 300 questions each. C0 is gray and C2 dark blue. The p-value in each title is the planned exact McNemar test of C2 against C0.*

## 5 Inside the Model

### 5.1 Validation

Before any intervention, the decoding loop with the custom mask was checked against the results in Section 4, so that any change in accuracy could be attributed to the block and not to the code. All of the checks listed below passed.

| Check | Result |
|---|---|
| Determinism: C0 run twice on 20 questions with the standard generate() | 20/20 identical, and identical to Section 4 |
| Custom-mask decoding loop with nothing blocked, C2, all 300 questions | 300/300 identical to Section 4, token for token |
| Blocking code applied to one-copy (C0) prompts, where there is nothing to block | 300/300 identical to Section 4 |
| Blocks take effect: attention weights on the first 5 questions | Largest weight on any blocked pair exactly 0 for all four blocks; rows sum to 1 within 5.4×10⁻⁷ |
| Token segments | No token spans two segments in any of the 600 prompts |

*Table 7. Validation checks for the custom-mask decoding loop.*

### 5.2 Blocking Copy 2 From Copy 1

| Version | Copy 2 cannot see | Accuracy | 95% CI | Gain removed (95% CI) |
|---|---|---|---|---|
| C0 | (one copy) | 12.67% (38/300) | 9.4–16.9% |  |
| C2 | (nothing blocked) | 62.33% (187/300) | 56.7–67.6% |  |
| C2-blocked | All of copy 1 (76–78 tokens) | 14.00% (42/300) | 10.5–18.4% | 97% (91–104%) |
| Block-Q1 | Copy 1’s question (9 tokens) | 11.67% (35/300) | 8.5–15.8% | 102% (94–111%) |
| Block-N1 (control) | Copy 1’s names (67–69 tokens) | 47.33% (142/300) | 41.8–53.0% | 30% (19–40%) |
| Block-random (control) | 9 random copy-1 list tokens, never the target name | 26.33% (79/300) | 21.7–31.6% | 72% (62–83%) |

*Table 8. The planned blocks, Qwen2.5-3B-Instruct, 20 names, 300 questions.*

| Comparison | b | c | p (raw) | p (Holm) |
|---|---|---|---|---|
| C2-blocked vs C2 | 145 | 0 | 4.48×10⁻⁴⁴ | 3.14×10⁻⁴³ |
| C2-blocked vs C0 | 10 | 14 | 0.5413 | 1 |
| Block-Q1 vs C2 | 152 | 0 | 3.50×10⁻⁴⁶ | 2.80×10⁻⁴⁵ |
| Block-Q1 vs C0 | 21 | 18 | 0.7493 | 1 |
| Block-N1 vs C2 | 69 | 24 | 3.30×10⁻⁶ | 1.32×10⁻⁵ |
| Block-N1 vs C0 | 2 | 106 | 3.63×10⁻²⁹ | 2.18×10⁻²⁸ |
| Block-random vs C2 | 115 | 7 | 2.68×10⁻²⁶ | 1.34×10⁻²⁵ |
| Block-random vs C0 | 23 | 64 | 1.27×10⁻⁵ | 3.80×10⁻⁵ |

*Table 9. McNemar tests for the planned blocks, Holm correction across these 8 tests. b = questions only the reference (C2 or C0) answered correctly; c = questions only the blocked version answered correctly.*

The prediction held. When copy 2 cannot see copy 1, accuracy falls from 62.33% to 14.00%, removing 97% of the gain and leaving no significant difference from C0 (b = 10, c = 14, Holm p = 1). Hiding only the 9 tokens of copy 1’s question has the same effect: accuracy falls to 11.67%, removing 102% of the gain. In an exploratory comparison, hiding all of copy 1 and hiding only its question did not differ (17 against 10 discordant questions, p = 0.2478). Without the blocks, 279 of C2’s 300 answers fell within two places of the 10th name; under C2-blocked and block-Q1 that drops to 155–160, the same spread as C0 (160).

The controls did more damage than expected. Hiding copy 1's entire name list (67–69 tokens) removed only 30% of the gain, so the second copy does not depend mainly on looking up the target in the first list. However, hiding just 9 randomly chosen list tokens, never including the target name, removed 72%, far more than expected of a control. Block-Q1, which hides the same number of tokens, still did significantly more damage: 64 questions were answered correctly only under block-random, against 20 only under block-Q1 (p = 1.59×10⁻⁶, exploratory). The question therefore matters more than an equal number of list tokens, but the 102% cannot be attributed to the question alone, because part of it likely reflects general disruption to copy 1. These data do not explain why hiding part of copy 1's list hurts more than hiding all of it. Section 6 follows up on the random control.

![Figure 3](results/figures/phase3b_intervention.png)

*Figure 3. Left: accuracy of each planned version with 95% Wilson confidence intervals. Right: share of the repetition gain removed with 95% bootstrap confidence intervals; the dashed lines mark the pre-set cut-offs.*

### 5.3 Attention Patterns

With no blocking applied, I recorded the model’s attention weights in all 36 layers and 16 heads for the C0 and C2 prompts of all 300 questions. Unless noted, the figures show averages over the 16 heads. “Correct” and “incorrect” refer to whether the model answered the C2 prompt correctly (187 questions) or not (113). All p-values in this section are exploratory.

Averaged over all layers, the answer position gives about 46% of its attention to the prefix and 22% to the suffix, the usual pattern of attention collecting on the first and most recent tokens. The questions receive little (Q1 0.04, Q2 0.06). Copy 2's list receives slightly more than copy 1's (0.12 against 0.10), and this difference is similar for correct and incorrect answers (Mann-Whitney p = 0.55). In the late layers (24–35), the lists receive more attention: 0.21 for copy 2 and 0.18 for copy 1, each below the 0.35 that C0's single list receives.

![Figure 4](results/figures/phase3a_answer_attention_by_segment.png)

*Figure 4. Attention from the answer position to each prompt segment, by layer, averaged over heads, with 95% confidence intervals over questions.*

The paper’s account implies that copy 2’s names, and especially the target name, should attend to copy 1’s question. A first comparison against the average of all other names suggested the reverse (0.029 against 0.040 per token), but that comparison was confounded by position: attention to copy 1’s question falls with distance along copy 2’s list, from 0.057 at the 1st name to 0.027–0.030 around the 7th to 11th names and 0.022–0.024 for the 12th to 19th, before rising again at the 20th (0.050). A follow-up comparison of the 10th name with the average of its neighbours, the 9th and 11th, cancels this trend. Against its neighbours, the target name attends to copy 1’s question more: 0.0295 against 0.0273 across all layers (Wilcoxon p = 1.53×10⁻²²) and 0.0352 against 0.0274 in layers 24–35 (p = 2.80×10⁻⁴⁴), mostly in layers 27–32. The difference is the same size for correct and incorrect answers (layers 24–35: +0.0078 in both cases, Mann-Whitney p = 0.97), so it is not shown to matter for the gain.

![Figure 5](results/figures/phase3a_target_name_to_question.png)

*Figure 5. Left: attention from copy 2’s 10th name to copy 1’s question, against the average of the 9th and 11th names, by layer. Right: attention to copy 1’s question by position in copy 2’s list, averaged over layers.*

The answer position also reads the target name, mainly in layers 27–33. It attends more to the target in copy 2 (layers 24–35: 0.026) than in copy 1 (0.010) or in C0’s single list (0.018), and about twice as much when the answer is correct (layers 24–35: 0.032 against 0.017; Mann-Whitney p = 5.06×10⁻²⁶ on the average across all layers). Since a model about to output a name will naturally attend to it, this may reflect the answer being chosen rather than causing it.

![Figure 6](results/figures/phase3a_answer_to_target_name.png)

*Figure 6. Attention from the answer position to the 10th name in copy 1, copy 2, and C0’s single list, by layer, for correct and incorrect C2 answers.*

Layer 31 has the most attention from the answer to the target, and was chosen as the key layer after looking at these curves. Four of its heads (7, 8, 12, and 15) attend strongly to the target in copy 2: 0.29, 0.30, 0.37, and 0.48 when the answer is correct, and 0.12, 0.13, 0.14, and 0.17 when it is wrong. Across all questions they attend far more to the target in copy 2 (0.23–0.36) than in copy 1 (0.03–0.05). They also attend to the target in C0 (0.08–0.09), so they are not specific to repetition. The other heads stay below 0.06, except head 5 (0.11 correct, 0.08 wrong).

![Figure 7](results/figures/phase3a_layer31_heads.png)

*Figure 7. Layer 31, by head. Left: attention from the answer position to the target name in copy 2, for correct and incorrect C2 answers. Right: attention to copy 1’s question from copy 2’s 10th name minus the average of all other names, with 95% confidence intervals. The right panel does not correct for list position, so it is descriptive only.*

## 6 Follow-up Experiments

Experiments in this section were decided after seeing the results of the previous section. They are follow-up work, not planned tests. Decision rules were fixed before each run.

### 6.1 The Random Control

The random control could have hurt because some of its 9 tokens fell near the target name, or because copy 2 is damaged by any holes in copy 1. The saved results could not settle this: 280 of the 300 random blocks included at least one token of the 8th to 12th names. Two new versions were therefore run: the same rule with a second random seed, and a version that draws only from tokens more than two names away from the 10th.

| Version | Accuracy | Gain removed (95% CI) | vs C2: p (raw / Holm) | vs original: b / c, p (raw / Holm) |
|---|---|---|---|---|
| Block-random (original) | 26.33% (79/300) | 72% (62–83%) | see Table 9 |  |
| Random, second seed | 27.33% (82/300) | 70% (61–80%) | 1.80×10⁻²⁵ / 5.39×10⁻²⁵ | 34 / 37, 0.8126 / 1 |
| Random, far from the target | 27.00% (81/300) | 71% (61–82%) | 9.02×10⁻²⁹ / 3.61×10⁻²⁸ | 28 / 30, 0.8957 / 1 |

*Table 10. Random-control follow-up, 300 questions. In the last column, b = questions only the original block-random answered correctly and c = questions only the new version answered correctly. Holm correction across these 4 tests.*

Both new versions match the original. The second seed moved accuracy by 1.0 point, within the 10-point rule for "stable", and the far-only version still removed 71% of the gain, above the 50% cut-off for "copy 2 is hurt by holes anywhere in copy 1". The damage does not come from hitting the target's neighbourhood. Wrong answers under the original random block tend to overshoot: of the 220 that were names from the list, 93 were the 11th name and 29 the 9th. This shift showed no clear link to whether more names were hidden before or after the target (Spearman ρ = −0.07, p = 0.31).
### 6.2 Contiguous Block, Which Part of Copy 2, and Head Ablation

Three more questions still remain. The random blocks are scattered while copy 1’s question is one contiguous run, so the question might do more damage simply because of its shape. Block-Q1 hid the question from all of copy 2, while the paper’s account is specifically that copy 2’s names benefit from seeing it. And the layer-31 heads might carry the gain or might only follow the answer. Four checks addressed these: a single contiguous run of 9 list tokens hidden from copy 2; copy 1’s question hidden only from copy 2’s names, or only from copy 2’s question; and heads 7, 8, 12, and 15 of layer 31 switched off by zeroing their output, against four randomly chosen control heads of the same layer (0, 1, 2, and 11), on both C0 and C2.

| Version | Accuracy | 95% CI | Gain removed (95% CI) |
|---|---|---|---|
| One run of 9 copy-1 list tokens hidden from copy 2 | 28.00% (84/300) | 23.2–33.3% | 69% (59 to 79%) |
| Copy 1’s question hidden from copy 2’s names only | 17.33% (52/300) | 13.5–22.0% | 91% (81 to 101%) |
| Copy 1’s question hidden from copy 2’s question only | 50.67% (152/300) | 45.0–56.3% | 23% (15 to 32%) |
| Layer 31 heads 7, 8, 12, 15 off, C2 | 47.67% (143/300) | 42.1–53.3% | 30% (20 to 39%) |
| Layer 31 control heads 0, 1, 2, 11 off, C2 | 66.00% (198/300) | 60.5–71.1% | -7% (-13 to -2%) |
| Heads 7, 8, 12, 15 off, C0 | 12.67% (38/300) | 9.4–16.9% |  |
| Control heads off, C0 | 13.00% (39/300) | 9.7–17.3% |  |

*Table 11. Extra controls, 300 questions each.*

| Comparison | Only first correct | Only second correct | p (raw) | p (Holm) |
|---|---|---|---|---|
| Contiguous vs C2 | 3 | 106 | 6.65×10⁻²⁸ | 5.99×10⁻²⁷ |
| Contiguous vs block-Q1 | 62 | 13 | 8.40×10⁻⁹ | 5.88×10⁻⁸ |
| Question from names only vs C2 | 2 | 137 | 2.79×10⁻³⁸ | 3.07×10⁻³⁷ |
| Question from names only vs block-Q1 | 25 | 8 | 0.0046 | 0.0182 |
| Question from question only vs C2 | 9 | 44 | 1.22×10⁻⁶ | 6.10×10⁻⁶ |
| Question from question only vs block-Q1 | 117 | 0 | 1.20×10⁻³⁵ | 1.20×10⁻³⁴ |
| Target heads off vs C2 | 10 | 54 | 2.00×10⁻⁸ | 1.20×10⁻⁷ |
| Control heads off vs C2 | 14 | 3 | 0.0127 | 0.0382 |
| Target heads off vs Control heads off | 7 | 62 | 4.10×10⁻¹² | 3.28×10⁻¹¹ |
| C0, target heads off vs C0 | 12 | 12 | 1 | 1 |
| C0, control heads off vs C0 | 6 | 5 | 1 | 1 |

*Table 12. McNemar tests for the extra controls, Holm correction across these 11 tests.*

The contiguous block removed 69% of the gain, about the same as the scattered random blocks, so the shape of a block does not explain why the question does more. Copy 1’s question still did significantly more damage than the contiguous block (Holm p = 5.88×10⁻⁸).

The which-part test gives the clearest support for the paper’s account. Hiding copy 1’s question from copy 2’s names alone removed 91% of the gain, while hiding it from copy 2’s question alone removed 23%, which meets the pre-set rule for “the names need the question”. Two qualifications apply. Part of the 91% is the same general disruption seen in Section 6.1: the names-only block (a drop of 45.0 points) did about 11 points more than the contiguous block (34.3 points), and that comparison is not perfectly matched, since the contiguous block hid tokens from all of copy 2. And hiding the question from all of copy 2 removed significantly more than hiding it from the names only (Holm p = 0.0182), so copy 2’s question also uses it.

The head ablation was mixed by the pre-set rule. Switching off heads 7, 8, 12, and 15 removed 30% of the gain (the rule for “the heads are needed” required 50%), while the control heads removed none and in fact raised C2 slightly to 66.00% (Holm p = 0.0382), which shows that zeroing heads is not a neutral operation. On C0, switching off the target heads left accuracy unchanged at 38/300, but 131 of the 300 answers changed, with 12 questions gained and 12 lost. Since C0 is close to the floor, this is a weak test of whether the heads matter only under repetition.

![Figure 8](results/figures/phase3_followups_gain_removed.png)

*Figure 8. Share of the repetition gain removed by every blocked or ablated version, with 95% bootstrap confidence intervals. Blue versions hide copy 1’s question, orange versions hide copy 1’s list tokens, and green versions switch off heads.*

### 6.3 How Much of the Drop Is the Question Itself

| Block (all hidden from copy 2 unless stated) | Drop from C2 (percentage points) |
|---|---|
| Copy 1’s question (block-Q1) | 50.7 |
| Copy 1’s question, from copy 2’s names only | 45.0 |
| 9 random copy-1 list tokens (three versions) | 35.0–36.0 |
| One run of 9 copy-1 list tokens | 34.3 |
| All 67–69 copy-1 name tokens (block-N1) | 15.0 |

*Table 13. Drop in accuracy from C2 under each block.*

Copy 1’s question removes about 15 points more than a block of list tokens of the same size (50.7 against 34.3–36.0), which is about 30% of the 49.7-point gain. The remaining drop is shared with any block of 9 list tokens. This split assumes that the effect of losing the question and the general disruption of a block add together, which was not tested. All size-matched blocks hid list tokens; the header line “Here’s a list of names:” was never hidden on its own.

## 7 What Is and Isn’t Supported

| Claim | Verdict | Evidence |
|---|---|---|
| Reading the names after the question helps | Supported on Gemini, partly on Qwen | Gemini (minimal thinking): question-first and names-repeated both match full repetition. Qwen2.5-3B, 20 names: both beat C0 but recover only 25% and 48% of the gain |
| The gain is not just extra tokens | Supported, with one exception | Filler after the query (C4) matched C0 on Gemini (minimal) and did not differ from C0 on either Qwen model. Filler before the query (C5) did not significantly help in any setting, and lowered accuracy on Gemini (minimal, Holm p = 0.0220). The exception is Gemini’s default thinking, where C4 did improve accuracy (Holm p = 0.0376) |
| Copy 2 needs to see copy 1 for the gain | Supported on one model | Blocking copy 2 from copy 1 removes 97% of the gain on Qwen2.5-3B, 20 names |
| Copy 2’s names need copy 1’s question | Supported, partly general disruption | Question hidden from copy 2’s names: 91% removed; from copy 2’s question: 23%. About 11 points beyond a size-matched block |
| The gain comes specifically from the question | Not supported | Any 9 hidden list tokens remove about 70% of the gain; the question adds about 15 points beyond that |
| Copy 2 simply looks up the target in copy 1 | Not supported | Hiding all of copy 1’s names removes only 30% |
| The four layer-31 heads carry the gain | Not supported (mixed) | Switching them off removes 30%; four control heads remove none |
| Attention from the target name to the question explains correct answers | Not shown | The target attends to the question more than its neighbours, but equally for correct and wrong answers |
| The mechanism holds on other models, tasks, or the 50-name task | Untested | The attention analysis used one model on one shortened task; the 50-name gain was too small to study |

*Table 14. Summary of which conclusions the Part 2 results support.*

## 8 Limitations

### 8.1 One Model and a Shortened Task

All of the mechanism evidence comes from Qwen2.5-3B-Instruct on the 20-name variant, which is not the paper’s task. On the paper’s 50-name task, Qwen2.5-3B-Instruct showed only a small gain (1.00% to 6.00%) and Qwen2.5-1.5B-Instruct none, too few correct answers to block. Whether the same picture holds for Gemini, for larger models, or for other model families is not known.

### 8.2 Follow-ups Chosen After Seeing Results

Only the planned blocks in Section 5.2 and the main attention measures in Section 5.3 were decided before running. The random-control follow-up, the extra controls in Section 6.2, the comparison of the 10th name with its neighbours, the per-head analysis, and the choice of layer 31 were all made after seeing earlier results. The follow-up experiments in Section 6 had their decision rules fixed before they ran, but the choice of what to test was not independent of the data.

### 8.3 General Disruption and Additivity

The split of the question block’s effect into a question-specific part and general disruption assumes the two add. It is also not explained why hiding 9 tokens of copy 1’s list does more damage than hiding all 67–69 of them, and the size-matched controls hid list tokens only, never the header line.

### 8.4 Head Ablation

Heads were switched off by setting their output to zero rather than to their mean value. Zeroing can disrupt the model on its own, as the control heads’ small improvement shows, and C0 is close to the floor, which weakens the check that the target heads matter only under repetition.

### 8.5 Attention Is Not Information Flow

Attention weights show where a token looks, not what information it uses. The answer’s attention to the target name may follow from the answer being chosen rather than cause it. The blocks also never touched the suffix or the generated tokens, which can still see copy 1 directly.

### 8.6 Gemini Sample Size and Ceiling

The Gemini controls used 75 questions. With thinking at minimal, the baseline was 89.33%, so the repetition-type conditions could fix at most eight questions, and their Holm-corrected p-values (0.0859) sit just under the 0.1 threshold. The Gemini conclusions rest on small numbers of discordant questions, and run-to-run variation at temperature 0 is of a similar size (Section 2.2).

### 8.7 Thinking

Minimal thinking is described by Google as near-off, not off. The usage data reported zero thinking tokens for every call in that run, but the setting is still not an exact match to the paper’s non-reasoning models. Part 1’s gemini-3.6-flash results, and probably those of the other Gemini 3.x models in Part 1 (not checked), were produced with thinking on by default.

### 8.8 Multiple Comparisons

Holm correction was applied within each planned family, not across the whole of Part 2. The attention statistics and the comparisons labelled exploratory are uncorrected. Most of the key results in Sections 5 and 6 have p-values far below any reasonable threshold, but the Gemini results do not.

## 9 Conclusion

The paper’s causal-attention explanation holds up in the direction it predicts. On gemini-3.6-flash with thinking at minimal, putting the question before the names, or repeating only the names after the question, matched full repetition, while length-matched filler after the query did nothing and filler before it lowered accuracy. On Qwen2.5-3B-Instruct, blocking the second copy from the first copy’s question removed the whole repetition gain, and the part of the second copy that needs the question is its names, which is what the explanation says.

The explanation is incomplete in two ways. First, the effect is not cleanly about the question. Hiding any 9 tokens of the first copy’s list from the second copy removes about 70% of the gain, scattered or contiguous, near the target or far from it. The question removes about 15 points more than that. The second copy appears to depend on an intact first copy in a way that a simple “the names can now see the question” account does not describe, and hiding all of the first copy’s names hurts less than hiding a few of them, which is unexplained. Second, on Qwen the reordered prompts recover only part of the gain, so seeing the question first is not the whole of what repetition provides on that model, even though it was on Gemini.

Part 2 also changes how Part 1 should be read. gemini-3.6-flash thinks by default, and under the setting Part 1 used, each call spends about 190 of its 200 output tokens on thinking. With thinking at minimal, its baseline rose from 70.67% to 89.33%, and the leaked list-continuation answers that dominated Part 1’s baseline failures disappeared. Part 1’s “non-reasoning” framing for this model needs that caveat.

Two gaps could be worth addressing. First, running the blocks on a second model family, ideally on the paper’s 50-name task with a model strong enough to score above the floor, would show whether the result is specific to Qwen2.5-3B. Second, hiding the header line and other non-list tokens, and using mean rather than zero ablation, would help separate the question’s effect from general disruption.

## References

Holm, S. “A simple sequentially rejective multiple test procedure.” Scandinavian Journal of Statistics, 6(2):65–70, 1979.

Leviathan, Kalman, and Matias. “Prompt Repetition Improves Non-Reasoning LLMs.” arXiv:2512.14982, December 2025.

McNemar, Q. “Note on the sampling error of the difference between correlated proportions or percentages.” Psychometrika, 12(2):153–157, 1947.

Ok and Lee. “Lost in the Prompt Order.” arXiv:2601.14152, 2026 (ACL 2026 Findings).

Qwen Team. “Qwen2.5 Technical Report.” arXiv:2412.15115, 2024.

Shaier, Sanz-Guerrero, and von der Wense. “Asking Again and Again: Exploring LLM Robustness to Repeated Questions.” arXiv:2412.07923, 2024.

Springer et al. “Repetition Improves Language Model Embeddings.” arXiv:2402.15449, 2024 (ICLR 2025).

Widjaja, Kim, Kim, and Lee. “PARTREP: Learning What to Repeat for Decoder-only LLMs.” arXiv:2607.01792, 2026.

Wilson, E. B. “Probable inference, the law of succession, and statistical inference.” Journal of the American Statistical Association, 22(158):209–212, 1927.

Xu et al. “Re-Reading Improves Reasoning in Large Language Models.” arXiv:2309.06275, 2024 (EMNLP 2024).

## Appendix A Additional McNemar Tables

Tests against C2 for the open models, which complete the 13-test Holm families in Tables 5 and 6. b = questions only C2 answered correctly; c = questions only the row’s condition answered correctly.

### A.1 Qwen2.5-1.5B-Instruct, 50 names

| Comparison | b | c | p (raw) | p (Holm) |
|---|---|---|---|---|
| C1 QN vs C2 | 3 | 9 | 0.1460 | 1 |
| C3 QNQN vs C2 | 2 | 4 | 0.6875 | 1 |
| C4 NQF vs C2 | 3 | 8 | 0.2266 | 1 |
| C5 FNQ vs C2 | 2 | 9 | 0.0654 | 0.8125 |
| C6 NQQ vs C2 | 2 | 9 | 0.0654 | 0.8125 |
| C7 NQN vs C2 | 3 | 4 | 1 | 1 |

### A.2 Qwen2.5-3B-Instruct, 50 names

| Comparison | b | c | p (raw) | p (Holm) |
|---|---|---|---|---|
| C1 QN vs C2 | 16 | 4 | 0.0118 | 0.1064 |
| C3 QNQN vs C2 | 17 | 2 | 7.29×10⁻⁴ | 0.0095 |
| C4 NQF vs C2 | 15 | 6 | 0.0784 | 0.5085 |
| C5 FNQ vs C2 | 17 | 4 | 0.0072 | 0.0792 |
| C6 NQQ vs C2 | 14 | 5 | 0.0636 | 0.5085 |
| C7 NQN vs C2 | 15 | 3 | 0.0075 | 0.0792 |

### A.3 Qwen2.5-1.5B-Instruct, 20 names

| Comparison | b | c | p (raw) | p (Holm) |
|---|---|---|---|---|
| C1 QN vs C2 | 7 | 22 | 0.0081 | 0.0976 |
| C3 QNQN vs C2 | 6 | 9 | 0.6072 | 1 |
| C4 NQF vs C2 | 8 | 9 | 1 | 1 |
| C5 FNQ vs C2 | 6 | 11 | 0.3323 | 1 |
| C6 NQQ vs C2 | 6 | 7 | 1 | 1 |
| C7 NQN vs C2 | 8 | 1 | 0.0391 | 0.4297 |

### A.4 Qwen2.5-3B-Instruct, 20 names

| Comparison | b | c | p (raw) | p (Holm) |
|---|---|---|---|---|
| C1 QN vs C2 | 138 | 26 | 1.24×10⁻¹⁹ | 1.11×10⁻¹⁸ |
| C3 QNQN vs C2 | 104 | 16 | 5.50×10⁻¹⁷ | 3.85×10⁻¹⁶ |
| C4 NQF vs C2 | 146 | 6 | 5.66×10⁻³⁶ | 6.23×10⁻³⁵ |
| C5 FNQ vs C2 | 146 | 7 | 6.23×10⁻³⁵ | 6.23×10⁻³⁴ |
| C6 NQQ vs C2 | 157 | 2 | 3.48×10⁻⁴⁴ | 4.53×10⁻⁴³ |
| C7 NQN vs C2 | 87 | 9 | 3.64×10⁻¹⁷ | 2.91×10⁻¹⁶ |

### A.5 Exploratory Comparisons

| Comparison | Test | p (raw) |
|---|---|---|
| Block-Q1 vs block-random (20 correct only under block-Q1, 64 only under block-random) | Exact McNemar | 1.59×10⁻⁶ |
| C2-blocked vs block-Q1 (17 vs 10 discordant) | Exact McNemar | 0.2478 |
| Question from names only vs contiguous block (16 correct only under names-only, 48 only under contiguous) | Exact McNemar | 7.73×10⁻⁵ |
| Answer attention to copy 2’s list minus copy 1’s, correct vs wrong | Mann-Whitney | 0.55 |
| Answer attention to the target name, correct vs wrong (all layers) | Mann-Whitney | 5.06×10⁻²⁶ |
| Target name vs neighbours, attention to copy 1’s question, all layers | Wilcoxon | 1.53×10⁻²² |
| Target name vs neighbours, layers 24–35 | Wilcoxon | 2.80×10⁻⁴⁴ |
| Target-minus-neighbour difference, correct vs wrong, layers 24–35 | Mann-Whitney | 0.97 |
| Random block: near vs far loss rate (far-only group, 13 questions) | Fisher exact | 1 |
| Random block: answer shift vs position of hidden tokens | Spearman | 0.31 |

## Appendix B Ambiguities #12–#28

Part 2 continues the ambiguity log from Part 1. Each entry below is condensed; the full text, including the observation that prompted each decision, is in `ambiguities.md` in the repository.

| # | Issue | Decision |
|---|---|---|
| 12 | Gemini is not deterministic at temperature 0 (Part 1 baselines 54, 50, 51 correct) | Re-run C0 on the same day; report the Part 1 spread as the noise floor |
| 13 | The paper already has a padding control | Keep C4 as a stronger version (prose, no “ignore”, token-matched) and say it extends the paper’s |
| 14 | Duplicate target names (3 of 75 questions; 12 of the first 300) | Keep Part 1 scoring; list the affected questions |
| 15 | How the reordered and partial prompts are joined | Split at the last newline into N and Q; join every block with one newline; no rewording |
| 16 | What filler to use and how to match it | A fixed weather passage, cut to the closest token count of one query copy |
| 17 | Which tests form the Holm family | 13 per Gemini setting: each condition vs C0 and vs C2; Holm p < 0.1 |
| 18 | gemini-3.6-flash thinks by default, and Part 1 never turned it off | Run the Gemini controls twice: unchanged and with thinking at MINIMAL |
| 19 | Qwen’s default generation settings sample and penalize repeated tokens | Build a fresh greedy configuration with no repetition penalty |
| 20 | What counts as a clear repetition gain | C2 beats C0 with p < 0.1 and by at least 5 points (15 questions) |
| 21 | Filler length on Qwen | Same text and rule, counted with Qwen’s tokenizer |
| 22 | Both open models are at the floor on 50 names | Add a 20-name, 10th-name variant; report the 50-name results too |
| 23 | First-name-only and missing-space answers | Keep exact-match scoring; report C1’s upper bound and space-insensitive scores |
| 24 | What copy 2 is, what it may still see, and how blocks are chosen | Token segments by first non-space character; block only copy 2 from copy 1; four planned blocks |
| 25 | What counts as falling back to baseline | Share of gain removed: ≥75% baseline, 25–75% partial, <25% no effect |
| 26 | Averaging attention over heads can hide individual heads | Save per-head data; show one key layer per head, chosen after looking |
| 27 | The random control removed far more than expected | Follow-up with a second seed and a far-only version, with fixed rules |
| 28 | Shape of the blocks, which part of copy 2 needs the question, and whether the heads matter | Contiguous block, names-only and question-only blocks, neighbour comparison, and head ablation |

## Appendix C Reproducibility

All Part 2 code is in the `part2` folder of the repository, and every new experiment imports from Part 1’s `experiment.py`, which was not modified. Per-question results, logs, and figures are in `part2/results`.

| File | What it does |
|---|---|
| `phase0_literature.md` | Literature check (Section 1.1) |
| `experiment_controls.py` | Gemini controls, both thinking settings (Section 3) |
| `open_model_repro.py` | Open-model conditions, 50 and 20 names (Section 4) |
| `attention_analysis.py` | Validation, planned blocks, and attention measures (Section 5) |
| `phase3_random_followup.py` | Random-control follow-up (Section 6.1) |
| `phase3_extra_controls.py` | Contiguous, which-part, and head-ablation controls (Section 6.2) |
| `phase3_plots.py`, `phase5_plots.py` | All figures |

Software: Python 3.13, PyTorch 2.15.0, transformers 5.27.1, statsmodels for McNemar and Holm, and google-genai for the Gemini calls. Hardware: Apple M3 Pro, PyTorch MPS backend, float32. Only the Gemini experiments cost money: 1,232 calls in total (600 per thinking setting and 32 smoke-test calls), about US$0.73 at US$0.75 per million input tokens and US$3.75 per million output tokens. The open-model and attention experiments ran locally at no cost.
