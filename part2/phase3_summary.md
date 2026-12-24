# Part 2, Phase 3: Looking inside the model

Run on Qwen2.5-3B-Instruct (fp32, eager attention, MPS) with the 20-name NameIndex task ("What's the 10th name?"), the Phase 2 setting where repetition clearly helps: C0's (names, question) accuracy of 12.7% vs C2's (the whole query twice) accuracy of 62.3%, 300 questions, a gain of 49.7 points. Prompts, decoding (greedy, 30 new tokens) and scoring are identical to Phase 2. There are no API calls.

Code: `attention_analysis.py` (validation, 3b, 3a), `phase3_random_followup.py` (random-control follow-up), `phase3_extra_controls.py` (four extra controls), `phase3_plots.py` (figures). Ambiguities #23-#28 in the root `ambiguities.md`.

Only the 3b blocks, their statistics and the 3a measures were planned before running. Everything after the first 3b result (the random-control follow-up, the four extra controls, the per-head analysis and layer 31) was chosen after seeing results and is reported as follow-up work, with decision rules fixed before each run.

## Main finding

When copy 2 of the query cannot see copy 1's question, the repetition gain disappears: accuracy falls from 62.3% to 11.7%, back to the C0 baseline (12.7%). Hiding the question only from copy 2's names removes 91% of the gain; hiding it only from copy 2's question removes 23%. This matches the paper's causal-attention account: names that come after the question can use it.

The effect is not purely about the question. Hiding 9 tokens of copy 1's name list from copy 2, scattered or in one run, already removes about 70% of the gain (34-36 points). Copy 1's question removes about 15 points more than that, about 30% of the gain, if the two kinds of damage add. The rest of the drop is general disruption from hiding part of copy 1.

## Terms

The C2 prompt, after the chat template, is split into labelled token segments (Ambiguity #24):

| Segment | Contents |
|---|---|
| prefix | system prompt and `<|im_start|>user\n` (30 tokens) |
| N1, Q1 | copy 1: "Here's a list of names:" + the list (67-69 tokens, depending on the names), then the question (9 tokens) |
| N2, Q2 | copy 2: the same again |
| suffix | `<|im_end|>\n<|im_start|>assistant\n` (5 tokens); its last token is the answer position |

The merged token `?\n` between the copies belongs to Q1. "Blocking" means the chosen copy-2 tokens get zero attention weight on the chosen copy-1 tokens, through a custom 4D attention mask. Copy 2 still sees the prefix and itself; the suffix and the generated answer still see everything; token positions are unchanged. "Gain removed" = (C2 - blocked) / (C2 - C0), with a paired bootstrap 95% CI.

## Step 0: validation (all passed)

| Check | Result |
|---|---|
| Determinism: C0 twice on 20 questions, standard `generate()` | 20/20 identical, and identical to Phase 2 |
| Custom-mask decoding loop, nothing blocked, C2 | 300/300 identical to Phase 2, token for token |
| Blocking code applied to 1x (C0) prompts | nothing to block; 300/300 identical to Phase 2 |
| Blocks take effect (attention weights, first 5 questions) | largest weight on a blocked pair = exactly 0 for all four blocks; rows sum to 1 within 5.4e-7 |
| Token segments | no token spans two segments in any of the 600 prompts |

For the head ablation (below), the same loop with the ablation hook but no heads selected reproduced Phase 2 on 3 questions for both C0 and C2, and the selected heads' outputs were exactly zero.

## 3b: Blocking copy 2 from copy 1 (planned)

![Intervention results](results/figures/phase3b_intervention.png)

| Version | Copy 2 cannot see | Correct / 300 | 95% CI | Gain removed (95% CI) | Label (#25) |
|---|---|---|---|---|---|
| C0 | (one copy) | 38 (12.7%) | 9.4-16.9% | | |
| C2 | (nothing blocked) | 187 (62.3%) | 56.7-67.6% | | |
| C2-blocked | all of copy 1 (76-78 tokens) | 42 (14.0%) | 10.5-18.4% | 97% (91-104%) | back to baseline |
| block-Q1 | copy 1's question (9) | 35 (11.7%) | 8.5-15.8% | 102% (94-111%) | back to baseline |
| block-N1 (control) | copy 1's names (67-69) | 142 (47.3%) | 41.8-53.0% | 30% (19-40%) | partial |
| block-random (control) | 9 random copy-1 list tokens, never the target name | 79 (26.3%) | 21.7-31.6% | 72% (62-83%) | partial |

Exact McNemar, Holm across these 8 planned tests, alpha 0.1:

| Comparison | Only first correct | Only second correct | p (Holm) |
|---|---|---|---|
| C2-blocked vs C2 | 0 | 145 | 3.1e-43 |
| C2-blocked vs C0 | 14 | 10 | 1 (n.s.) |
| block-Q1 vs C2 | 0 | 152 | 2.8e-45 |
| block-Q1 vs C0 | 18 | 21 | 1 (n.s.) |
| block-N1 vs C2 | 24 | 69 | 1.3e-05 |
| block-N1 vs C0 | 106 | 2 | 2.2e-28 |
| block-random vs C2 | 7 | 115 | 1.3e-25 |
| block-random vs C0 | 64 | 23 | 3.8e-05 |

Exploratory: block-Q1 is worse than block-random (20 vs 64 discordant questions, p = 1.6e-06); C2-blocked and block-Q1 do not differ (17 vs 10, p = 0.25).

- Hiding the 9 question tokens does as much as hiding all 76-78 tokens of copy 1.
- Hiding all 67-69 name tokens removes only 30%, less than hiding 9 of them (about 70%; see below). Why hiding part of the list hurts more than hiding all of it is not explained.
- Blocked answers spread out again: 155-160 of 300 within 2 places of the 10th name, like C0 (160) and unlike C2 (279). Answers that were not a name from the list: 19 (C2-blocked), 14 (block-Q1), 1 (block-N1), 1 (block-random), mostly a single word such as a first name.

## Follow-up 1: the random control (Ambiguity #27)

The random control removed far more than a control was expected to. Two explanations were tested: collateral damage near the target, or general fragility.

Part A, saved results only:
- The code reproduces all 300 saved random draws.
- 280 of 300 questions had at least one hidden token near the target (8th-12th name), so near vs far could not be compared from these data (far-only: 13 questions C2 got right; 62% lost vs 61% for near, Fisher p = 1).
- Wrong answers overshoot: of 220 wrong answers that were list names, 93 were the 11th name and 29 the 9th; the shift did not depend on whether the holes fell before or after the target (Spearman rho = -0.07, p = 0.31).

Part B, two new versions, 300 questions each:

| Version | Correct / 300 | Gain removed (95% CI) | vs original random |
|---|---|---|---|
| block-random (original) | 79 (26.3%) | 72% (62-83%) | |
| random, second seed | 82 (27.3%) | 70% (61-80%) | 37 vs 34, p = 0.81 |
| random, far only (no token within 2 places of the 10th name) | 81 (27.0%) | 71% (61-82%) | 30 vs 28, p = 0.90 |

Both differ from C2 (Holm p < 1e-24). By the fixed rules: the second seed is stable (+1.0 point), and far-only removes 71% (above the 50% cutoff), so copy 2 is hurt by hiding list tokens anywhere in copy 1, not by hitting the target's neighbourhood. Wrong far-only answers still overshoot (203 of 217 land after the 10th name).

## Follow-up 2: four extra controls (Ambiguity #28)

Holm across these 11 McNemar tests, alpha 0.1. All significant except the two C0 rows.

| Version | Correct / 300 | 95% CI | Gain removed (95% CI) |
|---|---|---|---|
| Contiguous: one run of 9 copy-1 list tokens hidden from copy 2 | 84 (28.0%) | 23.2-33.3% | 69% (59-79%) |
| Copy 1's question hidden from copy 2's names only | 52 (17.3%) | 13.5-22.0% | 91% (81-101%) |
| Copy 1's question hidden from copy 2's question only | 152 (50.7%) | 45.0-56.3% | 23% (15-32%) |
| Layer 31 heads 7, 8, 12, 15 switched off, C2 | 143 (47.7%) | 42.1-53.3% | 30% (20-39%) |
| Layer 31 control heads 0, 1, 2, 11 switched off, C2 | 198 (66.0%) | 60.5-71.1% | -7% (-13 to -2%) |
| Heads 7, 8, 12, 15 switched off, C0 | 38 (12.7%) | 9.4-16.9% | |
| Control heads switched off, C0 | 39 (13.0%) | 9.7-17.3% | |

| Comparison | Only first correct | Only second correct | p (Holm) |
|---|---|---|---|
| contiguous vs C2 | 3 | 106 | 6.0e-27 |
| contiguous vs block-Q1 | 62 | 13 | 5.9e-08 |
| from names only vs C2 | 2 | 137 | 3.1e-37 |
| from names only vs block-Q1 | 25 | 8 | 0.018 |
| from question only vs C2 | 9 | 44 | 6.1e-06 |
| from question only vs block-Q1 | 117 | 0 | 1.2e-34 |
| target heads off vs C2 | 10 | 54 | 1.2e-07 |
| control heads off vs C2 | 14 | 3 | 0.038 |
| target heads off vs control heads off | 7 | 62 | 3.3e-11 |
| C0, target heads off vs C0 | 12 | 12 | 1 (n.s.) |
| C0, control heads off vs C0 | 6 | 5 | 1 (n.s.) |

Exploratory: names-only is worse than contiguous (16 vs 48 discordant questions, p = 7.7e-05).

**1. Contiguous control.** By the fixed rule (50% or more), any solid block of copy 1's list hurts: one run of 9 list tokens removes 69%, the same as scattered tokens (about 70%). The shape of the block is not why the question does more. The question still removes significantly more than the contiguous block.

**2. Which part of copy 2 needs the question.** By the fixed rule (names-only at least 75%, question-only under 25%), this matches the paper's mechanism: the names need the question. Two qualifications: part of the 91% (45.0 points) is the same general disruption, and names-only removes about 11 points more than the contiguous block (34.3 points), a comparison that is not perfectly matched (the contiguous block hid tokens from all of copy 2); and the question-only block still removes 23%, with the full block-Q1 removing significantly more than names-only (p = 0.018).

**4. Head ablation.** Mixed by the fixed rule: switching off the four heads removes 30% of the gain (needed for "the heads are needed": 50%), while the control heads remove none. On C0, accuracy is unchanged (38/300), but 131 of 300 outputs changed (12 questions gained, 12 lost), and C0 is near the floor, so this is a weak test of whether the heads matter only for repetition. Switching off the control heads slightly improved C2 (p = 0.038), so zeroing heads is not a neutral operation.

(Item 3 is under 3a.)

## How much of the drop is the question itself

| Block (all from copy 2) | Drop from C2 (points) |
|---|---|
| Copy 1's question (block-Q1) | 50.7 |
| Copy 1's question, from copy 2's names only | 45.0 |
| 9 random copy-1 list tokens (three versions) | 35.0-36.0 |
| One run of 9 copy-1 list tokens | 34.3 |
| All 67-69 copy-1 name tokens (block-N1) | 15.0 |

Copy 1's question removes about 15 points more than a size-matched block of list tokens (50.7 vs 34.3-36.0), about 30% of the 49.7-point gain. This assumes the question's effect and the general disruption add up, which is not tested. All size-matched blocks hid list tokens; the header "Here's a list of names:" was never hidden on its own.

## 3a: Attention (standard causal mask, no blocking; planned measures, follow-up per-head and neighbour analyses)

Attention weights for all 36 layers and 16 heads, saved per question as [questions, layers, heads]. Figures average over heads with 95% CIs over questions (Ambiguity #26). Correct/incorrect refers to C2 (187 / 113). p-values here are exploratory.

**Where the answer position looks** ([figure](results/figures/phase3a_answer_attention_by_segment.png)). About 46% of its attention goes to the prefix and 22% to the suffix, typical sink behaviour. Of the rest, copy 2's list gets slightly more than copy 1's (layers 24-35: 0.21 vs 0.18), both less than C0's single list (0.35). The copy-2-minus-copy-1 difference is the same for correct and incorrect answers (p = 0.55). The questions get little attention (Q1 0.04, Q2 0.06).

**Does copy 2's target name look at copy 1's question? (item 3 corrects the first analysis)** Compared with the average of all other names, the 10th name looked at copy 1's question less (0.029 vs 0.040 per token). That comparison was confounded by position: along copy 2's list, attention to copy 1's question falls from the 1st name (0.057, the name closest to copy 1's question) to 0.027-0.030 for the 7th-11th and 0.022-0.024 for the 12th-19th, then jumps for the 20th (0.050). Averaging the 9th and 11th cancels the local trend around the 10th. Compared with its neighbours (the 9th and 11th), the 10th name looks at copy 1's question more: 0.0295 vs 0.0273 over all layers (Wilcoxon p = 1.5e-22) and 0.0352 vs 0.0274 in layers 24-35 (p = 2.8e-44), most in layers 27-32. The difference is the same for correct and wrong answers (layers 24-35: +0.0078 vs +0.0078, p = 0.97), so it is not shown to matter for the gain.

![Copy 2's target name vs its neighbours](results/figures/phase3a_target_name_to_question.png)

Left: the 10th name vs the average of the 9th and 11th, by layer; the gap opens in layers 26-33. Right: attention to copy 1's question by position in copy 2's list, averaged over layers, with a small bump at the 10th name.

**Does the answer read the target name?** ([figure](results/figures/phase3a_answer_to_target_name.png)). Yes, in late layers (27-33): more from copy 2 (layers 24-35: 0.026) than from copy 1 (0.010) or C0's single list (0.018), and about twice as much when the answer is correct (0.032 vs 0.017; p = 5e-26 on the all-layer average). Because a model about to output a name naturally attends to it, this may reflect the answer being chosen rather than cause it.

![Answer position attention to the target name](results/figures/phase3a_answer_to_target_name.png)

**Per head, layer 31** ([figure](results/figures/phase3a_layer31_heads.png)), the layer with the most answer-to-target attention, chosen after seeing the curves:
- Heads 7, 8, 12 and 15 attend strongly to the target in copy 2: 0.29, 0.30, 0.37 and 0.48 when the answer is right, 0.12, 0.13, 0.14 and 0.17 when wrong. Over all questions they attend far more to the target in copy 2 (0.23-0.36) than in copy 1 (0.03-0.05). They also attend to it in C0 (0.08-0.09), so they are not repetition-only heads. The other heads stay below 0.06, except head 5 (0.11 right, 0.08 wrong).
- For "target name looks at copy 1's question more than other names", some heads are positive (head 6 +0.042, head 0 +0.028, head 13 +0.024) and others negative (head 8 -0.015, head 5 -0.011). This per-head check used the all-other-names comparison, which is confounded by distance.

## What Phase 3 shows

1. Hiding copy 1's question from copy 2's names removes 91% of the gain; hiding it from copy 2's question removes 23%. This matches the paper's account, but part of the 91% is general disruption: about 11 points beyond a size-matched block.
2. Hiding 9 tokens of copy 1's name list from copy 2 already removes about 70% of the gain (34-36 points). Copy 1's question removes about 15 points more, assuming the two kinds of damage add.
3. In late layers, copy 2's 10th name attends to copy 1's question slightly more than its neighbours do, but no more when the answer is right. At layer 31 (chosen after looking), four heads attend strongly to the target in copy 2.
4. Switching off those four heads removes 30% (20-39%) of the gain. C0's accuracy is unchanged, though 131 of its outputs change. Four control heads remove none.

This matches the direction of Ok & Lee (2026), who found that masking option-to-context attention drops accuracy on multiple-choice tasks, and extends it to repetition with copy-level blocks and size-matched controls.

## Limits

- One model (Qwen2.5-3B) and one task variant (20 names). The 50-name task showed only a small gain on this model (1.0% to 6.0%) and none on Qwen2.5-1.5B, too small to block.
- All checks after the first 3b result were chosen after seeing results; layer 31 and its heads were picked after looking at the curves.
- The split of the drop into "question" and "general disruption" assumes the two add.
- Size-matched blocks hid list tokens only, never the header.
- Head ablation sets outputs to zero, which can disrupt the model on its own (the control heads changed C2 slightly); C0 is near the floor, which weakens the C0 check.
- Attention-to-target may follow the answer rather than cause it; attention weights are not the same as information flow.
- Generated tokens and the suffix were never blocked, so copy 1 can still reach the answer directly.

## Open questions

- Why hiding part of copy 1's list (9 tokens, about 70% removed) hurts more than hiding all of it (67-69 tokens, 30% removed).
- Which heads or layers carry the other 70% of the gain left after switching off the four layer-31 heads.
- Whether the results hold on another model family.
- Whether hiding the header, or mean ablation instead of zeroing, changes the picture.

## Files

| File | Contents |
|---|---|
| `results/phase3_validation_run.log`, `results/phase3_open_qwen2.5-3b_n20_validation.json` | Step 0 checks |
| `results/phase3_open_qwen2.5-3b_n20_intervention_results.json`, `..._intervention_summary.json`, `results/phase3_intervention_run.log` | 3b |
| `results/phase3_open_qwen2.5-3b_n20_random_followup_part_a.json`, `..._random_followup_results.json`, `..._random_followup_summary.json`, `results/phase3_random_followup_run.log` | follow-up 1 |
| `results/phase3_open_qwen2.5-3b_n20_extra_results.json`, `..._extra_summary.json`, `..._extra_name_attention.npz`, `results/phase3_extra_controls_run.log` | follow-up 2 |
| `results/phase3_open_qwen2.5-3b_n20_attention.npz`, `results/phase3_attention_run.log` | 3a |
| `results/figures/*.png` | five figures |
