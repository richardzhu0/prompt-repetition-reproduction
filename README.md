# prompt-repetition-reproduction

A two-part study of Leviathan, Kalman, and Matias, **"Prompt Repetition Improves Non-Reasoning LLMs"** ([arXiv:2512.14982](https://arxiv.org/abs/2512.14982)).

- **Part 1: Does it work?** A reproduction on six current Gemini models. **[Read the Part 1 report](part1/report%20%28part%201%29.pdf)**
- **Part 2: Why does it work?** A test of the paper's explanation, using reordered prompts on Gemini and attention blocking on a small open model. **[Read the Part 2 report](part2/report%20%28part%202%29.md)**

## What was found

**The paper's claim still holds true.** Repeating the prompt verbatim produced large, statistically significant accuracy gains on the NameIndex positional-retrieval task for five of the six models, with no measurable latency penalty. ARC-Challenge results were directionally consistent but did not reach significance at n=100.

**The paper's explanation is supported, but incomplete.** The paper says repetition helps because the second copy of the names can see the question in the first copy. Blocking that view removed the entire gain on Qwen2.5-3B-Instruct. However, hiding a few unrelated tokens of the first copy also removed most of it, so the question is not the whole story.

**gemini-3.5-flash scored lower under repetition** (85.78% to 81.78%). The drop was not statistically significant, but it is the only model tested that did not benefit.

---

## Part 1: Does it work?

### ARC-Challenge (n=100)

| Ordering | Baseline | Repetition | Δ | p-value |
|---|---:|---:|---:|---:|
| Question-first | 87.00% | 93.00% | +6.00 | 0.1094 |
| Options-first | 84.00% | 90.00% | +6.00 | 0.2632 |

### NameIndex (mean of three runs, n=75)

| Model | Baseline | Repetition | Δ |
|---|---:|---:|---:|
| gemini-2.0-flash-lite *(paper)* | 21.33% | 97.33% | +76.00 |
| gemini-3.1-flash-lite | 70.67% | 100.00% | +29.33 |
| gemini-3.5-flash-lite | 45.33% | 95.56% | +50.22 |
| gemini-3.5-flash | 85.78% | 81.78% | −4.00 |
| gemini-3.6-flash | 68.89% | 97.78% | +28.89 |
| gemini-3.7-flash | 80.00% | 94.22% | +14.22 |
| gemini-3.8-flash | 82.22% | 95.56% | +13.33 |

### Repetition count (gemini-3.6-flash)

| Repetitions | Template | Mean accuracy |
|---|---|---:|
| 1× | none | 68.89% |
| 2× | `<Query>\n<Query>` | 97.78% |
| 2× verbose | paper's template | 95.08% |
| 3× verbose | paper's template | 94.22% |
| 4× verbose | custom | 89.72% |

A bare newline outperformed every verbose variant. This does not support the paper's claim that 3× often substantially outperforms 2×.

### Mandarin instructions (gemini-3.6-flash)

| Condition | Baseline | Repetition |
|---|---:|---:|
| English | 68.89% | 97.78% |
| Mandarin | 70.67% | 93.78% |

### Latency (424 baseline / 425 repetition calls)

| | Median | Mean |
|---|---:|---:|
| Baseline | 2.60s | 5.99s |
| Repetition | 2.54s | 5.44s |

### Failure taxonomy

Every failure is assigned to one of five categories rather than scored as simply incorrect.

| Category | Definition |
|---|---|
| `ERROR` | API call did not complete; excluded from the denominator of 75 |
| `BLOCKED` | Provider returned a block instead of generated text |
| `EMPTY` | Model returned text, extractor found no name |
| `LEAKED` | Model answered, then continued into the next list item |
| `OTHER` | A single well-formed but incorrect name |

The effect arrives by different routes in different model families. On lite models, repetition removes ordinary wrong answers. On most flash models, many baseline failures run past the answer into the next list item, and repetition suppresses both the malformed output and the wrong answers.

Two questions about these failures were checked:

- **Does the extractor discard correct answers?** No. Across 312 failures (excluding `ERROR` and `BLOCKED`), the correct answer appeared in the raw output exactly once.
- **Do numbered answers like `23. Mary Lewis` name the item at that position?** Yes. Of 80 such wrong answers, 76 gave exactly the name at that number, and the other four match if a dropped first digit is restored. The model appears to have been counting through the list and stopped before the 25th name. *This corrects Appendix A of the Part 1 report.*

---

## Part 2: Why does it work?

### Order matters, not length (gemini-3.6-flash, minimal thinking, n=75)

| Prompt | Accuracy |
|---|---:|
| Names, question (baseline) | 89.33% |
| Question, names | 100.00% |
| Full prompt twice | 100.00% |
| Names, question, names | 100.00% |
| Names, question, filler of equal length | 89.33% |

Reading the names after the question was enough to match full repetition. Extra text after the prompt did nothing.

### Blocking the second copy (Qwen2.5-3B-Instruct, 20 names, n=300)

| Version | Accuracy | Gain removed |
|---|---:|---:|
| One copy | 12.67% | |
| Two copies | 62.33% | |
| Second copy cannot see any of the first copy | 14.00% | 97% |
| Second copy cannot see the first copy's question | 11.67% | 102% |
| Second copy cannot see 9 random list tokens of the first copy | 26.33% | 72% |
| Second copy cannot see any of the first copy's names | 47.33% | 30% |

Hiding the 9-token question did the most damage, as the paper's explanation predicts. Hiding 9 random list tokens also did a lot, and why that hurts more than hiding the whole list is not explained.

### Limitations

- The blocking results come from one model on a shortened 20-name task. On the paper's 50-name task, the gain was small on Qwen2.5-3B-Instruct (1.00% to 6.00%) and absent on Qwen2.5-1.5B-Instruct (1.67% to 1.00%).
- gemini-3.6-flash thinks by default, which Part 1 did not turn off. Its Part 1 results are therefore not strictly "non-reasoning". With thinking set to minimal, its baseline rose from 70.67% to 89.33%.

---

## Repository layout

| Path | Contents |
|---|---|
| `part1/` | Part 1 report, code, per-question results, and failure taxonomy |
| `part2/` | Part 2 report, code, per-question results, and figures |
| `ambiguities.md` | Decision log for both parts (#1–#11 for Part 1, #12–#28 for Part 2) |
| `experimentsOriginal/experiment.py` | Part 1 code that the Part 2 scripts import |
