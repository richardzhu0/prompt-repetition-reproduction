# Part 2, Phase 0: Literature check

Checked 2026-12-11. Papers were read from arXiv HTML (main text verbatim; some appendices only via a summary, marked below). The original paper was read from the local PDF.

## What each paper tested

| Paper                                                                              | Setting | Repetition tested | Controls | Mechanism evidence |
|------------------------------------------------------------------------------------|---|---|---|---|
| Leviathan, Kalman, Matias 2025 (arXiv 2512.14982), the original                    | 7 API models, 7 benchmarks incl. NameIndex, no reasoning | Whole prompt 2x, verbose 2x, 3x | **Padding**: query + "Ignore these periods..." + periods, char-length matched; no gain (Figs 2-3, bars only). Question-first vs options-first on MC tasks | None. Causal-attention account is stated, not tested. Lists "analyze attention patterns" and "reorder the prompt" as future work |
| PARTREP: Widjaja, Kim, Kim, Lee 2026 (arXiv 2607.01792)                            | Qwen2.5-3B, Llama-3.2-3B, Gemma-4-E4B; 7 MC/math benchmarks + RULER | Selected high-NLL prompt tokens appended after "Pay attention to these key tokens:" | Repeating low-NLL or random tokens works less well (App. B.1, Fig. 4, no numbers). No filler, no reordering, no question-vs-data split | None. Mechanism assumed, citing Xu et al. and Springer et al. No attention analysis, no mask intervention |
| Ok & Lee 2026, "Lost in the Prompt Order" (arXiv 2601.14152, ACL 2026 Findings)    | 21 decoder-only models 0.5B-9B (Llama 3, Qwen 2.5/3, Gemma 2); LogiQA, RACE, SciQ | Options only, repeated after context (QOC to QOCO: 54.5 to 62.8) | Reordering is the main result: context-question-options beats question-options-context by ~14.7 pts. No filler control | **Causal tests**: masking option-to-context attention drops CQO 69.3 to 42.5; activation patching +6.0. Layer-wise option attention (observational). Flan-T5 gap 2.3 vs decoder 14.7 |
| Re2: Xu et al. 2024 (arXiv 2309.06275, EMNLP 2024)                                 | davinci-003, ChatGPT, Llama-2, GPT-4o-mini; 14 reasoning datasets; CoT and no-CoT | Question 2x with "Read the question again:"; 1 to 5 reads (2 best) | None of filler, reordering, partial repetition | Observational only: attention heatmap averaged over all layers and heads (Llama-2); question share of attention 0.32 to 0.40 (App. D) |
| Echo embeddings: Springer et al. 2024 (arXiv 2402.15449, ICLR 2025)                | Mistral-7B, Llama-2-7B, S-Llama-1.3B; MTEB (embeddings only) | Whole input 2x, pool the second copy | Compute-matched echo; whole-model bidirectional attention swap; BERT/RoBERTa | Synthetic early- vs late-discriminative sentences show second-copy early tokens carry later information. No attention analysis, no copy-2-to-copy-1 mask. No generative QA |
| Shaier, Sanz-Guerrero, von der Wense 2024 (arXiv 2412.07923), cited by the original | GPT-4o-mini, DeepSeek-V3, Llama-3.1-8B, Mistral-7B, Phi-4; SQuAD, HotPotQA, NQ | **Question only**, 1x/3x/5x, placed after the context | None | None. Result: no significant change (up to +6 pts on some cells) |

## Coverage of the Part 2 conditions

N = name list, Q = question, F = length-matched neutral filler.

| Condition | Already done? | Decision |
|---|---|---|
| C0 NQ (baseline), C2 NQNQ (repetition) | Part 1 | Keep (same-day re-run; see Ambiguity #12) |
| C1 QN, question first, 1x | Not for NameIndex. Ok & Lee show order matters on MCQA but did not ask whether reordering recovers the repetition gain | Keep (NameIndex is data-first, so C1 applies) |
| C3 QNQN, question first, repeated | No | Keep (added 2026-12-11): tells whether repetition adds anything once the question already comes first |
| C4 NQF, query + filler | Partly: original paper's Padding (periods + "ignore", char-matched, old models, figure only) | Keep as the stronger version (Ambiguity #13) |
| C5 FNQ, filler + query | No | Keep |
| C6 NQQ, repeat question only | Partly: Shaier 2024 (reading comprehension, different models), null result | Keep: cheap, and it pairs with C7 |
| C7 NQN, repeat names only | Closest: Ok & Lee option repetition (MCQA) | Keep |
| 3a per-layer copy-1 vs copy-2 attention, correct vs incorrect | No. Re2 averaged all layers; Ok & Lee measured option attention, not copies | Keep |
| 3b block copy 2 from attending to copy 1 | No. Closest: Ok & Lee option-to-context masking; Echo whole-model bidirectional swap | Keep: this is the new contribution |
| Phase 4 Flan-T5 C0 vs C2 (NQ vs NQNQ) | No for repetition. Ok & Lee used Flan-T5 for the order effect only | Keep as optional |
