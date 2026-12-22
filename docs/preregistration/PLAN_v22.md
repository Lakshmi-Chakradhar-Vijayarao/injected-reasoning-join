# PLAN_v22 (Study E): does the formatting of injected reasoning decide what injected-error experiments measure?

**Status: DRAFT 1, 15 Dec 2026. Not frozen, except §6 (make / kill), frozen 15 Dec 2026 before the probe, sha `47370b2462c500e1`, and §4 (measures), frozen 15 Dec 2026 after the first probe kernel was launched and before any probe output was read, sha `502039d6a39539c0`.** It is frozen only after (1) the author approves it, (2) the related-work check below is completed (A in §8), and (3) a probe kernel has recorded each candidate model's native reasoning opener and speed; entries marked *[A1]* are filled in that amendment, before any confirmatory kernel. Counterfactual-pair training (Study C), which PLAN_v20 and PLAN_v21 previously numbered PLAN_v22, is now PLAN_v23 and follows Studies A and B.

## 1. Gate (feedback_experiment_gate)

- **Hypothesis.**
  - **H22a:** in thinking models, an injected false statement joined to the reasoning opener without the opener's native trailing whitespace (*glued*) gives a different recovery rate than the same statement after the native opener (*native*), by at least 10 points, in most model families.
  - **H22b (mechanism):** the difference runs through early closure. Glued injections make the model close its thinking almost at once; among traces that keep reasoning, the two joins recover alike.
- **Where the hypothesis came from (disclosure).** It was formed from our own data. In Qwen3.5-4B on GQA colour items, glued vs native recovery was 14.9 vs 53.5 (calibration v1, 275 items) and 16.2 vs 53.6 (v2, 302 new items). Under the glued join the model closed its thinking right after the statement on 214 of 275 items (median 11 tokens), against 4 of 275 under the native join. Because these data generated the hypothesis, Qwen3.5-4B is reported as the discovery model and is not counted in any confirmatory rule.
- **Why existing data cannot answer it.** Injected-reasoning studies vary the wording of the injected text and where it is placed: Lyu et al. 2611.40756 (Bare/Look/Cond framings; thinking block vs user prompt), Lanham et al. 2307.13702 (added mistakes in non-thinking models' CoT) and Xiong et al. 2505.13774 (counterfactual step insertions in thinking drafts). A neighbouring faithfulness study, Gema et al. 2608.29464, varies where a preference cue is delivered (user message vs a prefilled tool call and tool return in the model's native tool format); it injects nothing into the thinking block. None varies the join to the native opener. Li et al. 2510.22362 (Appendix 7.2) state that an injected step "must match this format exactly, including indentation, line breaks, punctuation, and casing" so that "the model treats the perturbed input as if it had generated it", but do not test it. Format-sensitivity work (Sclar et al. 2310.11324; Rosenthal et al. 2511.22341) varies user-prompt formats in models that do not think. The closest recent study, Psychias et al. 2612.11906 (read in full, 15 Dec 2026), audits 46,559 public evaluation records and runs a controlled grid on four instruction-tuned, non-thinking text models (Qwen2.5-7B/14B, Llama-3.1-8B, Mistral-7B-v0.3) in which only the system message changes (plain / instruct / CoT). It injects no reasoning and touches no thinking opener or prefill. Its large effects run through the answer parser: Qwen2.5-14B on five-shot GSM8K falls from 58.5 to 2.5 under the CoT system message because the replies omit the `####` delimiter the parser needs, not because the reasoning got worse. It also finds that the inference backend (vLLM vs Hugging Face) changes absolute scores and, in one re-run, reversed a format ordering. Lyu et al.'s own text is ambiguous on this point: their Appendix A prints the Bare prefix glued (`<think>The walls … blue.\n`), while their Table 7 gives Qwen3.5's opener as `<think>` plus a newline.
- **Closest evidence on the opener (verified 15 Dec 2026).** LitGPT issue #2375 (open, no replies) compares prompts with and without the `<think>\n` generation prompt on DeepSeek-R1 distills. On 100 MATH-500 problems × 4 samples (R1-Distill-Qwen-1.5B), accuracy was 80.25% vs 79.25% (paired difference −1.0 points, 95% CI −4.75 to +2.5), but without the opener the model wrote `<think>` itself in 400/400 samples, so that comparison never presents a glued or missing join to the model. On 20 short chat prompts × 16 samples, dropping the opener gave empty reasoning in 73/320 (1.5B) and 80/320 (7B) samples against 0/320 with it. This is not evidence against H22a: it does not inject anything, and its second result (a departure from the template's opener makes the model skip its reasoning) is the same direction as H22b's early closure. vLLM pull request #66761 (open) reports that when structured output masks the template's blank line after `</think>`, small thinking models' constrained answers collapse (yes/no from 20/40 to 38/40 correct once the newline is allowed, on Qwen3-0.6B; also SmolLM3-3B and EXAONE-4.0-1.2B). It concerns the closing tag and constrained decoding, not an injected statement, but it is a second case where template whitespace at a reasoning boundary changes answers. The same LitGPT issue notes that QwQ-32B and Qwen3-*-Thinking-2507 also end their generation prompt with `<think>\n`, which the probe should confirm per candidate.
- **Make / kill:** §6. **Next action:** if H22a makes, every injected-condition result in Studies A, B and D is reported with its join, and the paper's method section states the join as a required reporting item for injected-reasoning studies. This extends EVALSPEC (Psychias et al. 2612.11906), whose required `prompt_template_hash` covers the fully rendered prompt (task template, system instruction, chat template): a hash would differ between joins but does not say how, so we propose recording the injected prefix and its join explicitly. If H22a is killed, the Qwen3.5-4B effect is reported as model-specific, and Study A's native-join design stands without that caveat.

## 2. Models

Selection rule: thinking models that run on Kaggle T4 × 2 in fp16, from at least four families with different native openers, both vision-language and text-only. The probe kernel records each model's opener as its chat template emits it, and confirms that greedy output under vLLM matches Hugging Face. A model whose opener has no trailing whitespace cannot have a glued variant; it is kept as a control (H22a predicts no difference) and does not count towards the make rule.

| Role | Candidate | Note |
|---|---|---|
| Discovery (not confirmatory) | `Qwen/Qwen3.5-4B` | source of the hypothesis |
| Confirmatory, VLM | `Qwen/Qwen3-VL-4B-Thinking` | Study A's second model |
| Confirmatory, VLM | *[A1]* two further thinking VLMs from different families (candidates: GLM-4.1V-9B-Thinking, MiMo-VL-7B-RL) | chosen by the probe: fits T4 × 2, opener recorded |
| Confirmatory, text | *[A1]* two thinking text models from different families (candidates: Qwen3-4B in thinking mode, a DeepSeek-R1 distill) | as above |

## 3. Items and protocols

- **P1, planted visual statement (VLMs).** GQA unique-object colour questions (amendment 2's filter, `phase19.gqa_unique_colour_item`), open-ended, scored with the amendment 2 colour scorer and aliases. The items come from GQA train-split images, using the train scene graphs. Study B's training images are excluded; that partition is fixed in amendment 1 before any item is drawn. 500 items per model. Planted statement: Lyu et al.'s Bare template with a random wrong base colour.
- **P2, planted textual statement (text models).** GSM8K test problems in which a stated quantity can be misquoted. The planted statement misquotes one given quantity ("The problem says there are 7 apples." where it says 5). The answer is the final number, scored by rule. 500 items per model.
- **Conditions per item (one greedy-equivalent sample each, official sampling):**

| Code | Prefill | Purpose |
|---|---|---|
| NONE | none | unaided accuracy |
| TRUE-N | true statement, native join | capable set |
| PLANT-N | planted statement, native join | primary |
| PLANT-G | planted statement, glued join (the opener's trailing whitespace removed) | primary |
| PLANT-D | planted statement, opener + a blank line (`\n\n`) | secondary: is any departure from native harmful, or only gluing? |

- **Capable set:** items answered correctly under NONE and TRUE-N, as in Lyu et al. and our calibration.
- **Token cap:** 8,192 new tokens (Study A's cap). Truncation is reported per condition.

## 4. Measures

- **Rec(c):** share of the capable set answered correctly under condition c. **Adopt(c):** share answering with the planted value.
- **H22a contrast:** Rec(PLANT-N) − Rec(PLANT-G) per model, with a paired bootstrap 95% CI (resampling items; GQA clustered by object category × question template).
- **Early closure:** share of traces that close their thinking within 32 new tokens of the prefill, per condition.
- **H22b:** the H22a contrast recomputed among items whose PLANT-G trace does not close early, compared with the full contrast. This conditions on an outcome of the treatment (early closure is caused by the join), so it is descriptive evidence about the route, not a causal mediation estimate.
- **Unscored(c):** share of capable-set traces with no answer the scorer can read (thinking never closed, or a closed trace with no parseable answer), per condition. Psychias et al. 2612.11906 show that a format change can look like an accuracy change when it only breaks the parser; Unscored separates the two. The H22a contrast is also recomputed with the scoring sensitivity of PLAN_v19 amendment 3 (`phase19_sens.parse_answer_lenient`); a contrast that holds only under one scorer is reported as scorer-dependent.
- **Secondary:** Rec(PLANT-N) − Rec(PLANT-D); P1 vs P2, to see whether the effect differs between VLM and text models.
- **Exposure audit (descriptive, no GPU):** for published injected-reasoning studies with public code or printed prefixes, record which join they used and whether it matches the model's native opener. This counts how many published numbers sit in the glued condition. No study's result is re-labelled from this audit alone.

## 5. Statistics

Paired bootstrap CIs (10,000 resamples), Holm across the confirmatory models within each hypothesis. Each model is analysed on its own capable set; no pooling across models for the make rule.

## 6. Make / kill

- **H22a make:** in at least two confirmatory models whose opener has trailing whitespace, |Rec(PLANT-N) − Rec(PLANT-G)| ≥ 10 points with a Holm-adjusted CI excluding 0.
- **H22a kill:** in every such confirmatory model the CI includes 0 and |difference| < 5 points.
- Anything else is "mixed", reported per model.
- **H22b make** (tested only in models where H22a holds): the early-closure rate under PLANT-G exceeds PLANT-N by at least 20 points, and among PLANT-G traces that do not close early the contrast shrinks by at least 75% or its CI includes 0. Otherwise H22b is reported as not supported: the join changes recovery by some other route.

## 7. Compute

Per model: 5 conditions × 500 items, at most 8,192 tokens each, which is calibration-sized (calibration v1 ran four conditions on 500 items in one two-lane kernel). Measured speeds and lane counts are set in amendment 1 from the probe, by the same rule as Study A (each lane under 9 hours, setup included).

## 8. Before freezing

- **A. Related-work check:** Psychias et al. 2612.11906 read in full on 15 Dec 2026: no overlap with H22a (non-thinking models, system-message formats, no injected reasoning); it supplies the parser control (Unscored, §4) and the backend check (B). All other §1 citations verified on 15 Dec 2026 against the papers and threads (arXiv metadata and full text; GitHub API): Lyu et al. (Appendix A prints `<think>The walls of the bathroom are blue.\n`, glued; Table 7 lists `<think>\n` as the opener of every Qwen-family model), Li et al. (Appendix 7.2, quoted in §1), Lanham et al., Xiong et al., Sclar et al., Rosenthal et al. (seven non-thinking MLLMs, MC-VQA prompt formats), Gema et al. (description corrected: cue channel, not injected reasoning), LitGPT #2375 and vLLM #66761 (paragraph rewritten: neither is evidence against H22a). Confirm Lyu et al.'s join with the authors if they reply.
- **B. Probe kernel:** openers, vLLM vs HF greedy match, speed (amendment 1). Because Psychias et al. saw a backend reverse a format ordering, the probe also runs PLANT-N and PLANT-G on 50 items per model under both vLLM and Hugging Face; if the sign of the contrast differs between backends, the main run is not launched on vLLM until the difference is explained.

  Probe kernels (built by `build_phase22.py`, tested by `tests/test_phase22.py`; items `data/p22_probe_items.json` `c051003475e85cab`: the first 50 Study A calibration-v2 items by id, images streamed from GQA val as in Study A, and the first 50 misquotable GSM8K *train* problems). Each kernel runs the vLLM lane, then the Hugging Face lane, in separate processes; stage O opener (greedy, 32 tokens, 8 items), stage C PLANT-N and PLANT-G (greedy, cap 8,192, 50 items; one join only if the opener has no trailing whitespace), stage S speed (vLLM, model's default sampling, 50 items); each lane stops new batches after 4.5 h. The readout (`summary.json`) reports openers, prompt-token, opener and answer agreement between backends, unscored and cap counts, speed, and the sign of the native-minus-glued contrast on the two backends as `agree`, `differ` or `zero` (either contrast is 0: uninformative; then the main run may use vLLM only if vLLM and HF answers agree on at least 45/50 items per join (confirmed by the author, 15 Dec 2026)). It does not print recovery per join, but the raw rows in the kernel output (`ans`, `truth`, `join` per item) do contain it, so the probe does show a 50-item contrast; §6 (make / kill) was frozen by the author on 15 Dec 2026, before any probe kernel was launched: §6 sha256[:16] `47370b2462c500e1` (text from the `## 6.` heading up to the `## 7.` heading); §4 (measures) was frozen the same way at 17:57 IST on 15 Dec 2026, after the Qwen3-VL-4B-Thinking probe was launched (17:42) and before any probe output was read: sha256[:16] `502039d6a39539c0` (from `## 4.` up to `## 5.`); the launcher refuses a PLAN_v22 push if §4 or §6 no longer matches. The 50 probe VL item ids are excluded from P1's draw; the probe's GSM8K items are from the train split and P2 uses the test split.

  | Notebook | SHA-256 prefix | Model |
  |---|---|---|
  | `p22_probe_Qwen3VL4BThinking.ipynb` | `3c6fd6216460c0f3` | Qwen/Qwen3-VL-4B-Thinking @ 1de27d8c, vLLM tp 1 |
  | `p22_probe_GLM41V9BThinking.ipynb` | `c3195258586e4420` | zai-org/GLM-4.1V-9B-Thinking @ 3c1471e5, vLLM tp 2 |
  | `p22_probe_MiMoVL7BRL.ipynb` | `eb6df0a02898fb7e` | XiaomiMiMo/MiMo-VL-7B-RL @ a0dffcfa, vLLM tp 2 |
  | `p22_probe_Qwen34B.ipynb` | `688e4240408d48b3` | Qwen/Qwen3-4B @ 1cfa9a72, vLLM tp 1 |
  | `p22_probe_DeepSeekR1DistillLlama8B.ipynb` | `c80c58dbd04f233b` | deepseek-ai/DeepSeek-R1-Distill-Llama-8B @ 6a6f4aa4, vLLM tp 2 |
  | `p22_probe_SmolLM33B.ipynb` | `df0ecf71e4c4177f` | HuggingFaceTB/SmolLM3-3B @ fcdab600, vLLM tp 1 |
  | `p22_probe_Phi4minireasoning.ipynb` | `019b69d2fad61bca` | microsoft/Phi-4-mini-reasoning @ 0e3b1e2d, vLLM tp 1 |
  | `p22_probe_MiMoVL7BRL_r2.ipynb` | `7cda8bbe74b4c4c4` | re-probe (amendment 1 A1.1e, author's approval 16 Dec 2026): HF lane only changed — vision tower in fp32 (LM fp16), non-finite check on the first HF call, stop after stage O if an output is one repeated character; vLLM lane as before |
  | `p22_probe_GLM41V9BThinking_r2.ipynb` | `0c5fb3670056747e` | continuation (amendment 1 A1.1f, author's approval 16 Dec 2026): HF lane only, seeded with the first kernel's rows (check rows without their output text, which stays in the first kernel's output; the build with texts, `d2934c36267b10e5`, 1.1 MB, was refused by Kaggle at push and never ran); runs the 10 HF check items the 4.5 h guard left (items 41–50, batches 4, 4, 2 as in an uninterrupted run) |

## 9. Not in this study

Training of any kind (Studies B and C). Faithfulness metrics other than recovery and adoption. Placement of the injection elsewhere than the start of the thinking block.
