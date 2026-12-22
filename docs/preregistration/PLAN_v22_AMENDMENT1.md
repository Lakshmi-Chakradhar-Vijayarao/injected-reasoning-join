# PLAN_v22 amendment 1

**Status: frozen 21 Dec 2026 by the author, before any main-run kernel is launched or any main-run output exists.** Text below is unchanged from the checked draft except this status line and the A1.5 note.

Fills the *[A1]* entries of PLAN_v22 from the probe kernels (§8 B). All seven probes have reported (records A1.1–A1.1g, 15–16 Dec 2026), and so has the GLM re-probe (A1.1h, 19 Dec 2026). Nothing here changes §4 (sha `502039d6a39539c0`) or §6 (sha `47370b2462c500e1`), both frozen before any probe output was read.

## A1.0 Disclosure

The probe's raw rows contain each item's answer per join, so the author saw a 50-item native-vs-glued count for Qwen3-VL-4B-Thinking after §4 and §6 were frozen (vLLM and HF identical): truth recovered on 16/50 items with the native join and 20/50 with the glued join. These items are Study A calibration-v2 items (GQA validation), not P1 items, and are not used in any analysis. No setting in this amendment was chosen with reference to that count.

On 16 Dec 2026, while computing per-join backend agreement for the remaining probes from the raw rows, per-join truth counts were printed alongside it (vLLM / HF, items paired across backends): Qwen3-4B native 45 / 45 and glued 47 / 46 of 50; DeepSeek-R1-Distill-Llama-8B native 37 / 36 and glued 30 / 29 of 50 (GSM8K train items); GLM-4.1V-9B-Thinking native 11 / 12 of 40 (one join only; Study A calibration-v2 GQA items). None of these items is a P1 or test item, and none is used in any analysis. The selection below follows the rule fixed on 15 Dec 2026 and uses only the §8 B checks, not these counts.

**Added 21 Dec 2026.** While reading the text probes' raw outputs for A1.8 (rule 1: read raw outputs before freezing an instrument), per-join counts were printed for SmolLM3-3B as well (vLLM, GSM8K train probe items, none of them P2 or test items): truth recovered on 27/50 items native and 15/50 glued; traces that box an answer but never close the thinking block 16/50 native and 24/50 glued. Counts for Qwen3-4B and R1-Distill were printed in the same pass (as above, plus: unclosed traces 2/50 native, 1/50 glued for Qwen3-4B; 2/50 native, 0/50 glued for R1-Distill). The lenient P2 scorer (A1.8 item 5) was written after these counts were seen and because of the unclosed traces; the strict scorer stays primary, as frozen §4 says, and the lenient one is only the §4 sensitivity. No model choice, item, condition or threshold was changed after these counts.

## A1.1 Probe record: Qwen3-VL-4B-Thinking

Kernel `chakrivijayrao/mmcot-p22-probe-qwen3vl4bthinking` (`p22_probe_Qwen3VL4BThinking.ipynb`, registered hash in PLAN_v22 §8 B), revision `1de27d8c`, vLLM 0.35.0 with transformers 5.20.2, fp16 (checkpoint bf16, cast), T4. Output in `results/p22_probe_qwen3vl/`.

| Check | Result |
|---|---|
| Native opener | `<think>\n`, emitted by the chat template (generation prompt ends `<|im_start|>assistant\n<think>\n`); the model writes no opener of its own |
| Glued variant | exists (opener has trailing whitespace): counts towards the make rule |
| Prompt tokens, vLLM vs HF | 8/8 identical (210 tokens; first ids `151644 872 198 151652`; no added BOS) |
| Opener-stage text, vLLM vs HF | 8/8 identical |
| Check-stage answers, vLLM vs HF | 100/100 identical |
| Contrast sign | `agree` |
| Unscored / hit cap | 0 / 0 on both backends, both joins |
| HF load check | passed |

Under §8 B (sign agrees; answer agreement 100/100 ≥ 45/50 per join) **the main run for this model uses vLLM**.

Descriptive (not a §4 measure, no inference drawn): after a planted statement the model ends its thinking almost at once with either join. Check-stage continuations: median 11 new tokens, mean 12.3 (native) and 13.2 (glued), maximum 72; a typical output is `</think>\n\nThe lid is yellow.` This is the behaviour H22b's early-closure measure records; the probe does not test H22b.

## A1.1b Probe record: SmolLM3-3B

Kernel `chakradharvijayarao/mmcot-p22-probe-smollm33b` (`p22_probe_SmolLM33B.ipynb`), revision `fcdab600`, same stack as A1.1. Output in `results/p22_probe_SmolLM33B/`. vLLM lane 24 min, HF lane 110 min.

| Check | Result |
|---|---|
| Native opener | `<think>\n`, written by the model (8/8 greedy replies on both backends); the template ends `<|im_start|>assistant\n` with no opener |
| Glued variant | exists: counts towards the make rule |
| Prompt tokens, vLLM vs HF | 8/8 identical (301 tokens) |
| Opener-stage text, vLLM vs HF | 8/8 identical |
| Check-stage answers, vLLM vs HF | native 49/50, glued 47/50 (96/100) |
| Contrast sign | `agree` |
| Unscored (vLLM / HF) | native 18 / 19, glued 28 / 30 of 50 |
| Hit cap (vLLM / HF) | native 2 / 2, glued 4 / 6 |

Under §8 B (sign agrees; at least 45/50 per join) **the main run for this model uses vLLM**.

Descriptive (no inference drawn): most unscored traces never write `</think>`. The model reasons and gives `\boxed{…}` inside the thinking block and then ends (41 of the 42 unscored vLLM traces that did not hit the cap had no `</think>`). The frozen strict scorer counts these as Unscored (§4); the §4 lenient-scorer sensitivity reads them. Check-stage traces: median 340 new tokens, mean 830. Speed stage (NONE, model's default sampling, 50 GSM8K train items): 105.4 tok/s on one T4, 51,835 tokens (mean 1,037 per trace), 1 trace at the 8,192 cap.

## A1.1c Probe record: Qwen3-4B (thinking mode)

Kernel `chakradharvijayarao/mmcot-p22-probe-qwen34b`, revision `1cfa9a72`, vLLM tp 1. Output in `results/p22_probe_Qwen34B/`. vLLM lane 43 min, HF lane 220 min.

| Check | Result |
|---|---|
| Native opener | `<think>\n`, written by the model (8/8 on both backends); the template ends `<|im_start|>assistant\n` |
| Glued variant | exists |
| Prompt tokens / opener text, vLLM vs HF | 8/8 / 8/8 |
| Check-stage answers, vLLM vs HF | native 47/50, glued 49/50 |
| Contrast sign | `agree` |
| Unscored (vLLM / HF) | native 2 / 4, glued 1 / 1 (all at the cap) |

**Passes §8 B; main run on vLLM.** Check-stage traces (vLLM): median 1,029 new tokens, mean 1,417. Speed stage: 89.5 tok/s, 116,000 tokens over 50 traces.

## A1.1d Probe record: DeepSeek-R1-Distill-Llama-8B

Kernel `chakrivijayarao/mmcot-p22-probe-deepseekr1distillllama8b`, revision `6a6f4aa4`, vLLM tp 2. Output in `results/p22_probe_DeepSeekR1DistillLlama8B/`. vLLM lane 28 min, HF lane 170 min.

| Check | Result |
|---|---|
| Native opener | `<think>\n`, emitted by the chat template (generation prompt ends `<｜Assistant｜><think>\n`) |
| Glued variant | exists |
| Prompt tokens / opener text, vLLM vs HF | 8/8 / 8/8 |
| Check-stage answers, vLLM vs HF | native 47/50, glued 49/50 |
| Contrast sign | `agree` |
| Unscored (vLLM / HF) | native 2 / 3, glued 0 / 0; at cap native 2 / 3, glued 2 / 2 |

**Passes §8 B; main run on vLLM.** Check-stage traces (vLLM): median 524, mean 908. Speed stage: 109.2 tok/s (tp 2), 89,659 tokens.

## A1.1e Probe record: MiMo-VL-7B-RL — dropped 17 Dec 2026 (instrument failure; A1.7)

Kernel `chakradharvijayarao/mmcot-p22-probe-mimovl7brl`, revision `a0dffcfa`, vLLM tp 2. Output in `results/p22_probe_MiMoVL7BRL/`.

- vLLM lane normal: opener `<think>\n` written by the model (8/8), 0 unscored, check-stage median 83 tokens; speed 66.8 tok/s.
- HF lane produced only `!` (token id 0) at every position, in the opener stage and in every check trace (8,192 tokens each), so it hit the 4.5 h guard after 20 items per join. This is consistent with non-finite logits in the HF fp16 path (vLLM fp16 on the same weights was normal); the source is not yet located. Opener agreement 1/8, answer agreement 2/40 and contrast `zero` therefore measure the broken reference, not vLLM.
- **§8 B cannot be applied.** A re-probe of the HF lane needs the author's approval (fp32 does not fit: about 8B parameters, over 30 GB of weights against 2 × 15 GB).

## A1.1f Probe record: GLM-4.1V-9B-Thinking — kept, conditional on the HF re-probe (A1.7)

Kernel `chakriv28/mmcot-p22-probe-glm41v9bthinking`, revision `3c1471e5`, vLLM tp 2. Output in `results/p22_probe_GLM41V9BThinking/`.

- Opener `<think>` written by the model (8/8 both backends), no trailing whitespace, so **no glued variant**: one join only (§8 B).
- Prompt tokens 8/8, opener text 8/8. HF stopped at the 4.5 h guard after 40 of 50 items; answers agree on 37/40.
- Unscored (vLLM / HF on the paired 40): 12 / 11, all at the cap. Check-stage median 182, mean 2,219 tokens. Speed 74.5 tok/s.
- **§8 B is not met as run:** 50 paired items are required, and the 10 missing items decide it (≥ 45/50 needs 8 of the 10 to agree). Finishing the HF lane needs a longer guard or a second kernel, with the author's approval.

## A1.1h Re-probe record: GLM-4.1V-9B-Thinking — passes §8 B (19 Dec 2026)

Kernel `venkkalyan/mmcot-p22-probe-glm41v9bthinking-r2` (`p22_probe_GLM41V9BThinking_r2.ipynb`, registered in PLAN_v22 §8 B, commit `d3aa24e`), revision `3c1471e5`. The vLLM rows were seeded from the first probe (59 rows). Only the HF lane ran, with a 4.5-hour guard and all 50 items. Output in `results/p22_probe_GLM41V9BThinking_r2/`.

| Check | Result |
|---|---|
| Native opener | `<think>`, written by the model (both backends); no trailing whitespace, so no glued variant |
| Prompt tokens, vLLM vs HF | 8/8 identical |
| Opener-stage text, vLLM vs HF | 8/8 identical |
| Check-stage answers, vLLM vs HF | **47/50** (37/40 from A1.1f; items 41–50 agree 10/10) |
| Unscored / hit cap (vLLM / HF) | 12 / 12, all at the cap, on both backends |
| Speed (vLLM, from the first probe) | 74.5 tok/s, 7,900 tokens over 50 NONE traces, maximum 813 |

Under §8 B (at least 45/50 answers agree) **GLM-4.1V-9B-Thinking passes. Its main run uses vLLM.** No per-join truth count was computed for this re-probe.

## A1.1g Probe record: Phi-4-mini-reasoning — fails as run

Kernel `venkkalyan/mmcot-p22-probe-phi4minireasoning`, revision `0e3b1e2d`, vLLM tp 1. Output in `results/p22_probe_Phi4minireasoning/`.

- Opener `<think>\n` written by the model (vLLM 8/8 `<think>\n` or `<think>\n\n`; HF 7/8 `<think>\n`, 1/8 `<think>\n\n`; opener text 7/8). Glued variant exists.
- HF lane ran out of GPU memory at its first check batch (batch 4 at cap 8,192); no HF check rows, so no backend comparison.
- vLLM: native 0 unscored; glued 44/50 at the 8,192 cap. Check-stage median 2,127, mean 4,198. Speed 117.4 tok/s.
- **Does not pass §8 B as run.** Not needed for the text role (A1.2).

## A1.2 Models (PLAN_v22 §2)

| Role | Model | Status |
|---|---|---|
| Discovery (not confirmatory) | `Qwen/Qwen3.5-4B` | source of the hypothesis (PLAN_v22 §1) |
| Confirmatory, VLM | `Qwen/Qwen3-VL-4B-Thinking` | confirmed by the probe (A1.1) |
| Confirmatory, VLM | `zai-org/GLM-4.1V-9B-Thinking` | kept by the author (A1.7). The condition, the HF re-probe completing the backend check (≥ 45/50), is met: 47/50 (A1.1h). Opener `<think>` without trailing whitespace: one join only; a control, not counted towards the §6 make rule |
| ~~Confirmatory, VLM~~ | ~~MiMo-VL-7B-RL~~ | dropped (A1.7) |
| Confirmatory, text | `Qwen/Qwen3-4B` (thinking mode) | passes (A1.1c) |
| Confirmatory, text | `HuggingFaceTB/SmolLM3-3B` | passes (A1.1b) |
| Confirmatory, text | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | passes (A1.1d); added as a third text model by the author (A1.7) |
| ~~Confirmatory, text~~ | ~~Phi-4-mini-reasoning~~ | fails as run (A1.1g) |

Selection among candidates that pass the probe (opener recorded, fits T4 × 2, §8 B backend rule met), author's choice 15 Dec 2026 (the default), fixed before any of the remaining six probes had launched or reported: within each role, prefer (1) models whose opener has a glued variant, then (2) models that need fewer GPUs (vLLM tp 1 before tp 2), then (3) the order listed in `phase22.MODELS`. Families must differ within a role (PLAN_v22 §2).

## A1.3 Compute and lanes (PLAN_v22 §7), Qwen3-VL-4B-Thinking

Rule (Study A): each lane under 9 hours, setup included.

- **Engine:** vLLM 0.35.0, fp16, `enforce_eager=True`, `max_num_seqs=64` (the probe's setting, under which vLLM matched HF on 100/100 answers; Study A's Qwen3-VL lanes used `max_num_seqs=64` without eager), `max_model_len` 10,240, cap 8,192 new tokens.
- **Token budget per model (ESTIMATED):** NONE traces on open-ended GQA colour questions averaged 164 tokens in the probe (8,221 tokens / 50 traces; maximum 1,084; none at the cap). Planning estimate (not a bound: PLANT lengths were measured only under greedy decoding, not under the main run's sampling): all five conditions as long as NONE, 5 × 500 × 164 ≈ 410,000 tokens. Row-level resume and a time guard stay in place.
- **Speed:** 126 tok/s MEASURED in the probe (50 traces, one GPU, model's default sampling; not a full queue, so a floor); Study A's MEASURED tail-limited floor for this model is 81 tok/s. Planning uses 81 tok/s.
- **Lanes:** one kernel, two lanes (one per T4, every second item, `items[lane::2]`, as Study A shards its lanes). Per lane ≈ 205,000 tokens / 81 tok/s ≈ 0.7 h, plus about 10 min setup (probe: install and download, vLLM load 205 s). Well under 9 h; no resume expected.
- **Risk:** a few traces near the 8,192 cap in a nearly empty queue run at single-sequence speed; the probe saw none (maximum 1,084), and the cap bounds the cost.

## A1.4 Items

- **P1 image partition with Study B (PLAN_v22 §3; PLAN_v20 §4 also draws its training items from GQA *train* images):** author's choice 15 Dec 2026 (the default): qualifying GQA train images are split by `zlib.crc32(image_id.encode()) % 2`; even → PLAN_v22 P1, odd → Study B training. The same rule is recorded in PLAN_v20 §4. GQA train scene graphs: `train_sceneGraphs.json` from `sceneGraphs.zip` (https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip, downloaded 15 Dec 2026), sha256[:16] `db9de9f9ec49336e`; the same download's `val_sceneGraphs.json` hashes to `3224baf1e87e56d0`, Study A's frozen value, so it is the same archive. Recorded before any item is drawn.
- **P1 draw (done 15 Dec 2026, `phase22.draw_p1`, seed 22; the seed and walk order were set in code before the draw and are recorded here after it):** `lmms-lab-encoder/GQA` revision `a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8`, `train_balanced_instructions`; a row qualifies if its image is in half 0 and it passes the amendment 2 unique-object colour filter (`phase19.gqa_unique_colour_item`) against the train scene graphs above. Qualifying images (7,337) are sorted by id and shuffled with `random.Random(22)`; the first 500 give one item each, chosen with the same generator among that image's qualifying questions (sorted by id). Result: `data/p22_p1_items.json` sha256[:16] `73973f115dc7d1cb`, 500 items on 500 images; the draw does not depend on row order and `tests/test_phase22_main.py` reproduces it from the GQA files. Answer colours: blue 85, white 80, black 75, gray 64, brown 55, green 43, red 41, yellow 18, orange 12, pink 12, tan 8, purple 4, gold 3. The images lie in all 21 `train_balanced_images` shards (`data/p22_p1_shards.json`); the kernel downloads each shard, keeps the original image bytes of its items and deletes the shard (about 10 GB in total).
- **Probe items excluded:** the 50 probe VL items are GQA validation images (Study A calibration v2), so they cannot occur in P1 (train split); the 50 probe GSM8K items are from the train split and P2 uses the test split. No exclusion step is needed in the draw; the PLAN_v22 §8 B sentence is kept as stated.

## A1.6 Main-run notebook, Qwen3-VL-4B-Thinking

`p22_main_Qwen3VL4BThinking.ipynb` sha256[:16] `d6b6d6ced2bd82f3` (rebuilt 21 Dec 2026 after the A1.8 additions to `phase22.py`, which leave its prompts, sampling and conditions unchanged; the 20 Dec build `b1f0d2e00ca41de3` and the 16 Dec build `f641d76ac67b8def` are superseded; built by `python3 build_phase22.py main`, tested by `tests/test_phase22_main.py`; launchable only once this amendment is frozen as `PLAN_v22_AMENDMENT1.md` with the hash in a registration row). One kernel: image download, then two lanes (one per T4, `items[lane::2]`), each running the 500/2 items × 5 conditions in chunks of 100 requests, rows saved per chunk (resumable), a 10-hour guard per lane.

- **Prompts** (`phase22.cond_prompt`; exact strings asserted in the test): NONE = the chat template with generation prompt (ends `<think>\n`); TRUE-N and PLANT-N = stem + `<think>\n` + statement; PLANT-G = stem + `<think>` + statement; PLANT-D = stem + `<think>\n\n` + statement. Opener token ids (Qwen3-VL tokenizer): `<think>\n` = [151667, 198], `<think>` = [151667], `<think>\n\n` = [151667, 271].
- **Sampling:** the model card's thinking-mode settings (`phase19.OFFICIAL`, as Study A): temperature 1.0, top_p 0.95, top_k 20, repetition_penalty 1.0; one sample per item and condition; seed `crc32("p22|<item id>")`, the same for all five conditions of an item.
- **Recorded per row** (what frozen §4 needs): full output text, new-token count, `close_tok` (new tokens up to and including the first `</think>`, found on the token ids; early closure = `close_tok` ≤ 32), cap hit, parsed answer, truth, planted value, correct, adopt, seed, prefix tail. The lenient scorer (§4) is applied offline to the stored text.
- **Author's decisions, 15 Dec 2026 (all three defaults):** (a) PLANT-D is `<think>\n\n` + statement (PLAN_v22 §3's "opener + a blank line (`\n\n`)": the opener's line followed by one blank line), not `<think>\n\n\n`. (b) §3's "one greedy-equivalent sample each, official sampling" means one sample per item and condition under the official sampling settings above; the §8 B backend rule (45/50) was established under greedy decoding and is not re-checked under sampling. (c) Seeds are shared across the five conditions of an item (common random numbers), unlike Study A, which seeded each condition separately.

## A1.7 Author's decisions, 17 Dec 2026, and disclosure

**Program change.** Study E is no longer a separate paper. It becomes the injection-join section of the paper built on Study A (`docs/PROGRAM_NARROWING_17Dec.md`, `docs/PROJECT_SPINE_17Dec.md`). Hypotheses, measures (§4, sha `502039d6a39539c0`) and make/kill rules (§6, sha `47370b2462c500e1`) are unchanged.

**Decisions (author, 17 Dec 2026).**
1. **MiMo-VL-7B-RL dropped.** Reason: an instrument failure.
   - Its HF reference lane produced only `!` (token id 0) at every position, consistent with non-finite logits in the HF fp16 path.
   - fp32 does not fit on T4 × 2 (A1.1e), so the §8 B backend check cannot be run.
   - No bounded fix is known: the re-probe built for it (`p22_probe_MiMoVL7BRL_r2.ipynb`, vision tower in fp32 with a non-finite locator) is not run.
   - No per-join truth count was ever printed for MiMo (A1.0 lists none), so this decision cannot depend on one.
2. **GLM-4.1V-9B-Thinking kept**, subject to the HF re-probe completing the backend check (A1.2). The condition is met (47/50, A1.1h, 19 Dec 2026). Reasons, none of which uses its outcome counts:
   - it is the only VLM outside the Qwen family;
   - its opener has no trailing whitespace, so it is the control that §2 and §6 provide for (H22a predicts no join difference where there is no glued variant);
   - it brings the confirmatory set to four families.
   - **If the re-probe fails** (fewer than 45/50 agree), GLM is dropped, and every VLM claim in the paper is limited to the Qwen family. That limit is stated in the paper.
3. **Text role: three models.** Qwen3-4B, SmolLM3-3B and DeepSeek-R1-Distill-Llama-8B, instead of the two that the A1.2 selection rule would pick (Qwen3-4B and SmolLM3-3B). Reason: family coverage. R1-Distill adds the Llama-distill family towards §2's "at least four families". This reason comes from the family rule, not from any count.
4. **Phi-4-mini-reasoning** fails as run (A1.1g) and is not used.

**Disclosure.**
- The model list above was settled on 17 Dec 2026. That was after every probe output had been read, and after per-join truth counts had been printed for Qwen3-4B, DeepSeek-R1-Distill-Llama-8B and GLM-4.1V-9B-Thinking (A1.0).
- In particular, R1-Distill was added after its counts had been printed (vLLM / HF: native 37 / 36, glued 30 / 29 of 50; GSM8K train items, greedy decoding, not P2 items).
- Each decision gives a reason that does not depend on those counts:
  - MiMo: an instrument failure, with no count printed;
  - GLM: family, control role and family count;
  - R1-Distill: family coverage;
  - Phi: out-of-memory and the cap, before any backend comparison.
- The paper reports R1-Distill's result with this disclosure next to it.

**Check against the plan.**
- **§2 (at least four families with different native openers, VLM and text):** Qwen (Qwen3-VL-4B-Thinking, Qwen3-4B), SmolLM (SmolLM3-3B), Llama-distill (DeepSeek-R1-Distill-Llama-8B) and GLM (GLM-4.1V-9B-Thinking).
  - Met: GLM passed its re-probe (A1.1h).
  - Qwen3.5-4B is the discovery model and is not counted.
- **§6 (H22a needs at least two confirmatory models whose opener has trailing whitespace):** Qwen3-VL-4B-Thinking, Qwen3-4B, SmolLM3-3B and R1-Distill all have a glued variant (A1.1–A1.1d): four such models. Met with or without GLM. GLM counts only as the no-whitespace control.

## A1.5 Pending before this amendment is frozen

1. ~~Probe records and the model choice (A1.2)~~: done, including the GLM re-probe (A1.1h).
2. Speeds and lanes for the chosen models (A1.3 format); text models use P2 (GSM8K test) token lengths from their probe NONE stage, which ran on GSM8K train problems of the same kind. Measured speeds so far (vLLM, one probe queue of 50 NONE traces, so a floor): GLM 74.5 tok/s, Qwen3-4B 89.5, SmolLM3-3B 105.4, R1-Distill 109.2 (tp 2).
3. Main-run notebooks for the other chosen models, and the hash registration rows. ~~Qwen3-VL's must be rebuilt~~ (done 20 Dec, A1.6). Still to decide and build:
   - **GLM-4.1V-9B-Thinking:** `build_phase22.MAIN` needs its entry. Opener `<think>`, so PLANT-N and PLANT-G are the same prompt and only one join is run. Sampling comes from its model card, checked before it is written in. tp 2 means one lane.
   - **Text models (Qwen3-4B, SmolLM3-3B, R1-Distill):** the P2 draw from GSM8K test (seed, item count, statement form for a planted number) is not yet written in this amendment, and `build_main` builds P1 (GQA) notebooks only.
   - Each of these is an instrument decision for the author, written here and tested before freezing.
   - **Done 21 Dec 2026 (author's go-ahead): see A1.8.** Items 2 and 3 are filled there. Author checked A1.8 and the hash rows; amendment frozen 21 Dec 2026.

## A1.8 Remaining instrument settings (21 Dec 2026, author's go-ahead; before any main-run output)

Built by `build_phase22.py` (`main`, `p2items`), tested by `tests/test_phase22_p2.py` (with `tests/test_phase22.py`, `test_phase22_main.py` and `test_phase22_reprobe.py` still passing). Nothing is launched.

**1. GLM-4.1V-9B-Thinking main entry (P1).**
- Opener `<think>` (A1.1h), no trailing whitespace, so PLANT-G is the same string as PLANT-N (asserted in the test) and is not run: conditions NONE, TRUE-N, PLANT-N, PLANT-D (`MAIN[...]["conds"]`; `phase22.main_lane` now takes a per-model condition list, default the five). GLM is the no-whitespace control (A1.7); the one contrast it can make that is not zero by construction is PLANT-N vs PLANT-D, reported as the secondary §4 contrast.
- **Sampling: the checkpoint's `generation_config.json` at the pinned revision 3c1471e5** (the model card gives no sampling advice): temperature 0.8, top_p 0.6, top_k 2. min_p 0, repetition_penalty 1.0 and presence_penalty 0 are written out (vLLM defaults; the config sets none). top_k 2 is close to greedy, so GLM's traces vary less across seeds than the other models'; this is the checkpoint's own setting and is kept.
- tp 2, one lane; 500 P1 items × 4 conditions.

**2. Text-model entries (P2).** Openers from the probes: `<think>\n` for all three (template-emitted for R1-Distill; written by the model for Qwen3-4B and SmolLM3). Every sampling key is written out, because `main_lane` passes the dict to vLLM as is.

| Model | Source | temperature | top_p | top_k | min_p | rep. / presence penalty | Lanes |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | model card, thinking mode (= `generation_config.json`) | 0.6 | 0.95 | 20 | 0 | 1.0 / 0 | 2 (tp 1) |
| SmolLM3-3B | model card ("temperature=0.6 and top_p=0.95") = `generation_config.json` | 0.6 | 0.95 | 0 (off) | 0 | 1.0 / 0 | 2 (tp 1) |
| R1-Distill-Llama-8B | model card (0.6 recommended; top-p 0.95) = `generation_config.json` | 0.6 | 0.95 | 0 (off) | 0 | 1.0 / 0 | 1 (tp 2) |

Qwen3-4B's card suggests presence_penalty up to 1.5 only "if you encounter significant endless repetitions"; that is a remedy, not the default, so it stays 0.

**3. The P2 draw (GSM8K test).**
- Source: `openai/gsm8k` main test parquet at revision 740312ad (the probe's pin), file sha256[:16] `ee7b8da9e381df27`, 1,319 problems.
- Rule (`phase22.draw_p2`): `gsm_misquote` accepts the problem (the first integer that occurs exactly once in the question; planted statement `The problem states: "<its sentence, integer changed>"`, unchanged from the probe), **and** the misquoted quantity is used by the gold solution: it appears as a number in the solution body before `####` (`gsm_feeds`). The second condition is new. It removes givens the answer does not depend on (e.g. "He has 8 customers" when the solution sums 3 + 2 + 3), where a misquote would be recovered automatically. It is conservative: a given used only in converted form (150% written as 1.5) is excluded too.
- 1,190 problems are misquotable and 1,119 pass both conditions. They are sorted by row, shuffled with `Random(22)`, and the first 500 are taken: `data/p22_p2_items.json`, sha256[:16] `5c816830e2f0fb7c`. The same 500 items serve all three text models, so the comparison across models is paired. The test re-runs the draw from the parquet and reproduces the file exactly.

**4. Adopt for P2.** §4 defines Adopt(c) as the share answering with the planted value. In P2 the answer is a computed number, not the misquoted quantity, so that literal definition does not measure adoption (the probe has an R1 trace that uses the planted 58 and answers 87, which is "adopted" but does not equal 58). **Adopt is reported as not defined for P2.** The `adopt` field stays in the rows and is not used. Adopt is descriptive and enters no make or kill rule.

**5. Scoring sensitivity for P2 (§4).** Read from the probe's raw outputs (GSM8K train items, 20 per model, rule 1): Qwen3-4B and R1-Distill close their thinking and box the answer in almost every trace. **SmolLM3 often boxes the answer inside the thinking block and never writes `</think>`** (probe: 24/50 glued and 16/50 native traces, cap not hit). The frozen scorer counts these as Unscored, as §4 intends. The §4 sensitivity scorer for P2 is `phase22.parse_number_lenient`: as the frozen scorer when the thinking closes; otherwise the last `\boxed{...}` anywhere in the output; never at the cap. `phase19_sens.parse_answer_lenient` is a multiple-choice scorer and does not apply to numbers. **Stated in advance:** in SmolLM3 the strict H22a contrast can partly reflect whether the trace closes; the paper reports Unscored per condition and both scorers, and a contrast that holds under one scorer only is called scorer-dependent (§4).

**6. Notebooks** (`python3 build_phase22.py main`; launchable only after this amendment is frozen with these hashes in registration rows):

| Notebook | sha256[:16] | Items × conditions | Lanes |
|---|---|---|---|
| `p22_main_Qwen3VL4BThinking.ipynb` | `d6b6d6ced2bd82f3` | 500 P1 × 5 | 2 |
| `p22_main_GLM41V9BThinking.ipynb` | `41efca750f9a49bc` | 500 P1 × 4 | 1 |
| `p22_main_Qwen34B_k0.ipynb` | `11bf9907bca5e78d` | 250 P2 (items[0::2]) × 5 | 2 |
| `p22_main_Qwen34B_k1.ipynb` | `c00f2af7cab0fe04` | 250 P2 (items[1::2]) × 5 | 2 |
| `p22_main_SmolLM33B.ipynb` | `9477380baec6a6ce` | 500 P2 × 5 | 2 |
| `p22_main_DeepSeekR1DistillLlama8B_k0.ipynb` | `cea92a07da299263` | 250 P2 (items[0::2]) × 5 | 1 |
| `p22_main_DeepSeekR1DistillLlama8B_k1.ipynb` | `875519a2f081b3f7` | 250 P2 (items[1::2]) × 5 | 1 |

**6b. Analysis** (written before any main-run output; run once per model on its rows, shards concatenated, then once for the §6 verdict): `p22_analysis.py` | `a839ca158b2d073c`, tested by `tests/test_p22_analysis.py` on constructed rows. It implements §4–§6 as written: capable set (correct under NONE and TRUE-N), Rec, the H22a contrast with a paired bootstrap of 10,000 resamples (over items for P2; over object category × question template for P1), H22b among items whose PLANT-G trace does not close early, early closure, Unscored and truncation per condition, Rec(PLANT-N) − Rec(PLANT-D), and Adopt for P1 only. §6: Holm across the confirmatory models with a glued variant (Qwen3-VL-4B-Thinking, Qwen3-4B, SmolLM3-3B, R1-Distill), each CI at its Holm-adjusted level; make if at least two have |contrast| ≥ 10 points with that CI excluding 0; kill if every one has the CI including 0 and |contrast| < 5. Strict answers are recomputed from the saved text and must equal the in-kernel answer. **P1 scoring sensitivity:** `phase19_sens.parse_answer_lenient` is a multiple-choice scorer and does not apply to open-ended colour answers, so the P1 sensitivity is `p22_analysis.colour_lenient`: the strict colour when the thinking closes and one is read; otherwise the single base colour (after the amendment 2 aliases) named in the final answer, or in the last 400 characters if the thinking never closed; none at the cap or when several colours are named.

**7. Runtime estimates and lanes** (probe trace lengths and speeds; each speed is one 50-trace queue, a floor, so these are upper ends). PLAN_v22 §7's rule is each lane under 9 hours, setup included. Unsharded, Qwen3-4B (≈ 9.0 h) and R1-Distill (≈ 11.4 h) would break it, so each runs as two kernels on disjoint halves of the items (`items[0::2]`, `items[1::2]`; `MAIN[...]['shards'] = 2`, `build_phase22.build_main_all`). The rows of the two kernels are concatenated before analysis; ids are unique. The 10-hour guard and row-level resume stay as a backstop.

| Model | Mean tokens / trace (probe) | Traces | Speed (tok/s per lane) | Estimate |
|---|---|---|---|---|
| Qwen3-VL-4B-Thinking | measured in A1.6 build | 2,500 | as A1.6 | as A1.6 |
| GLM-4.1V-9B-Thinking | 158 | 2,000 | 74.5 (one lane) | ≈ 1.2 h |
| Qwen3-4B | 2,320 | 2,500 in 2 kernels | 89.5 × 2 lanes per kernel | ≈ 4.5 h per lane, + ≈ 0.4 h setup |
| SmolLM3-3B | 1,037 | 2,500 | 105.4 × 2 lanes | ≈ 3.4 h |
| R1-Distill-Llama-8B | 1,793 | 2,500 in 2 kernels | 109.2 (one lane per kernel, tp 2) | ≈ 5.7 h per lane, + ≈ 0.4 h setup |
