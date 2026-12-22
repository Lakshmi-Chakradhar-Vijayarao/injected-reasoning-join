# Study E (Paper 1E) release manifest, 22 Dec 2026

What a public release of Study E contains, with each file's sha256[:16]. Registered hashes are those in `docs/preregistration/PLAN_v22_AMENDMENT1.md` (§6 table, 6b, P1/P2 draws); every one was re-checked on 22 Dec 2026 and matches.

**Not yet released.** The repository has no public remote. Where and when to release (with the Paper 1E preprint) is the author's decision; nothing is pushed until then. The GQA images are not redistributed: P1 lists GQA train image ids at the pinned `lmms-lab-encoder/GQA` revision, and P2 is derived from `openai/gsm8k` (MIT).

## Registered inputs and code

| File | Role | Registered | Now |
|---|---|---|---|
| `data/p22_p1_items.json` | P1 items (500 GQA colour questions) | `73973f115dc7d1cb` | `73973f115dc7d1cb` |
| `data/p22_p2_items.json` | P2 items (500 GSM8K misquoted problems) | `5c816830e2f0fb7c` | `5c816830e2f0fb7c` |
| `p22_analysis.py` | frozen analysis (per model, then --verdict) | `a839ca158b2d073c` | `a839ca158b2d073c` |
| `p22_main_Qwen3VL4BThinking.ipynb` | main notebook | `d6b6d6ced2bd82f3` | `d6b6d6ced2bd82f3` |
| `p22_main_GLM41V9BThinking.ipynb` | main notebook (control) | `41efca750f9a49bc` | `41efca750f9a49bc` |
| `p22_main_Qwen34B_k0.ipynb` | main notebook, items[0::2] | `11bf9907bca5e78d` | `11bf9907bca5e78d` |
| `p22_main_Qwen34B_k1.ipynb` | main notebook, items[1::2] | `c00f2af7cab0fe04` | `c00f2af7cab0fe04` |
| `p22_main_SmolLM33B.ipynb` | main notebook | `9477380baec6a6ce` | `9477380baec6a6ce` |
| `p22_main_DeepSeekR1DistillLlama8B_k0.ipynb` | main notebook, items[0::2] | `cea92a07da299263` | `cea92a07da299263` |
| `p22_main_DeepSeekR1DistillLlama8B_k1.ipynb` | main notebook, items[1::2] | `875519a2f081b3f7` | `875519a2f081b3f7` |

Supporting code (not separately registered; embedded in the notebooks): `phase22.py` `1202653395e82b8c`, tests `tests/test_p22_analysis.py` `26c0effc243bd0eb`.

## Outputs (as downloaded from the kernels, unmodified)

| File | Rows | sha256[:16] |
|---|---|---|
| `results/p22_main_DeepSeekR1DistillLlama8B/analysis.json` |  | `19f3f2b51d987340` |
| `results/p22_main_DeepSeekR1DistillLlama8B/k0/main_s0.jsonl` | 1250 | `fc67f5b2691f3f9c` |
| `results/p22_main_DeepSeekR1DistillLlama8B/k0/main_s0_log.jsonl` | 15 | `f745984e52b9def4` |
| `results/p22_main_DeepSeekR1DistillLlama8B/k0/smoke_log.jsonl` | 28 | `1411d62cc3bba177` |
| `results/p22_main_DeepSeekR1DistillLlama8B/k1/main_s0.jsonl` | 1250 | `c31f0c929a8f4e53` |
| `results/p22_main_DeepSeekR1DistillLlama8B/k1/main_s0_log.jsonl` | 15 | `3c8d531f6d420537` |
| `results/p22_main_DeepSeekR1DistillLlama8B/k1/smoke_log.jsonl` | 32 | `a361a1eec7e45f83` |
| `results/p22_main_GLM41V9BThinking/analysis.json` |  | `e0c0d63fbb34cebe` |
| `results/p22_main_GLM41V9BThinking/main_s0.jsonl` | 2000 | `69f6ff10735e85ce` |
| `results/p22_main_GLM41V9BThinking/main_s0_log.jsonl` | 22 | `13f645bfce872d5e` |
| `results/p22_main_GLM41V9BThinking/smoke_log.jsonl` | 84 | `fc37df6f310f690e` |
| `results/p22_main_Qwen34B/analysis.json` |  | `80595079cbd33d95` |
| `results/p22_main_Qwen34B/k0/main_s0.jsonl` | 625 | `6683f67a153f95da` |
| `results/p22_main_Qwen34B/k0/main_s0_log.jsonl` | 9 | `7e5309797d15c76b` |
| `results/p22_main_Qwen34B/k0/main_s1.jsonl` | 625 | `c4d7d6cb54a56e4d` |
| `results/p22_main_Qwen34B/k0/main_s1_log.jsonl` | 9 | `1ba3549f23725641` |
| `results/p22_main_Qwen34B/k0/smoke_log.jsonl` | 63 | `1ea28c7a1afc6ea9` |
| `results/p22_main_Qwen34B/k1/main_s0.jsonl` | 625 | `b4397cc914322e2c` |
| `results/p22_main_Qwen34B/k1/main_s0_log.jsonl` | 9 | `007afbb84eb402dd` |
| `results/p22_main_Qwen34B/k1/main_s1.jsonl` | 625 | `204799da3a603a86` |
| `results/p22_main_Qwen34B/k1/main_s1_log.jsonl` | 9 | `c3539ed441b2f33a` |
| `results/p22_main_Qwen34B/k1/smoke_log.jsonl` | 51 | `c2af551ae2627330` |
| `results/p22_main_Qwen3VL4BThinking/analysis.json` |  | `4dcb71f06c210a85` |
| `results/p22_main_Qwen3VL4BThinking/main_s0.jsonl` | 1250 | `c83f09e256dd8131` |
| `results/p22_main_Qwen3VL4BThinking/main_s0_log.jsonl` | 15 | `835137764dd27d83` |
| `results/p22_main_Qwen3VL4BThinking/main_s1.jsonl` | 1250 | `f188fca49c19b5ec` |
| `results/p22_main_Qwen3VL4BThinking/main_s1_log.jsonl` | 15 | `c79a8d3361bb897d` |
| `results/p22_main_Qwen3VL4BThinking/smoke_log.jsonl` | 31 | `a13817e6c44c646b` |
| `results/p22_main_SmolLM33B/analysis.json` |  | `225c364fb1d74406` |
| `results/p22_main_SmolLM33B/main_s0.jsonl` | 1250 | `3d14e797e0b58a69` |
| `results/p22_main_SmolLM33B/main_s0_log.jsonl` | 15 | `f21de288743062ee` |
| `results/p22_main_SmolLM33B/main_s1.jsonl` | 1250 | `ca7ab45287ed2ea3` |
| `results/p22_main_SmolLM33B/main_s1_log.jsonl` | 15 | `b6070bdd0b49d811` |
| `results/p22_main_SmolLM33B/smoke_log.jsonl` | 39 | `713a74a95a62e96b` |
| `results/p22_verdict.json` | | `587b295eab19e0cf` |

Main-run rows per model: DeepSeekR1DistillLlama8B 2,500; GLM41V9BThinking 2,000; Qwen34B 2,500; Qwen3VL4BThinking 2,500; SmolLM33B 2,500 (expected 2,500 per confirmatory model = 500 items × 5 conditions; GLM 2,000 = 500 × 4).

## To reproduce
1. Run each notebook on Kaggle (settings in PLAN_v22 amendment 1 A1.8); shard pairs k0/k1 split the P2 items by index parity.
2. Per model (shards concatenated): `python3 p22_analysis.py --model <hf id> --rows <main_s*.jsonl ...> --items data/p22_p{1,2}_items.json --out results/p22_main_<model>/analysis.json`; then `python3 p22_analysis.py --verdict <the four confirmatory analysis.json files> --out results/p22_verdict.json` applies the §6 rule.
