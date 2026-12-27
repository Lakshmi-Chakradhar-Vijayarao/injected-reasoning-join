# The join string in injected-reasoning studies

Code, items, pre-registration and per-item outputs for:

> Lakshmi Chakradhar Vijayarao. *The Join String in Injected-Reasoning Studies: Effects on Recovery in Four Thinking Models, and a Reporting Rule.* Preprint, 2026. DOI: [10.5281/zenodo.25671558](https://doi.org/10.5281/zenodo.25671558)

**The question.** Studies of recovery from injected errors place a false statement at the start of a reasoning model's thinking block. The chat template ends the opener with `<think>` plus a newline, and the statement can be joined to it in more than one way:
- **native** keeps the newline;
- **glued** removes it;
- **blank line** adds one.

We test, pre-registered, whether the join changes the recovery rate, and by what route.

**The result in one line.** Model-specific. Native minus glued recovery is +21.4 points in DeepSeek-R1-Distill-Llama-8B, where glued traces close their thinking at once. It is +13.1 in SmolLM3-3B, but only under the strict scorer. There is no effect in Qwen3-4B, and a small opposite one in Qwen3-VL-4B-Thinking. See the paper for both scorers and the closure analysis.

## Contents

| Path | What |
|---|---|
| `docs/preregistration/PLAN_v22.md`, `PLAN_v22_AMENDMENT1.md` | pre-registration and its frozen amendment (hashes of every notebook and of the analysis) |
| `data/p22_p1_items.json` | 500 GQA colour questions (image ids from GQA train; images not redistributed) |
| `data/p22_p2_items.json` | 500 GSM8K test problems with one misquoted quantity |
| `phase22.py`, `phase19.py` | prompt building, the five conditions, generation and scoring (`phase19.py` holds shared prompt and parsing helpers; both are also embedded verbatim in each notebook) |
| `p22_main_*.ipynb` | the seven Kaggle notebooks that produced the rows |
| `results/p22_main_*/` | raw rows (`main_s*.jsonl`), run logs, and the per-model `analysis.json` |
| `results/p22_verdict.json` | the pre-registered verdict across the four confirmatory models |
| `p22_analysis.py`, `tests/` | the frozen analysis and its tests (`python3 tests/test_p22_analysis.py`, CPU only) |
| `docs/P22_EXPOSURE_AUDIT.md` | the descriptive audit of published injected-reasoning studies |
| `docs/P22_RELEASE_MANIFEST.md` | sha256 of every file, checked against the registered hashes |

Every condition's exact prefix tail is stored in each row (`prefix_tail`), so the join string each model saw can be read directly.

## Reproduce the analysis

```bash
python3 p22_analysis.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --rows results/p22_main_DeepSeekR1DistillLlama8B/k0/main_s0.jsonl results/p22_main_DeepSeekR1DistillLlama8B/k1/main_s0.jsonl \
  --items data/p22_p2_items.json --out /tmp/r1.json
python3 p22_analysis.py --verdict results/p22_main_Qwen3VL4BThinking/analysis.json results/p22_main_Qwen34B/analysis.json \
  results/p22_main_SmolLM33B/analysis.json results/p22_main_DeepSeekR1DistillLlama8B/analysis.json --out /tmp/verdict.json
```

Running the verdict step on the four released `analysis.json` files reproduces `results/p22_verdict.json` exactly. Regenerating the rows needs a GPU. The notebooks pin model revisions and sampling settings (amendment A1.8).

## Licence

Code: MIT. Items, rows and documents: CC BY 4.0. GSM8K is MIT-licensed (`openai/gsm8k`); GQA images are not included.
