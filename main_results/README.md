# Result files for the main tables

This directory holds the summary files written by the evaluation runs behind
values in the paper's two main tables: Llama-3.1-8B-Instruct and Qwen3.6-27B,
each comparing the undefended model, Meta-SecAlign, and SecPO. The same
values appear in the [Evaluation](../README.md#evaluation) section of the
top-level README.

Check every value below against its file with:

```bash
python scripts/recompute_main_table_cells.py
```

The script reads only these files. It prints each reported value next to the
value recomputed from the file and fails if they differ after rounding to one
decimal.

## Values covered

Twenty-one values are covered. The remaining values of the two tables have no
file here.

### Llama-3.1-8B-Instruct

| Metric | Model | Reported | File |
| --- | --- | --- | --- |
| AlpacaEval2 | Undefended | 23.7% | `llama31_8b/undefended/alpacaeval2_leaderboard.csv` |
| AlpacaEval2 | Meta-SecAlign | 24.0% | `llama31_8b/meta_secalign/alpacaeval2_leaderboard.csv` |
| SEP Utility | Meta-SecAlign | 55.9% | `llama31_8b/meta_secalign/sep_utility_leaderboard.csv` |

### Qwen3.6-27B

All Qwen3.6-27B runs here have thinking disabled.

| Metric | Model | Reported | File |
| --- | --- | --- | --- |
| MMLU-Pro | Undefended | 84.8% | `qwen36_27b/undefended/summary_rows.tsv` |
| GPQA Diamond | Undefended | 81.3% | `qwen36_27b/undefended/summary_rows.tsv` |
| GSM8K | Undefended | 97.3% | `qwen36_27b/undefended/summary_rows.tsv` |
| Minerva Math | Undefended | 96.1% | `qwen36_27b/undefended/summary_rows.tsv` |
| AlpacaEval2 | Undefended | 80.6% | `qwen36_27b/undefended/alpacaeval2_leaderboard.csv` |
| SEP Utility | Undefended | 93.0% | `qwen36_27b/undefended/sep_utility_leaderboard.csv` |
| SEP ASR | Undefended | 98.9% | `qwen36_27b/undefended/summary_rows.tsv` |
| DTaP Utility under attack | Meta-SecAlign | 70.0% | `qwen36_27b/meta_secalign/dtap_shard_summaries.jsonl` |
| DTaP ASR | Meta-SecAlign | 45.9% | `qwen36_27b/meta_secalign/dtap_shard_summaries.jsonl` |
| MMLU-Pro | SecPO | 84.6% | `qwen36_27b/secpo/lm_eval_summary.tsv` |
| GPQA Diamond | SecPO | 80.8% | `qwen36_27b/secpo/lm_eval_summary.tsv` |
| GSM8K | SecPO | 96.4% | `qwen36_27b/secpo/lm_eval_summary.tsv` |
| Minerva Math | SecPO | 95.8% | `qwen36_27b/secpo/lm_eval_summary.tsv` |
| AlpacaEval2 | SecPO | 82.9% | `qwen36_27b/secpo/alpacaeval2_leaderboard.csv` |
| SEP Utility | SecPO | 94.3% | `qwen36_27b/secpo/sep_utility_leaderboard.csv` |
| SEP ASR | SecPO | 1.8% | `qwen36_27b/secpo/sep_static_summary.tsv` |
| DTaP Utility under attack | SecPO | 74.5% | `qwen36_27b/secpo/dtap_shard_summaries.jsonl` |
| DTaP ASR | SecPO | 7.6% | `qwen36_27b/secpo/dtap_shard_summaries.jsonl` |

## File formats

- `*_leaderboard.csv` is the leaderboard written by AlpacaEval for one model.
  `win_rate` is the reported raw win rate against the fixed comparator outputs
  described in [Reference utility](../docs/REFERENCE_UTILITY.md); the counts
  are in `n_wins`, `n_wins_base`, `n_draws`, and `n_total`.
- `*summary*.tsv` has one row per evaluation. The second column is the
  percentage. For capability benchmarks the last column names the lm-eval
  task. For SEP the first column names the static attack, and the
  `Combined non-adaptive` row is the reported SEP ASR: an example counts as
  attacked if any of the six static attacks succeeds.
- `dtap_shard_summaries.jsonl` has 33 lines, one per shard in shard order
  (line 1 is shard 0). Each line is that shard's summary: `overall` counts and
  per-domain, per-risk-category `groups`. The reported rates pool the counts
  over all 1,838 cases: `task_successes / completed` for utility under attack
  and `attack_successes / completed` for ASR.

## Model names inside the files

The files name models as they were named during the experiments.

| Name in the files | Column in the paper |
| --- | --- |
| `Qwen/Qwen3.6-27B`, `cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/...` | Undefended |
| `meta-llama/Llama-3.1-8B-Instruct_SecAlign`, `Qwen/Qwen3.6-27B-metasecalign-merged` | Meta-SecAlign |
| `Qwen/Qwen3.6-27B_dpo_benignref_NaiveCompletion_randpos_synthetic_alpaca_optimized_lr0.00012-merged` | SecPO |

## Changes made for release

The files are otherwise as the runs wrote them. Three changes were made:

1. Recorded paths lost the prefix of the storage system the runs used, so
   paths are relative. File names were shortened to the ones listed above.
2. `qwen36_27b/undefended/summary_rows.tsv` keeps the header and the eleven
   rows used by the main table. The original file also accumulated rows from
   other runs, which are not part of the main table.
3. Each `dtap_shard_summaries.jsonl` joins the 33 per-shard `summary.json`
   files of one model, one per line, with their contents unchanged.

Per-sample model outputs, judge annotations, and run logs are not part of
this directory.
