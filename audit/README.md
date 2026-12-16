# audit/: Supplementary Experiments (frozen)

These three audits check the frozen v2 main run. They do **not** modify `01`–`05_*.py`, `results_v2/` or the corpus. Their results are kept here and are **not** merged into the v2 ANOVA. The full statistics and interpretation are in `../Final_Results_Integrated.md`, section 4.

Every audit imports `run_single()` and `get_split_indices()` unchanged from `04_run_experiments.py`. Each one changes exactly one thing:

- `anon`: the text (ASAP `@` tokens removed).
- `bpe`: the BPE feature matrix (fitted on the training split only).
- `semi`: the paradigm label (labeled-only SVM in place of Self-Training).

Both arms of each pair therefore share the same split, held-out prompt, labeled subset, classifier settings and seed.

## Run

From the project root (needs `data/corpus.parquet` and `results_v2/results_v2.csv`; CPU only):

```bash
uv run python audit/audit_scripts.py anon      # ~25 min, 400 runs x 2
uv run python audit/audit_scripts.py bpe       # ~2 min, 120 runs x 2
uv run python audit/audit_scripts.py semi      # ~2 min, 120 runs x 2
uv run python audit/audit_scripts.py analyze   # statistics + figures
```

`--limit K` runs only the first K sampled runs, for smoke tests. Sampling is deterministic: `random_state=1` for anon and `random_state=3` for bpe; semi uses all matching runs.

## Files

| File | Content |
| --- | --- |
| `audit_scripts.py` | All audit code |
| `anon_token_ablation.csv` | 400 runs: `orig` (original text, rerun), `clean` (tokens removed), `diff = clean − orig`, `orig_v2` (value in results_v2) |
| `anon_ablation_stats.csv` | Paired stats by paradigm, genre and paradigm × genre (run level) |
| `anon_rule_baseline.csv` | One-rule baseline ("has @ token → human") per LLM × genre, plus pooled |
| `bpe_leakage_check.csv` | 120 BPE runs: `rerun_trans` (corpus-wide BPE, as in v2), `inductive` (train-only BPE), `diff = inductive − rerun_trans` |
| `bpe_leakage_stats.csv` | Paired stats by topic shift, config and run level |
| `semi_supervised_paired.csv` | 120 runs (40 configs × 3 seeds): `self_training`, `svm_labeled_only`, `diff = self_training − svm_labeled_only` |
| `semi_supervised_config_level.csv` | Seed-averaged paired differences per configuration (n = 40) |
| `semi_supervised_stats.csv` | Paired stats overall, by N and by topic shift, config and run level |
| `figures/*.png` | One figure per audit |

## Statistics

- **Unit:** the configuration, with seeds averaged, is the primary unit. Run-level rows are pseudoreplicated and kept for reference only.
- **Test:** two-sided Wilcoxon signed-rank with `zero_method="wilcox"`, which drops zero differences; `n_nonzero` reports how many were tested.
- **Interval:** 95% bootstrap percentile interval of the mean difference, 10,000 resamples, seed 0.
- **Multiple comparisons:** no correction across subgroups.

## Environment used

Python 3.13 (CPU): numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, xgboost 3.4.1, tokenizers 0.23.3, pyarrow 26.0.1, matplotlib 3.11.2. The main pipeline versions are listed in `../README.md`.
