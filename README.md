# Multi-Factor Classification of LLM-Generated vs. Human-Written Essays

Term project of **Group 07**, course **文字探勘初論** (Introduction to Text Mining).

A constrained mixed-factorial study of AI-generated essay detection. The study varies 6 factors at once: learning paradigm, data quantity, feature representation, classifier, essay genre and topic shift, and target LLM. It covers 8 open-weight LLMs (Gemma 3/4 and Qwen 3/3.5), 14,400 essays and 2,160 experimental runs. The analysis uses Type-II multi-way ANOVA (partial η²) and an XGBoost + TreeSHAP meta-model.

**Status: frozen.** The final numbers come from the v2 pipeline (`results_v2/`) plus three supplementary audit experiments (`audit/`). The audit results are reported separately and are **not** merged into the v2 ANOVA. The consolidated findings, statistics and caveats used for the written report are in [`Final_Results_Integrated.md`](Final_Results_Integrated.md).

---

## Key Findings (v2 main run + audit)

1. **Task framing is more strongly associated with Macro-F1 than the target LLM.** In the seed-averaged Type-II ANOVA (720 configurations, residual df = 694), learning paradigm has the largest partial η² (0.2006; partial η² values are not shares of total variance and do not sum). Genre follows (0.1005), then topic shift (0.0643) and feature representation (0.0477). Target-LLM attributes are smaller: size tier 0.0190 and version 0.0096. Vendor (Google vs. Alibaba) is not significant (p = 0.809). These are associations within the fractional factorial design, not isolated causal effects.
2. **Lexical TF-IDF features outperform frozen dense embeddings in the v2 runs.** Character n-gram TF-IDF is fitted on the training split only. It reaches mean Macro-F1 0.8874 in-domain and 0.8249 on unseen topics. Frozen BGE-M3 reaches 0.8263 / 0.7332 and fastText 0.8422 / 0.7307.
   - **BPE caveat:** BPE TF-IDF (0.9019 / 0.8329) was fitted on the full corpus. In a paired audit of 120 sampled runs, train-only BPE scored lower on unseen topics (config-level mean difference −0.035, 95% bootstrap CI −0.065 to −0.008). BPE is therefore not claimed to be the best feature.
   - **fastText caveat:** fastText was also trained on the full corpus. The direction and size of any leakage effect on fastText were not measured.
3. **Self-Training SVM did not benefit from unlabeled essays in the tested settings.** The paired audit used identical splits, labeled subsets and SVM settings for both arms (40 configurations × 3 seeds, word/char/BPE features). Self-Training scored below the labeled-only SVM: overall mean difference −0.063 (Wilcoxon p = 0.0011) and at N = 40 −0.107 (p = 0.0061). At N = 100 the difference is −0.070; the Wilcoxon test is not significant (p = 0.148) although the bootstrap CI excludes 0, so with only 10 configurations this result should be read with caution. At N = 200 the two were close (−0.0003), with no improvement observed. In the v2 aggregate table, semi-supervised appears to approach full supervision at N = 200, but the aggregate groups differ in classifiers and configurations. The paired audit only shows that the tested Self-Training SVM did not gain from unlabeled data; it does not explain how every semi-supervised result in the main run arose, and Label Spreading was not tested. Confirmation bias in pseudo-labeling is a possible explanation and has not been tested directly.
4. **Classifier ordering within paradigms.** These are descriptive run-level means over different sampled configurations, not paired comparisons under fixed conditions.
   - Full supervision (100% labels): MLP (0.9581) > Linear SVM (0.9310) > XGBoost (0.8486).
   - 10% labels: MLP (0.9142) > Linear SVM (0.8662) > XGBoost (0.7189).
   - Semi-supervised: Self-Training SVM (0.8227) > Label Spreading (0.8050).
   - Unsupervised: K-Means (0.7273, ARI 0.4405) > GMM (0.6392, ARI 0.3032).
5. **Genre and prompt shift matter.** Source-dependent essays are hardest: 0.8137 in-domain and 0.6922 on unseen prompts. Persuasive essays score 0.9352 / 0.8395 and narrative essays 0.8635 / 0.8280.
6. **Dataset artifact disclosed.** 67.1% of ASAP human essays contain anonymization tokens (`@CAPS1`, `@PERSON1`, …). LLM essays contain none. A one-rule baseline (token present → human) reaches an equal-weight mean Macro-F1 of 0.862 across the three genres. Removing the tokens changed sampled word/char TF-IDF results little overall (mean −0.006 over 400 runs). Changes were larger for some semi-supervised and unsupervised narrative settings. These run-level results are exploratory.

## Limitations

- **Dataset artifact:** ASAP anonymization tokens appear only in human essays. The token ablation covered only 400 sampled word/char TF-IDF runs.
- **Feature leakage:** in v2, BPE and fastText were fitted on the full corpus. The BPE effect was measured on 120 sampled runs only; fastText was not tested.
- **No cross-LLM test:** every run trains and tests on the same target LLM.
- **Length confound:** `qwen3:4b` essays are longer (mean 394 words vs. 247 for human essays).
- **Sampling and scope:** human essays are the first 200 per prompt in file order (not random), written by US secondary-school students. LLM essays were not human-edited or adversarially paraphrased.
- **Statistics:** the ANOVA omits the nested classifier, its normality and equal-variance assumptions were not fully checked, and all configurations share one corpus, so observations are not fully independent. Audit subgroup tests are not corrected for multiple comparisons.
- **Reproducibility:** LLM generation is not seeded, and fastText and BGE-M3 runs were not re-verified (see Reproduction).

---

## Figures

| v2 main run | Audit |
| --- | --- |
| `results_v2/shap_importance.png`: TreeSHAP meta-model | `audit/figures/semi_supervised_paired_diff.png` |
| `results_v2/interaction_plot.png`: Data Quantity × Paradigm × Feature × Topic Shift | `audit/figures/bpe_leakage_paired_diff.png` |
| | `audit/figures/anon_token_ablation.png` |

![SHAP Feature Importance (v2)](results_v2/shap_importance.png)

---

## Experimental Architecture (6 Factors)

| Factor | Relationship | Levels |
| :-- | :-- | :-- |
| 1. Learning Paradigm | Crossed | `supervised_100`, `supervised_10`, `semi_supervised`, `unsupervised` |
| 2. Data Quantity (N) | Crossed | 40, 100, 200 essays / class |
| 3. Feature Representation | Crossed | `word_tfidf`, `char_tfidf`, `bpe_tfidf`, `fasttext`, `transformer_bge_m3` |
| 4. Classifier | Nested in paradigm | Sup: `linear_svm`, `xgboost`, `mlp` · Semi: `self_training_svm`, `label_spreading` · Unsup: `kmeans`, `gmm` |
| 5. Topic & Topic Shift | Crossed | `{persuasive, narrative, source_dependent}` × `{in_domain, unseen_topic}` |
| 6. Target LLM | 2 × 2 × 2 grid | Google: `gemma3:4b`, `gemma3:12b`, `gemma4:e2b`, `gemma4:e4b` · Alibaba: `qwen3:4b`, `qwen3:8b`, `qwen3.5:4b`, `qwen3.5:9b` |

- **Sampling:** 10% stratified fraction of 7,200 valid configurations gives 720 configurations. Each runs with 3 seeds (42, 102, 202), for 2,160 runs.
- **Held-out prompt:** under `unseen_topic`, the held-out prompt is chosen from the `run_id` hash, which includes the seed. Different seeds of the same configuration may therefore hold out different prompts.
- **Statistics:** Type-II OLS ANOVA on seed-averaged configurations, plus an XGBoost + TreeSHAP meta-model on all runs.

---

## Repository Structure

```text
.
├── 01_generate_corpus.py         # Stage 1: Ollama essay generation (length & passage matched)
├── 02_extract_features.py        # Stage 2: cached features (BPE TF-IDF, fastText, BGE-M3; word/char are refit in stage 4)
├── 03_generate_design.py         # Stage 3: stratified fractional design + deterministic run IDs
├── 04_run_experiments.py         # Stage 4: resumable runner (train-only word/char TF-IDF, rotated held-out prompts)
├── 05_analyze.py                 # Stage 5: seed-averaged Type-II ANOVA, XGBoost+SHAP, interaction plot
├── run_all.py                    # Runs stages 1-5
├── pyproject.toml  uv.lock  .python-version   # Environment: Python 3.12, locked dependencies
├── .gitignore                    # Ignores data/, features/, *.parquet, *.npy, ...
├── src/llm_text_mining/__init__.py  # Package stub from `uv init`; not used by the pipeline
├── v1_to_v2.py                   # One-off migration: dropped v1 source_dependent rows before v2 regeneration
├── configs/experiment_matrix.csv # 2,160 run configurations
├── results_v1_pilot/  results_v1/  results_v1_1/   # Historical runs (superseded)
├── results_v2/                   # FINAL main run: results_v2.csv, anova_table_v2.csv, figures
├── audit/                        # Supplementary audits (separate from results_v2; see audit/README.md)
├── data/                         # (git-ignored) raw ASAP TSV, reading passages, corpus.parquet
├── features/                     # (git-ignored) cached feature matrices
├── results/                      # (created by stages 4-5; not tracked) working output of a new run
├── Final_Results_Integrated.md   # FINAL consolidated findings, statistics and caveats
├── Multi-Factor ... Essays v2.md # v2 technical report (superseded; its semi-supervised and BPE claims are corrected by the audit)
└── Multi-Factor ... Essays.md    # v1 report (historical; superseded)
```

---

## Data Sources

- **Human essays:** Hewlett Foundation Automated Student Assessment Prize (ASAP-AES, 2012), from [Kaggle](https://www.kaggle.com/c/asap-aes/data). Save `training_set_rel3.tsv` as `data/raw/asap_essays.tsv`. The first 200 essays of each of the 8 prompts are used.
- **Reading passages (prompts 3–6):** from `Essay_Set_Descriptions.zip` in the same competition, saved as `data/raw/passages/prompt_{3,4,5,6}.txt`.
- **LLM essays:** generated locally with Ollama (stage 1). Generation is not seeded, so regenerating will not reproduce the same texts. The frozen corpus is `data/corpus.parquet` (14,400 rows). It is not tracked in git and is not distributed with this repository, because it contains the ASAP essays, which Kaggle distributes under the competition rules. To rebuild the human part, download ASAP from Kaggle after accepting those rules. For the frozen LLM essays, contact the project team. SHA-256 hashes for checking a copy are listed in `Final_Results_Integrated.md`.

## Reproduction

### Prerequisites

- [uv](https://docs.astral.sh/uv/) and Python 3.12 (`.python-version`). `uv sync` installs the locked environment from `uv.lock`.
- `uv.lock` pins `torch 2.11.0+cu128` from the PyTorch CUDA 12.8 index, which provides Linux (x86_64, aarch64) and Windows wheels only. `uv sync` is therefore not expected to work unchanged on macOS. Stage 2 uses CUDA for BGE-M3 when available and otherwise falls back to CPU.
- **Stage 1 only:** a running [Ollama](https://ollama.com) server. Stage 1 calls `ollama.pull()` for all 8 model tags itself; pulling them manually first (for example `ollama pull gemma3:4b`) is optional.
- Stage 2 downloads `BAAI/bge-m3` on first use.
- ASAP files placed as described in **Data Sources**.

### A. Full pipeline from scratch

```bash
uv sync
uv run python run_all.py
```

This runs stages 01–05 in order. Stage 1 generates new LLM essays without a seed, so a regenerated corpus, and every number computed from it, will differ from `results_v2/`.

### B. Re-run the v2 experiments on the frozen corpus

Place the frozen `data/corpus.parquet` (14,400 rows; check its SHA-256), then run stages 2–5 one by one. Do not use `run_all.py` here: stage 1 still contacts Ollama to pull every model even when the corpus is already complete.

```bash
uv sync
uv run python 02_extract_features.py
uv run python 03_generate_design.py
uv run python 04_run_experiments.py
uv run python 05_analyze.py
```

- Stage 2 skips feature files that already exist; delete `features/` after any corpus change.
- Stage 3 rewrites `configs/experiment_matrix.csv`; it regenerates identically.
- Stages 4–5 write to `results/`, never to `results_v2/`. Stage 4 resumes from `results/results.csv`; delete that file to start over. `results/` is not listed in `.gitignore`, so do not commit it over the frozen results.
- **Verified scope:** 93 of 100 sampled word/char runs reproduced `results_v2` exactly; the rest differed by at most 0.008. fastText (trained with 8 workers and no seed) and BGE-M3 runs were not re-verified.

### C. Supplementary audits

These need `data/corpus.parquet` and `results_v2/results_v2.csv` and run on CPU. See [`audit/README.md`](audit/README.md).

```bash
uv run python audit/audit_scripts.py anon
uv run python audit/audit_scripts.py bpe
uv run python audit/audit_scripts.py semi
uv run python audit/audit_scripts.py analyze
```

- Every step writes into `audit/` and **overwrites the committed CSVs and figures**, including when `--limit K` is used for a smoke test. Run on a separate branch or copy, or restore the committed files with `git restore audit/`.
- **Consistency:** a full rerun of the three audits reproduced the committed CSVs exactly (400/400, 120/120 and 120/120 runs). Against `results_v2`, the original-condition arms matched for 372/400 runs (anon, original text), 120/120 (corpus-wide BPE) and 118/120 (Self-Training).
- **Environment:** the committed audit results were produced in a separate CPU-only Python 3.13 environment (see **Environment**), not through `uv run`. Its numpy (2.5.3) and pandas (3.0.5) are older than the minimums in `pyproject.toml`. Running the audits inside the locked uv environment has not been tested.

## Methodological Evolution

- **Pilot → v1:** fixed GMM covariance singularity, XGBoost small-sample collapse, LabelSpreading NaNs and calibration class floors.
- **v1 → v1.1:** ANOVA on seed-averaged configurations, to reduce pseudoreplication.
- **v1.1 → v2:**
  - Reading passages injected for source-dependent prompts.
  - The same labeled-sampling rule and labeled count for `supervised_10` and `semi_supervised`. Runs are not paired in the main design; fully paired splits and labeled subsets are used only in the audit.
  - Rotated held-out prompts.
  - Train-only word/char TF-IDF.
- **v2 → audit (no change to the main pipeline):**
  - ASAP anonymization-token ablation.
  - BPE train-only leakage check.
  - Paired Self-Training vs. labeled-only SVM comparison.

## Environment

Main pipeline (`uv.lock`, Python 3.12): numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, xgboost 3.4.1, tokenizers 0.23.3, gensim 4.4.0, sentence-transformers 6.3.0, torch 2.11.0+cu128, statsmodels 0.15.0, shap 0.54.1, matplotlib 3.11.2, seaborn 0.13.2, ollama 0.6.5, pyarrow 26.0.1.
Audit runs: Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, xgboost 3.4.1, tokenizers 0.23.3, pyarrow 26.0.1, matplotlib 3.11.2 (CPU only).

## Acknowledgments

- Human essays: Hewlett Foundation ASAP (2012).
- LLM inference via Ollama (`gemma3`, `gemma4`, `qwen3`, `qwen3.5`). Contextual embeddings via `BAAI/bge-m3`.
