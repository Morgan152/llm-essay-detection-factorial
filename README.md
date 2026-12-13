# Multi-Factor Classification of LLM-Generated vs. Human-Written Essays

A **Constrained Mixed-Factorial Experimental Study** evaluating AI-generated essay detection across **6 experimental factors**, **8 open-weight LLMs** (Google Gemma 3/4 & Alibaba Qwen 3/3.5), **14,400 essays**, and **2,160 experimental runs**, analyzed via **Type-II Multi-Way ANOVA** ($\eta_p^2$) and **XGBoost + TreeSHAP** meta-modeling.

Instead of a traditional One-Factor-at-a-Time (OFAT) benchmark, this project varies learning paradigm, data quantity, feature representation, nested classifier, essay genre, topic shift, and target LLM simultaneously to quantify *what actually drives AI-text detection performance*.

---

## Key Findings (v2 Hardened Run)

1. **Task Framing Dwarfs Target-LLM Choice:** Modeling and task-context decisions (`paradigm` $\eta_p^2 = 0.2006$, `topic` $\eta_p^2 = 0.1005$, `topic_shift` $\eta_p^2 = 0.0643$, `feature_rep` $\eta_p^2 = 0.0477$) explain an order of magnitude more variance than target-LLM attributes (`size_tier` $\eta_p^2 = 0.0190$, `version` $\eta_p^2 = 0.0096$). Vendor choice (`company`: Google vs. Alibaba) is a clean null ($p = 0.8088$).
2. **Surface Stylometry Beats Frozen Semantics:** Subword (`bpe_tfidf`: `0.9019` in-domain / `0.8329` unseen topic) and strictly inductive character $n$-gram (`char_tfidf`: `0.8874` / `0.8249`) TF-IDF consistently outperform frozen dense semantic embeddings (`BAAI/bge-m3`: `0.8263` / `0.7332`) and `FastText` (`0.8422` / `0.7307`) by 6–10 Macro-F1 points.
3. **Semi-Supervised Confirmation Bias vs. Convergence (`paradigm` $\times N$, $p = 1.41 \times 10^{-5}$):**
   * At ultra-low data ($N = 40$, 4 labeled essays/class), `semi_supervised` (`0.6809`) *underperforms* the exact counterfactual `supervised_10` baseline (`0.7720`) due to pseudo-labeling confirmation bias.
   * By $N = 200$ (20 labeled + 180 unlabeled/class), `semi_supervised` surges to **`0.9195`** (`self_training_svm`: `0.9363`), beating `supervised_10` (`0.8837`) and recovering **99.5% of `supervised_100` (`0.9241`)** at 10% of the annotation cost.
4. **Classifier Hierarchy Is Invariant:** Within every paradigm, a clear winner emerges: **`MLP` (`0.9581`)** $>$ **`Linear SVM` (`0.9310`)** $>$ **`XGBoost` (`0.8486`)**; **`Self-Training SVM` (`0.8227`)** $>$ **`Label Spreading` (`0.8050`)**; **`K-Means` (`0.7273`, ARI `0.4405`)** $>$ **`GMM` (`0.6392`, ARI `0.3032`)**.
5. **Source Constraints & Compact Edge Models Narrow Detectability:** Grounding LLMs in the original ASAP reading passages lowered `source_dependent` in-domain F1 to `0.8137` (`0.6922` unseen). Meanwhile, compact next-gen models like `gemma4:e2b` (`0.7808`) are now nearly as hard to detect as larger previous-gen models (`qwen3:8b` at `0.7632`, `gemma3:12b` at `0.8236`).

---

## Visual Summary (v2 Results)

### TreeSHAP Meta-Model Feature Impact

![SHAP Feature Importance (v2)](results_v2/shap_importance.png)

### Faceted Interaction Plot (`Data Quantity` $\times$ `Paradigm` $\times$ `Feature Rep` $\times$ `Topic Shift`)

![Interaction Plot (v2)](results_v2/interaction_plot.png)

---

## Experimental Architecture (6 Factors)

| Factor                              | Relationship                 | Levels                                                                                                                                                           |
| :---------------------------------- | :--------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Learning Paradigm**      | Crossed                      | `supervised_100`, `supervised_10`, `semi_supervised`, `unsupervised`                                                                                     |
| **2. Data Quantity ($N$)**  | Crossed                      | `40`, `100`, `200` essays / class                                                                                                                          |
| **3. Feature Representation** | Crossed                      | `word_tfidf`, `char_tfidf`, `bpe_tfidf`, `fasttext`, `transformer_bge_m3`                                                                              |
| **4. Classifier / Algorithm** | Nested in Paradigm           | *Sup:* `linear_svm`, `xgboost`, `mlp` · *Semi:* `self_training_svm`, `label_spreading` · *Unsup:* `kmeans`, `gmm`                          |
| **5. Topic & Topic Shift**    | Crossed                      | `{persuasive, narrative, source_dependent}` $\times$ `{in_domain, unseen_topic}` (rotated across all 8 prompts)                                            |
| **6. Target LLM**             | $2 \times 2 \times 2$ Grid | **Google:** `gemma3:4b`, `gemma3:12b`, `gemma4:e2b`, `gemma4:e4b` · **Alibaba:** `qwen3:4b`, `qwen3:8b`, `qwen3.5:4b`, `qwen3.5:9b` |

* **Sampling & Replication:** 10% stratified fractional design across 7,200 valid configurations $\rightarrow$ 720 balanced configurations $\times$ 3 random seeds (`42, 102, 202`) = **2,160 runs**.
* **Statistical Inference:** Type-II OLS ANOVA is computed on **720 seed-averaged configurations** ($df_{\text{res}} = 694$) to eliminate pseudoreplication, paired with an XGBoost + TreeSHAP meta-model to capture nested classifier and non-linear effects.

---

## Repository Structure

```text
.
├── 01_generate_corpus.py       # Stage 1: Resumable Ollama LLM essay generation with passage & length matching
├── 02_extract_features.py      # Stage 2: Compute-once feature extraction (TF-IDF, BPE, FastText, BGE-M3)
├── 03_generate_design.py       # Stage 3: Stratified fractional factorial design matrix & deterministic run IDs
├── 04_run_experiments.py       # Stage 4: Resumable experiment runner (inductive TF-IDF, prompt rotation)
├── 05_analyze.py               # Stage 5: Seed-aggregated Type-II ANOVA, XGBoost+SHAP, interaction plots
├── run_all.py                  # End-to-end pipeline orchestrator
├── v1_to_v2.py                 # Migration helper to drop v1 source_dependent rows before v2 regeneration
├── configs/
│   └── experiment_matrix.csv   # 2,160 deterministic run configurations
├── results_v1_pilot/           # Pilot study logs, ANOVA, and plots (1,440 runs)
├── results_v1/                 # Initial full-scale v1 logs, flat ANOVA, and plots (2,160 runs)
├── results_v1_1/               # v1 logs re-analyzed with seed-averaged 720-config ANOVA
├── results_v2/                 # Final hardened v2 logs, ANOVA, and plots (2,160 runs)
├── data/                       # (Ignored) ASAP raw TSV, reading passages, generated corpus.parquet
├── features/                   # (Ignored) Cached .npz / .npy feature matrices
├── Multi-Factor Classification of LLM-Generated vs. Human-Written Essays.md     # Original v1 report
└── Multi-Factor Classification of LLM-Generated vs. Human-Written Essays v2.md  # Full technical report (Pilot -> v1 -> v2)
```

---

## Setup & Reproduction

### 1. Prerequisites

* **Python 3.12+** managed with [`uv`](https://docs.astral.sh/uv/) (PyTorch with CUDA recommended for `BAAI/bge-m3`).
* [**Ollama**](https://ollama.com/) installed and running locally for Stage 1 corpus generation.

### 2. Download the ASAP (2012) Dataset & Reading Passages

Because of Kaggle dataset licensing, raw ASAP files are not bundled in this repository:

1. Download `training_set_rel3.tsv` and `Essay_Set_Descriptions.zip` from the [Kaggle ASAP-AES competition](https://www.kaggle.com/c/asap-aes/data).
2. Save the essays TSV to `data/raw/asap_essays.tsv`.
3. Extract the reading passages for Prompts 3–6 from `Essay_Set_Descriptions.zip` into:
   * `data/raw/passages/prompt_3.txt`
   * `data/raw/passages/prompt_4.txt`
   * `data/raw/passages/prompt_5.txt`
   * `data/raw/passages/prompt_6.txt`

### 3. Run the 5-Stage Pipeline

```bash
# Install dependencies
uv sync

# Option A: Run all 5 stages via the orchestrator
uv run python run_all.py

# Option B: Run stages individually (each stage is resumable / checkpointed)
uv run python 01_generate_corpus.py
uv run python 02_extract_features.py
uv run python 03_generate_design.py
uv run python 04_run_experiments.py
uv run python 05_analyze.py
```

---

## Methodological Evolution (Pilot $\rightarrow$ v1 $\rightarrow$ v2)

Full details and v1-vs-v2 comparisons are documented in the [v2 technical report](<Multi-Factor%20Classification%20of%20LLM-Generated%20vs.%20Human-Written%20Essays%20v2.md>) (with the original baseline preserved in the [v1 report](<Multi-Factor%20Classification%20of%20LLM-Generated%20vs.%20Human-Written%20Essays.md>)):

* **Pilot (`results_v1_pilot/`) $\rightarrow$ v1 (`results_v1/`):** Fixed GMM high-dimensional covariance singularity (`diag` + regularization), XGBoost small-sample tree collapse, LabelSpreading disconnected-graph NaNs, and 3-fold calibration class floors.
* **v1 $\rightarrow$ v1.1 (`results_v1_1/`):** Aggregated seeds to 720 unique configurations before Type-II ANOVA to eliminate pseudoreplication.
* **v1.1 $\rightarrow$ v2 (`results_v2/`):** Injected full reading passages for `source_dependent` prompts, enforced exact counterfactual label parity between `supervised_10` and `semi_supervised`, rotated `unseen_topic` holdouts across all 8 prompts, and switched `word_tfidf`/`char_tfidf` to strictly inductive per-split fitting.

---

## Acknowledgments

* Human ground-truth essays are drawn from the **Hewlett Foundation Automated Student Assessment Prize (ASAP, 2012)** dataset.
* Open-weight LLM inference powered by **Ollama** (`gemma3`, `gemma4`, `qwen3`, `qwen3.5`) and contextual embeddings by **`BAAI/bge-m3`**

# Multi-Factor Classification of LLM-Generated vs. Human-Written Essays

A **Constrained Mixed-Factorial Experimental Study** evaluating AI-generated essay detection across **6 experimental factors**, **8 open-weight LLMs** (Google Gemma 3/4 & Alibaba Qwen 3/3.5), **14,400 essays**, and **2,160 experimental runs**, analyzed via **Type-II Multi-Way ANOVA** ($\eta_p^2$) and **XGBoost + TreeSHAP** meta-modeling.

Instead of a traditional One-Factor-at-a-Time (OFAT) benchmark, this project varies learning paradigm, data quantity, feature representation, nested classifier, essay genre, topic shift, and target LLM simultaneously to quantify *what actually drives AI-text detection performance*.

---

## Key Findings (v2 Hardened Run)

1. **Task Framing Dwarfs Target-LLM Choice:** Modeling and task-context decisions (`paradigm` $\eta_p^2 = 0.2006$, `topic` $\eta_p^2 = 0.1005$, `topic_shift` $\eta_p^2 = 0.0643$, `feature_rep` $\eta_p^2 = 0.0477$) explain an order of magnitude more variance than target-LLM attributes (`size_tier` $\eta_p^2 = 0.0190$, `version` $\eta_p^2 = 0.0096$). Vendor choice (`company`: Google vs. Alibaba) is a clean null ($p = 0.8088$).
2. **Surface Stylometry Beats Frozen Semantics:** Subword (`bpe_tfidf`: `0.9019` in-domain / `0.8329` unseen topic) and strictly inductive character $n$-gram (`char_tfidf`: `0.8874` / `0.8249`) TF-IDF consistently outperform frozen dense semantic embeddings (`BAAI/bge-m3`: `0.8263` / `0.7332`) and `FastText` (`0.8422` / `0.7307`) by 6–10 Macro-F1 points.
3. **Semi-Supervised Confirmation Bias vs. Convergence (`paradigm` $\times N$, $p = 1.41 \times 10^{-5}$):**
   * At ultra-low data ($N = 40$, 4 labeled essays/class), `semi_supervised` (`0.6809`) *underperforms* the exact counterfactual `supervised_10` baseline (`0.7720`) due to pseudo-labeling confirmation bias.
   * By $N = 200$ (20 labeled + 180 unlabeled/class), `semi_supervised` surges to **`0.9195`** (`self_training_svm`: `0.9363`), beating `supervised_10` (`0.8837`) and recovering **99.5% of `supervised_100` (`0.9241`)** at 10% of the annotation cost.
4. **Classifier Hierarchy Is Invariant:** Within every paradigm, a clear winner emerges: **`MLP` (`0.9581`) $>$ `Linear SVM` (`0.9310`) $>$ `XGBoost` (`0.8486`)**; **`Self-Training SVM` (`0.8227`) $>$ `Label Spreading` (`0.8050`)**; **`K-Means` (`0.7273`, ARI `0.4405`) $>$ `GMM` (`0.6392`, ARI `0.3032`)**.
5. **Source Constraints & Compact Edge Models Narrow Detectability:** Grounding LLMs in the original ASAP reading passages lowered `source_dependent` in-domain F1 to `0.8137` (`0.6922` unseen). Meanwhile, compact next-gen models like `gemma4:e2b` (`0.7808`) are now nearly as hard to detect as larger previous-gen models (`qwen3:8b` at `0.7632`, `gemma3:12b` at `0.8236`).

---

## Experimental Architecture (6 Factors)

| Factor                              | Relationship                 | Levels                                                                                                                                                           |
| :---------------------------------- | :--------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Learning Paradigm**      | Crossed                      | `supervised_100`, `supervised_10`, `semi_supervised`, `unsupervised`                                                                                     |
| **2. Data Quantity ($N$)**  | Crossed                      | `40`, `100`, `200` essays / class                                                                                                                          |
| **3. Feature Representation** | Crossed                      | `word_tfidf`, `char_tfidf`, `bpe_tfidf`, `fasttext`, `transformer_bge_m3`                                                                              |
| **4. Classifier / Algorithm** | Nested in Paradigm           | *Sup:* `linear_svm`, `xgboost`, `mlp` · *Semi:* `self_training_svm`, `label_spreading` · *Unsup:* `kmeans`, `gmm`                          |
| **5. Topic & Topic Shift**    | Crossed                      | `{persuasive, narrative, source_dependent}` $\times$ `{in_domain, unseen_topic}` (rotated across all 8 prompts)                                            |
| **6. Target LLM**             | $2 \times 2 \times 2$ Grid | **Google:** `gemma3:4b`, `gemma3:12b`, `gemma4:e2b`, `gemma4:e4b` · **Alibaba:** `qwen3:4b`, `qwen3:8b`, `qwen3.5:4b`, `qwen3.5:9b` |

* **Sampling & Replication:** 10% stratified fractional design across 7,200 valid configurations $\rightarrow$ 720 balanced configurations $\times$ 3 random seeds (`42, 102, 202`) = **2,160 runs**.
* **Statistical Inference:** Type-II OLS ANOVA is computed on **720 seed-averaged configurations** ($df_{\text{res}} = 694$) to eliminate pseudoreplication, paired with an XGBoost + TreeSHAP meta-model to capture nested classifier and non-linear effects.

---

## Repository Structure

```text
.
├── 01_generate_corpus.py       # Stage 1: Resumable Ollama LLM essay generation with passage & length matching
├── 02_extract_features.py      # Stage 2: Compute-once feature extraction (TF-IDF, BPE, FastText, BGE-M3)
├── 03_generate_design.py       # Stage 3: Stratified fractional factorial design matrix & deterministic run IDs
├── 04_run_experiments.py       # Stage 4: Resumable experiment runner (inductive TF-IDF, prompt rotation)
├── 05_analyze.py               # Stage 5: Seed-aggregated Type-II ANOVA, XGBoost+SHAP, interaction plots
├── configs/
│   └── experiment_matrix.csv   # 2,160 deterministic run configurations
├── results/
│   ├── results.csv             # Full v2 experiment log (2,160 runs)
│   ├── anova_table.csv         # Type-II ANOVA table with partial eta-squared
│   ├── shap_importance.png     # TreeSHAP beeswarm plot
│   └── interaction_plot.png    # Faceted Paradigm x N x Feature x Topic Shift plot
├── data/                       # (Not tracked) ASAP raw TSV, reading passages, generated corpus.parquet
├── features/                   # (Not tracked) Cached .npz / .npy feature matrices
└── Multi-Factor Classification of LLM-Generated vs. Human-Written Essays.md  # Full technical report (Pilot -> v1 -> v2)
```

---

## Setup & Reproduction

### 1. Prerequisites

* **Python 3.12+** managed with [`uv`](https://docs.astral.sh/uv/) (PyTorch with CUDA recommended for `BAAI/bge-m3`).
* **[Ollama](https://ollama.com/)** installed and running locally for Stage 1 corpus generation.

### 2. Download the ASAP (2012) Dataset & Reading Passages

Because of Kaggle dataset licensing, raw ASAP files are not bundled in this repository:

1. Download `training_set_rel3.tsv` and `Essay_Set_Descriptions.zip` from the [Kaggle ASAP-AES competition](https://www.kaggle.com/c/asap-aes/data).
2. Save the essays TSV to `data/raw/asap_essays.tsv`.
3. Extract the reading passages for Prompts 3–6 from `Essay_Set_Descriptions.zip` into:
   * `data/raw/passages/prompt_3.txt`
   * `data/raw/passages/prompt_4.txt`
   * `data/raw/passages/prompt_5.txt`
   * `data/raw/passages/prompt_6.txt`

### 3. Run the 5-Stage Pipeline

```bash
# Install dependencies
uv sync

# Run stages sequentially (each stage is resumable / checkpointed)
uv run python 01_generate_corpus.py
uv run python 02_extract_features.py
uv run python 03_generate_design.py
uv run python 04_run_experiments.py
uv run python 05_analyze.py
```

---

## Methodological Evolution (Pilot $\rightarrow$ v1 $\rightarrow$ v2)

Full details and v1-vs-v2 comparisons are documented in the [project report](<Multi-Factor%20Classification%20of%20LLM-Generated%20vs.%20Human-Written%20Essays%20v2.md>):

* **Pilot $\rightarrow$ v1:** Fixed GMM high-dimensional covariance singularity (`diag` + regularization), XGBoost small-sample tree collapse, LabelSpreading disconnected-graph NaNs, and 3-fold calibration class floors.
* **v1 $\rightarrow$ v2:** Injected full reading passages for `source_dependent` prompts, enforced exact counterfactual label parity between `supervised_10` and `semi_supervised`, rotated `unseen_topic` holdouts across all 8 prompts, switched `word_tfidf`/`char_tfidf` to strictly inductive per-split fitting, and aggregated seeds to 720 configurations before Type-II ANOVA.

---

## Acknowledgments

* Human ground-truth essays are drawn from the **Hewlett Foundation Automated Student Assessment Prize (ASAP, 2012)** dataset.
* Open-weight LLM inference powered by **Ollama** (`gemma3`, `gemma4`, `qwen3`, `qwen3.5`) and contextual embeddings by **`BAAI/bge-m3`**.
