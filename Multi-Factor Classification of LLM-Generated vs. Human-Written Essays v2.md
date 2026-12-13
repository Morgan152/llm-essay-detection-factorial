# Multi-Factor Classification of LLM-Generated vs. Human-Written Essays

---

## 1\. Research Objective & Experimental Philosophy

Most introductory text-mining projects evaluate models using a **One-Factor-at-a-Time (OFAT)** approach—for example, fixing one dataset and one LLM, then comparing three classifiers in a bar chart. While simple, OFAT suffers from three fundamental flaws:

1. **Blindness to Interaction Effects:** It cannot answer conditional questions such as *"Does semi-supervised learning rescue low-data performance equally well for TF-IDF and Transformer embeddings?"* or *"Do lexical features degrade faster than dense embeddings when the essay topic changes?"*  
2. **Low External Validity:** A finding observed on a single LLM (e.g., Qwen3 4B) or a single writing genre often fails to generalize to larger models or unseen prompts.  
3. **Inefficient Attribution:** Without a joint statistical model, it is impossible to quantify *which* design decision—learning paradigm, data quantity, feature representation, or target LLM—actually drives detection performance the most.

To overcome these limitations, this project employs a **Constrained Mixed-Factorial Experimental Design** paired with **Multi-Way ANOVA** and **SHAP Meta-Modeling**. Rather than isolating variables one by one, all six major factors are varied simultaneously across a structured, statistically valid design space.

---

## 2\. Corpus Construction & Confounding Controls

### 2.1 Why Pre-2022 Prompted Essays (ASAP)?

A common pitfall in AI-text detection studies is pairing pre-2022 academic papers (e.g., arXiv) with LLM outputs generated from reverse-engineered prompts. Academic papers lack explicit writing prompts, introducing severe distribution mismatch.

Instead, this study uses the **ASAP (Automated Student Assessment Prize, 2012\)** dataset as the human ground truth:

* **Guaranteed Human Origin:** Published in 2012, completely free of modern LLM contamination.  
* **Exact Prompt Alignment:** Every human essay is tied to one of 8 recorded writing prompts, allowing us to feed the *exact same prompt* (including full reading passages in v2) to every LLM.  
* **Built-in Genre Diversity:** The 8 prompts naturally span three distinct cognitive genres: **Persuasive** (Prompts 1–2), **Source-Dependent** (Prompts 3–6), and **Narrative** (Prompts 7–8).

### 2.2 Controlling Confounding Variables

If an LLM is given a raw prompt, it tends to produce uniform, Markdown-formatted, 500-word essays with predictable discourse markers. A trivial classifier could achieve 99% accuracy merely by counting words or `#` headers, invalidating the experiment. Four strict controls are enforced during data generation:

1. **Empirical Length Matching:** For each human essay, its exact word count is extracted and injected into the LLM system prompt (e.g., *"Write approximately $W$ words"*), aligning the length distributions of human and LLM corpora.  
2. **Formatting & Reasoning-Tag Stripping:** System prompts forbid Markdown, titles, and bullet points. Post-processing strips any residual formatting symbols as well as internal reasoning blocks (`<think>...</think>`) emitted by reasoning-capable models (e.g., Qwen3.5, Gemma 4).  
3. **Temperature Variance:** Generation temperatures are randomly sampled from $T\in \{0.7,0.9,1.0\}$ so the LLM corpus reflects realistic output diversity rather than artificially low-variance greedy decoding.  
4. **Leakage-Free Topic Splitting:** Every experiment is evaluated under two splitting regimes:  
   * `in_domain`: Stratified 75% / 25% train/test split within the same genre.  
   * `unseen_topic`: Leave-One-Prompt-Out evaluation (fixed to Prompts 2, 6, and 8 in v1; deterministically rotated across all 8 prompts in v2) to separate *stylistic AI detection* from *topic memorization*.

---

## 3\. The 6-Factor Experimental Architecture

A naive Cartesian product of all text-mining components (`Tokenizer` $\times$ `Embedding` $\times$ `Classifier` $\times$ `Paradigm` $\times$ `LLM`) creates **structural zeros** (mathematically invalid combinations, such as feeding character $n$\-grams into a pretrained Transformer) and **unbalanced nesting** (closed APIs hide parameter counts). Our 6-factor schema resolves these constraints explicitly:

| Factor | Relationship | Levels | Statistical / Experimental Role |
| :---- | :---- | :---- | :---- |
| **1\. Learning Paradigm** | Crossed (Fixed) | `supervised_100`, `supervised_10`, `semi_supervised`, `unsupervised` | Compares full supervision, label scarcity, unlabeled-data leverage, and zero-label clustering. |
| **2\. Data Quantity ($N$)** | Crossed (Fixed) | Full scale: `40`, `100`, `200` essays/class | Measures sample efficiency across low, medium, and high data regimes. |
| **3\. Feature Representation** | Crossed (Fixed) | `word_tfidf`, `char_tfidf`, `bpe_tfidf`, `fasttext`, `transformer_bge_m3` | Merges `Tokenizer` $\times$ `Embedding` to eliminate structural zeros while enabling pairwise contrasts. |
| **4\. Classifier / Algorithm** | **Nested** in Paradigm | *Sup:* `linear_svm`, `xgboost`, `mlp`  *Semi:* `self_training_svm`, `label_spreading` *Unsup:* `kmeans`, `gmm` | Ensures every algorithm is only paired with compatible learning paradigms. |
| **5\. Topic & Topic Shift** | Crossed (Fixed) | `persuasive`, `narrative`, `source_dependent` $\times$ `{in_domain, unseen_topic}` | Tests genre difficulty and cross-prompt generalization. |
| **6\. Target LLM** | Decomposed Metadata | **Google:** `gemma3:4b`, `gemma3:12b`, `gemma4:e2b`, `gemma4:e4b` **Alibaba:** `qwen3:4b`, `qwen3:8b`, `qwen3.5:4b`, `qwen3.5:9b` | Balanced $2\times 2\times 2$ open-weight grid isolating `company`, `version` (`prev` vs. `latest`), and `size_tier` (`small` vs. `medium`). |

### Key Statistical Design Choices Inside the Factors

* **The Counterfactual Baseline (`supervised_10`):** Including `semi_supervised` (10% labeled \+ 90% unlabeled) alongside `supervised_100` (100% labeled) is not enough to prove that unlabeled data helped. Adding `supervised_10` (10% labeled only) creates a direct counterfactual control: the difference `F1(semi_supervised) - F1(supervised_10)` measures the exact marginal value of unlabeled essays.  
* **Isolating Tokenizer vs. Embedding Effects via Feature Representation:** By holding TF-IDF constant across `word_tfidf`, `char_tfidf`, and `bpe_tfidf`, pairwise comparisons isolate pure **tokenization** effects. Comparing `word_tfidf` $\rightarrow$ `fasttext` $\rightarrow$ `transformer_bge_m3` isolates sparse vs. static dense vs. contextual **embedding** effects—all without creating invalid combinations.  
* **Avoiding Silent Data Capping:** Under `unseen_topic`, Persuasive and Narrative genres only have 1 prompt left in the training pool. Therefore, the maximum `Data Quantity` ($N$) must never exceed the number of human essays sampled per prompt (`MAX_HUMAN_PER_PROMPT = 200` $\Rightarrow N\in \{40,100,200\}$), guaranteeing that every level of $N$ is genuinely distinct.

---

## 4\. Statistical Thinking & Analytical Framework

### 4.1 Stratified Fractional Sampling & Replication

The complete valid configuration space consists of: 10 valid (paradigm, classifier) pairs × 3 N × 5 features × 3 topics × 2 shifts × 8 LLMs \= 7,200 configurations

Running every configuration across 3 random seeds ($21,600$ runs) is statistically redundant for estimating main effects and 2-way interactions. Instead, we use **Stratified Fractional Sampling** (`sample_fraction = 0.10`), stratified across `paradigm`, `feature_rep`, and `company`, yielding $720$ balanced configurations. Each sampled configuration is replicated across **3 random seeds** (`42, 102, 202`) for **$2,160$ total experimental runs**. Replication provides the within-cell variance required for valid hypothesis testing and confidence intervals.

### 4.2 Evaluation Metrics

* **Macro-F1 (Primary Dependent Variable):** Balanced harmonic mean of precision and recall across Human and LLM classes; robust and directly comparable across all four learning paradigms.  
* **ROC-AUC:** Threshold-independent discrimination metric for supervised and semi-supervised models.  
* **Adjusted Rand Index (ARI) & Optimal Cluster Alignment:** Because unsupervised clustering (`kmeans`, `gmm`) outputs arbitrary cluster IDs (`0/1`), predictions are aligned to ground-truth labels via optimal $2\times 2$ permutation (equivalent to the Hungarian algorithm) before computing Macro-F1, while ARI records raw clustering agreement.

### 4.3 Multi-Way Type-II ANOVA & Effect Size (${\eta }_{p}^{2}$)

Rather than relying solely on $p$\-values—which trivially become significant ($p<0.001$) when $N$ is large—we fit a **Multi-Way Ordinary Least Squares (OLS) ANOVA** using **Type-II Sum of Squares**: `Macro-F1 ~ Paradigm + N + Feature + Topic + Shift + Company + Version + Size + (Paradigm × N) + (Feature × Shift)`

* **Why Type-II SS?** Type-II tests each main effect after adjusting for all other main effects (respecting the principle of marginality), making it appropriate for fractional/slightly unbalanced designs where factor ordering should not bias results.  
* **Why Partial Eta-Squared (${\eta }_{p}^{2}$)?** Defined as: `ηₚ² = SS_effect / (SS_effect + SS_residual)` Partial eta-squared ranks factors by **practical importance** (proportion of variance explained), allowing us to make clear empirical claims (e.g., whether *Learning Paradigm* matters significantly more than *LLM Company*).

### 4.4 Meta-Modeling with XGBoost \+ SHAP

Linear ANOVA cannot easily include deeply nested categorical factors (like `classifier`, which only exists inside specific paradigms) or capture complex non-linear interactions. To complement ANOVA, we treat the experiment log (`results.csv`) as a meta-dataset, train an **XGBoost Regressor** to predict `macro_f1` from all experimental factors, and compute **TreeSHAP values**. The resulting SHAP beeswarm plot visualizes both **importance ranking** and **directionality** (e.g., showing at a glance whether `unseen_topic` or `size_tier_medium` pushes F1 up or down).

---

## 5\. Implementation Workflow

To execute thousands of experiments reliably on a single workstation, the project was engineered as a **5-stage idempotent pipeline** managed via `uv` (Python 3.12 \+ PyTorch CUDA 12.8) and **Ollama** for local LLM inference:

1. **Stage 1 — Resumable Corpus Generation:** Reads ASAP human essays and queries all 8 local LLMs (4B–12B Q4-quantized models) via Ollama. Checkpoints to a columnar `Parquet` file every 25 essays. Because it tracks completed `(model, essay_id)` pairs, scaling up from a pilot run to a full run (or selectively regenerating `source_dependent` essays in v2) automatically reuses unchanged essays without repeating work.  
2. **Stage 2 — Compute-Once Feature Caching:** Extracts all 5 feature representations once across the entire corpus—sparse matrices (`word_tfidf`, `char_tfidf`, `bpe_tfidf`), static dense vectors (`fasttext` mean+max pooled), and FP16 GPU-accelerated contextual embeddings (`BAAI/bge-m3`)—and caches them to disk. (In v2, `word_tfidf` and `char_tfidf` are instead fit strictly inductively inside Stage 4 per split.)  
3. **Stage 3 — Deterministic Design Matrix Generation:** Generates the valid, stratified fractional configuration table (`experiment_matrix.csv`) and assigns each run a deterministic MD5 `run_id`.  
4. **Stage 4 — Resumable Experiment Runner:** Loads cached features into RAM once, iterates through pending `run_id`s, applies dimensionality reduction (`TruncatedSVD`) automatically when dense-only algorithms (`label_spreading`, `gmm`) receive sparse TF-IDF inputs, and appends metrics row-by-row to `results.csv`.  
5. **Stage 5 — Automated Statistical Reporting:** Aggregates seeds to configuration-level means (in v2), computes the Type-II ANOVA table with ${\eta }_{p}^{2}$, trains the XGBoost+SHAP meta-model, and exports publication-ready faceted interaction plots (`Data Quantity` $\times$ `Paradigm` $\times$ `Feature Rep` $\times$ `Topic Shift`).

A single orchestrator script (`run_all.py`) chains all five stages for unattended overnight execution.

---

## 6\. Iterative Validation & Methodological Refinements (Pilot $\rightarrow$ v1 $\rightarrow$ v2)

Rather than treating the first full-scale execution as final, this study followed a two-stage validation loop: a **Pilot Study** to catch numerical/runtime edge cases before scaling up to **v1**, followed by a **Post-v1 Methodological Audit** that identified five subtle statistical and experimental flaws and led to the hardened **v2** pipeline.

### 6.1 Pilot Study Validation (Numerical & Algorithmic Stability)

Before committing to v1, we executed a full-factor pilot (`MAX_HUMAN_PER_PROMPT = 25`, 1,800 total essays across all 8 LLMs, 1,440 experimental runs). Running a complete end-to-end pilot caught four critical numerical edge cases:

1. **High-Dimensional Covariance Singularity ($D\gg N$) in GMM:** Default full-covariance Gaussian Mixture Models ($1024\times 1024$ for BGE-M3) failed Cholesky decomposition when $N$ was small. Switching to diagonal covariance (`covariance_type="diag"`) with regularization (`reg_covar=1e-3`) in `float64` stabilized unsupervised estimation.  
2. **Small-Sample Tree Collapse in XGBoost:** The pilot's SHAP plot immediately flagged `classifier_xgboost` as the \#1 negative driver; inspection showed it was predicting a single constant class (`0.3334` F1) under `supervised_10` because default Hessian thresholds (`min_child_weight=1`) blocked splits on tiny samples. Relaxing regularization (`min_child_weight=0.5`, `reg_lambda=0.1`) restored realistic performance (`0.6230` mean F1) without inducing overfitting.  
3. **Disconnected Graph NaNs in Semi-Supervised Learning:** `LabelSpreading(kernel="knn")` occasionally produced `NaN` probabilities for isolated test nodes, crashing `roc_auc_score`. Replacing undefined probabilities with maximum-entropy `0.5` preserved valid AUC evaluation.  
4. **Cross-Validation Minimum Class Floor:** Guaranteed at least 3 labeled examples per class in `supervised_10` and `semi_supervised` so 3-fold Platt scaling (`CalibratedClassifierCV`) never fails.

### 6.2 Post-v1 Methodological Audit & v2 Pipeline Hardening

Auditing the completed v1 codebase (`01_generate_corpus.py`, `04_run_experiments.py`, `05_analyze.py`) and results revealed five methodological vulnerabilities that could distort key claims. In **v2**, all five were patched and the pipeline was re-executed:

| \# | v1 Vulnerability | Why It Mattered | v2 Fix Implemented |
| :---: | :---- | :---- | :---- |
| **1** | **Missing Reading Passages (`source_dependent`)** | In v1, Prompts 3–6 passed only a one-sentence summary to LLMs without the actual reading excerpts. Human students quoted and summarized the source texts, whereas LLMs had to rely on pretraining memory or hallucination—contradicting the hypothesis that both groups were constrained by the same source vocabulary. | Extracted the official ASAP reading passages (`prompt_3.txt`–`prompt_6.txt`), injected them into `build_full_prompt()`, dropped all v1 `source_dependent` rows, and regenerated all 6,400 `source_dependent` LLM essays (`01_generate_corpus_2.py`). |
| **2** | **Broken Counterfactual Label Count (`semi_supervised` vs. `supervised_10`)** | In v1, `semi_supervised` randomly kept \~10% labeled *and then* unconditionally forced the first 3 essays per class (`c_pos[:3]`) to be labeled. At $N=40$ (80 training essays), `supervised_10` received exactly 8 labels (10%), whereas `semi_supervised` received $\sim 13$–$14$ labels (\~17%). Part of v1's low\-$N$ semi-supervised gain was simply having 50–70% more labeled data. | Unified label selection via a single stratified `train_test_split` (`labeled_pos`) shared identically by `supervised_10` and `semi_supervised`, guaranteeing an exact 1-to-1 counterfactual at every $N$ (`04_run_experiments_3.py`). |
| **3** | **Single-Prompt Confounding in `unseen_topic`** | v1 hardcoded a single held-out prompt per genre (`2`, `6`, `8`). Consequently, the estimated `topic_shift` effect was completely confounded with the idiosyncrasies of those three prompts (e.g., Prompt 8 in `narrative` and Prompt 6 in `source_dependent`). | Replaced fixed holdouts with deterministic prompt rotation across all 8 prompts (`[1, 2]`, `[7, 8]`, `[3, 4, 5, 6]`) indexed by `int(run_id, 16) % len(candidates)`, logging `held_out_prompt` for per-prompt auditing (`04_run_experiments_3.py`). |
| **4** | **Transductive TF-IDF Leakage** | v1 fitted `word_tfidf` and `char_tfidf` once on the entire 14,400-essay corpus before train/test splitting, leaking held-out prompt vocabulary and IDF weights into the training representation under `unseen_topic`. | Enabled strictly inductive per-split `TfidfVectorizer` fitting (`INDUCTIVE_TFIDF = True`) inside `run_single()` for `word_tfidf` and `char_tfidf` (`04_run_experiments_3.py`). |
| **5** | **ANOVA Pseudoreplication & Draft Reporting Drift** | v1 fitted flat OLS ANOVA across all 2,160 rows, treating the 3 random seeds per configuration as independent observations (artificially inflating $F$\-statistics by $\sim 2.5\times$ and shrinking $p$\-values). Additionally, several prose figures in the v1 draft of Section 8.2 had drifted from `results.csv`. | Aggregated Macro-F1 across the 3 seeds to the **720 unique configurations** (df\_res \= 694\) before running Type-II ANOVA (`05_analyze_2.py`), and reconciled all v1/v2 metrics directly from the raw CSV logs. |

---

## 7\. Completed Execution Summary (Pilot vs. v1 vs. v2)

| Parameter | Pilot Run | Full-Scale v1 (Initial) | Full-Scale v2 (Hardened) |
| :---- | :---- | :---- | :---- |
| **Human Essays / Prompt** | `25` (200 total) | `200` (1,600 total) | **`200` (1,600 total)** |
| **Total Corpus Size (Human \+ 8 LLMs)** | 1,800 essays | 14,400 essays *(reused pilot)* | **14,400 essays** *(regenerated 6,400 `source_dependent` with passages)* |
| **Data Quantities ($N$ / class)** | `[10, 18, 25]` | `[40, 100, 200]` | **`[40, 100, 200]`** |
| **Fractional Sampling & Seeds** | `10%` $\times$ 2 seeds (1,440 runs) | `10%` $\times$ 3 seeds (2,160 runs) | **`10%` $\times$ 3 seeds (2,160 runs)** |
| **`unseen_topic` Holdout Scheme** | Fixed (`2, 6, 8`) | Fixed (`2, 6, 8`) | **Rotated across all 8 prompts (`1`–`8`)** |
| **Word / Char TF-IDF Fitting** | Transductive (corpus-wide) | Transductive (corpus-wide) | **Strictly Inductive (train-split only)** |
| **Stage 4 Execution Runtime** | $\sim 12$ min | `24.29` min | **`34.51` min** *(zero crashes / zero NaNs)* |
| **ANOVA Sample Unit** | 1,440 flat runs | 2,160 flat runs *(re-audited at 720 configs)* | **720 seed-averaged configs (df\_res \= 694\)** |

---

## 8\. Results & Discussion (v2 Hardened Findings & v1 Comparison)

The hardened **v2** pipeline completed all $2,160$ experimental runs in $34.51$ minutes with zero runtime errors, zero missing `macro_f1` entries, and balanced rotation across all 8 held-out prompts (183–186 runs per `persuasive` prompt, 153–165 per `narrative` prompt, and 86–96 per `source_dependent` prompt).

Crucially, comparing **v1** against **v2** demonstrates how methodological rigor sharpens empirical conclusions: **the core variance hierarchy and primary engineering takeaways remained rock-solid, while two major interaction claims flipped** once counterfactual labeling, prompt rotation, inductive TF-IDF, and seed aggregation were enforced.

### 8.1 Global Variance Attribution: v2 vs. v1 ANOVA

To isolate the effect of removing pseudoreplication from the effect of fixing the experimental pipeline, the table below compares the **v1 flat ANOVA** (2,160 rows), the **v1 seed-averaged ANOVA** (720 configs), and the **v2 hardened ANOVA** (720 configs, df\_res \= 694):

| v2 Rank | ANOVA Term | v1 Flat (2,160) $p$ / ${\eta }_{p}^{2}$ | v1 Agg. (720) $p$ / ${\eta }_{p}^{2}$ | v2 Hardened (720) $F$ | v2 Hardened $p$\-Value | v2 Hardened ${\eta }_{p}^{2}$ | v1 $\rightarrow$ v2 Shift |
| :---: | :---- | :---: | :---: | :---: | :---: | :---: | :---- |
| **1** | `C(paradigm)` | $1.42\times 1{0}^{-70}$ / `0.1420` | $1.16\times 1{0}^{-27}$ / `0.1689` | **$58.03$** | **$1.75\times 1{0}^{-33}$** | **`0.2006`** | Stronger \#1 driver |
| **2** | `C(topic)` | $9.16\times 1{0}^{-42}$ / `0.0848` | $6.01\times 1{0}^{-17}$ / `0.1021` | **$38.75$** | **$1.11\times 1{0}^{-16}$** | **`0.1005`** | Stable \#2 driver |
| **3** | `C(topic_shift)` | $1.03\times 1{0}^{-32}$ / `0.0643` | $6.59\times 1{0}^{-14}$ / `0.0778` | **$47.66$** | **$1.14\times 1{0}^{-11}$** | **`0.0643`** | Rose to \#3 |
| **4** | `C(feature_rep)` | $1.02\times 1{0}^{-32}$ / `0.0705` | $1.19\times 1{0}^{-12}$ / `0.0851` | **$8.69$** | **$7.52\times 1{0}^{-7}$** | **`0.0477`** | Smaller but highly sig. |
| **5** | `C(paradigm):C(data_quantity)` | $4.16\times 1{0}^{-5}$ / `0.0139` | $0.0636$ / `0.0170` | **$5.50$** | **$1.41\times 1{0}^{-5}$** | **`0.0454`** | **Flipped to strongly sig.** |
| **6** | `C(data_quantity)` | $1.81\times 1{0}^{-13}$ / `0.0271` | $8.50\times 1{0}^{-6}$ / `0.0331` | **$16.23$** | **$1.29\times 1{0}^{-7}$** | **`0.0447`** | Stronger main effect |
| **7** | `C(size_tier)` | $2.18\times 1{0}^{-11}$ / `0.0208` | $2.42\times 1{0}^{-5}$ / `0.0254` | **$13.47$** | **$2.60\times 1{0}^{-4}$** | **`0.0190`** | Stable |
| **8** | `C(version)` | $7.33\times 1{0}^{-4}$ / `0.0053` | $0.0330$ / `0.0065` | **$6.70$** | **$9.86\times 1{0}^{-3}$** | **`0.0096`** | Slightly stronger |
| **9** | `C(feature_rep):C(topic_shift)` | $1.68\times 1{0}^{-9}$ / `0.0217` | $9.21\times 1{0}^{-4}$ / `0.0265` | **$0.66$** | **$0.6234$** | **`0.0038`** | **Flipped to null** |
| **10** | `C(company)` | $0.2583$ / `0.0006` | $0.4752$ / `0.0007` | **$0.06$** | **$0.8088$** | **`0.0001`** | Even cleaner null |

Three overarching findings stand out from the hardened variance decomposition:

1. **Task Framing Still Dwarfs Target-LLM Properties:** Across both v1 and v2, experimental design choices (`paradigm`, `topic`, `topic_shift`, `feature_rep`, `data_quantity`) account for an order of magnitude more variance than target-LLM attributes (`size_tier`, `version`, `company`). Even after eliminating pseudoreplication, **8 of 10 terms remain highly significant ($p<0.01$)**.  
2. **Flip \#1 — `paradigm` $\times$ `data_quantity` Surges to \#5 (${\eta }_{p}^{2}=0.0454$, $p=1.41\times 1{0}^{-5}$):** When v1 was merely re-aggregated to 720 configs, this interaction faded to marginal ($p=0.0636$). Once v2 fixed the label-count bug between `semi_supervised` and `supervised_10`, the interaction re-emerged with nearly triple the effect size—driven by a sharp crossover between low\-$N$ confirmation bias and high\-$N$ convergence.  
3. **Flip \#2 — `feature_rep` $\times$ `topic_shift` Collapses to Null ($p=0.6234$, ${\eta }_{p}^{2}=0.0038$):** In v1, this interaction was significant ($p=9.21\times 1{0}^{-4}$ even after aggregation) because `word_tfidf` appeared to suffer a uniquely severe $-0.1546$ drop on fixed prompts 2, 6, and 8\. Under v2's prompt rotation and inductive TF-IDF, all five feature representations degrade in roughly parallel fashion (\~6%–11%) under topic shift, even though `bpe_tfidf` and `char_tfidf` maintain a decisive overall lead (`C(feature_rep)`, $p=7.52\times 1{0}^{-7}$).

---

### 8.2 Learning Paradigm & Data Quantity: Confirmation Bias vs. Convergence

| Learning Paradigm | v1 Mean (SD / Median) | v2 Mean (SD / Median) | v1 $\rightarrow$ v2 Diff |
| :---- | :---: | :---: | :---: |
| **`supervised_100`** | `0.9169` (`0.1737` / `0.9950`) | **`0.9143`** (`0.1740` / `0.9925`) | `-0.0026` |
| **`supervised_10`** | `0.8387` (`0.2083` / `0.9398`) | **`0.8387`** (`0.2010` / `0.9298`) | `0.0000` |
| **`semi_supervised`** | `0.8543` (`0.1920` / `0.9562`) | **`0.8135`** (`0.2219` / `0.9260`) | **`-0.0408`** |
| **`unsupervised`** | `0.7077` (`0.2526` / `0.6978`) | **`0.6839`** (`0.2506` / `0.6400`) | `-0.0238` |

Stratifying by `data_quantity` reveals *why* `semi_supervised` dropped overall by `-0.0408` while its interaction with $N$ became dramatically stronger:

| Learning Paradigm | $N=40$ (v1 $\rightarrow$ v2) | $N=100$ (v1 $\rightarrow$ v2) | $N=200$ (v1 $\rightarrow$ v2) | v2 Scaling Gain (${\Delta }_{40\rightarrow 200}$) |
| :---- | :---: | :---: | :---: | :---: |
| **`supervised_100`** | `0.9082` $\rightarrow$ **`0.9158`** | `0.9127` $\rightarrow$ **`0.9023`** | `0.9284` $\rightarrow$ **`0.9241`** | `+0.0083` |
| **`semi_supervised`** | `0.7929` $\rightarrow$ **`0.6809`** | `0.8581` $\rightarrow$ **`0.8577`** | `0.9246` $\rightarrow$ **`0.9195`** | **`+0.2386`** |
| **`supervised_10`** | `0.7578` $\rightarrow$ **`0.7720`** | `0.8759` $\rightarrow$ **`0.8639`** | `0.8878` $\rightarrow$ **`0.8837`** | `+0.1117` |
| **`unsupervised`** | `0.7022` $\rightarrow$ **`0.6721`** | `0.6865` $\rightarrow$ **`0.6904`** | `0.7322` $\rightarrow$ **`0.6913`** | `+0.0192` |

Because `supervised_10` includes `MLP` (the strongest overall classifier) while `semi_supervised` uses `Self-Training SVM` and `Label Spreading`, an apples-to-apples **v2 classifier-by\-$N$ breakdown** makes the counterfactual even clearer:

| Paradigm / Classifier (v2) | $N=40$ (4 lbl/cls) | $N=100$ (10 lbl/cls) | $N=200$ (20 lbl/cls) |
| :---- | :---: | :---: | :---: |
| `semi_supervised` / `self_training_svm` | `0.6958` | `0.8696` | **`0.9363`** |
| `semi_supervised` / `label_spreading` | `0.6654` | `0.8470` | `0.9057` |
| `supervised_10` / `linear_svm` | `0.8014` | `0.8930` | `0.9176` |
| `supervised_10` / `mlp` | `0.8417` | `0.9434` | `0.9512` |
| `supervised_10` / `xgboost` | `0.6513` | `0.7648` | `0.7358` |
| `supervised_100` / `linear_svm` | `0.9476` | `0.8919` | `0.9649` |
| `supervised_100` / `mlp` | `0.9700` | `0.9558` | `0.9487` |

Three sharpened conclusions emerge from v2:

1. **Low\-$N$ Confirmation Bias Overturns v1's Ultra-Low-Data Claim:** In v1, `semi_supervised` appeared to beat `supervised_10` at $N=40$ (`0.7929` vs. `0.7578`). Once v2 removed the extra forced labels, **`semi_supervised` dropped to `0.6809`—underperforming `supervised_10` (`0.7720`) by `-0.0911`**. Even comparing linear SVMs directly, `self_training_svm` (`0.6958`) loses to `supervised_10` `linear_svm` (`0.8014`) by `-0.1056`. With only 4 labeled essays per class, the initial decision boundary is too noisy, causing iterative pseudo-labeling and kNN graph propagation to amplify early errors (*confirmation bias*).  
2. **High\-$N$ Semi-Supervised Convergence Is Genuine:** By $N=200$ (20 labeled \+ 180 unlabeled per class), the crossover is decisive: `semi_supervised` surges by `+0.2386` to **`0.9195`**, beating `supervised_10` (`0.8837`) by `+0.0358` and recovering **99.5% of `supervised_100` (`0.9241`)** using 10% of the labels. Apples-to-apples, `self_training_svm` (`0.9363`) cleanly outperforms `supervised_10` `linear_svm` (`0.9176`) by `+0.0187`.  
3. **Early Saturation of Full Supervision & Unsupervised Stagnation:** `supervised_100` saturates immediately at $N=40$ (`0.9158` $\rightarrow$ `0.9241`), while `unsupervised` remains flat (`0.6721` $\rightarrow$ `0.6913`) with high variance (`SD = 0.2506`).

---

### 8.3 Feature Representation & Topic Shift: Main Effect Holds, Interaction Flattens

| Feature Representation | v1 `in_domain` / `unseen` ($\Delta$) | v2 `in_domain` | v2 `unseen_topic` | v2 Drop ($\Delta$) | Representation Type |
| :---- | :---: | :---: | :---: | :---: | :---- |
| **`bpe_tfidf`** | `0.9152` / `0.8825` (`-0.0326`) | **`0.9019`** | **`0.8329`** | `-0.0690` | Subword Lexical (Sparse) |
| **`char_tfidf`** | `0.9058` / `0.8711` (`-0.0347`) | `0.8874` | `0.8249` | **`-0.0625`** | Character $n$\-gram Lexical (Sparse) |
| **`word_tfidf`** | `0.9117` / `0.7571` (`-0.1546`) | `0.8841` | `0.7849` | `-0.0992` | Word Lexical (Sparse) |
| **`transformer_bge_m3`** | `0.8442` / `0.7261` (`-0.1181`) | `0.8263` | `0.7332` | `-0.0931` | Contextual Semantic (Frozen Dense) |
| **`fasttext`** | `0.8539` / `0.7081` (`-0.1458`) | `0.8422` | `0.7307` | `-0.1115` | Static Subword-Aware (Dense) |

Comparing v1 and v2 clarifies *both* what is robust and what was an artifact of fixed holdouts:

1. **Surface Style Still Decisively Beats Frozen Semantics:** The headline NLP finding survives v2 intact (`C(feature_rep)`, $p=7.52\times 1{0}^{-7}$). Subword (`bpe_tfidf`: `0.9019` in-domain / `0.8329` unseen) and character $n$\-gram (`char_tfidf`: `0.8874` / `0.8249`) TF-IDF outperform frozen `transformer_bge_m3` (`0.8263` / `0.7332`) and `fasttext` (`0.8422` / `0.7307`) by roughly **\+6 to \+10 F1 points** in both regimes. Contrastive retrieval encoders like `BGE-M3` intentionally compress away surface stylometry to align semantically equivalent answers to the same prompt.  
2. **Why `feature_rep` $\times$ `topic_shift` Flattened ($p=0.6234$):** In v1, `word_tfidf` appeared to collapse by `-0.1546` while `bpe_tfidf` and `char_tfidf` lost only `-0.033`. In v2, rotating across all 8 prompts and fitting `word_tfidf`/`char_tfidf` inductively narrowed that divergence: `word_tfidf`'s drop softened to `-0.0992`, while `bpe_tfidf` (`-0.0690`) and `char_tfidf` (`-0.0625`) absorbed a realistic \~6.5% shift penalty. Subword and character $n$\-grams still show the smallest degradation and highest absolute `unseen_topic` F1 (`+0.040` to `+0.048` ahead of `word_tfidf`), but the advantage is now a **consistent main-effect offset** rather than a statistically significant interaction.

---

### 8.4 Essay Genre, Reading Passages & Held-Out Prompt Rotation

| Essay Genre (`topic`) | v1 `in_domain` / `unseen` ($\Delta$) | v2 `in_domain` | v2 `unseen_topic` | v2 Shift Penalty ($\Delta$) |
| :---- | :---: | :---: | :---: | :---: |
| **`persuasive`** | `0.9327` / `0.8403` (`-0.0924`) | **`0.9352`** | **`0.8395`** | `-0.0956` |
| **`narrative`** | `0.8697` / `0.8977` (`+0.0281`) | `0.8635` | `0.8280` | **`-0.0355`** |
| **`source_dependent`** | `0.8570` / `0.6578` (`-0.1992`) | **`0.8137`** | **`0.6922`** | **`-0.1216`** |

Logging `held_out_prompt` in v2 exposed substantial within-genre prompt heterogeneity that v1's fixed holdouts had masked:

| Genre (`topic`) | Held-Out Prompt | v2 Runs ($n$) | v2 Mean Macro-F1 | v2 Std. Dev. | v1 Holdout? |
| :---- | :---: | :---: | :---: | :---: | :---: |
| **`persuasive`** | Prompt 1 *(Computers)* | `183` | `0.8403` | `0.2334` | No |
| **`persuasive`** | Prompt 2 *(Library Censorship)* | `186` | `0.8388` | `0.2321` | **Yes** |
| **`narrative`** | Prompt 7 *(Patience)* | `165` | `0.7588` | `0.2204` | No |
| **`narrative`** | Prompt 8 *(Laughter)* | `153` | **`0.9026`** | `0.1699` | **Yes** |
| **`source_dependent`** | Prompt 3 *(Cyclist in Desert)* | `96` | `0.7255` | `0.2594` | No |
| **`source_dependent`** | Prompt 4 *(Winter Hibiscus)* | `86` | `0.6888` | `0.2619` | No |
| **`source_dependent`** | Prompt 5 *(Narciso Rodriguez)* | `93` | `0.7230` | `0.2678` | No |
| **`source_dependent`** | Prompt 6 *(Mooring Mast)* | `91` | **`0.6287`** | `0.2735` | **Yes** |

Two critical insights emerge from this comparison:

* **Reading Passages Validated the `source_dependent` Mechanism:** Giving LLMs the actual source excerpts caused `source_dependent` `in_domain` F1 to drop from `0.8570` (v1) to **`0.8137`** (v2). When constrained by the same reading passage as students, LLM outputs converge much closer to human vocabulary and factual framing. At the same time, rotating across Prompts 3–6 revealed that v1's fixed holdout (Prompt 6, `0.6287`) was the hardest outlier in the genre, moderating the true `source_dependent` shift penalty from `-0.1992` to `-0.1216`.  
* **Prompt Rotation Exposed the `narrative` Illusion:** In v1, `narrative` appeared to *improve* under topic shift (`+0.0281`) solely because Prompt 8 (`0.9026`) was unusually easy to separate. Rotating to Prompt 7 (`0.7588`) eliminated that artifact, yielding a realistic `-0.0355` penalty—still the most cross-prompt-resilient genre, but no longer spuriously positive. By contrast, `persuasive` prompts 1 (`0.8403`) and 2 (`0.8388`) were nearly identical.

---

### 8.5 Classifier Dynamics (Nested in Paradigm) & Unsupervised ARI

| Paradigm | Classifier / Algorithm | v1 Mean F1 | v2 Mean F1 | v1 $\rightarrow$ v2 Diff | v2 ARI (Mean $\pm$ SD) |
| :---- | :---- | :---: | :---: | :---: | :---: |
| **`supervised_100`** | **`mlp`** | `0.9543` | **`0.9581`** | `+0.0038` | — |
| **`supervised_100`** | `linear_svm` | `0.9188` | `0.9310` | `+0.0121` | — |
| **`supervised_100`** | `xgboost` | `0.8719` | `0.8486` | `-0.0233` | — |
| **`supervised_10`** | **`mlp`** | `0.9057` | **`0.9142`** | `+0.0085` | — |
| **`supervised_10`** | `linear_svm` | `0.8696` | `0.8662` | `-0.0034` | — |
| **`supervised_10`** | `xgboost` | `0.7239` | `0.7189` | `-0.0050` | — |
| **`semi_supervised`** | **`self_training_svm`** | `0.8720` | **`0.8227`** | `-0.0493` | — |
| **`semi_supervised`** | `label_spreading` | `0.8381` | `0.8050` | `-0.0331` | — |
| **`unsupervised`** | **`kmeans`** | `0.7728` | **`0.7273`** | `-0.0454` | **`0.4405` $\pm$ `0.4410`** |
| **`unsupervised`** | `gmm` | `0.6407` | `0.6392` | `-0.0015` | **`0.3032` $\pm$ `0.4090`** |

Every within-paradigm winner from v1 held identically in v2: **`MLP` $>$ `Linear SVM` $>$ `XGBoost`**, **`Self-Training SVM` $>$ `Label Spreading`**, and **`K-Means` $>$ `GMM`**. Notably, `MLP` and `Linear SVM` actually *improved* slightly under v2's inductive TF-IDF (`0.9581` and `0.9310` in `supervised_100`), whereas `XGBoost` slipped (`-0.0233`), further confirming that axis-aligned decision trees struggle on high-dimensional sparse text. Surfacing **Adjusted Rand Index (ARI)** for unsupervised clustering (`0.4405` for K-Means, `0.3032` for GMM, both with SD $>0.40$) underscores how fragile zero-label detection is—best-of-2 cluster alignment floors balanced Macro-F1 near `0.50`, whereas ARI reveals frequent near-random partitions (`ARI` $\approx 0$).

---

### 8.6 Target LLM Architecture: Scaling, Generational Progress, and Vendor Parity

| Company | Version | Size Tier | Model Tag | v1 Mean F1 | v2 Mean F1 | v1 $\rightarrow$ v2 Diff |
| :---- | :---- | :---- | :---- | :---: | :---: | :---: |
| **Alibaba** | `prev` | `small` | `qwen3:4b` | `0.9424` | **`0.9188`** *(easiest)* | `-0.0236` |
| **Alibaba** | `prev` | `medium` | `qwen3:8b` | `0.7774` | **`0.7632`** *(hardest)* | `-0.0142` |
| **Alibaba** | `latest` | `small` | `qwen3.5:4b` | `0.8204` | `0.8325` | `+0.0121` |
| **Alibaba** | `latest` | `medium` | `qwen3.5:9b` | `0.8414` | `0.8161` | `-0.0253` |
| **Google** | `prev` | `small` | `gemma3:4b` | `0.8677` | `0.8700` | `+0.0022` |
| **Google** | `prev` | `medium` | `gemma3:12b` | `0.8214` | `0.8236` | `+0.0022` |
| **Google** | `latest` | `small` | `gemma4:e2b` | `0.8219` | **`0.7808`** | **`-0.0411`** |
| **Google** | `latest` | `medium` | `gemma4:e4b` | `0.8286` | `0.8209` | `-0.0077` |

All three structural LLM findings strengthened in v2:

1. **Vendor Parity Confirmed (`company`: $p=0.8088$, ${\eta }_{p}^{2}=0.0001$):** Google and Alibaba open-weight models remain statistically indistinguishable in detectability.  
2. **Scaling Still Lowers Detectability (`size_tier`: $p=2.60\times 1{0}^{-4}$, ${\eta }_{p}^{2}=0.0190$):** Previous-generation small models (`qwen3:4b` at `0.9188`, `gemma3:4b` at `0.8700`) remain substantially easier to detect than their medium counterparts (`qwen3:8b` at `0.7632`, `gemma3:12b` at `0.8236`).  
3. **Generational Compression Deepened (`version`: $p=9.86\times 1{0}^{-3}$, ${\eta }_{p}^{2}=0.0096$):** Providing full reading passages made **`gemma4:e2b`** notably harder to detect (`0.8219` $\rightarrow$ **`0.7808`**), placing a compact edge model nearly on par with `qwen3:8b` (`0.7632`) and harder to detect than `gemma3:12b` (`0.8236`).

---

### 8.7 Direct v1 vs. v2 Comparative Synthesis

The table below summarizes how each headline v1 conclusion fared under the hardened v2 experimental controls:

| v1 Headline Claim | v2 Status | Empirical Summary (v1 $\rightarrow$ v2) | Methodological Lesson |
| :---- | :---: | :---- | :---- |
| **Task/modeling factors dwarf LLM properties** | **Confirmed** | `paradigm` (ηₚ² \= 0.201) and `topic` (`0.101`) still outweigh `size_tier` (`0.019`) and `version` (`0.010`); `company` remains null (ηₚ² \= 0.0001). | Robust to all five methodological controls. |
| **Subword/char TF-IDF beats frozen `BGE-M3` & `FastText`** | **Confirmed** | `bpe_tfidf` (`0.833` unseen) and `char_tfidf` (`0.825`) still lead `bge_m3` (`0.733`) and `fasttext` (`0.731`) by $\sim 9$–$10$ F1 points. | Stylometry vs. semantics gap is real, not a leakage artifact. |
| **`MLP` $>$ `Linear SVM` $>$ `XGBoost`; `Self-Training` $>$ `Label Spreading`; `K-Means` $>$ `GMM`** | **Confirmed** | Every within-paradigm ranking held identically; `MLP` rose to `0.958` (`sup_100`) and `0.914` (`sup_10`). | Algorithmic hierarchy is invariant to inductive vectorization. |
| **Semi-supervised beats `supervised_10` across all $N$, including $N=40$** | **Overturned at low $N$; Confirmed at $N=200$** | At $N=40$, `semi_supervised` (`0.681`) *loses* to `supervised_10` (`0.772`); at $N=200$, it surges to `0.920` (vs. `0.884` `sup_10` and `0.924` `sup_100`). | Counterfactual label parity exposed low\-$N$ confirmation bias and made `paradigm` $\times$ `N` strongly significant ($p=1.4\times 1{0}^{-5}$). |
| **`word_tfidf` uniquely collapses under `unseen_topic` (`feature` $\times$ `shift` interaction)** | **Overturned (Interaction $\rightarrow$ Main Effect)** | `feature_rep` $\times$ `topic_shift` fell from $p=9.2\times 1{0}^{-4}$ to $p=0.623$. All 5 features drop \~6%–11% under rotated prompts. | Fixed single-prompt holdouts \+ transductive TF-IDF exaggerated `word_tfidf`'s divergence. |
| **`narrative` gains accuracy on `unseen_topic` (`+0.028`)** | **Overturned** | Rotating Prompts 7 (`0.759`) and 8 (`0.903`) turned `+0.028` into a realistic `-0.036` drop. | Never equate a single held-out prompt with a genre-level shift. |
| **`source_dependent` is hardest because LLMs & students share source text** | **Empirically Validated** | Injecting reading passages lowered `source_dependent` `in_domain` F1 (`0.857` $\rightarrow$ `0.814`) while prompt rotation moderated `unseen` (`0.658` $\rightarrow$ `0.692`). | Experimental prompts must match human task conditions verbatim. |

---

### 8.8 Updated Practical Synthesis & Engineering Guidance

Synthesizing all $2,160$ hardened v2 runs yields four concrete engineering recommendations for deploying AI-text detectors:

* **Default to subword (`BPE`) or character $n$\-gram TF-IDF paired with an `MLP` or `Linear SVM`:** Across both in-domain and unseen-prompt settings, sparse subword/character representations with linear or shallow neural classifiers decisively outperform off-the-shelf frozen semantic embeddings (`BGE-M3`) and gradient-boosted trees (`XGBoost`).  
* **Respect the semi-supervised sample-size threshold:** Do **not** deploy self-training or label spreading with ultra-small seed sets (e.g., 4 labeled essays/class), where confirmation bias degrades F1 by `-9` points relative to a simple supervised baseline. Once at least $\sim 20$ labeled essays/class plus a large unlabeled pool ($N=200$) are available, `Self-Training SVM` (`0.9363`) recovers nearly full supervised performance (`0.9241` overall / `0.9649` `Linear SVM`) at 10% of the annotation cost.  
* **Never trust unsupervised clustering alone:** Despite best-of-2 Macro-F1 averaging `0.727` (`K-Means`), raw cluster agreement (`ARI = 0.441`, `SD = 0.441`) is too unstable for academic integrity decisions.  
* **Audit detectors across multiple held-out prompts and source-constrained genres:** High in-domain accuracy on persuasive essays (`0.935`) conceals substantial degradation on unseen source-dependent writing (`0.692`, dipping to `0.629` on Prompt 6\) and modern compact edge models (`gemma4:e2b` at `0.781`).

---

## 9\. Limitations & Future Prospects

### 9.1 Methodological Limitations

While v2 resolved five major vulnerabilities from v1, five boundaries of the current study remain important for responsible interpretation:

1. **Remaining Partial Transductive Fitting (`bpe_tfidf` & `fasttext`):** v2 converted `word_tfidf` and `char_tfidf` to strictly inductive per-split fitting, eliminating leakage for the primary lexical comparison. However, `bpe_tfidf` (BPE merge vocabulary \+ IDF) and `fasttext` (unsupervised subword embeddings) remained cached across the full 14,400-essay corpus for runtime tractability. Because `bpe_tfidf` (`0.8329`) and strictly inductive `char_tfidf` (`0.8249`) performed nearly identically on `unseen_topic`, any residual transductive lift is small, but production benchmarks should fit BPE tokenizers strictly on training folds.  
2. **Bounded & Skewed Dependent Variable in OLS ANOVA:** Aggregating across seeds eliminated pseudoreplication (df\_res \= 694), but Macro-F1 remains bounded in $[0,1]$ and left-skewed (e.g., `supervised_100` median `0.9925` vs. mean `0.9143`), and omitting the nested `classifier` term absorbs classifier variance into `SS_residual`. Future statistical modeling could verify robustness via **Beta regression** or a **logit-transformed Linear Mixed-Effects Model (LMM)** with `classifier` nested in `paradigm` and `held_out_prompt` as a random intercept.  
3. **Single-LLM Evaluation Regime:** Each run trained and tested on `Human vs. Model X` (same LLM in train and test). Real-world academic integrity detectors rarely know *which* LLM a student used.  
4. **Residual Length Confounding in One Model (`qwen3:4b`):** Despite explicit word-count injection, `qwen3:4b` frequently over-generated relative to human targets, keeping its detectability elevated (`0.9188`) compared to length-compliant models.  
5. **Native-English, Pure-Generation Scope:** ASAP essays were written by U.S. students in 2012, and all LLM samples were generated end-to-end without human post-editing or adversarial paraphrasing.

### 9.2 Future Prospects

Because the entire hardened $14,400$\-essay corpus (now including passage-grounded `source_dependent` essays) and feature matrices are cached to disk, this project provides a ready-made foundation for five high-impact extensions:

1. **Zero-Cost Cross-LLM Generalization Matrix:** Using the existing corpus and features, a follow-up script can evaluate an $8\times 8$ **Leave-One-LLM-Out transfer matrix** (e.g., train on `gemma3:12b`, test on `qwen3.5:9b`, or train on `prev` generation and test on `latest`). This will test whether `bpe_tfidf` and `char_tfidf` capture universal LLM stylometry or overfit to a specific model family's tokenizer artifacts.  
2. **Fine-Tuned Encoders & White-Box Perplexity/Burstiness Features:** Frozen `BGE-M3` embeddings underperformed because they optimize semantic similarity. Future work should contrast frozen embeddings against **task-specific fine-tuned encoders** (e.g., LoRA fine-tuned `DeBERTa-v3`) and **statistical likelihood features** (token-level log-probability curvature, perplexity, and burstiness computed via a local reference LLM), testing whether combining `bpe_tfidf` \+ perplexity creates a hybrid detector resilient to `source_dependent` topic shifts.  
3. **Fairness & False-Positive Auditing on Non-Native (ESL) Writing:** Prior literature shows AI detectors disproportionately flag non-native English writers due to simpler vocabulary and formulaic transitions. Replicating this exact 6-factor pipeline on the **TOEFL11 (2013)** dataset—and adding `L1_proficiency` (`low`, `medium`, `high`) as a factor—would directly measure whether subword TF-IDF or contextual embeddings exhibit lower false-positive bias against ESL students.  
4. **Adversarial Robustness & Human–AI Co-Authorship:** Real students rarely submit raw LLM output; they paraphrase, mix human drafts with AI polishing, or prompt LLMs to mimic casual student errors. Extending the corpus to a 3-class or continuous-ratio setting (`Human`, `AI-Polished Human`, `Pure LLM`) and testing adversarial prompting (e.g., *"write with occasional informal grammar like an 8th grader"*) will stress-test how rapidly surface-level `bpe_tfidf` detectors degrade under deliberate evasion.  
5. **Multilingual & Frontier-Model Scaling:** Expanding the LLM registry to include closed frontier APIs (e.g., Gemini, GPT, Claude) alongside Traditional Chinese essay benchmarks (e.g., 學測國寫 essays) would test whether character/subword dominance generalizes from alphabetic English morphology to logographic Chinese text—an especially relevant direction for Taiwanese educational contexts.  
   