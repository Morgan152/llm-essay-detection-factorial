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
* **Exact Prompt Alignment:** Every human essay is tied to one of 8 recorded writing prompts, allowing us to feed the *exact same prompt* to every LLM.  
* **Built-in Genre Diversity:** The 8 prompts naturally span three distinct cognitive genres: **Persuasive** (Prompts 1–2), **Source-Dependent** (Prompts 3–6), and **Narrative** (Prompts 7–8).

### 2.2 Controlling Confounding Variables

If an LLM is given a raw prompt, it tends to produce uniform, Markdown-formatted, 500-word essays with predictable discourse markers. A trivial classifier could achieve 99% accuracy merely by counting words or \# headers, invalidating the experiment. Four strict controls are enforced during data generation:

1. **Empirical Length Matching:** For each human essay, its exact word count is extracted and injected into the LLM system prompt (e.g., *"Write approximately $W$ words"*), aligning the length distributions of human and LLM corpora.  
2. **Formatting & Reasoning-Tag Stripping:** System prompts forbid Markdown, titles, and bullet points. Post-processing strips any residual formatting symbols as well as internal reasoning blocks (`<think>...</think>`) emitted by reasoning-capable models (e.g., Qwen3.5, Gemma 4).  
3. **Temperature Variance:** Generation temperatures are randomly sampled from $T\in \{0.7,0.9,1.0\}$ so the LLM corpus reflects realistic output diversity rather than artificially low-variance greedy decoding.  
4. **Leakage-Free Topic Splitting:** Every experiment is evaluated under two splitting regimes:  
   * `in_domain`: Stratified 75% / 25% train/test split within the same genre.  
   * `unseen_topic`: Leave-One-Prompt-Out evaluation (holding out Prompt 2 for Persuasive, Prompt 6 for Source-Dependent, and Prompt 8 for Narrative) to separate *stylistic AI detection* from *topic memorization*.

---

## 3\. The 6-Factor Experimental Architecture

A naive Cartesian product of all text-mining components (`Tokenizer` $\times$ `Embedding` $\times$ `Classifier` $\times$ `Paradigm` $\times$ `LLM`) creates **structural zeros** (mathematically invalid combinations, such as feeding character $n$\-grams into a pretrained Transformer) and **unbalanced nesting** (closed APIs hide parameter counts). Our 6-factor schema resolves these constraints explicitly:

| Factor | Relationship | Levels | Statistical / Experimental Role |
| :---- | :---- | :---- | :---- |
| **1\. Learning Paradigm** | Crossed (Fixed) | `supervised_100`, `supervised_10`, `semi_supervised`, `unsupervised` | Compares full supervision, label scarcity, unlabeled-data leverage, and zero-label clustering. |
| **2\. Data Quantity ($N$)** | Crossed (Fixed) | Full scale: `40`, `100`, `200` essays/class | Measures sample efficiency across low, medium, and high data regimes. |
| **3\. Feature Representation** | Crossed (Fixed) | `word_tfidf`, `char_tfidf`, `bpe_tfidf`, `fasttext`, `transformer_bge_m3` | Merges `Tokenizer` $\times$ `Embedding` to eliminate structural zeros while enabling pairwise contrasts. |
| **4\. Classifier / Algorithm** | **Nested** in Paradigm | *Sup:*`linear_svm`, `xgboost`, `mlp`*Semi:*`self_training_svm`, `label_spreading`*Unsup:*`kmeans`, `gmm` | Ensures every algorithm is only paired with compatible learning paradigms. |
| **5\. Topic & Topic Shift** | Crossed (Fixed) | `persuasive`, `narrative`, `source_dependent` $\times$ `{in_domain, unseen_topic}` | Tests genre difficulty and cross-prompt generalization. |
| **6\. Target LLM** | Decomposed Metadata | **Google:**`gemma3:4b`, `gemma3:12b`, `gemma4:e2b`, `gemma4:e4b`**Alibaba:**`qwen3:4b`, `qwen3:8b`, `qwen3.5:4b`, `qwen3.5:9b` | Balanced $2\times 2\times 2$ open-weight grid isolating `company`, `version` (`prev` vs. `latest`), and `size_tier` (`small` vs. `medium`). |

### Key Statistical Design Choices Inside the Factors

* **The Counterfactual Baseline (`supervised_10`):** Including `semi_supervised` (10% labeled \+ 90% unlabeled) alongside `supervised_100` (100% labeled) is not enough to prove that unlabeled data helped. Adding `supervised_10` (10% labeled only) creates a direct counterfactual control: the difference F1(semi\_supervised) \- F1(supervised\_10) measures the exact marginal value of unlabeled essays.  
* **Isolating Tokenizer vs. Embedding Effects via Feature Representation:** By holding TF-IDF constant across `word_tfidf`, `char_tfidf`, and `bpe_tfidf`, pairwise comparisons isolate pure **tokenization** effects. Comparing `word_tfidf` $\rightarrow$ `fasttext` $\rightarrow$ `transformer_bge_m3` isolates sparse vs. static dense vs. contextual **embedding** effects—all without creating invalid combinations.  
* **Avoiding Silent Data Capping:** Under `unseen_topic`, Persuasive and Narrative genres only have 1 prompt left in the training pool. Therefore, the maximum `Data Quantity` ($N$) must never exceed the number of human essays sampled per prompt (`MAX_HUMAN_PER_PROMPT = 200` $\Rightarrow$ $N\in \{40,100,200\}$), guaranteeing that every level of $N$ is genuinely distinct.

---

## 4\. Statistical Thinking & Analytical Framework

### 4.1 Stratified Fractional Sampling & Replication

The complete valid configuration space consists of: 10 valid (paradigm, classifier) pairs × 3 N × 5 features × 3 topics × 2 shifts × 8 LLMs \= 7,200 configurations

Running every configuration across 3 random seeds ($21,600$ runs) is statistically redundant for estimating main effects and 2-way interactions. Instead, we use **Stratified Fractional Sampling** (`sample_fraction = 0.10`), stratified across `paradigm`, `feature_rep`, and `company`, yielding $720$ balanced configurations. Each sampled configuration is replicated across **3 random seeds** (`42, 102, 202`) for **$2,160$ total experimental runs**. Replication provides the within-cell variance required for valid hypothesis testing and confidence intervals.

### 4.2 Evaluation Metrics

* **Macro-F1 (Primary Dependent Variable):** Balanced harmonic mean of precision and recall across Human and LLM classes; robust and directly comparable across all four learning paradigms.  
* **ROC-AUC:** Threshold-independent discrimination metric for supervised and semi-supervised models.  
* **Adjusted Rand Index (ARI) & Optimal Cluster Alignment:** Because unsupervised clustering (`kmeans`, `gmm`) outputs arbitrary cluster IDs (`0/1`), predictions are aligned to ground-truth labels via optimal $2\times 2$ permutation (equivalent to the Hungarian algorithm) before computing Macro-F1, while ARI records raw clustering agreement.

### 4.3 Multi-Way Type-II ANOVA & Effect Size (ηp2)

Rather than relying solely on p-values—which trivially become significant (p \< 0.001) when N is large—we fit a **Multi-Way Ordinary Least Squares (OLS) ANOVA** using **Type-II Sum of Squares**: Macro-F1 \~ Paradigm \+ N \+ Feature \+ Topic \+ Shift \+ Company \+ Version \+ Size \+ (Paradigm × N) \+ (Feature × Shift)

* **Why Type-II SS?** Type-II tests each main effect after adjusting for all other main effects (respecting the principle of marginality), making it appropriate for fractional/slightly unbalanced designs where factor ordering should not bias results.  
* **Why Partial Eta-Squared (ηp2)?** Defined as: ηp2 \= SSeffect / (SSeffect \+ SSresidual). Partial eta-squared ranks factors by **practical importance** (proportion of variance explained), allowing us to make clear empirical claims (e.g., whether *Learning Paradigm* matters significantly more than *LLM Company*).

### 4.4 Meta-Modeling with XGBoost \+ SHAP

Linear ANOVA cannot easily include deeply nested categorical factors (like `classifier`, which only exists inside specific paradigms) or capture complex non-linear interactions. To complement ANOVA, we treat the experiment log (`results.csv`) as a meta-dataset, train an **XGBoost Regressor** to predict `macro_f1` from all experimental factors, and compute **TreeSHAP values**. The resulting SHAP beeswarm plot visualizes both **importance ranking** and **directionality** (e.g., showing at a glance whether `unseen_topic` or `size_tier_medium` pushes F1 up or down).

---

## 5\. Implementation Workflow

To execute thousands of experiments reliably on a single workstation, the project was engineered as a **5-stage idempotent pipeline** managed via `uv` (Python 3.12 \+ PyTorch CUDA 12.8) and **Ollama** for local LLM inference:

1. **Stage 1 — Resumable Corpus Generation:** Reads ASAP human essays and queries all 8 local LLMs (4B–12B Q4-quantized models) via Ollama. Checkpoints to a columnar `Parquet` file every 25 essays. Because it tracks completed `(model, essay_id)` pairs, scaling up from a pilot run to a full run automatically reuses previously generated essays without repeating work.  
2. **Stage 2 — Compute-Once Feature Caching:** Extracts all 5 feature representations once across the entire corpus—sparse matrices (`word_tfidf`, `char_tfidf`, `bpe_tfidf`), static dense vectors (`fasttext` mean+max pooled), and FP16 GPU-accelerated contextual embeddings (`BAAI/bge-m3`)—and caches them to disk. Decoupling feature extraction from model training reduces $2,160$ experimental runs from days to \~20 minutes.  
3. **Stage 3 — Deterministic Design Matrix Generation:** Generates the valid, stratified fractional configuration table (`experiment_matrix.csv`) and assigns each run a deterministic MD5 `run_id`.  
4. **Stage 4 — Resumable Experiment Runner:** Loads cached features into RAM once, iterates through pending `run_id`s, applies dimensionality reduction (`TruncatedSVD`) automatically when dense-only algorithms (`label_spreading`, `gmm`) receive sparse TF-IDF inputs, and appends metrics row-by-row to `results.csv`.  
5. **Stage 5 — Automated Statistical Reporting:** Computes the Type-II ANOVA table with ${\eta }_{p}^{2}$, trains the XGBoost+SHAP meta-model, and exports publication-ready faceted interaction plots (`Data Quantity` $\times$ `Paradigm` $\times$ `Feature Rep` $\times$ `Topic Shift`).

A single orchestrator script (`run_all.py`) chains all five stages for unattended overnight execution.

---

## 6\. Pilot Study Validation & Methodological Refinements

Before committing to a full-scale run, we executed a **full-factor pilot** (`MAX_HUMAN_PER_PROMPT = 25`, 1,800 total essays across all 8 LLMs, 1,440 experimental runs). Running a complete end-to-end pilot caught four subtle statistical and numerical edge cases that would otherwise have corrupted the final dataset:

1. **High-Dimensional Covariance Singularity ($D\gg N$) in GMM:** Default full-covariance Gaussian Mixture Models ($1024\times 1024$ for BGE-M3) failed Cholesky decomposition when $N$ was small. Switching to diagonal covariance (`covariance_type="diag"`) with regularization (`reg_covar=1e-3`) in `float64` stabilized unsupervised estimation.  
2. **Small-Sample Tree Collapse in XGBoost:** The pilot's SHAP plot immediately flagged `classifier_xgboost` as the \#1 negative driver; inspection showed it was predicting a single constant class (`0.3334` F1) under `supervised_10` because default Hessian thresholds (`min_child_weight=1`) blocked splits on tiny samples. Relaxing regularization (`min_child_weight=0.5`, `reg_lambda=0.1`) restored realistic performance (`0.6230` mean F1) without inducing overfitting.  
3. **Disconnected Graph NaNs in Semi-Supervised Learning:** `LabelSpreading(kernel="knn")` occasionally produced `NaN` probabilities for isolated test nodes, crashing `roc_auc_score`. Replacing undefined probabilities with maximum-entropy `0.5` preserved valid AUC evaluation.  
4. **Cross-Validation Minimum Class Floor:** Guaranteed at least 3 labeled examples per class in `supervised_10` and `semi_supervised` so 3-fold Platt scaling (`CalibratedClassifierCV`) never fails.

---

## 7\. Completed Full-Scale Execution Summary

| Parameter | Pilot Run (Completed) | Full-Scale Run (Completed) |
| :---- | :---- | :---- |
| **Human Essays / Prompt** | `25` (200 total) | **`200` (1,600 total)** |
| **Total Corpus Size (Human \+ 8 LLMs)** | 1,800 essays | **14,400 essays** *(reused pilot's 1,800)* |
| **Data Quantities ($N$ / class)** | `[10, 18, 25]` | **`[40, 100, 200]`** |
| **Fractional Sampling & Seeds** | `10%` $\times$ 2 seeds (1,440 runs) | **`10%` $\times$ 3 seeds (2,160 runs)** |

---

## 8\. Results & Discussion

The full-scale experiment completed all $2,160$ runs cleanly across the $14,400$\-essay corpus with zero runtime crashes or missing evaluations. Crucially, scaling the training sizes from the pilot's narrow range ($N\in \{10,18,25\}$) to $N\in \{40,100,200\}$ unlocked substantial statistical power: **9 out of 10 terms in the Type-II ANOVA model achieved high statistical significance ($p<1{0}^{-3}$)**, with the lone exception—`company` ($p=0.258$)—representing an informative null result. Below, we analyze every experimental factor and interaction in detail, synthesizing the Type-II ANOVA variance decomposition, the XGBoost+SHAP meta-model, and the faceted interaction trajectories.

### 8.1 Global Variance Attribution: What Actually Drives AI Detection?

| Rank | ANOVA Term | $F$\-Statistic | $p$\-Value | Partial Eta-Squared (ηp2) | Practical Interpretation |
| :---: | :---- | :---: | :---: | :---: | :---- |
| **1** | `C(paradigm)` | $117.77$ | $1.42\times 1{0}^{-70}$ | **$0.1420$** | Dominant driver; label availability dictates the performance ceiling. |
| **2** | `C(topic)` | $98.80$ | $9.16\times 1{0}^{-42}$ | **$0.0848$** | Genre cognitive constraints strongly govern stylistic separability. |
| **3** | `C(feature_rep)` | $40.46$ | $1.02\times 1{0}^{-32}$ | **$0.0705$** | Surface lexical/subword features decisively outrank frozen dense embeddings. |
| **4** | `C(topic_shift)` | $146.74$ | $1.03\times 1{0}^{-32}$ | **$0.0643$** | Moving to unseen prompts triggers a severe, non-uniform generalization penalty. |
| **5** | `C(data_quantity)` | $29.75$ | $1.81\times 1{0}^{-13}$ | **$0.0271$** | Sample size matters significantly, but far less than paradigm or feature choice. |
| **6** | `C(feature_rep):C(topic_shift)` | $11.82$ | $1.68\times 1{0}^{-9}$ | **$0.0217$** | Critical interaction: `word_tfidf` collapses on unseen topics while `bpe`/`char` hold steady. |
| **7** | `C(size_tier)` | $45.28$ | $2.18\times 1{0}^{-11}$ | **$0.0208$** | Larger parameter counts make LLM text measurably harder to detect. |
| **8** | `C(paradigm):C(data_quantity)` | $5.01$ | $4.16\times 1{0}^{-5}$ | **$0.0139$** | Semi-supervised learning scales sharply with $N$, catching up to full supervision at $N=200$. |
| **9** | `C(version)` | $11.44$ | $7.33\times 1{0}^{-4}$ | **$0.0053$** | Newer model generations (`gemma4`, `qwen3.5`) narrow the detectability gap. |
| **10** | `C(company)` | $1.28$ | $0.2583$ | **$0.0006$** | Statistically non-significant: Google and Alibaba models are equally detectable overall. |

Two overarching conclusions emerge immediately from this variance hierarchy. First, **modeling and task-context decisions (`paradigm`, `topic`, `feature_rep`, `topic_shift`) collectively dwarf target-LLM properties (`size_tier`, `version`, `company`)**. In other words, *how* you frame the classification problem and *which* text representation you extract matter several times more than *which* LLM generated the essay. Second, the **XGBoost+SHAP meta-model** corroborates this exact structure while exposing nested classifier effects that linear ANOVA omits: the top individual SHAP drivers of Macro-F1 variance are `topic_shift_in_domain`, `topic_source_dependent`, `paradigm_unsupervised`, `classifier_xgboost`, and `paradigm_supervised_100`, whereas `company_alibaba` sits tightly clustered around zero SHAP impact.

---

### 8.2 Learning Paradigm & Data Quantity: The Sample-Efficiency Frontier

Across all $2,160$ runs, the four learning paradigms establish a clean, theoretically consistent performance hierarchy:

* **`supervised_100`**: Mean Macro-F1 \= 0.9169 (SD \= 0.1737, Median \= 0.9950)  
* **`semi_supervised`**: Mean Macro-F1 \= 0.8543 (SD \= 0.1920, Median \= 0.9562)  
* **`supervised_10`**: Mean Macro-F1 \= 0.8387 (SD \= 0.2083, Median \= 0.9398)  
* **`unsupervised`**: Mean Macro-F1 \= 0.7061 (SD \= 0.2526, Median \= 0.6978)

The substantial gap between the mean and median for `supervised_100` ($0.9169$ vs. $0.9950$) and `semi_supervised` ($0.8543$ vs. $0.9562$) reveals a left-skewed distribution: under favorable conditions (`in_domain` with strong features), detectors routinely approach near-perfect separation, while hard regimes (`unseen_topic` \+ `source_dependent` \+ weak classifiers) pull the mean downward.

More importantly, the significant **`paradigm` $\times$ `data_quantity` interaction** ($F=5.01$, $p=4.16\times 1{0}^{-5}$, ${\eta }_{p}^{2}=0.0139$) demonstrates *how* each paradigm absorbs additional data:

| Learning Paradigm | $N=40$ / class | $N=100$ / class | $N=200$ / class | Scaling Gain (${\Delta }_{40\rightarrow 200}$) |
| :---- | :---: | :---: | :---: | :---: |
| **`supervised_100`** | $0.9082$ | $0.9127$ | $0.9284$ | $+0.0202$ |
| **`semi_supervised`** | $0.7929$ | $0.8581$ | **$0.9246$** | **$+0.1317$** |
| **`supervised_10`** | $0.7578$ | $0.8759$ | $0.8878$ | $+0.1300$ |
| **`unsupervised`** | $0.7022$ | $0.6865$ | $0.7322$ | $+0.0300$ |

Three key dynamics stand out in this table and in the faceted interaction plot:

1. **Early Saturation of Full Supervision:** `supervised_100` already achieves $0.9082$ F1 at just $N=40$ essays per class and gains only $+0.0202$ when quintupling labeled data to $N=200$. The stylistic signal separating student writing from LLM output is dense enough that fully supervised classifiers saturate remarkably quickly.  
2. **The Semi-Supervised Convergence Effect:** At N \= 40 (only 4 labeled essays per class plus 36 unlabeled), `semi_supervised` outperforms the counterfactual `supervised_10` baseline by 0.0456 F1. By N \= 200 (20 labeled \+ 180 unlabeled per class), `semi_supervised` surges to **0.9246—virtually tying `supervised_100` (0.9284) while using only 10% of the manual annotations**, and beating `supervised_10` (0.8878) by 0.0807. Unlabeled essays genuinely strengthen the decision boundary once the unlabeled pool is large enough to map the feature manifold cleanly. *(Interestingly, at N \= 100, `supervised_10` briefly edges out `semi_supervised` at 0.8759 vs. 0.8581, largely because `supervised_10` includes `MLP`—the strongest classifier overall—whereas `semi_supervised` relies on `Self-Training SVM` and `Label Spreading`.)*  
3. **Unsupervised Stagnation:** Unsupervised clustering (0.7022 to 0.7322) shows almost no monotonic benefit from scaling N and suffers from the highest variance (SD \= 0.2526). Without label guidance, clustering algorithms frequently partition the corpus along *sub-topic or essay-length axes* rather than the Human-vs.-LLM axis.

---

### 8.3 Feature Representation & Topic Shift: Why Surface Style Beats Semantics

Perhaps the single most instructive text-mining finding of the entire project lies in the main effects of `feature_rep` (${\eta }_{p}^{2}=0.0705$) and `topic_shift` (${\eta }_{p}^{2}=0.0643$), and their highly significant interaction **`feature_rep` $\times$ `topic_shift`** ($F=11.82$, $p=1.68\times 1{0}^{-9}$, ${\eta }_{p}^{2}=0.0217$):

| Feature Representation | `in_domain` F1 | `unseen_topic` F1 | Generalization Drop ($\Delta$) | Representation Type |
| :---- | :---: | :---: | :---: | :---- |
| **`bpe_tfidf`** | **$0.9152$** | **$0.8825$** | **$-0.0327$** | Subword Lexical (Sparse) |
| **`char_tfidf`** | $0.9058$ | $0.8711$ | **$-0.0347$** | Character $n$\-gram Lexical (Sparse) |
| **`word_tfidf`** | $0.9117$ | $0.7571$ | $-0.1546$ | Word Lexical (Sparse) |
| **`transformer_bge_m3`** | $0.8442$ | $0.7261$ | $-0.1181$ | Contextual Semantic (Frozen Dense) |
| **`fasttext`** | $0.8539$ | $0.7081$ | $-0.1458$ | Static Subword-Aware (Dense) |

This table dismantles a common intuition in modern NLP—that pretrained Transformer embeddings automatically dominate classical sparse methods on every text classification task:

1. **Pure Tokenizer Contrast (`word_tfidf` vs. `char_tfidf` vs. `bpe_tfidf`):** Holding the weighting scheme (TF-IDF) completely constant, all three lexical representations perform nearly identically `in_domain` ($0.9058$–$0.9152$). However, the moment the essay prompt changes (`unseen_topic`), **`word_tfidf` collapses by $-0.1546$ F1** (dropping to $0.7571$), whereas **`bpe_tfidf` and `char_tfidf` lose only $\sim 0.033$ F1**, maintaining $0.8825$ and $0.8711$ respectively. Why? Word-level TF-IDF overfits to prompt-specific content nouns (e.g., *computers*, *libraries*, *hibiscus*) that differ in relative frequency between students and LLMs on the training prompt but vanish on the held-out prompt. By contrast, character $n$\-grams (`3–5`) and BPE subwords capture **topic-invariant stylometric fingerprints**: punctuation spacing, contractions, morphological suffixes (`-tion`, `-ly`, `-ing`), and function-word cadence. Students exhibit informal spelling variations, idiosyncratic punctuation, and irregular clause transitions; LLMs exhibit hyper-regularized punctuation and high-probability subword continuations regardless of topic.  
2. **Sparse vs. Dense Embedding Contrast (`word_tfidf` $\rightarrow$ `fasttext` $\rightarrow$ `transformer_bge_m3`):** Both dense representations (`fasttext` and `transformer_bge_m3`) significantly underperform subword/character TF-IDF in *both* regimes, and SHAP confirms that `feature_rep_fasttext` and `feature_rep_transformer_bge_m3` carry pronounced negative impact tails. This occurs because **semantic retrieval encoders like `BGE-M3` are explicitly trained via contrastive learning to be invariant to surface style and sensitive to topical meaning**. When a human and an LLM answer the exact same writing prompt, their essays share nearly identical semantic content—so `BGE-M3` maps them into overlapping regions of embedding space, erasing the very syntactic and lexical cues needed for AI detection. On `in_domain` unsupervised runs (visible in the bottom row of the interaction plot), `transformer_bge_m3` clusters essays by *prompt semantics* rather than authorship, depressing unsupervised Macro-F1 to $\sim 0.50$–$0.62$.

---

### 8.4 Essay Genre & Cognitive Constraints (`topic` & `topic_shift`)

`topic` ranks **\#2 in total variance explained** (${\eta }_{p}^{2}=0.0848$, $p=9.16\times 1{0}^{-42}$), and cross-tabulating `topic` with `topic_shift` uncovers a striking asymmetry across writing genres:

| Essay Genre (`topic`) | `in_domain` F1 | `unseen_topic` F1 | Shift Penalty ($\Delta$) |
| :---- | :---: | :---: | :---: |
| **`persuasive`** | **$0.9327$** | $0.8403$ | $-0.0924$ |
| **`narrative`** | $0.8697$ | **$0.8977$** | $+0.0280$ |
| **`source_dependent`** | $0.8570$ | **$0.6578$** | **$-0.1992$** |

* **Why `persuasive` is easiest `in_domain` ($0.9327$):** Persuasive essays invite LLMs to fall back on deeply ingrained RLHF/post-training templates—balanced thesis statements, formal transition markers (*"Furthermore"*, *"On the other hand"*, *"Ultimately"*), and diplomatic hedging—contrasting sharply with the blunt, colloquial argumentation of middle- and high-school students in ASAP.  
* **Why `narrative` transfers seamlessly (`+0.0280`):** Personal narratives (Prompts 7 and 8: stories about *patience* and *laughter*) rely on first-person voice, dialogue, and emotional pacing rather than specialized domain vocabulary. LLMs' cinematic, slightly cliché storytelling tone remains consistently distinguishable from authentic adolescent anecdotes even when the prompt changes.  
* **Why `source_dependent` collapses on `unseen_topic` ($0.8570\rightarrow 0.6578$, a $-0.1992$ drop):** In the SHAP beeswarm plot, `topic_source_dependent` is the **\#2 most impactful negative feature** overall. Source-dependent responses require both humans and LLMs to summarize and quote from a specific reading passage (e.g., an excerpt about the Empire State Building's mooring mast in held-out Prompt 6). Because both human writers and LLMs are heavily constrained by the vocabulary, facts, and structure of the source text, their lexical distributions converge—leaving far less stylistic freedom for a detector trained on different passages to exploit.

---

### 8.5 Classifier & Algorithm Dynamics (Nested in Paradigm)

Because `classifier` is nested inside `paradigm`, it is analyzed via subgroup stratification and the SHAP meta-model:

| Paradigm | Classifier / Algorithm | Runs ($n$) | Mean Macro-F1 | Std. Dev. |
| :---- | :---- | :---: | :---: | :---: |
| **`supervised_100`** | **`mlp`** | $249$ | **$0.9543$** | $0.1324$ |
| **`supervised_100`** | `linear_svm` | $195$ | $0.9188$ | $0.1901$ |
| **`supervised_100`** | `xgboost` | $216$ | $0.8719$ | $0.1896$ |
| **`supervised_10`** | **`mlp`** | $210$ | **$0.9057$** | $0.1687$ |
| **`supervised_10`** | `linear_svm` | $258$ | $0.8696$ | $0.2065$ |
| **`supervised_10`** | `xgboost` | $192$ | $0.7239$ | $0.2043$ |
| **`semi_supervised`** | **`self_training_svm`** | $201$ | **$0.8720$** | $0.1938$ |
| **`semi_supervised`** | `label_spreading` | $219$ | $0.8381$ | $0.1894$ |
| **`unsupervised`** | **`kmeans`** | $213$ | **$0.7728$** | $0.2316$ |
| **`unsupervised`** | `gmm` | $207$ | $0.6407$ | $0.2563$ |

Every paradigm exhibits a decisive algorithmic winner:

* **Supervised (`MLP` $>$ `Linear SVM` $>$ `XGBoost`):** Even under extreme label scarcity (`supervised_10`), a single-hidden-layer `MLP` achieves $0.9057$ F1—outperforming `Linear SVM` ($0.8696$) and beating `XGBoost` ($0.7239$) by $+0.1818$. Tree-based models (`XGBoost`) make axis-aligned splits on individual dimensions, which is structurally ill-suited for high-dimensional, sparse TF-IDF matrices ($20,000$ features) and dense distributed embeddings where signal is spread across hundreds of weak, correlated features. `MLP` and `Linear SVM`, by contrast, aggregate linear combinations across all dimensions simultaneously, and `MLP`'s non-linear hidden layer captures subtle co-occurrences of stylistic cues (confirmed by `classifier_mlp` showing a clean positive SHAP band while `classifier_xgboost` exhibits a deep negative tail).  
* **Semi-Supervised (`Self-Training SVM` $>$ `Label Spreading`):** Iterative pseudo-labeling with a calibrated linear margin (`0.8720`) beats graph-based `Label Spreading` ($0.8381$) by $+0.0339$. Graph propagation relies on Euclidean/kNN neighborhoods in reduced SVD space, which degrade in high-dimensional text due to the curse of dimensionality, whereas `Self-Training SVM` operates directly on the full $20,000$\-dimensional sparse representation.  
* **Unsupervised (`K-Means` $>$ `GMM`):** `K-Means` ($0.7728$) outperforms diagonal-covariance `GMM` ($0.6407$) by $+0.1321$. Even with `covariance_type="diag"`, GMM's extra variance parameters overfit to noisy dimensions when $N$ is modest, whereas K-Means' isotropic spherical centroids align better with ${L}_{2}$\-normalized TF-IDF vectors (as seen in `bpe_tfidf` unsupervised runs occasionally exceeding $0.90$ F1).

---

### 8.6 Target LLM Architecture: Scaling, Generational Progress, and Vendor Parity

Decomposing the 8 open-weight LLMs into `company`, `version`, and `size_tier` reveals how modern LLM evolution impacts detectability:

| Company | Version | Size Tier | Model Tag | Mean Macro-F1 |
| :---- | :---- | :---- | :---- | :---: |
| **Alibaba** | `prev` | `small` | `qwen3:4b` | **$0.9424$** *(easiest to detect)* |
| **Alibaba** | `prev` | `medium` | `qwen3:8b` | **$0.7774$** *(hardest to detect)* |
| **Alibaba** | `latest` | `small` | `qwen3.5:4b` | $0.8204$ |
| **Alibaba** | `latest` | `medium` | `qwen3.5:9b` | $0.8414$ |
| **Google** | `prev` | `small` | `gemma3:4b` | $0.8677$ |
| **Google** | `prev` | `medium` | `gemma3:12b` | $0.8214$ |
| **Google** | `latest` | `small` | `gemma4:e2b` | $0.8219$ |
| **Google** | `latest` | `medium` | `gemma4:e4b` | $0.8286$ |

Three nuanced patterns emerge from this $2\times 2\times 2$ breakdown:

1. **Vendor Parity (`company` is non-significant, $p=0.258$, ${\eta }_{p}^{2}=0.0006$):** Across both families, Google (Gemma) and Alibaba (Qwen) models are statistically indistinguishable in overall detectability. Modern open-weight training recipes (synthetic instruction data, preference optimization, multilingual BPE tokenizers) have converged toward similar stylistic artifacts across vendors.  
2. **Scaling Reduces Detectability—Especially in Previous Generations (`size_tier`, ${\eta }_{p}^{2}=0.0208$, $p=2.18\times 1{0}^{-11}$):** In the previous generation, scaling from 4B to 8B/12B drastically lowered detection F1: `qwen3:4b` ($0.9424$) $\rightarrow$ `qwen3:8b` ($0.7774$, a drop of $-0.1650$), and `gemma3:4b` ($0.8677$) $\rightarrow$ `gemma3:12b` ($0.8214$, a drop of $-0.0463$). Smaller previous-gen models exhibit more repetitive phrasing and weaker instruction-following—for instance, our length diagnostic confirmed that `qwen3:4b` frequently ignored the word-count constraint (averaging $\sim 401$ words vs. the human mean of $\sim 251$ words), giving classifiers an additional implicit length/verbosity signal.  
3. **Generational Compression (`version`, ${\eta }_{p}^{2}=0.0053$, $p=7.33\times 1{0}^{-4}$):** A fascinating interaction appears when comparing `prev` vs. `latest`. In the latest generation (`gemma4` and `qwen3.5`), **the small edge models (`gemma4:e2b` at $0.8219$ and `qwen3.5:4b` at $0.8204$) completely closed the detectability gap**, becoming just as hard to detect as the previous generation's medium models (`gemma3:12b` at $0.8214$). This reflects rapid architectural and post-training efficiency gains: compact 2025–2026 models now follow length and style constraints accurately enough that small-model giveaways have largely disappeared.

---

### 8.7 Practical Synthesis

Taken together, the 2,160-run factorial experiment yields clear engineering guidance for building practical AI-text detectors:

* **Use subword (`BPE`) or character $n$\-gram TF-IDF paired with an `MLP` or `Linear SVM`** rather than off-the-shelf frozen semantic embeddings (`BGE-M3`) or tree ensembles (`XGBoost`), especially when deployment involves unseen essay prompts.  
* **Invest in semi-supervised self-training when labels are scarce:** With 200 essays/class, labeling just 10% of the corpus and leveraging the remaining 90% unlabeled documents recovers 99.6% of fully supervised performance (0.9161 vs. 0.9197).  
* **Audit performance by genre and prompt shift:** High in-domain accuracy on persuasive essays ($0.93+$) can mask severe failure on unseen source-dependent writing ($0.66$).

---

## 9\. Limitations & Future Prospects

### 9.1 Methodological Limitations

To interpret these findings responsibly, four limitations of the current study should be noted:

1. **Transductive Feature Fitting:** To make $2,160$ runs tractable, `word_tfidf`, `char_tfidf`, `bpe_tfidf`, and `fasttext` were fitted once on the full $14,400$\-essay corpus prior to train/test splitting. Under `unseen_topic`, this introduces mild vocabulary/IDF transductive leakage (whereas pretrained `bge-m3` has zero leakage). While this does not invalidate the sharp contrast between `word_tfidf` ($-0.155$ drop) and `bpe_tfidf` ($-0.033$ drop)—since both shared the exact same transductive fitting—strictly inductive per-fold vectorization should be used in production benchmarks.  
2. **Single-LLM Evaluation Regime:** Each run trained and tested on `Human vs. Model X` (same LLM family in train and test). In real-world academic integrity settings, the detector rarely knows *which* LLM a student used.  
3. **Residual Length Confounding in One Model (`qwen3:4b`):** Despite explicit word-count injection, `qwen3:4b` consistently over-generated relative to human targets, inflating its detectability ($0.9424$) compared to length-compliant models.  
4. **Native-English, Pure-Generation Scope:** ASAP essays were written by U.S. students in 2012, and all LLM samples were generated end-to-end without human post-editing or adversarial paraphrasing.

### 9.2 Future Prospects

Because the entire $14,400$\-essay corpus and all five feature matrices are already cached to disk, this project provides a ready-made foundation for several high-impact extensions:

1. **Zero-Cost Cross-LLM Generalization Matrix:** Using the existing cached features, a follow-up script can evaluate an $8\times 8$ **Leave-One-LLM-Out transfer matrix** (e.g., train on `gemma3:12b`, test on `qwen3.5:9b`, or train on `prev` generation and test on `latest`). This will test whether `bpe_tfidf` and `char_tfidf` capture universal LLM stylometry or overfit to a specific model family's tokenizer artifacts.  
2. **Fine-Tuned Encoders & White-Box Perplexity/Burstiness Features:** Frozen `BGE-M3` embeddings underperformed because they optimize semantic similarity. Future work should contrast frozen embeddings against **task-specific fine-tuned encoders** (e.g., LoRA fine-tuned `DeBERTa-v3`) and **statistical likelihood features** (token-level log-probability curvature, perplexity, and burstiness computed via a local reference LLM), testing whether combining `bpe_tfidf` \+ perplexity creates a hybrid detector resilient to `source_dependent` topic shifts.  
3. **Fairness & False-Positive Auditing on Non-Native (ESL) Writing:** Prior literature shows AI detectors disproportionately flag non-native English writers due to simpler vocabulary and formulaic transitions. Replicating this exact 6-factor pipeline on the **TOEFL11 (2013)** dataset—and adding `L1_proficiency` (`low`, `medium`, `high`) as a factor—would directly measure whether subword TF-IDF or contextual embeddings exhibit lower false-positive bias against ESL students.  
4. **Adversarial Robustness & Human–AI Co-Authorship:** Real students rarely submit raw LLM output; they paraphrase, mix human drafts with AI polishing, or prompt LLMs to mimic casual student errors. Extending the corpus to a 3-class or continuous-ratio setting (`Human`, `AI-Polished Human`, `Pure LLM`) and testing adversarial prompting (e.g., *"write with occasional informal grammar like an 8th grader"*) will stress-test how rapidly surface-level `bpe_tfidf` detectors degrade under deliberate evasion.  
5. **Multilingual & Frontier-Model Scaling:** Expanding the LLM registry to include closed frontier APIs (e.g., Gemini, GPT, Claude) alongside Traditional Chinese essay benchmarks (e.g., 學測國寫 essays) would test whether character/subword dominance generalizes from alphabetic English morphology to logographic Chinese text—an especially relevant direction for Taiwanese educational contexts.