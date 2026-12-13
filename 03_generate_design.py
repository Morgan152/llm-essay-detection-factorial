import itertools
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

# 1. Define the 6 Factors
PARADIGM_CLASSIFIERS = {
    "supervised_100": ["linear_svm", "xgboost", "mlp"],
    "supervised_10": ["linear_svm", "xgboost", "mlp"],
    "semi_supervised": ["self_training_svm", "label_spreading"],
    "unsupervised": ["kmeans", "gmm"],
}

# DATA_QUANTITIES = [10, 18, 25]
DATA_QUANTITIES = [40, 100, 200] # [100, 500, 2000]
SAMPLE_FRACTION = 0.10
SEEDS = [42, 102, 202]

FEATURE_REPRESENTATIONS = [
    "word_tfidf",
    "char_tfidf",
    "bpe_tfidf",
    "fasttext",
    "transformer_bge_m3",
]

TOPICS = ["persuasive", "narrative", "source_dependent"]
TOPIC_SHIFTS = ["in_domain", "unseen_topic"]

# Structured LLM metadata for downstream ANOVA / LMM / SHAP
LLM_REGISTRY = [
    {"llm_tag": "gemma3:4b",   "company": "google",  "version": "prev",   "size_tier": "small"},
    {"llm_tag": "gemma3:12b",  "company": "google",  "version": "prev",   "size_tier": "medium"},
    {"llm_tag": "gemma4:e2b",  "company": "google",  "version": "latest", "size_tier": "small"},
    {"llm_tag": "gemma4:e4b",  "company": "google",  "version": "latest", "size_tier": "medium"},
    {"llm_tag": "qwen3:4b",    "company": "alibaba", "version": "prev",   "size_tier": "small"},
    {"llm_tag": "qwen3:8b",    "company": "alibaba", "version": "prev",   "size_tier": "medium"},
    {"llm_tag": "qwen3.5:4b",  "company": "alibaba", "version": "latest", "size_tier": "small"},
    {"llm_tag": "qwen3.5:9b",  "company": "alibaba", "version": "latest", "size_tier": "medium"},
]


def make_run_id(cfg: dict) -> str:
    """Deterministic hash so 04_run_experiments.py can resume safely."""
    key = "|".join(f"{k}={cfg[k]}" for k in sorted(cfg.keys()))
    return hashlib.md5(key.encode()).hexdigest()[:12]


def build_experiment_matrix(
    sample_fraction: float | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    rows = []
    for paradigm, classifiers in PARADIGM_CLASSIFIERS.items():
        for clf, n_data, feat, topic, shift, llm in itertools.product(
            classifiers,
            DATA_QUANTITIES,
            FEATURE_REPRESENTATIONS,
            TOPICS,
            TOPIC_SHIFTS,
            LLM_REGISTRY,
        ):
            base_cfg = {
                "paradigm": paradigm,
                "classifier": clf,
                "data_quantity": n_data,
                "feature_rep": feat,
                "topic": topic,
                "topic_shift": shift,
                **llm,
            }
            rows.append(base_cfg)

    df = pd.DataFrame(rows)

    # Replace this block in 03_generate_design.py:
    if sample_fraction is not None and 0 < sample_fraction < 1.0:
        df = (
            df.groupby(["paradigm", "feature_rep", "company"], group_keys=False)
            .sample(frac=sample_fraction, random_state=random_state)
            .reset_index(drop=True)
        )

    # Expand across random seeds for within-cell variance
    expanded = []
    for _, row in df.iterrows():
        for seed in SEEDS:
            cfg = row.to_dict()
            cfg["seed"] = seed
            cfg["run_id"] = make_run_id(cfg)
            expanded.append(cfg)

    out_df = pd.DataFrame(expanded)
    cols = ["run_id"] + [c for c in out_df.columns if c != "run_id"]
    return out_df[cols]


if __name__ == "__main__":
    Path("configs").mkdir(exist_ok=True)

    # Full valid space = 10 valid (paradigm, clf) * 3 N * 5 feats * 3 topics * 2 shifts * 8 LLMs = 7,200 configs.
    # 0.10 -> 720 configs * 3 seeds = 2,160 runs (finishes in ~15-30 min on cached features).
    matrix = build_experiment_matrix(sample_fraction=SAMPLE_FRACTION, random_state=42)
    matrix.to_csv("configs/experiment_matrix.csv", index=False)
    print(f"Generated {len(matrix)} total runs across {matrix['run_id'].nunique()} unique IDs.")
    print(matrix.head(5).to_string(index=False))