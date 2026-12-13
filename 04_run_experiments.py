import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score, roc_auc_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

CORPUS_PATH = Path("data/corpus.parquet")
MATRIX_PATH = Path("configs/experiment_matrix.csv")
RESULTS_PATH = Path("results/results.csv")
FEAT_DIR = Path("features")


# Rotate held-out prompts across runs instead of hardcoding one prompt per genre
UNSEEN_PROMPTS_BY_TOPIC = {
    "persuasive": [1, 2],
    "narrative": [7, 8],
    "source_dependent": [3, 4, 5, 6],
}
INDUCTIVE_TFIDF = True  # Fit word/char TF-IDF strictly on train split to prevent leakage


def get_split_indices(df: pd.DataFrame, row: pd.Series, rng: np.random.Generator):
    sub = df[(df["topic"] == row["topic"]) & (df["source"].isin(["human", row["llm_tag"]]))]
    held_out = np.nan

    if row["topic_shift"] == "unseen_topic":
        candidates = UNSEEN_PROMPTS_BY_TOPIC[row["topic"]]
        # Deterministically rotate held-out prompt by seed + run_id hash
        held_out = int(candidates[int(row["run_id"], 16) % len(candidates)])
        train_pool = sub[sub["essay_set"] != held_out]
        test_pool = sub[sub["essay_set"] == held_out]
    else:
        train_pool, test_pool = train_test_split(
            sub, test_size=0.25, stratify=sub["source"], random_state=int(row["seed"])
        )

    n_target = int(row["data_quantity"])
    tr_idx = []
    for cls in ["human", row["llm_tag"]]:
        cls_idx = train_pool[train_pool["source"] == cls].index.to_numpy()
        take = min(n_target, len(cls_idx))
        tr_idx.extend(rng.choice(cls_idx, size=take, replace=False))

    te_idx = test_pool.index.to_numpy()
    y_train = (df.loc[tr_idx, "source"] != "human").astype(int).to_numpy()
    y_test = (df.loc[te_idx, "source"] != "human").astype(int).to_numpy()
    return np.array(tr_idx), te_idx, y_train, y_test, held_out

def load_all_features() -> dict:
    return {
        "word_tfidf": sp.load_npz(FEAT_DIR / "word_tfidf.npz"),
        "char_tfidf": sp.load_npz(FEAT_DIR / "char_tfidf.npz"),
        "bpe_tfidf": sp.load_npz(FEAT_DIR / "bpe_tfidf.npz"),
        "fasttext": np.load(FEAT_DIR / "fasttext.npy"),
        "transformer_bge_m3": np.load(FEAT_DIR / "transformer_bge_m3.npy"),
    }

def run_single(X_all, df: pd.DataFrame, row: pd.Series) -> dict:
    t0 = time.perf_counter()
    seed = int(row["seed"])
    rng = np.random.default_rng(seed)

    tr_idx, te_idx, y_train, y_test, held_out = get_split_indices(df, row, rng)

    # 1. Strictly inductive TF-IDF for word/char representations
    feat_name = row["feature_rep"]
    if INDUCTIVE_TFIDF and feat_name in {"word_tfidf", "char_tfidf"}:
        tr_texts = df.loc[tr_idx, "text"].fillna("").tolist()
        te_texts = df.loc[te_idx, "text"].fillna("").tolist()
        if feat_name == "word_tfidf":
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
        else:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000)
        X_train = vec.fit_transform(tr_texts)
        X_test = vec.transform(te_texts)
    else:
        X_train, X_test = X_all[tr_idx], X_all[te_idx]

    clf_name = row["classifier"]
    paradigm = row["paradigm"]

    # Dense reduction for algorithms that cannot handle high-dim sparse matrices
    if sp.issparse(X_train) and clf_name in {"label_spreading", "gmm"}:
        svd = TruncatedSVD(n_components=min(64, X_train.shape[0] - 1), random_state=seed)
        X_train = svd.fit_transform(X_train)
        X_test = svd.transform(X_test)

    ari = np.nan
    auc = np.nan

    # 2. Exact counterfactual labeled subset for supervised_10 & semi_supervised
    if paradigm in {"supervised_10", "semi_supervised"}:
        keep = max(6, int(len(y_train) * 0.10))
        all_pos = np.arange(len(y_train))
        labeled_pos, _ = train_test_split(
            all_pos, train_size=keep, stratify=y_train, random_state=seed
        )

    if paradigm in {"supervised_100", "supervised_10"}:
        if paradigm == "supervised_10":
            X_train, y_train = X_train[labeled_pos], y_train[labeled_pos]
        
        if clf_name == "linear_svm":
            model = CalibratedClassifierCV(LinearSVC(random_state=seed), cv=3)
        elif clf_name == "xgboost":
            model = XGBClassifier(
                n_estimators=100,
                max_depth=4,
                min_child_weight=0.5,
                reg_lambda=0.1,
                n_jobs=-1,
                random_state=seed,
                eval_metric="logloss",
            )   
        else:
            model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, random_state=seed)

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)


    elif paradigm == "semi_supervised":
        y_semi = np.full(len(y_train), -1, dtype=int)
        y_semi[labeled_pos] = y_train[labeled_pos]

        if clf_name == "self_training_svm":
            base = CalibratedClassifierCV(LinearSVC(random_state=seed), cv=3)
            model = SelfTrainingClassifier(base, threshold=0.75)
        else:
            model = LabelSpreading(kernel="knn", n_neighbors=7)

        model.fit(X_train, y_semi)
        preds = model.predict(X_test)
        probs = np.nan_to_num(model.predict_proba(X_test)[:, 1], nan=0.5)
        auc = roc_auc_score(y_test, probs)

    else:  # unsupervised
        if clf_name == "kmeans":
            model = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X_train)
            raw_preds = model.predict(X_test)
        else:
            model = GaussianMixture(
                n_components=2,
                covariance_type="diag",
                reg_covar=1e-3,
                random_state=seed,
            ).fit(np.asarray(X_train, dtype=np.float64))
            raw_preds = model.predict(np.asarray(X_test, dtype=np.float64))

        # Best-of-2 cluster-to-label alignment (equivalent to 2x2 Hungarian)
        f1_a = f1_score(y_test, raw_preds, average="macro")
        f1_b = f1_score(y_test, 1 - raw_preds, average="macro")
        preds = raw_preds if f1_a >= f1_b else (1 - raw_preds)
        ari = adjusted_rand_score(y_test, preds)

    return {
        **row.to_dict(),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "roc_auc": round(float(auc), 4) if not np.isnan(auc) else np.nan,
        "ari": round(float(ari), 4) if not np.isnan(ari) else np.nan,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "held_out_prompt": held_out
    }


def main():
    Path("results").mkdir(exist_ok=True)
    df = pd.read_parquet(CORPUS_PATH)
    matrix = pd.read_csv(MATRIX_PATH)
    feats = load_all_features()

    done_ids = set()
    if RESULTS_PATH.exists():
        done_ids = set(pd.read_csv(RESULTS_PATH)["run_id"])
        print(f"Resuming: {len(done_ids)} runs already completed.")

    pending = matrix[~matrix["run_id"].isin(done_ids)]
    write_header = not RESULTS_PATH.exists()

    for _, row in tqdm(pending.iterrows(), total=len(pending), desc="Running experiments"):
        res = run_single(feats[row["feature_rep"]], df, row)
        pd.DataFrame([res]).to_csv(RESULTS_PATH, mode="a", header=write_header, index=False)
        write_header = False

    print(f"All experiments finished. Results saved to {RESULTS_PATH}.")


if __name__ == "__main__":
    main()