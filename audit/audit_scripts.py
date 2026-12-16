"""Supplementary audit experiments for the v2 pipeline (frozen; does NOT modify 01-05 or results_v2).

Run from the project root:
    uv run python audit/audit_scripts.py anon      # ASAP anonymization-token ablation (word/char TF-IDF, 400 sampled runs)
    uv run python audit/audit_scripts.py bpe       # BPE leakage check (120 sampled BPE runs, corpus-wide vs train-only BPE)
    uv run python audit/audit_scripts.py semi      # Paired Self-Training SVM vs labeled-only SVM (120 runs = 40 configs x 3 seeds)
    uv run python audit/audit_scripts.py analyze   # statistics (run + config level), rule baseline, figures
Options: --limit K  (only the first K sampled runs; for smoke tests)

Each experiment imports run_single()/get_split_indices() from 04_run_experiments.py unchanged and only swaps
the text (anon) or the feature matrix (bpe) or the paradigm label (semi), so both arms of every pair share the
same train/test split, held-out prompt, labeled subset, classifier settings and seed.
Requires data/corpus.parquet (v2 corpus) and results_v2/results_v2.csv. Outputs go to audit/.
"""
import argparse, importlib.util, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "audit"
COLS = ["run_id", "paradigm", "classifier", "data_quantity", "feature_rep", "topic", "topic_shift",
        "llm_tag", "company", "version", "size_tier", "seed"]
CFG = ["paradigm", "classifier", "data_quantity", "feature_rep", "topic", "topic_shift", "llm_tag"]
ANON = r"@[A-Z]+\d*"


def load():
    spec = importlib.util.spec_from_file_location("runner", ROOT / "04_run_experiments.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    df = pd.read_parquet(ROOT / "data" / "corpus.parquet")
    R = pd.read_csv(ROOT / "results_v2" / "results_v2.csv")
    return m, df, R


def config_id(frame):
    return frame[CFG].astype(str).agg("|".join, axis=1).values


# ---------------- BPE helpers (same settings as 02_extract_features.build_bpe_tfidf) ----------------
def bpe_fit(texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token="[UNK]")); tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainer=trainers.BpeTrainer(vocab_size=16000, special_tokens=["[UNK]"], show_progress=False))
    return tok


def bpe_tfidf(fit_texts, apply_texts_list):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tok = bpe_fit(fit_texts); enc = lambda L: [" ".join(tok.encode(t).tokens) for t in L]
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, max_features=20000)
    first = vec.fit_transform(enc(fit_texts))
    return first, [vec.transform(enc(L)) for L in apply_texts_list]


def bpe_corpus_wide(df):
    """Reproduces the cached features/bpe_tfidf.npz: tokenizer + TF-IDF fitted on all 14,400 essays."""
    X, _ = bpe_tfidf(df["text"].fillna("").tolist(), [])
    return X.tocsr()


def bpe_train_only(m, df, cfg):
    """BPE vocabulary, merge rules, TF-IDF vocabulary and IDF fitted on this run's training rows only."""
    tr, te, *_ = m.get_split_indices(df, cfg, np.random.default_rng(int(cfg["seed"])))
    t = lambda idx: df.loc[idx, "text"].fillna("").tolist()
    A, (B,) = bpe_tfidf(t(tr), [t(te)])
    X = sp.lil_matrix((len(df), A.shape[1]), dtype=np.float64); X[tr] = A; X[te] = B
    return X.tocsr()


# ---------------- experiments ----------------
def run_anon(limit):
    m, df, R = load()
    dc = df.copy(); dc["text"] = dc.text.str.replace(ANON, "", regex=True).str.replace(r"\s+", " ", regex=True)
    rr = R[R.feature_rep.isin(["word_tfidf", "char_tfidf"])]
    sub = pd.concat([g.sample(min(len(g), 40), random_state=1) for _, g in rr.groupby(["paradigm", "classifier"])]).reset_index(drop=True)
    sub = sub.head(limit) if limit else sub
    rows = []
    for _, row in sub.iterrows():
        cfg = row[COLS]
        a = m.run_single(None, df, cfg)["macro_f1"]; b = m.run_single(None, dc, cfg)["macro_f1"]
        rows.append(dict(run_id=row.run_id, seed=row.seed, paradigm=row.paradigm, clf=row.classifier, feat=row.feature_rep,
                         topic=row.topic, topic_shift=row.topic_shift, data_quantity=row.data_quantity, llm_tag=row.llm_tag,
                         held_out_prompt=row.held_out_prompt, config_id=config_id(row.to_frame().T)[0],
                         orig_v2=row.macro_f1, orig=a, clean=b, diff=b - a))
    pd.DataFrame(rows).to_csv(OUT / "anon_token_ablation.csv", index=False)


def run_bpe(limit):
    m, df, R = load()
    XT = bpe_corpus_wide(df)
    sub = pd.concat([g.sample(min(len(g), 12), random_state=3) for _, g in R[R.feature_rep == "bpe_tfidf"].groupby(["paradigm", "classifier"])]).reset_index(drop=True)
    sub = sub.head(limit) if limit else sub
    rows = []
    for _, row in sub.iterrows():
        cfg = row[COLS]
        a = m.run_single(XT, df, cfg)["macro_f1"]; b = m.run_single(bpe_train_only(m, df, cfg), df, cfg)["macro_f1"]
        rows.append(dict(run_id=row.run_id, seed=row.seed, paradigm=row.paradigm, clf=row.classifier, shift=row.topic_shift,
                         topic=row.topic, data_quantity=row.data_quantity, llm_tag=row.llm_tag, held_out_prompt=row.held_out_prompt,
                         config_id=config_id(row.to_frame().T)[0], orig_v2=row.macro_f1, rerun_trans=a, inductive=b, diff=b - a))
    pd.DataFrame(rows).to_csv(OUT / "bpe_leakage_check.csv", index=False)


def run_semi(limit):
    m, df, R = load()
    XT = bpe_corpus_wide(df)  # same cached-style BPE matrix as the main v2 run
    sub = R[(R.classifier == "self_training_svm") & R.feature_rep.isin(["word_tfidf", "char_tfidf", "bpe_tfidf"])].reset_index(drop=True)
    sub = sub.head(limit) if limit else sub
    rows = []
    for _, row in sub.iterrows():
        cfg = row[COLS].copy()
        s = m.run_single(XT, df, cfg)["macro_f1"]
        c2 = cfg.copy(); c2["paradigm"] = "supervised_10"; c2["classifier"] = "linear_svm"  # run_id kept -> same held-out prompt
        b = m.run_single(XT, df, c2)["macro_f1"]
        rows.append(dict(run_id=row.run_id, seed=row.seed, N=row.data_quantity, feat=row.feature_rep, topic=row.topic,
                         shift=row.topic_shift, llm_tag=row.llm_tag, held_out_prompt=row.held_out_prompt,
                         config_id=config_id(row.to_frame().T)[0], orig_v2=row.macro_f1, self_training=s,
                         svm_labeled_only=b, diff=s - b))
    pd.DataFrame(rows).to_csv(OUT / "semi_supervised_paired.csv", index=False)


# ---------------- statistics & figures ----------------
def boot_ci(x, B=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2: return (np.nan, np.nan)
    bs = np.random.default_rng(seed).choice(x, (B, len(x)), replace=True).mean(1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


def summarize(d, unit, label, n_runs):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); nz = int((d != 0).sum())
    p = wilcoxon(d, zero_method="wilcox").pvalue if nz > 0 else np.nan
    lo, hi = boot_ci(d)
    return dict(group=label, unit=unit, n=len(d), n_runs=n_runs, n_nonzero=nz, mean_diff=d.mean(), median_diff=np.median(d),
                sd_diff=d.std(ddof=1) if len(d) > 1 else np.nan, boot95_low=lo, boot95_high=hi,
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()), wilcoxon_p=p)


def analyze():
    from sklearn.metrics import f1_score
    _, df, _ = load()
    # 1) anonymization-token rule baseline
    d = df.copy(); d["has_at"] = d.text.str.contains(ANON)
    rows = []
    for tag in [s for s in d.source.unique() if s != "human"]:
        for t in ["persuasive", "narrative", "source_dependent", "pooled_all_topics"]:
            s = d[d.source.isin(["human", tag]) & ((d.topic == t) | (t == "pooled_all_topics"))]
            rows.append(dict(llm=tag, topic=t, n_human=int((s.source == "human").sum()), n_llm=int((s.source == tag).sum()),
                             macro_f1=f1_score(s.source != "human", ~s.has_at, average="macro")))
    rows.append(dict(llm="all_8_llms", topic="pooled_all_topics", n_human=int((d.source == "human").sum()),
                     n_llm=int((d.source != "human").sum()), macro_f1=f1_score(d.source != "human", ~d.has_at, average="macro")))
    pd.DataFrame(rows).to_csv(OUT / "anon_rule_baseline.csv", index=False)
    # 2) anonymization ablation stats (run level; 400 runs from 248 configs, mostly 1 seed each)
    a = pd.read_csv(OUT / "anon_token_ablation.csv")
    st = [summarize(a["diff"], "run", "all", len(a))]
    st += [summarize(g["diff"], "run", k, len(g)) for k, g in a.groupby("paradigm")]
    st += [summarize(g["diff"], "run", k, len(g)) for k, g in a.groupby("topic")]
    st += [summarize(g["diff"], "run", f"{p}|{t}", len(g)) for (p, t), g in a.groupby(["paradigm", "topic"])]
    pd.DataFrame(st).to_csv(OUT / "anon_ablation_stats.csv", index=False)
    # 3) BPE leakage stats (config level = average over the sampled seeds of each config)
    b = pd.read_csv(OUT / "bpe_leakage_check.csv")
    bc = b.groupby(["config_id", "shift"], as_index=False)[["rerun_trans", "inductive", "diff"]].mean()
    st = []
    for lab, gr, gc in [("all", b, bc)] + [(s, b[b["shift"] == s], bc[bc["shift"] == s]) for s in ("in_domain", "unseen_topic")]:
        for unit, x in [("config", gc), ("run", gr)]:
            r = summarize(x["diff"], unit, lab, len(gr)); r.update(mean_corpus_wide=x.rerun_trans.mean(), mean_train_only=x.inductive.mean()); st.append(r)
    pd.DataFrame(st).to_csv(OUT / "bpe_leakage_stats.csv", index=False)
    # 4) semi-supervised paired stats (config level = mean of 3 seeds)
    s = pd.read_csv(OUT / "semi_supervised_paired.csv")
    sc = s.groupby(["config_id", "N", "shift"], as_index=False)[["self_training", "svm_labeled_only", "diff"]].mean()
    sc.to_csv(OUT / "semi_supervised_config_level.csv", index=False)
    st = []
    groups = [("all", s, sc)] + [(f"N={n}", s[s.N == n], sc[sc.N == n]) for n in (40, 100, 200)] + \
             [(x, s[s["shift"] == x], sc[sc["shift"] == x]) for x in ("in_domain", "unseen_topic")]
    for lab, gr, gc in groups:
        for unit, x in [("config", gc), ("run", gr)]:
            r = summarize(x["diff"], unit, lab, len(gr)); r.update(mean_svm_labeled_only=x.svm_labeled_only.mean(), mean_self_training=x.self_training.mean()); st.append(r)
    pd.DataFrame(st).to_csv(OUT / "semi_supervised_stats.csv", index=False)
    figures(a, bc, sc)


def figures(a, bc, sc):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    figdir = OUT / "figures"; figdir.mkdir(exist_ok=True)
    INK, INK2, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"
    TOPIC = {"persuasive": ("#257de0", "o"), "narrative": ("#f47230", "s"), "source_dependent": ("#00b894", "^")}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

    def strip(ax, groups, title, ylabel, note):
        rng = np.random.default_rng(0)
        for i, (lab, x) in enumerate(groups):
            x = np.asarray(x, float); lo, hi = boot_ci(x)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=22, color=BLUE, alpha=0.35, edgecolors="none", zorder=2)
            ax.errorbar(i + 0.28, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], fmt="o", ms=8, color=INK, lw=2, capsize=4, zorder=3)
            lab_ = f"{x.mean():+.3f}" if abs(x.mean()) >= 0.0005 else "≈0.000"
            ax.annotate(lab_, (i + 0.36, x.mean()), va="center", fontsize=9, color=INK)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
        ax.set_xlim(-0.5, len(groups) - 0.5 + 0.25)
        ax.figure.text(0.01, 0.01, note, fontsize=8, color=INK2)

    fig, ax = plt.subplots(figsize=(7, 4.4))
    strip(ax, [(f"N={n}\n({(sc.N == n).sum()} configs)", sc[sc.N == n]["diff"]) for n in (40, 100, 200)] + [(f"All\n({len(sc)} configs)", sc["diff"])],
          "Self-Training SVM minus labeled-only SVM (paired, seed-averaged per config)", "Paired Macro-F1 difference",
          "Dots: configurations. Black: mean with 95% bootstrap CI. Below 0 = unlabeled data did not help.")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(figdir / "semi_supervised_paired_diff.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.4))
    strip(ax, [(f"In-domain\n({(bc['shift'] == 'in_domain').sum()} configs)", bc[bc["shift"] == "in_domain"]["diff"]),
               (f"Unseen topic\n({(bc['shift'] == 'unseen_topic').sum()} configs)", bc[bc["shift"] == "unseen_topic"]["diff"])],
          "BPE TF-IDF: train-only minus corpus-wide fitting (paired)", "Paired Macro-F1 difference",
          "Dots: configurations (sampled seeds averaged). Black: mean with 95% bootstrap CI.")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(figdir / "bpe_leakage_paired_diff.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    pars = ["supervised_100", "supervised_10", "semi_supervised", "unsupervised"]
    for j, (t, (col, mk)) in enumerate(TOPIC.items()):
        for i, p in enumerate(pars):
            x = a[(a.paradigm == p) & (a.topic == t)]["diff"].values; lo, hi = boot_ci(x); xpos = i + (j - 1) * 0.22
            ax.errorbar(xpos, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], fmt=mk, ms=7, color=col, lw=2, capsize=3,
                        label=t if i == 0 else None)
    ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(pars)
    ax.set_ylabel("Macro-F1 change after removing @ tokens"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("ASAP anonymization-token ablation (word/char TF-IDF, 400 sampled runs)", loc="left", fontsize=11, color=INK)
    for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=9)
    fig.text(0.01, 0.01, "Mean with 95% bootstrap CI per paradigm x genre (run level).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(figdir / "anon_token_ablation.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["anon", "bpe", "semi", "analyze"]); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"anon": lambda: run_anon(a.limit), "bpe": lambda: run_bpe(a.limit), "semi": lambda: run_semi(a.limit), "analyze": analyze}[a.step]()
