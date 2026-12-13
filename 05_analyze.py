from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from xgboost import XGBRegressor
import shap

RESULTS_PATH = Path("results/results.csv")
OUT_DIR = Path("results")


def main():
    df = pd.read_csv(RESULTS_PATH).dropna(subset=["macro_f1"])

    # 1. Aggregate across seeds to avoid pseudoreplication in OLS ANOVA
    config_cols = [
        "paradigm", "classifier", "data_quantity", "feature_rep",
        "topic", "topic_shift", "company", "version", "size_tier",
    ]
    df_cfg = (
        df.groupby(config_cols, as_index=False)["macro_f1"]
        .mean()
    )

    main_factors = [
        "paradigm", "data_quantity", "feature_rep", "topic",
        "topic_shift", "company", "version", "size_tier",
    ]
    active_factors = [f for f in main_factors if df_cfg[f].nunique() > 1]
    terms = [f"C({f})" for f in active_factors]

    if "paradigm" in active_factors and "data_quantity" in active_factors:
        terms.append("C(paradigm):C(data_quantity)")
    if "feature_rep" in active_factors and "topic_shift" in active_factors:
        terms.append("C(feature_rep):C(topic_shift)")

    formula = "macro_f1 ~ " + " + ".join(terms)
    ols_model = smf.ols(formula, data=df_cfg).fit()
    anova_tbl = anova_lm(ols_model, typ=2)


    ss_res = anova_tbl.loc["Residual", "sum_sq"]
    anova_tbl["partial_eta_sq"] = anova_tbl["sum_sq"] / (anova_tbl["sum_sq"] + ss_res)

    anova_tbl.loc["Residual", "partial_eta_sq"] = float("nan")
    anova_tbl = anova_tbl.sort_values("partial_eta_sq", ascending=False)
    anova_tbl.to_csv(OUT_DIR / "anova_table.csv")
    print("\n=== Top Factors by Partial Eta-Squared ===")
    print(anova_tbl[["F", "PR(>F)", "partial_eta_sq"]].head(10))

    # 2. Meta-Model (XGBoost + SHAP) to rank all independent variables
    factor_cols = [
        "paradigm", "classifier", "data_quantity", "feature_rep",
        "topic", "topic_shift", "company", "version", "size_tier",
    ]
    X_meta = pd.get_dummies(df[factor_cols], drop_first=False)
    y_meta = df["macro_f1"]

    meta_xgb = XGBRegressor(n_estimators=200, max_depth=5, random_state=42).fit(X_meta, y_meta)
    explainer = shap.TreeExplainer(meta_xgb)
    shap_values = explainer(X_meta)

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("SHAP Impact of Experimental Factors on Macro-F1")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_importance.png", dpi=300)
    plt.close()

    # 3. Faceted Interaction Plot: Data Quantity x Paradigm x Feature Rep
    g = sns.relplot(
        data=df,
        x="data_quantity",
        y="macro_f1",
        hue="paradigm",
        col="feature_rep",
        row="topic_shift",
        kind="line",
        marker="o",
        height=3.2,
        aspect=1.1,
    )
    g.set_titles(col_template="{col_name}", row_template="{row_name}")
    g.set_axis_labels("Training Essays / Class", "Macro-F1")
    g.savefig(OUT_DIR / "interaction_plot.png", dpi=300)
    plt.close()

    print(f"\nSaved anova_table.csv, shap_importance.png, and interaction_plot.png to {OUT_DIR}/.")


if __name__ == "__main__":
    main()