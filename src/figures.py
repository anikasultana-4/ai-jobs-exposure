"""
All charts used in the app and the report. Each function returns a matplotlib
figure and also saves it as a PNG in figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
BLUE, ORANGE, GREY = "#2f6db3", "#e07b39", "#8a8f98"
sns.set_theme(style="whitegrid", font_scale=0.95)


def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def missing_values(report):
    before = report["missing_before_cleaning"]
    after = report["missing_after_cleaning"]
    labels = {"median_salary_k": "Median salary", "mean_salary_k": "Mean salary",
              "education": "Education", "automation_prob": "Automation probability"}
    rows = [(labels[k], before.get(k, 0), after.get(k, 0)) for k in labels]
    d = pd.DataFrame(rows, columns=["Variable", "Before cleaning", "After cleaning"]).set_index("Variable")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    d.plot.barh(ax=ax, color=[ORANGE, BLUE])
    ax.set_xlabel("Number of occupations with a missing value")
    ax.set_ylabel("")
    ax.set_title("Missing values before and after cleaning (n = 774 occupations)")
    for c in ax.containers:
        ax.bar_label(c, padding=2, fontsize=8)
    return _save(fig, "01_missing_values")


def ai_distribution(df):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.histplot(df["ai_exposure"], bins=30, kde=True, color=BLUE, ax=ax)
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.text(0.05, ax.get_ylim()[1] * 0.92, "average (0)", fontsize=8)
    ax.set_xlabel("Language-model AI exposure score (standardized)")
    ax.set_ylabel("Number of occupations")
    ax.set_title("Distribution of AI exposure across 774 occupations")
    return _save(fig, "02_ai_distribution")


def salary_boxplot(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    sns.boxplot(x=df["median_salary"] / 1000, ax=axes[0], color=BLUE)
    axes[0].set_xlabel("Median annual salary (US$ thousands)")
    axes[0].set_title("Salary: raw scale")
    sns.boxplot(x=df["log_median_salary"], ax=axes[1], color=ORANGE)
    axes[1].set_xlabel("log(median salary)")
    axes[1].set_title("Salary: log scale")
    fig.suptitle("Salary outliers before and after the log transformation", y=1.02)
    return _save(fig, "03_salary_boxplot")


def group_means(summary):
    s = summary.sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    colors = [BLUE if m > 0 else ORANGE for m in s["mean"]]
    labels = [f"{g} (n={int(n)})" for g, n in zip(s.index, s["count"])]
    ax.barh(labels, s["mean"], xerr=s["std"] / np.sqrt(s["count"]), color=colors, capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Mean AI exposure score (error bars = standard error)")
    ax.set_title("Average AI exposure by major occupational group")
    return _save(fig, "04_group_means")


def correlation_heatmap(df):
    cols = {"ai_exposure": "AI exposure", "log_median_salary": "log salary",
            "education": "Education", "automation_prob": "Automation prob."}
    c = df[list(cols)].rename(columns=cols).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(c, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title("Spearman correlations between the main variables")
    return _save(fig, "05_correlation_heatmap")


def scatter_salary(df):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    obs = df[df["median_salary_k_imputed"] == 0]
    imp = df[df["median_salary_k_imputed"] == 1]
    ax.scatter(obs["median_salary"] / 1000, obs["ai_exposure"], s=12, alpha=0.5, color=BLUE, label="Observed salary")
    ax.scatter(imp["median_salary"] / 1000, imp["ai_exposure"], s=14, alpha=0.7, color=ORANGE,
               marker="x", label="Imputed salary")
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v in (30, 50, 70, 150) else ""))
    m, b = np.polyfit(df["log_median_salary"], df["ai_exposure"], 1)
    xs = np.linspace(df["log_median_salary"].min(), df["log_median_salary"].max(), 50)
    ax.plot(np.exp(xs) / 1000, m * xs + b, color="black", lw=1.2, label="Linear fit (log salary)")
    ax.set_xlabel("Median annual salary (US$ thousands, log scale)")
    ax.set_ylabel("AI exposure score")
    ax.set_title("Higher-paid occupations tend to be more exposed to AI")
    ax.legend(fontsize=8)
    return _save(fig, "06_scatter_salary")


def scatter_automation(df):
    sub = df.dropna(subset=["automation_prob"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(sub["automation_prob"], sub["ai_exposure"], s=12, alpha=0.5, color=BLUE)
    ax.axhline(0, color=GREY, ls="--", lw=1)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_xlabel("Automation probability (Frey & Osborne, 2013)")
    ax.set_ylabel("AI exposure score (Felten et al., 2023)")
    ax.set_title(f"AI exposure vs. earlier automation risk (n = {len(sub)})")
    for x, y, t in [(0.03, 1.8, "High AI,\nlow automation"), (0.78, 1.8, "Exposed\nto both"),
                    (0.03, -1.8, "Low on both"), (0.78, -1.8, "Low AI,\nhigh automation")]:
        ax.text(x, y, t, fontsize=8, color=GREY, va="center")
    return _save(fig, "07_scatter_automation")


def quadrant_counts(table):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Occupations by AI exposure and automation risk")
    return _save(fig, "08_quadrant_counts")


def state_map(state_df):
    import plotly.express as px
    abbrev = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
              "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
              "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
              "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
              "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
              "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
              "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
              "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
              "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
              "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
              "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY"}
    d = state_df.assign(code=state_df["state"].map(abbrev))
    return px.choropleth(d, locations="code", locationmode="USA-states", color="ai_exposure_weighted",
                         scope="usa", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                         hover_name="state", labels={"ai_exposure_weighted": "Weighted AI exposure"},
                         title="Employment-weighted AI exposure by state")


def state_bars(state_df):
    s = state_df.sort_values("ai_exposure_weighted")
    fig, ax = plt.subplots(figsize=(7, 9))
    colors = [BLUE if v > 0 else ORANGE for v in s["ai_exposure_weighted"]]
    ax.barh(s["state"], s["ai_exposure_weighted"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Employment-weighted mean AI exposure")
    ax.set_title("AI exposure of each state's workforce")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, "11_state_exposure")


def confusion_matrices(results, suffix=""):
    models = [r for r in results if not r["name"].startswith("Majority")]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.5))
    for ax, r in zip(np.atleast_1d(axes), models):
        sns.heatmap(r["confusion"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Below avg", "Above avg"], yticklabels=["Below avg", "Above avg"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(r["name"].split(" (")[0])
    fig.suptitle("Confusion matrices on the held-out test set", y=1.03)
    return _save(fig, f"09_confusion{suffix}")


def roc_curves(results, suffix=""):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for r, c in zip(results, [GREY, ORANGE, BLUE]):
        fpr, tpr, _ = r["roc"]
        ax.plot(fpr, tpr, color=c, label=f"{r['name'].split(' (')[0]} (AUC = {r['test_auc']:.2f})")
    ax.plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, f"10_roc{suffix}")


def importance_bar(imp, top=12):
    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(s.index, s.values, color=BLUE)
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Random Forest: most important features")
    return _save(fig, "12_feature_importance")
