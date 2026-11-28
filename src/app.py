"""
Streamlit report: Who Is Exposed to Generative AI?

Run from the project root:
    streamlit run src/app.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai_assistant as ai  # noqa: E402
import analysis as A  # noqa: E402
import data_prep  # noqa: E402
import figures as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

st.set_page_config(page_title="Who Is Exposed to Generative AI?", layout="wide")


# ---------------------------------------------------------------- data/cache
@st.cache_data
def load_data():
    if not (PROC / "occupations_clean.csv").exists():
        data_prep.main()
    df = pd.read_csv(PROC / "occupations_clean.csv", dtype={"group_code": str})
    states = pd.read_csv(PROC / "state_ai_exposure.csv")
    report = json.loads((PROC / "cleaning_report.json").read_text())
    return df, states, report


@st.cache_resource
def stats_results(_df):
    return A.rq1_correlations(_df), A.rq2_group_differences(_df), A.rq3_automation(_df)


@st.cache_resource
def model_results(_df):
    d = _df.copy()
    d["top_quartile"] = (d["ai_exposure"] > d["ai_exposure"].quantile(0.75)).astype(int)
    return {
        "A": A.run_models(d),                                   # all 774 jobs
        "A_matched": A.run_models(d, matched_only=True),        # same jobs as B
        "B": A.run_models(d, with_automation=True),             # + automation prob
        "topq": A.run_models(d, target="top_quartile"),         # sensitivity check
    }


df, states, report = load_data()
rq1, rq2, rq3 = stats_results(df)


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


REPO_URL = "https://github.com/anikasultana-4/ai-jobs-exposure"
REPORT = False  # True when rendering the printable full report


def tbl(d, hide_index=True):
    """Interactive table in the app; static full-width table in the printable report."""
    if REPORT:
        st.table(d.reset_index(drop=True) if hide_index else d)
    else:
        st.dataframe(d, hide_index=hide_index, width="stretch")


def esc(text):
    """Stop Streamlit from reading $...$ as a maths formula."""
    return str(text).replace("$", "\\$")


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def interpret(text):
    st.markdown(f"**Interpretation.** {text}")


# ------------------------------------------------------------------ sections
def section_overview():
    st.header("1. Overview")
    st.markdown(
        "**Research question.** How does exposure to language-model AI (tools like ChatGPT) differ "
        "from earlier estimates of automation risk, and how is it related to salary, education and "
        "type of occupation in the United States?\n\n"
        "- **RQ1:** Is AI exposure correlated with median salary and required education?\n"
        "- **RQ2:** Does average AI exposure differ across major occupational groups?\n"
        "- **RQ3:** Is AI exposure related to earlier automation risk?\n"
        "- **RQ4:** Can salary, education, occupational group and automation risk classify occupations "
        "as having above-average AI exposure?\n\n"
        "This project measures *exposure* to AI, meaning how much the abilities a job needs overlap "
        "with what language models can do. It does not measure whether jobs will disappear."
    )
    st.subheader("Data sources")
    st.markdown(
        "| Source | What it gives | Rows |\n|---|---|---|\n"
        "| [AIOE data, GitHub](https://github.com/AIOE-Data/AIOE) (Felten, Raj & Seamans, 2021, 2023) "
        "| Language-model AI exposure score; 2021 salary; required education | 774 / 831 / 773 |\n"
        "| [Kaggle: Occupation, Salary and Likelihood of Automation]"
        "(https://www.kaggle.com/datasets/andrewmvd/occupation-salary-and-likelihood-of-automation) "
        "(based on Frey & Osborne, 2013) | Automation probability; employment by state; 2016 BLS wages "
        "(used only to fill missing 2021 salaries) | 702 / 820 |"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Occupations", len(df))
    c2.metric("Major groups", df["major_group"].nunique())
    c3.metric("With automation score", int(df["automation_prob"].notna().sum()))
    c4.metric("Above-average AI exposure", int(df["high_ai"].sum()))
    st.subheader("Dataset preview")
    preview_cols = ["soc", "occupation", "major_group", "ai_exposure", "median_salary",
                    "education", "automation_prob", "salary_source"]
    tbl(df[preview_cols].head(10).round(3) if REPORT else df.head(10))
    st.caption("One row per occupation after merging and cleaning. Salaries are in US dollars.")


def section_cleaning():
    st.header("2. Data Cleaning")
    st.markdown(
        f"The four files were joined on the six-digit SOC occupation code. None of the files has "
        f"duplicate codes, so each occupation appears once. Of the 774 occupations in the AI exposure "
        f"file, **{report['matched_rows']['salary']}** matched a 2021 salary, "
        f"**{report['matched_rows']['education']}** matched an education score and "
        f"**{report['matched_rows']['automation']}** matched an automation probability."
    )
    cov = pd.DataFrame({
        "File": ["AI exposure (base)", "2021 salary", "Required education", "Automation probability"],
        "Rows in file": [report["rows_per_file"][k] for k in ["ai_exposure", "salary", "education", "automation"]],
        "Duplicate codes": [report["duplicate_soc_codes"][k] for k in ["ai_exposure", "salary", "education", "automation"]],
        "Matched to the 774 occupations": [774, report["matched_rows"]["salary"],
                                           report["matched_rows"]["education"], report["matched_rows"]["automation"]],
    })
    tbl(cov)

    show(F.missing_values(report))
    st.caption("Figure 1. Missing values per variable before and after cleaning.")
    interpret(
        "107 occupations (14%) had no 2021 median salary and one had no education score. Dropping them "
        "would remove whole groups of jobs. My plan was to fill each gap with the median of the same major "
        "occupational group, but a check showed that salary is **not missing at random**: all physicians and "
        "surgeons were missing, because the Bureau of Labor Statistics hides wages at or above its "
        "\\$208,000 reporting cap. A group median would have given surgeons about \\$76,000. I therefore improved "
        "the plan: (1) where the same occupation has a 2016 BLS median in the Kaggle download, I used it, "
        f"scaled by the typical 2016–2021 wage growth (×{report['wage_growth_2016_2021']:.2f}); occupations "
        "above the cap were set to \\$208,000 (a lower bound); (2) only the few occupations with no 2016 value "
        "received the group median. A flag column marks every filled value, and RQ1 is also run on observed "
        "salaries only. The 89 occupations with "
        "no automation probability were **not** filled in: the 2013 study never scored them (many are "
        "newer job codes, such as Information Security Analysts and Web Developers), so any value would "
        "be invented. They are left out only of the analyses that need automation probability (RQ3 and "
        "Model B)."
    )
    counts = report["salary_imputation_counts"]
    tbl(pd.DataFrame({"How the missing salary was filled": list(counts),
                      "Occupations": list(counts.values())}))
    if REPORT:
        st.markdown("Examples of occupations without an automation probability: "
                    + ", ".join(report["unmatched_automation_examples"]) + ".")
    else:
        with st.expander("Occupations without an automation probability (examples)"):
            st.write(report["unmatched_automation_examples"])

    st.subheader("Outliers")
    show(F.salary_boxplot(df))
    st.caption("Figure 2. Box plots of median salary on the raw scale and the log scale.")
    out = df[df["salary_outlier"] == 1].sort_values("median_salary", ascending=False)
    interpret(
        f"Using the 1.5×IQR rule, {len(out)} occupations earn more than "
        f"\\${report['salary_outlier_fence']:,.0f}. They are real wages (e.g. "
        f"{', '.join(out['occupation'].head(3))}), not errors, so they are kept. Salary is strongly "
        "right-skewed, so the log of salary is used for the Pearson correlation and the models; on the "
        "log scale the distribution is much more symmetric."
    )
    tbl(out[["occupation", "major_group", "median_salary", "salary_source"]].round(0))


def section_eda():
    st.header("3. Exploratory Data Analysis")
    st.subheader("Descriptive statistics")
    desc = df[["ai_exposure", "median_salary", "education", "automation_prob"]].describe().T
    desc.index = ["AI exposure", "Median salary (US$)", "Education score", "Automation probability"]
    tbl(desc.round(2), hide_index=False)

    show(F.ai_distribution(df))
    st.caption("Figure 3. Histogram of the AI exposure score with a density curve.")
    interpret(
        f"The score is standardized (mean {df['ai_exposure'].mean():.2f}, SD {df['ai_exposure'].std():.2f}). "
        f"The distribution is wide and slightly bimodal: there is a cluster of physical jobs with low "
        f"exposure and a cluster of office and professional jobs with high exposure. "
        f"{df['high_ai'].sum()} occupations ({df['high_ai'].mean():.0%}) are above the average."
    )

    st.subheader("Group-by aggregation: AI exposure by major occupational group")
    summ = rq2["summary"]
    tbl(summ.round(2).rename(columns={"count": "n", "mean": "mean exposure",
                                      "median": "median exposure", "std": "SD"}), hide_index=False)
    show(F.group_means(summ))
    st.caption("Figure 4. Mean AI exposure per major group; blue = above average, orange = below.")
    top, bottom = summ.index[0], summ.index[-1]
    interpret(
        f"Exposure is highest in **{top}** (mean {summ['mean'].iloc[0]:.2f}) and lowest in **{bottom}** "
        f"(mean {summ['mean'].iloc[-1]:.2f}). Knowledge and office work (legal, education, business, "
        "management, computer jobs) sits above average, while physical work (construction, cleaning, "
        "farming, repair, production) sits well below. Group sizes vary from "
        f"{int(summ['count'].min())} to {int(summ['count'].max())} occupations, which matters for the choice of test in RQ2."
    )

    show(F.correlation_heatmap(df))
    st.caption("Figure 5. Spearman correlations between the main numeric variables.")
    interpret(
        "AI exposure is strongly positively related to education and moderately to salary, and "
        "negatively related to the older automation probability. Education and salary are also strongly "
        "related to each other, so their separate effects should not be over-interpreted."
    )


def section_stats():
    st.header("4. Statistical Analysis and Hypothesis Testing")
    st.markdown("All tests use a significance level of α = 0.05.")

    st.subheader("RQ1: AI exposure, salary and education")
    s, so, e = rq1["salary_pearson"], rq1["salary_pearson_observed_only"], rq1["education_spearman"]
    st.markdown(
        "- **H₀:** There is no correlation between AI exposure and salary (or education).\n"
        "- **Why these tests:** both variables are numeric. Pearson's r is used with **log** salary because "
        "salary is skewed; Spearman's ρ is used for education because it is a ranked scale.\n"
        f"- **Salary (Pearson, log salary):** r = {s['r']:.3f}, 95% CI [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}], "
        f"p {fmt_p(s['p'])}, n = {s['n']}.\n"
        f"- **Salary, observed values only (check on imputation):** r = {so['r']:.3f}, p {fmt_p(so['p'])}, n = {so['n']}.\n"
        f"- **Education (Spearman):** ρ = {e['r']:.3f}, p {fmt_p(e['p'])}, n = {e['n']}."
    )
    show(F.scatter_salary(df))
    st.caption("Figure 6. AI exposure against median salary (log scale). Crosses mark imputed salaries.")
    interpret(
        f"We reject H₀ for both variables. Higher-paid occupations tend to have higher AI exposure "
        f"(a moderate relationship, r ≈ {s['r']:.2f}), and the result is almost identical when imputed "
        f"salaries are removed, so the imputation did not create the pattern. The link with education is "
        f"stronger (ρ ≈ {e['r']:.2f}): jobs that need more schooling rely more on the reading, writing and "
        "reasoning abilities that language models can perform. This is an association, not a cause."
    )

    st.subheader("RQ2: Differences across major occupational groups")
    st.markdown(
        "- **H₀:** Mean AI exposure is the same in all 22 major occupational groups.\n"
        f"- **Assumption check:** Levene's test p {fmt_p(rq2['levene_p'])}, so the group variances are "
        "**not** equal, and group sizes are very unequal. Standard ANOVA assumes equal variances, so "
        "**Welch's ANOVA** is used instead, with the **Games-Howell** post-hoc test (also designed for "
        "unequal variances) to find which pairs differ. Kruskal-Wallis is a non-parametric robustness check.\n"
        f"- **Welch's ANOVA:** F({rq2['welch_df1']}, {rq2['welch_df2']:.1f}) = {rq2['welch_F']:.1f}, "
        f"p {fmt_p(rq2['welch_p'])}, n = {rq2['n']}.\n"
        f"- **Effect size:** η² = {rq2['eta_sq']:.2f} (between-group sum of squares ÷ total sum of squares; "
        "a descriptive measure of how much of the variation is explained by group).\n"
        f"- **Kruskal-Wallis:** H = {rq2['kruskal_H']:.1f}, p {fmt_p(rq2['kruskal_p'])}.\n"
        f"- **Games-Howell:** {rq2['n_sig_pairs']} of {rq2['n_pairs']} group pairs differ significantly."
    )
    gh = rq2["games_howell"].copy()
    gh["significant"] = gh["p_adj"] < A.ALPHA
    if REPORT:
        ns = gh[~gh["significant"]].head(8)
        st.markdown("Examples of group pairs that do **not** differ significantly (Games-Howell):")
        tbl(ns[["group_a", "group_b", "mean_diff", "p_adj"]].round(3))
    else:
        with st.expander("Games-Howell pairwise comparisons (all pairs)"):
            st.dataframe(gh.round(4), hide_index=True, width="stretch")
    interpret(
        f"We reject H₀: average AI exposure clearly differs between types of work. The effect is very "
        f"large: group membership alone explains about {rq2['eta_sq']:.0%} of the variation in exposure. "
        "Games-Howell shows that most pairs of groups differ; the non-significant pairs are mainly groups "
        "with similar kinds of work (for example, two groups of physical or manual jobs). The Kruskal-Wallis "
        "test gives the same conclusion, so the result does not depend on the normality assumption."
    )

    st.subheader("RQ3: AI exposure and earlier automation risk")
    sp = rq3["spearman"]
    st.markdown(
        "- **H₀:** AI exposure and automation probability are not associated (independent).\n"
        "- **Why these tests:** Spearman's ρ measures a monotonic relationship between two scores. For the "
        "chi-square test of independence, both scores are split into two categories (AI exposure above 0 "
        "= above average; automation probability above 0.5, the midpoint of the scale). The 0.5 cut-off is "
        "a simple convention for this comparison, not a line between safe and unsafe jobs. All expected "
        f"counts are above 5 (smallest = {rq3['min_expected']:.0f}), so the chi-square test is valid.\n"
        f"- **Spearman:** ρ = {sp['r']:.3f}, p {fmt_p(sp['p'])}, n = {sp['n']}.\n"
        f"- **Chi-square:** χ²({rq3['dof']}) = {rq3['chi2']:.1f}, p {fmt_p(rq3['p'])}, "
        f"Cramér's V = {rq3['cramers_v']:.2f}, n = {rq3['n']}."
    )
    c1, c2 = st.columns(2)
    with c1:
        show(F.scatter_automation(df))
        st.caption("Figure 7. AI exposure against the 2013 automation probability.")
    with c2:
        show(F.quadrant_counts(rq3["table"]))
        st.caption("Figure 8. Number of occupations in each combination of categories.")
    t = rq3["table"]
    both = int(t.loc["Above-average AI exposure", "High automation risk (>0.5)"])
    hi_auto = int(t["High automation risk (>0.5)"].sum())
    interpret(
        f"We reject H₀. The two measures are related, but in the **opposite** direction (ρ ≈ {sp['r']:.2f}, "
        f"a moderate association, Cramér's V ≈ {rq3['cramers_v']:.2f}). Occupations that the 2013 study saw "
        "as easy to automate (routine, physical or clerical work) tend to have *low* language-model "
        f"exposure, and the reverse. Only {both} of the {hi_auto} high-automation-risk occupations also have "
        "above-average AI exposure. In other words, generative AI mainly touches a different set of jobs "
        "than earlier automation did."
    )
    st.markdown(
        f"**Sensitivity check on the threshold.** Splitting continuous scores loses information, and the result "
        f"could depend on the cut-off. Frey & Osborne themselves label probabilities above 0.7 as high risk, so the "
        f"test was repeated with 0.7: χ²(1) = {rq3['chi2_07']:.1f}, p {fmt_p(rq3['p_07'])}, Cramér's V = "
        f"{rq3['cramers_v_07']:.2f}. The association stays significant and in the same direction, so the "
        "conclusion does not depend on the 0.5 threshold. The Spearman correlation, which uses the full "
        "continuous scores, confirms it."
    )


def _model_block(run, title, suffix):
    st.markdown(f"**{title}** — n = {run['n']} occupations (train {run['n_train']}, test {run['n_test']}); "
                f"features: {', '.join(run['features'])}. Majority-class share = {run['majority_share']:.1%}.")
    tbl(A.results_table(run))


def section_ml():
    st.header("5. Machine Learning")
    with st.spinner("Training models (first load takes about a minute)..."):
        M = model_results(df)
    st.markdown(
        "**Task:** classify each occupation as having above-average AI exposure (score > 0) or not. "
        "**Models:** Logistic Regression (baseline: simple and interpretable) and Random Forest (advanced: "
        "captures non-linear effects and interactions). Both are compared with a majority-class "
        "classifier that always predicts the larger class.\n\n"
        "**Method:** stratified 80/20 train-test split; 5-fold stratified cross-validation on the training "
        "set (mean ± SD shown); Random Forest tuned with a grid search over the number of trees, maximum "
        "depth and minimum leaf size. Median imputation, scaling and one-hot encoding are inside a "
        "scikit-learn Pipeline, so they are fitted only on training folds (no data leakage). The test set "
        "is used once, for the final evaluation."
    )
    st.subheader("Model set A: salary, education and major group (all occupations)")
    _model_block(M["A"], "Model set A", "")
    if M["A"]["best_rf_params"]:
        st.caption(f"Best Random Forest settings from the grid search: {M['A']['best_rf_params']}")
    res = M["A"]["results"]
    c1, c2 = st.columns(2)
    with c1:
        show(F.confusion_matrices(res))
        st.caption("Figure 9. Confusion matrices on the test set (Model set A).")
    with c2:
        show(F.roc_curves(res))
        st.caption("Figure 10. ROC curves on the test set (Model set A).")
    lr, rf = res[1], res[2]
    interpret(
        f"Both models are far better than the majority-class reference "
        f"(accuracy {res[0]['test_accuracy']:.0%}, ROC-AUC 0.50). Logistic Regression reaches a cross-validated "
        f"accuracy of {lr['cv_accuracy_mean']:.0%} and ROC-AUC of {lr['cv_auc_mean']:.2f}; Random Forest reaches "
        f"{rf['cv_accuracy_mean']:.0%} and {rf['cv_auc_mean']:.2f}. The difference is smaller than the "
        "variation between folds, so the more complex model does **not** clearly beat the simple one. "
        "The relationship between these features and AI exposure is close to linear, so the interpretable "
        "baseline is a good choice. Most errors are borderline occupations with scores close to 0."
    )
    imp = A.feature_importance(rf["pipe"])
    coef = A.logistic_coefficients(lr["pipe"])
    c1, c2 = st.columns(2)
    with c1:
        show(F.importance_bar(imp))
        st.caption("Figure 11. Random Forest feature importance (Model set A).")
    with c2:
        st.markdown("**Logistic Regression coefficients** (standardized features)")
        if REPORT:
            c = coef.round(2)
            tbl(pd.concat([c.head(5), c.tail(5)]).rename("coefficient").to_frame(), hide_index=False)
            st.caption("Five most negative and five most positive coefficients.")
        else:
            st.dataframe(coef.round(2).rename("coefficient").to_frame(), width="stretch", height=340)
    interpret(
        f"Required education is the most important feature ({imp.index[0]} has the highest importance), "
        "followed by salary and a few occupational groups. This matches RQ1 and RQ2. Because education and "
        "salary are correlated, importance is shared between them and should not be read as a causal effect."
    )

    st.subheader("Model set B: adding the 2013 automation probability")
    _model_block(M["A_matched"], "Model set A on the same matched occupations", "")
    _model_block(M["B"], "Model set B (with automation probability)", "")
    a_auc = M["A_matched"]["results"][1]["cv_auc_mean"]
    b_auc = M["B"]["results"][1]["cv_auc_mean"]
    interpret(
        f"To compare fairly, both feature sets are trained on the same {M['B']['n']} matched occupations. "
        f"Adding automation probability changes the Logistic Regression cross-validated ROC-AUC from "
        f"{a_auc:.3f} to {b_auc:.3f}, a small difference compared with the fold-to-fold variation. "
        "Automation risk adds little information beyond education, salary and group."
    )

    st.subheader("Sensitivity check: stricter threshold (top 25% of exposure)")
    _model_block(M["topq"], "Top-quartile target", "")
    tq = M["topq"]["results"]
    interpret(
        f"With the stricter label only {M['topq']['positive_share']:.0%} of occupations are positive, so the "
        f"majority-class reference already scores {M['topq']['majority_share']:.0%} accuracy. Accuracy is "
        "therefore less informative here; ROC-AUC stays high "
        f"(Logistic Regression {tq[1]['cv_auc_mean']:.2f}, Random Forest {tq[2]['cv_auc_mean']:.2f}) but "
        "recall drops, meaning the most exposed jobs are harder to pick out exactly. The main conclusions "
        "do not depend on the choice of threshold."
    )


def section_states():
    st.header("Optional extension: AI exposure by state")
    if not REPORT:  # the interactive map does not print well; the bar chart shows the same values
        st.plotly_chart(F.state_map(states), width="stretch")
        st.caption("Figure 12. Employment-weighted mean AI exposure of each state's workforce "
                   "(employment counts from the Kaggle file).")
    show(F.state_bars(states))
    st.caption("Figure 13. The same values as a ranked bar chart.")
    interpret(
        f"The District of Columbia ({states.iloc[0]['ai_exposure_weighted']:.2f}) and states such as "
        f"{states.iloc[1]['state']} and {states.iloc[2]['state']} have the most AI-exposed workforces, "
        "reflecting many government, professional and office jobs. States with more manufacturing, "
        f"tourism or resource jobs, such as {states.iloc[-1]['state']} and {states.iloc[-2]['state']}, are "
        "least exposed. Differences between states are much smaller than between occupations."
    )


def section_ai():
    st.header("6. AI-Assisted Analysis (Gemini via LangChain)")
    secrets = {}
    try:
        secrets = dict(st.secrets)
    except Exception:
        pass
    key, model = ai.get_settings(secrets)

    contexts = {
        "Missing salary values": (
            "Salary missing for 107 of 774 occupations (14%). Missing counts by major group: "
            + df[df["median_salary_k_imputed"] == 1]["major_group"].value_counts().to_dict().__repr__()
            + f". Median salary overall ${df['median_salary'].median():,.0f}.",
            "How should I handle the missing salary values: drop the rows, use the overall median, use the "
            "median of the occupation's major group, or another method? What are the risks?"),
        "Salary missing not at random (follow-up)": (
            "After choosing group-median imputation, I found that all physicians and surgeons (e.g. Surgeons, "
            "Anesthesiologists, Psychiatrists) have no 2021 salary. In the 2016 BLS file their wages are marked "
            "'#', which BLS uses for wages at or above its $208,000 reporting cap. The group median would give "
            "them about $76,400. The Kaggle download also has 2016 BLS medians for 102 of the 107 occupations "
            "with a missing 2021 salary; the typical 2016-2021 wage growth among matched jobs is x1.135.",
            "Is it better to fill the missing 2021 salaries with the 2016 median times wage growth, setting "
            "jobs above the cap to $208,000, and use the group median only for the rest? What are the risks?"),
        "Salary outliers": (
            f"IQR upper fence ${report['salary_outlier_fence']:,.0f}; {report['salary_outliers']} occupations "
            f"above it, e.g. {', '.join(df[df['salary_outlier'] == 1]['occupation'].head(5))}. "
            f"Skewness of salary: {df['median_salary'].skew():.2f}; of log salary: {df['log_median_salary'].skew():.2f}.",
            "Should I remove these salary outliers, cap them, or keep them and transform salary? Why?"),
        "Choice of test for RQ2": (
            f"Comparing AI exposure across 22 major groups; group sizes from {int(rq2['summary']['count'].min())} "
            f"to {int(rq2['summary']['count'].max())}; group SDs from {rq2['summary']['std'].min():.2f} to "
            f"{rq2['summary']['std'].max():.2f}; Levene's test p = {rq2['levene_p']:.2e}.",
            "Which test should I use to compare the group means, and which post-hoc test should follow it?"),
        "Chi-square threshold (RQ3)": (
            f"Contingency table (n = {rq3['n']}): {rq3['table'].to_dict()}. AI exposure split at 0 (its mean); "
            "automation probability split at 0.5.",
            "Is splitting the automation probability at 0.5 reasonable for a chi-square test? What should I "
            "say about this choice in my report?"),
        "Model choice and tuning": (
            "Binary target: above-average AI exposure; 774 rows, 47% positive. Features: log salary, "
            "education, major group (22 categories), optionally automation probability (missing for 89 rows).",
            "Which Random Forest hyperparameters should I tune for this small dataset, and how should I "
            "avoid overfitting and data leakage?"),
        "Interpreting the results": (
            f"RQ1: r(AI, log salary) = {rq1['salary_pearson']['r']:.2f}; rho(AI, education) = "
            f"{rq1['education_spearman']['r']:.2f}. RQ2: Welch F = {rq2['welch_F']:.1f}, eta^2 = {rq2['eta_sq']:.2f}. "
            f"RQ3: rho(AI, automation) = {rq3['spearman']['r']:.2f}, Cramer's V = {rq3['cramers_v']:.2f}.",
            "Explain these results for a non-technical reader in 4-5 sentences, without claiming causation "
            "or job loss."),
        "Free question": ("(add any context you want)", ""),
    }

    st.markdown(
        "Each important decision in this project was discussed with Gemini through a LangChain pipeline "
        "(prompt template → Gemini chat model → text output). The data context is added to the prompt "
        "automatically. After reading each answer, I decided whether to **accept**, **modify** or "
        "**reject** the suggestion and recorded why in the decision log below."
    )
    if REPORT:
        _ai_log_full()
        return
    if not key:
        st.warning("No API key found. Add GOOGLE_API_KEY to .streamlit/secrets.toml to use the assistant "
                   "(see README). The decision log below still works.")
    st.caption(f"Model: {model}")

    step = st.selectbox("Analysis decision", list(contexts))
    ctx_default, q_default = contexts[step]
    context = st.text_area("Context sent to the AI (from my data)", ctx_default, height=110, key=f"ctx_{step}")
    question = st.text_area("My prompt", q_default, height=90, key=f"q_{step}")

    if st.button("Ask Gemini", disabled=not key, type="primary"):
        try:
            with st.spinner("Waiting for Gemini..."):
                chain = ai.build_chain(key, model)
                st.session_state["last"] = {"step": step, "prompt": ai.full_prompt_text(step, context, question),
                                            "response": ai.ask(chain, step, context, question)}
        except Exception as e:  # show API errors instead of crashing the app
            st.error(f"The API call failed: {e}")

    last = st.session_state.get("last")
    if last and last["step"] == step:
        st.markdown("**Gemini's answer:**")
        st.info(last["response"].replace("$", "\\$"))
        with st.form("decision"):
            decision = st.radio("My decision", ["Accepted", "Modified", "Rejected"], horizontal=True)
            why = st.text_area("Justification (what I checked and why I decided this)")
            if st.form_submit_button("Save to AI decision log"):
                if not why.strip():
                    st.error("Please write a justification first.")
                else:
                    ai.save_entry(step, model, last["prompt"], last["response"], decision, why.strip())
                    st.success("Saved to ai_log.csv")

    st.subheader("AI decision log")
    log = ai.load_log()
    if log.empty:
        st.write("No entries yet.")
    else:
        for _, r in log.iterrows():
            with st.expander(f"{r['timestamp']} · {r['step']} · {r['decision']}"):
                _log_entry(r)


def _log_entry(r):
    prompt = esc(r["prompt"]).replace("\n", "  \n")
    st.markdown(f"**Prompt sent to Gemini**  \n{prompt}")
    st.markdown("**Gemini's response**")
    st.info(esc(r["ai_response"]))
    st.markdown(f"**My decision: {r['decision']}**  \n**Justification:** " + esc(r["justification"]))


def _ai_log_full():
    """Printable version: every log entry written out in full."""
    log = ai.load_log()
    st.subheader(f"AI decision log ({len(log)} decisions)")
    if not log.empty:
        st.markdown("Summary: " + ", ".join(f"{k} {v}" for k, v in log["decision"].value_counts().items()) + ".")
    for i, (_, r) in enumerate(log.iterrows(), 1):
        st.markdown(f"#### Decision {i}: {r['step']} ({r['timestamp']})")
        _log_entry(r)


def section_conclusions():
    st.header("7. Conclusions")
    s, e, sp = rq1["salary_pearson"], rq1["education_spearman"], rq3["spearman"]
    st.markdown(
        f"1. **Who is exposed?** Language-model AI exposure is highest in jobs that need more education "
        f"(ρ = {e['r']:.2f}) and pay more (r = {s['r']:.2f}). Legal, education, business and management "
        "occupations are the most exposed; construction, cleaning, farming and repair the least.\n"
        f"2. **Type of work matters most.** Major occupational group explains about {rq2['eta_sq']:.0%} of the "
        "variation in exposure (Welch's ANOVA, p < 0.001).\n"
        f"3. **A different pattern from earlier automation.** AI exposure is negatively related to the 2013 "
        f"automation probability (ρ = {sp['r']:.2f}). Jobs that earlier research judged likely to be automated are mainly "
        "routine and physical; the jobs most exposed to generative AI are mainly knowledge and office jobs. Only about 100 occupations "
        "score high on both.\n"
        "4. **Prediction.** A simple Logistic Regression classifies above-average exposure with about 88% "
        "accuracy; Random Forest does not clearly improve on it.\n\n"
        "**Answer to the main question:** generative AI exposure follows almost the opposite pattern to "
        "earlier automation risk. It is concentrated in higher-paid, more educated occupations.\n\n"
        "**Changes from the proposal.** (1) The proposal planned to fill missing salaries with the major-group "
        "median. During cleaning I found that salary is missing not at random (physicians and surgeons are "
        "above the BLS reporting cap), so I used 2016 BLS wages from the same Kaggle download first and the "
        "group median only as a last step (see Data Cleaning and AI decision 7). (2) I added robustness checks "
        "that were not in the proposal: Kruskal-Wallis for RQ2, a 0.7 threshold for the chi-square test in RQ3, "
        "and a top-quartile target for the models. (3) The optional state-level analysis was completed. "
        "All other parts follow the proposal.\n\n"
        "**Limitations.** Exposure measures what AI *could* do, not actual adoption or job losses; high "
        "exposure may mean AI helps workers rather than replaces them. The sources come from different years "
        "(2013, 2021, 2023) and 89 occupations could not be matched to the automation data. Salaries were "
        "imputed for 14% of occupations, using 2016 BLS wages where available; nine physician and surgeon "
        "occupations above the BLS reporting cap were set to \\$208,000, which is a lower bound (results were "
        "checked without imputed values). All results are associations "
        "between occupations, not causal effects."
    )


SECTIONS = {
    "1. Overview": section_overview,
    "2. Data Cleaning": section_cleaning,
    "3. Exploratory Analysis": section_eda,
    "4. Statistical Tests": section_stats,
    "5. Machine Learning": section_ml,
    "6. AI-Assisted Analysis": section_ai,
    "7. Conclusions": section_conclusions,
    "Extra: State Map": section_states,
}

st.sidebar.title("Who Is Exposed to Generative AI?")
st.sidebar.caption("Comparing language-model AI exposure and earlier automation risk across US occupations")
choice = st.sidebar.radio("Section", list(SECTIONS) + ["Full report (for PDF export)"])
st.sidebar.caption("PDF: open 'Full report', wait for it to load, then press Ctrl + P → Save as PDF "
                   "(tick 'Background graphics').")
st.markdown("<style>@media print { section[data-testid='stSidebar'], header, "
            "[data-testid='stToolbar'] { display: none !important; } }</style>", unsafe_allow_html=True)
if choice == "Full report (for PDF export)":
    REPORT = True
    st.title("Who Is Exposed to Generative AI?")
    st.caption("Comparing language-model AI exposure and earlier automation risk across US occupations")
    for name, fn in SECTIONS.items():
        fn()
        st.divider()
    st.header("Code Repository")
    st.markdown(f"All source code, data, figures and the AI decision log are available on GitHub:  \n"
                f"**[{REPO_URL}]({REPO_URL})**  \n"
                "Instructions for running the app are in the README.")
else:
    SECTIONS[choice]()
