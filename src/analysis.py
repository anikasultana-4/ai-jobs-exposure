"""
Statistical tests and machine learning models.

Every function returns plain Python results so they can be shown in the
Streamlit app and in the report.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ALPHA = 0.05
SEED = 42


# ---------------------------------------------------------------- statistics
def correlation_test(x, y, method="pearson"):
    """Correlation with p-value, n and (for Pearson) a 95% confidence interval."""
    mask = x.notna() & y.notna()
    x, y = x[mask], y[mask]
    if method == "pearson":
        res = stats.pearsonr(x, y)
        ci = res.confidence_interval(0.95)
        ci = (float(ci.low), float(ci.high))
    else:
        res = stats.spearmanr(x, y)
        ci = None
    return {"method": method, "r": float(res.statistic), "p": float(res.pvalue),
            "n": int(mask.sum()), "ci": ci}


def rq1_correlations(df):
    """RQ1: AI exposure vs. salary (Pearson on log salary) and education (Spearman).
    Run on all rows (imputed salaries included) and, as a check, on observed salaries only."""
    observed = df[df["median_salary_k_imputed"] == 0]
    return {
        "salary_pearson": correlation_test(df["ai_exposure"], df["log_median_salary"], "pearson"),
        "salary_pearson_observed_only": correlation_test(observed["ai_exposure"],
                                                         observed["log_median_salary"], "pearson"),
        "salary_spearman": correlation_test(df["ai_exposure"], df["median_salary"], "spearman"),
        "education_spearman": correlation_test(df["ai_exposure"], df["education"], "spearman"),
    }


def games_howell(df, value, group):
    """Games-Howell post-hoc test (unequal variances and group sizes)."""
    g = df.groupby(group)[value]
    n, m, v = g.count(), g.mean(), g.var(ddof=1)
    k = len(n)
    rows = []
    for a, b in combinations(n.index, 2):
        se = np.sqrt(v[a] / n[a] + v[b] / n[b])
        t = abs(m[a] - m[b]) / se
        dof = (v[a] / n[a] + v[b] / n[b]) ** 2 / (
            (v[a] / n[a]) ** 2 / (n[a] - 1) + (v[b] / n[b]) ** 2 / (n[b] - 1))
        p = stats.studentized_range.sf(t * np.sqrt(2), k, dof)
        rows.append({"group_a": a, "group_b": b, "mean_diff": m[a] - m[b],
                     "t": t, "df": dof, "p_adj": min(float(p), 1.0)})
    return pd.DataFrame(rows).sort_values("p_adj")


def rq2_group_differences(df, value="ai_exposure", group="major_group"):
    """RQ2: Levene's test, Welch's ANOVA, eta-squared, Kruskal-Wallis, Games-Howell."""
    groups = [g[value].values for _, g in df.groupby(group)]
    levene = stats.levene(*groups)
    welch = stats.f_oneway(*groups, equal_var=False)
    classic = stats.f_oneway(*groups)
    kruskal = stats.kruskal(*groups)

    # Welch's ANOVA degrees of freedom (for reporting)
    g = df.groupby(group)[value]
    n, var = g.count(), g.var(ddof=1)
    k = len(n)
    w = n / var
    tmp = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    df2 = (k ** 2 - 1) / (3 * tmp)

    # eta-squared = between-group sum of squares / total sum of squares
    grand = df[value].mean()
    ss_between = (n * (g.mean() - grand) ** 2).sum()
    ss_total = ((df[value] - grand) ** 2).sum()
    eta_sq = ss_between / ss_total

    gh = games_howell(df, value, group)
    summary = (df.groupby(group)[value].agg(["count", "mean", "median", "std"])
                 .sort_values("mean", ascending=False))
    return {"levene_stat": float(levene.statistic), "levene_p": float(levene.pvalue),
            "welch_F": float(welch.statistic), "welch_p": float(welch.pvalue),
            "welch_df1": k - 1, "welch_df2": float(df2),
            "classic_F": float(classic.statistic), "classic_p": float(classic.pvalue),
            "kruskal_H": float(kruskal.statistic), "kruskal_p": float(kruskal.pvalue),
            "eta_sq": float(eta_sq), "k": k, "n": int(len(df)),
            "games_howell": gh, "n_sig_pairs": int((gh["p_adj"] < ALPHA).sum()),
            "n_pairs": int(len(gh)), "summary": summary}


def rq3_automation(df):
    """RQ3: AI exposure vs. earlier automation risk (only rows with a match)."""
    sub = df.dropna(subset=["automation_prob"]).copy()
    spear = correlation_test(sub["ai_exposure"], sub["automation_prob"], "spearman")
    table = pd.crosstab(sub["high_ai"].map({1: "Above-average AI exposure", 0: "Below-average AI exposure"}),
                        sub["high_automation"].astype(int).map({1: "High automation risk (>0.5)",
                                                                0: "Low automation risk (<=0.5)"}))
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    # Sensitivity check: Frey & Osborne call probabilities above 0.7 "high risk"
    t7 = pd.crosstab(sub["high_ai"], sub["automation_prob"] > 0.7)
    chi2_7, p_7, _, _ = stats.chi2_contingency(t7, correction=False)
    v_7 = np.sqrt(chi2_7 / t7.values.sum())
    return {"spearman": spear, "table": table, "chi2": float(chi2), "p": float(p),
            "dof": int(dof), "cramers_v": float(cramers_v),
            "min_expected": float(expected.min()), "n": int(len(sub)),
            "chi2_07": float(chi2_7), "p_07": float(p_7), "cramers_v_07": float(v_7)}


# ---------------------------------------------------------- machine learning
NUM_A = ["log_median_salary", "education"]
CAT = ["major_group"]


def _preprocessor(numeric):
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, numeric), ("cat", cat, CAT)])


def _models(numeric):
    return {
        "Majority class (reference)": Pipeline([("prep", _preprocessor(numeric)),
                                               ("model", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression (baseline)": Pipeline([("prep", _preprocessor(numeric)),
                                                    ("model", LogisticRegression(max_iter=2000))]),
        "Random Forest (advanced)": Pipeline([("prep", _preprocessor(numeric)),
                                              ("model", RandomForestClassifier(random_state=SEED))]),
    }


RF_GRID = {"model__n_estimators": [200, 400],
           "model__max_depth": [None, 5, 10],
           "model__min_samples_leaf": [1, 5]}


def _evaluate(name, pipe, X_tr, X_te, y_tr, y_te, cv):
    scoring = ["accuracy", "f1", "roc_auc"]
    cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    prob = pipe.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, prob) if len(np.unique(prob)) > 1 else 0.5
    return {
        "name": name,
        "cv_accuracy_mean": cv_res["test_accuracy"].mean(), "cv_accuracy_sd": cv_res["test_accuracy"].std(),
        "cv_f1_mean": cv_res["test_f1"].mean(), "cv_f1_sd": cv_res["test_f1"].std(),
        "cv_auc_mean": cv_res["test_roc_auc"].mean(), "cv_auc_sd": cv_res["test_roc_auc"].std(),
        "test_accuracy": accuracy_score(y_te, pred),
        "test_precision": precision_score(y_te, pred, zero_division=0),
        "test_recall": recall_score(y_te, pred, zero_division=0),
        "test_f1": f1_score(y_te, pred, zero_division=0),
        "test_auc": auc,
        "confusion": confusion_matrix(y_te, pred),
        "roc": roc_curve(y_te, prob),
        "pipe": pipe,
    }


def run_models(df, target="high_ai", with_automation=False, matched_only=False, tune_rf=True):
    """Train and evaluate the three models.

    with_automation=False -> Model set A: salary, education, major group (all 774 jobs)
    with_automation=True  -> Model set B: adds automation probability (matched jobs only)
    matched_only=True     -> Model set A refitted on the matched jobs, for a fair A vs. B comparison
    """
    numeric = NUM_A + (["automation_prob"] if with_automation else [])
    data = df.dropna(subset=["automation_prob"]) if (with_automation or matched_only) else df
    X, y = data[numeric + CAT], data[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, best_params = [], None
    for name, pipe in _models(numeric).items():
        if tune_rf and name.startswith("Random Forest"):
            search = GridSearchCV(pipe, RF_GRID, cv=cv, scoring="roc_auc", n_jobs=-1)
            search.fit(X_tr, y_tr)
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            pipe = search.best_estimator_
        results.append(_evaluate(name, pipe, X_tr, X_te, y_tr, y_te, cv))

    majority_share = float(max(y.mean(), 1 - y.mean()))
    return {"results": results, "features": numeric + CAT, "n": len(data),
            "n_train": len(X_tr), "n_test": len(X_te), "majority_share": majority_share,
            "best_rf_params": best_params, "positive_share": float(y.mean())}


def feature_importance(pipe):
    """Random Forest feature importances with readable names."""
    prep = pipe.named_steps["prep"]
    names = [n.split("__", 1)[1].replace("major_group_", "Group: ") for n in prep.get_feature_names_out()]
    imp = pipe.named_steps["model"].feature_importances_
    return pd.Series(imp, index=names).sort_values(ascending=False)


def logistic_coefficients(pipe):
    prep = pipe.named_steps["prep"]
    names = [n.split("__", 1)[1].replace("major_group_", "Group: ") for n in prep.get_feature_names_out()]
    return pd.Series(pipe.named_steps["model"].coef_[0], index=names).sort_values()


def results_table(run):
    rows = []
    for r in run["results"]:
        rows.append({
            "Model": r["name"],
            "CV accuracy": f"{r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_sd']:.3f}",
            "CV F1": f"{r['cv_f1_mean']:.3f} ± {r['cv_f1_sd']:.3f}",
            "CV ROC-AUC": f"{r['cv_auc_mean']:.3f} ± {r['cv_auc_sd']:.3f}",
            "Test accuracy": round(r["test_accuracy"], 3),
            "Test precision": round(r["test_precision"], 3),
            "Test recall": round(r["test_recall"], 3),
            "Test F1": round(r["test_f1"], 3),
            "Test ROC-AUC": round(r["test_auc"], 3),
        })
    return pd.DataFrame(rows)
