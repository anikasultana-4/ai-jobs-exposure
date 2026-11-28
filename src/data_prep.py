"""
Data loading, merging and cleaning.

Run from the project root:
    python src/data_prep.py

It reads the four raw files in data/raw/, merges them on the six-digit SOC
occupation code, handles missing values and saves:
    data/processed/occupations_clean.csv
    data/processed/state_ai_exposure.csv
    data/processed/cleaning_report.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# SOC 2018 major occupational groups (first two digits of the SOC code)
MAJOR_GROUPS = {
    "11": "Management",
    "13": "Business and Financial Operations",
    "15": "Computer and Mathematical",
    "17": "Architecture and Engineering",
    "19": "Life, Physical, and Social Science",
    "21": "Community and Social Service",
    "23": "Legal",
    "25": "Educational Instruction and Library",
    "27": "Arts, Design, Entertainment, Sports, and Media",
    "29": "Healthcare Practitioners and Technical",
    "31": "Healthcare Support",
    "33": "Protective Service",
    "35": "Food Preparation and Serving",
    "37": "Building and Grounds Cleaning and Maintenance",
    "39": "Personal Care and Service",
    "41": "Sales and Related",
    "43": "Office and Administrative Support",
    "45": "Farming, Fishing, and Forestry",
    "47": "Construction and Extraction",
    "49": "Installation, Maintenance, and Repair",
    "51": "Production",
    "53": "Transportation and Material Moving",
}


def clean_soc(series: pd.Series) -> pd.Series:
    """Make SOC codes comparable across files: text, no spaces."""
    return series.astype(str).str.strip()


def load_raw():
    """Load the four raw files and give them consistent column names."""
    ai = pd.read_excel(RAW / "Language Modeling AIOE and AIIE.xlsx", sheet_name="LM AIOE")
    ai = ai.rename(columns={"SOC Code": "soc", "Occupation Title": "occupation",
                            "Language Modeling AIOE": "ai_exposure"})

    salary = pd.read_stata(RAW / "occ_salary_data_2021.dta")
    salary = salary.rename(columns={"occ_code": "soc",
                                    "mean_salary_2021": "mean_salary_k",
                                    "median_salary_2021": "median_salary_k"})

    education = pd.read_stata(RAW / "occ_required_education.dta")
    education = education.rename(columns={"occ_code": "soc", "occ_req_education": "education"})

    # The Kaggle CSV is not UTF-8, so it needs the Windows (cp1252) encoding
    automation = pd.read_csv(RAW / "automation_data_by_state.csv", encoding="cp1252")
    automation = automation.rename(columns={"SOC": "soc", "Occupation": "occupation_2013",
                                            "Probability": "automation_prob"})

    for df in (ai, salary, education, automation):
        df["soc"] = clean_soc(df["soc"])
    return ai, salary, education, automation


def build_dataset():
    ai, salary, education, automation = load_raw()
    report = {}

    # 1. Duplicate check on the join key
    report["rows_per_file"] = {
        "ai_exposure": len(ai), "salary": len(salary),
        "education": len(education), "automation": len(automation),
    }
    report["duplicate_soc_codes"] = {
        "ai_exposure": int(ai["soc"].duplicated().sum()),
        "salary": int(salary["soc"].duplicated().sum()),
        "education": int(education["soc"].duplicated().sum()),
        "automation": int(automation["soc"].duplicated().sum()),
    }

    # 2. Merge: the AI exposure file is the base (one row per occupation).
    #    Only exact six-digit matches are used, so no older automation score
    #    is copied to several newer occupations.
    df = (ai.merge(salary, on="soc", how="left")
            .merge(education, on="soc", how="left")
            .merge(automation[["soc", "automation_prob"]], on="soc", how="left"))

    report["matched_rows"] = {
        "salary": int(df["median_salary_k"].notna().sum()),
        "education": int(df["education"].notna().sum()),
        "automation": int(df["automation_prob"].notna().sum()),
    }
    report["missing_before_cleaning"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}

    # 3. Derived columns
    df["group_code"] = df["soc"].str[:2]
    df["major_group"] = df["group_code"].map(MAJOR_GROUPS)
    df["high_ai"] = (df["ai_exposure"] > 0).astype(int)          # ML label
    df["high_automation"] = (df["automation_prob"] > 0.5).astype("Int64")
    df.loc[df["automation_prob"].isna(), "high_automation"] = pd.NA

    # 4. Missing values
    for col in ["median_salary_k", "mean_salary_k", "education"]:
        df[f"{col}_imputed"] = df[col].isna().astype(int)

    #    Salary is NOT missing at random. A check showed that physicians and
    #    surgeons are missing because BLS hides wages at or above its reporting
    #    cap ($208,000), so a group median ($76,400) would badly understate them.
    #    Step 1: use the same occupation's 2016 BLS median (from the Kaggle
    #    download), scaled by the typical 2016->2021 wage growth; jobs marked
    #    "#" (above the cap) in 2016, or estimated above the cap, get $208,000
    #    (a lower bound).
    #    Step 2: anything still missing gets the median of its major group.
    df["salary_source"] = np.where(df["median_salary_k"].notna(), "Observed 2021", None)
    bls16 = pd.read_excel(RAW / "occupation_salary_2016.xlsx")
    bls16 = bls16[bls16["OCC_GROUP"] == "detailed"][["OCC_CODE", "A_MEDIAN"]]
    bls16 = bls16.rename(columns={"OCC_CODE": "soc", "A_MEDIAN": "median_2016"})
    bls16["soc"] = clean_soc(bls16["soc"])
    df = df.merge(bls16, on="soc", how="left")
    both = pd.to_numeric(df["median_2016"], errors="coerce")
    growth = float((df["median_salary_k"] * 1000 / both).median())
    report["wage_growth_2016_2021"] = growth
    CAP_K = 208.0
    miss = df["median_salary_k"].isna()
    topcoded = miss & (df["median_2016"].astype(str).str.strip() == "#")
    est = both * growth / 1000
    from_2016 = miss & ~topcoded & est.notna()
    df.loc[topcoded, "median_salary_k"] = CAP_K
    df.loc[topcoded, "salary_source"] = "Above BLS cap (set to $208,000)"
    df.loc[from_2016, "median_salary_k"] = est[from_2016].clip(upper=CAP_K)
    df.loc[from_2016, "salary_source"] = "2016 BLS median x wage growth"
    df.loc[from_2016 & (est >= CAP_K), "salary_source"] = "Above BLS cap (set to $208,000)"
    group_median = df.groupby("group_code")["median_salary_k"].transform("median")
    still = df["median_salary_k"].isna()
    df.loc[still, "median_salary_k"] = group_median[still]
    df.loc[still, "salary_source"] = "Major-group median"
    report["salary_imputation_counts"] = df.loc[miss, "salary_source"].value_counts().to_dict()

    #    Mean salary and education: median of the same major group
    for col in ["mean_salary_k", "education"]:
        group_median = df.groupby("group_code")[col].transform("median")
        df[col] = df[col].fillna(group_median)

    #    Automation probability is NOT imputed: the 2013 study did not score
    #    these occupations, so a filled value would be invented. These rows are
    #    left out only of analyses that need automation probability.
    report["unmatched_automation_examples"] = (
        df.loc[df["automation_prob"].isna(), "occupation"].head(15).tolist())

    # 5. Units: salary is stored in thousands of US dollars
    df["median_salary"] = df["median_salary_k"] * 1000
    df["mean_salary"] = df["mean_salary_k"] * 1000
    df["log_median_salary"] = np.log(df["median_salary"])

    # 6. Outliers (IQR rule) are flagged, not removed: they are real wages
    q1, q3 = df["median_salary"].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    df["salary_outlier"] = (df["median_salary"] > fence).astype(int)
    report["salary_outlier_fence"] = float(fence)
    report["salary_outliers"] = int(df["salary_outlier"].sum())

    report["missing_after_cleaning"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    report["final_rows"] = len(df)

    cols = ["soc", "occupation", "group_code", "major_group", "ai_exposure", "high_ai",
            "median_salary", "mean_salary", "log_median_salary", "education",
            "automation_prob", "high_automation",
            "median_salary_k_imputed", "salary_source", "mean_salary_k_imputed", "education_imputed",
            "salary_outlier"]
    df = df[cols]

    # 7. State-level AI exposure (optional extension): employment-weighted mean
    states = [c for c in automation.columns if c not in ("soc", "occupation_2013", "automation_prob")]
    emp = automation[["soc"] + states].merge(ai[["soc", "ai_exposure"]], on="soc", how="inner")
    state_rows = []
    for s in states:
        w = emp[s]
        state_rows.append({"state": s,
                           "ai_exposure_weighted": float((emp["ai_exposure"] * w).sum() / w.sum()),
                           "workers_covered": int(w.sum())})
    state_df = pd.DataFrame(state_rows).sort_values("ai_exposure_weighted", ascending=False)
    return df, state_df, report


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df, state_df, report = build_dataset()
    df.to_csv(PROCESSED / "occupations_clean.csv", index=False)
    state_df.to_csv(PROCESSED / "state_ai_exposure.csv", index=False)
    with open(PROCESSED / "cleaning_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nSaved {len(df)} rows to data/processed/occupations_clean.csv")


if __name__ == "__main__":
    main()
