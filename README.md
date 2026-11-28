# Who Is Exposed to Generative AI?
### Comparing language-model AI exposure and earlier automation risk across US occupations

**Author:** Anika Sultana

## Objective
This project studies which US occupations are most exposed to language-model AI (tools like ChatGPT)
and whether this pattern differs from earlier estimates of automation risk. It asks:

1. Is AI exposure correlated with median salary and required education?
2. Does average AI exposure differ across major occupational groups?
3. Is AI exposure related to earlier automation risk?
4. Can salary, education, occupational group and automation risk classify occupations as having above-average AI exposure?

The project measures *exposure* (what AI could do in a job), not job loss.

## Data sources
| File (in `data/raw/`) | Source | Description |
|---|---|---|
| `Language Modeling AIOE and AIIE.xlsx` (sheet `LM AIOE`) | https://github.com/AIOE-Data/AIOE | Language-model AI exposure score for 774 occupations (Felten, Raj & Seamans, 2023) |
| `occ_salary_data_2021.dta` | https://github.com/AIOE-Data/AIOE (folder `Generative AI`) | 2021 mean and median salary, in US$ thousands |
| `occ_required_education.dta` | https://github.com/AIOE-Data/AIOE (folder `Generative AI`) | Required-education score per occupation |
| `automation_data_by_state.csv` | https://www.kaggle.com/datasets/andrewmvd/occupation-salary-and-likelihood-of-automation | Automation probability (Frey & Osborne, 2013) and employment by state |
| `occupation_salary_2016.xlsx` (file `occupation_salary.xlsx` in the same Kaggle download, renamed) | same Kaggle link | 2016 BLS wages, used only to fill missing 2021 salaries |

Data accessed October 2026. All files are joined on the six-digit SOC occupation code.

## Project structure
```
data/raw/            original downloaded files
data/processed/      cleaned, merged data (created by src/data_prep.py)
src/data_prep.py     loading, merging, missing values, outliers
src/analysis.py      hypothesis tests and machine learning models
src/figures.py       all charts (also saved to figures/)
src/ai_assistant.py  Gemini via LangChain + AI decision log
src/app.py           Streamlit report
figures/             generated figures
report/              exported PDF report
ai_log.csv           AI decision log (prompts, responses, decisions, justifications)
```

## How to run
1. Install Python 3.10 or newer, then install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Add your Gemini API key (free at https://aistudio.google.com):
   copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key.
   This file is in `.gitignore`, so the key is never uploaded.
3. (Optional) Rebuild the cleaned data:
   ```
   python src/data_prep.py
   ```
4. Start the app from the project folder:
   ```
   streamlit run src/app.py
   ```
5. To export the PDF report, choose **"Full report (for PDF export)"** in the sidebar and use your
   browser's Print → Save as PDF. Save it in `report/`.

## Methods (summary)
- **Cleaning:** exact SOC-code matching; missing salaries (14%) are not missing at random (BLS hides wages
  above $208,000, e.g. all physicians), so they were filled with the 2016 BLS median × wage growth, set to
  $208,000 when above the cap, and the group median only when no 2016 value exists; all filled values are flagged;
  one missing education value filled with the group median; automation probability not imputed (89 unmatched occupations are
  excluded only from analyses that need it); salary outliers kept and log-transformed.
- **Statistics:** Pearson and Spearman correlation (RQ1); Levene's test, Welch's ANOVA, Games-Howell,
  η² and Kruskal-Wallis (RQ2); Spearman correlation and chi-square test with Cramér's V (RQ3).
- **Machine learning:** Logistic Regression (baseline) vs. Random Forest (advanced, grid-searched),
  compared with a majority-class classifier; stratified 80/20 split, 5-fold cross-validation,
  preprocessing inside a scikit-learn Pipeline; sensitivity check with a top-quartile target.
- **AI assistance:** Gemini through a LangChain pipeline inside the app; every major decision is
  logged with the prompt, the response, the decision (accepted / modified / rejected) and a justification.

## References
- Felten, E., Raj, M., & Seamans, R. (2021). Occupational, industry, and geographic exposure to artificial intelligence. *Strategic Management Journal*, 42(12), 2195–2217.
- Felten, E., Raj, M., & Seamans, R. (2023). How will language modelers like ChatGPT affect occupations and industries? arXiv:2303.01157.
- Frey, C. B., & Osborne, M. A. (2013). *The future of employment: How susceptible are jobs to computerisation?* Oxford Martin School.
