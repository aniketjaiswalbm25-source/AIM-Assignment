# Employee Attrition Prediction & Retention Strategy Dashboard

**Praxis Business School | PGDM Generative AI for Managers | Group 9**

A modular Streamlit HR analytics decision-support application. The default data is a reproducible **synthetic dataset of 1,000 records** and must not be represented as real organizational evidence.

## Features

- Executive workforce dashboard with global department, role and status filters
- EDA: distributions, group comparisons, box plots, scatter plot, correlation heatmap and cross-tabs
- Statistical analysis: Welch independent-samples t-tests with Cohen's d; chi-square tests with Cramér's V
- ML comparison: Logistic Regression, Decision Tree and Random Forest; stratified 80:20 split; accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve and permutation importance
- Aggregate-only risk segments (minimum segment size 8)
- Evidence-based retention recommendations with optional OpenAI integration and rule-based fallback
- What-if scenario simulator based on model-predicted probabilities; explicitly not causal
- CSV upload, validation, preview, statistics and downloads

## Run locally

Python 3.10+ is recommended.

```bash
cd employee_attrition_project
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at the local Streamlit address.

## Optional OpenAI integration

The GenAI page accepts an API key through a password-type session input. Alternatively, set `OPENAI_API_KEY` in your environment or use Streamlit secrets. Never commit keys to source control.

Example `.streamlit/secrets.toml` (do not share or commit this file):

```toml
OPENAI_API_KEY = "your-key-here"
```

The app falls back to deterministic, rule-based recommendations when no key is configured or the API is unavailable. The configured model default is `gpt-4.1-mini`; change it in `genai_recommendations.py` if your account uses another supported model.

## Dataset schema

Required fields:

`Employee ID`, `Department`, `Job Role`, `Years of Experience`, `Tenure`, `Salary`, `Performance Rating`, `Satisfaction Score`, `Training Hours`, `Promotion History`, `Overtime`, `Work-Life Balance`, `Attrition Status`.

`Attrition Status` must resolve to `Stayed` or `Left`. Upload CSV files with these headers. Numeric missing values are median-imputed, categorical missing values are mode-imputed, duplicates are removed by Employee ID, ranges are clipped to plausible bounds, and tenure is constrained not to exceed experience.

## Statistical methods

- **Attrition rate:** number of records marked Left / total records × 100.
- **Welch t-test:** compares means of a numeric variable for Stayed and Left without equal-variance assumption. Cohen's d is included as a standardized effect size.
- **Chi-square independence:** tests association between categorical variables and attrition. Cramér's V summarizes association strength.
- **Correlation:** numeric-only exploratory measure. It does not establish causation. Categorical factors are not Pearson-correlated.

P-values should be interpreted alongside effect sizes, sample sizes, confidence intervals, data quality and multiple-testing concerns. For skewed/small samples, add a non-parametric sensitivity test such as Mann–Whitney U before making formal conclusions.

## Machine learning methods

The target is `Left` versus `Stayed`. Employee ID and target are excluded from features. A stratified 80:20 train/test split is used. Numeric fields are median-imputed and standardized; categorical fields are mode-imputed and one-hot encoded. Preprocessing lives inside each sklearn pipeline, so it is fitted on training data only. Class weights help address imbalance. The held-out test metrics include accuracy, precision, recall, F1 and ROC-AUC. Permutation importance is computed on the holdout data.

Accuracy alone can be misleading when most employees belong to one class. Recall is relevant to how many leavers are detected; precision captures false alarms; F1 balances precision and recall; ROC-AUC summarizes ranking discrimination. No model metric makes a prediction certain.

## GenAI recommendation methodology

Aggregate descriptive evidence (department rates and group mean comparisons) is serialized into a constrained prompt. The LLM is instructed to use only supplied evidence, avoid causal claims and return practical actions with evidence, rationale and measurement. If the API is unavailable, the rule-based fallback produces evidence-linked recommendations. Review all suggestions with employees, managers, legal/compliance and HR leadership.

## Scenario methodology and limitation

The scenario module changes workforce-level distributions for training, promotion prevalence, satisfaction, work-life balance and overtime, then computes average probabilities from a selected fitted classifier. The difference is a **model-conditional predictive scenario estimate**, not a causal impact estimate. The model is trained on observational/synthetic relationships; slider movement cannot prove that an intervention will reduce turnover. Evaluate real interventions using a prospective pilot and appropriate comparison design.

## Ethics, privacy and responsible use

- This is a decision-support tool, not an automated employment decision system.
- Do not display or act on individual employee risk scores.
- Do not use predictions to punish, deny promotion/benefits, or otherwise disadvantage employees.
- Use only authorized, necessary, representative data with access controls and retention limits.
- Explain data use to employees and involve employee voice in interpreting results.
- Synthetic data is illustrative only; it is not evidence about Praxis or any real employer.
- Human HR judgment is essential; assess fairness and validity across groups before any organizational use.

## Project structure

```text
employee_attrition_project/
├── app.py
├── data_generator.py
├── analysis.py
├── ml_models.py
├── genai_recommendations.py
├── scenario_simulator.py
├── requirements.txt
├── README.md
└── data/
    └── employee_attrition.csv
```
