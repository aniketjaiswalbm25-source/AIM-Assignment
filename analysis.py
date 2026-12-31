"""Descriptive, inferential and segment-level HR analytics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind, mannwhitneyu
from scipy.stats import cramervonmises_2samp

TARGET = "Attrition Status"
NUMERIC = ["Years of Experience","Tenure","Salary","Performance Rating","Satisfaction Score","Training Hours","Work-Life Balance"]
CATEGORICAL = ["Department","Job Role","Promotion History","Overtime"]

def attrition_rate(df):
    return float((df[TARGET] == "Left").mean() * 100) if len(df) else 0.0

def group_attrition(df, column):
    return (df.groupby(column, dropna=False)[TARGET]
            .apply(lambda s: (s == "Left").mean()*100)
            .rename("Attrition Rate").reset_index()
            .sort_values("Attrition Rate", ascending=False))

def descriptive_comparison(df):
    rows = []
    for col in NUMERIC:
        a = df.loc[df[TARGET]=="Stayed", col].astype(float)
        b = df.loc[df[TARGET]=="Left", col].astype(float)
        rows.append({"Variable":col,"Stayed mean":a.mean(),"Left mean":b.mean(),
                     "Stayed median":a.median(),"Left median":b.median(),
                     "Stayed n":len(a),"Left n":len(b)})
    return pd.DataFrame(rows)

def statistical_tests(df):
    """Welch t-test + Cohen's d for numeric variables; chi-square + Cramer's V for categories."""
    results = []
    for col in NUMERIC:
        stayed = df.loc[df[TARGET]=="Stayed", col].astype(float).dropna()
        left = df.loc[df[TARGET]=="Left", col].astype(float).dropna()
        if len(stayed)<2 or len(left)<2: continue
        stat,p = ttest_ind(stayed,left,equal_var=False)
        pooled = np.sqrt(((len(stayed)-1)*stayed.var(ddof=1)+(len(left)-1)*left.var(ddof=1))/(len(stayed)+len(left)-2))
        d = (left.mean()-stayed.mean())/pooled if pooled else np.nan
        results.append({"Variable":col,"Test":"Welch independent t-test","Statistic":stat,"P-value":p,
                        "Effect size":"Cohen's d","Effect value":d,
                        "H0":"The group means are equal.","H1":"The group means differ.",
                        "Interpretation":("Statistically significant difference (p < 0.05)." if p<.05 else "No statistically significant difference detected (p ≥ 0.05)."),
                        "Managerial implication":"Review this measure as a potential workforce signal; significance does not establish causality."})
    for col in CATEGORICAL:
        tab = pd.crosstab(df[col],df[TARGET])
        if tab.shape[0]<2 or tab.shape[1]<2: continue
        chi2,p,dof,_ = chi2_contingency(tab)
        n=tab.to_numpy().sum()
        v=np.sqrt(chi2/(n*max(1,min(tab.shape)-1)))
        results.append({"Variable":col,"Test":"Chi-square independence test","Statistic":chi2,"P-value":p,
                        "Effect size":"Cramer's V","Effect value":v,
                        "H0":f"{col} and attrition status are independent.",
                        "H1":f"{col} and attrition status are associated.",
                        "Interpretation":("Evidence of association (p < 0.05)." if p<.05 else "No statistically significant association detected (p ≥ 0.05)."),
                        "Managerial implication":"Compare subgroup rates and investigate context; association is not proof of cause."})
    return pd.DataFrame(results)

def numeric_correlations(df):
    work=df[NUMERIC].copy()
    work["Attrition (1=Left)"]=(df[TARGET]=="Left").astype(int)
    return work.corr(numeric_only=True)

def risk_segments(df):
    """Aggregate-only segments; no employee-level scores or identifiers."""
    x=df.copy()
    x["Tenure Band"]=pd.cut(x["Tenure"],[-1,1,3,7,50],labels=["0–1 years","2–3 years","4–7 years","8+ years"])
    x["Satisfaction Band"]=pd.cut(x["Satisfaction Score"],[0,4,7,10],labels=["Low (1–4)","Moderate (5–7)","High (8–10)"])
    keys=["Department","Tenure Band","Satisfaction Band","Overtime","Work-Life Balance","Promotion History"]
    g=x.groupby(keys,observed=True).agg(Employees=(TARGET,"size"),Leavers=(TARGET,lambda s:(s=="Left").sum()))
    g["Attrition Rate (%)"]=g["Leavers"]/g["Employees"]*100
    # Suppress small groups to reduce unstable and potentially identifiable reporting.
    return g.reset_index().query("Employees >= 8").sort_values(["Attrition Rate (%)","Employees"],ascending=[False,False])

def build_evidence_summary(df):
    overall=attrition_rate(df)
    dept=group_attrition(df,"Department")
    high_dept=dept.iloc[0] if len(dept) else None
    overtime=group_attrition(df,"Overtime")
    promo=group_attrition(df,"Promotion History")
    numeric=descriptive_comparison(df).set_index("Variable")
    return {
        "employee_count":len(df),"attrition_rate":overall,
        "highest_department":str(high_dept["Department"]) if high_dept is not None else "N/A",
        "highest_department_rate":float(high_dept["Attrition Rate"]) if high_dept is not None else 0,
        "overtime_rates":overtime.to_dict("records"),"promotion_rates":promo.to_dict("records"),
        "satisfaction_stayed":float(numeric.loc["Satisfaction Score","Stayed mean"]),
        "satisfaction_left":float(numeric.loc["Satisfaction Score","Left mean"]),
        "wlb_stayed":float(numeric.loc["Work-Life Balance","Stayed mean"]),
        "wlb_left":float(numeric.loc["Work-Life Balance","Left mean"]),
        "training_stayed":float(numeric.loc["Training Hours","Stayed mean"]),
        "training_left":float(numeric.loc["Training Hours","Left mean"]),
    }
