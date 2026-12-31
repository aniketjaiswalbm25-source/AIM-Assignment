"""Hypothetical model-propensity scenarios; not calibrated or causal impact estimates."""
from __future__ import annotations
import numpy as np
import pandas as pd

def create_scenario_frame(df, training_hours, promotion_rate, wlb, overtime_rate, satisfaction):
    """Shift aggregate features in a synthetic scenario frame without changing identities."""
    x=df.copy()
    rng=np.random.default_rng(123)
    x["Training Hours"]=np.clip(np.rint(rng.normal(training_hours,8,len(x))),0,100).astype(int)
    x["Work-Life Balance"]=np.clip(np.rint(rng.normal(wlb,.65,len(x))),1,5).astype(int)
    x["Satisfaction Score"]=np.clip(np.rint(rng.normal(satisfaction,1.1,len(x))),1,10).astype(int)
    x["Overtime"]=np.where(rng.random(len(x))<overtime_rate,"Yes","No")
    # Scenario promotion rate is implemented as a workforce-level proportion, not an individual selection.
    n_yes=int(round(len(x)*promotion_rate))
    promo=np.array(["Yes"]*n_yes+["No"]*(len(x)-n_yes))
    rng.shuffle(promo)
    x["Promotion History"]=promo
    return x

def scenario_estimate(df, model_pipeline, training_hours, promotion_rate, wlb, overtime_rate, satisfaction):
    scenario=create_scenario_frame(df,training_hours,promotion_rate,wlb,overtime_rate,satisfaction)
    X=scenario.drop(columns=["Employee ID","Attrition Status"],errors="ignore")
    baseline_X=df.drop(columns=["Employee ID","Attrition Status"],errors="ignore")
    baseline=float(model_pipeline.predict_proba(baseline_X)[:,1].mean()*100)
    simulated=float(model_pipeline.predict_proba(X)[:,1].mean()*100)
    dept=[]
    for d in sorted(df["Department"].unique()):
        mask=df["Department"]==d
        dept.append({"Department":d,
                     "Baseline estimate (%)":float(model_pipeline.predict_proba(baseline_X.loc[mask])[:,1].mean()*100),
                     "Scenario estimate (%)":float(model_pipeline.predict_proba(X.loc[mask])[:,1].mean()*100)})
    return {"baseline":baseline,"scenario":simulated,"difference":simulated-baseline,
            "department":pd.DataFrame(dept)}
