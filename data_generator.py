"""Reproducible synthetic employee data generation and validation."""
from __future__ import annotations
import numpy as np
import pandas as pd

DEPARTMENTS = ["HR", "Finance", "Marketing", "Sales", "IT", "Operations"]
ROLE_MAP = {
    "HR": ["HR Executive", "Talent Acquisition Specialist", "HR Business Partner", "HR Manager"],
    "Finance": ["Accountant", "Financial Analyst", "Finance Manager", "Auditor"],
    "Marketing": ["Marketing Executive", "Digital Marketing Specialist", "Brand Manager", "Marketing Manager"],
    "Sales": ["Sales Executive", "Business Development Manager", "Account Manager", "Sales Manager"],
    "IT": ["Software Engineer", "Data Analyst", "IT Support Specialist", "IT Manager"],
    "Operations": ["Operations Associate", "Process Analyst", "Quality Manager", "Operations Manager"],
}
ROLE_SALARY = {
    role: (base, spread) for role, base, spread in [
        ("HR Executive", 480000, 90000), ("Talent Acquisition Specialist", 560000, 110000),
        ("HR Business Partner", 950000, 180000), ("HR Manager", 1350000, 220000),
        ("Accountant", 520000, 100000), ("Financial Analyst", 750000, 150000),
        ("Finance Manager", 1450000, 250000), ("Auditor", 680000, 120000),
        ("Marketing Executive", 500000, 100000), ("Digital Marketing Specialist", 650000, 140000),
        ("Brand Manager", 1250000, 220000), ("Marketing Manager", 1400000, 240000),
        ("Sales Executive", 480000, 130000), ("Business Development Manager", 900000, 200000),
        ("Account Manager", 850000, 180000), ("Sales Manager", 1500000, 280000),
        ("Software Engineer", 1050000, 250000), ("Data Analyst", 900000, 200000),
        ("IT Support Specialist", 550000, 110000), ("IT Manager", 1650000, 300000),
        ("Operations Associate", 500000, 100000), ("Process Analyst", 720000, 150000),
        ("Quality Manager", 1150000, 220000), ("Operations Manager", 1400000, 250000),
    ]
}

def generate_employee_data(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create plausible synthetic workforce data; no real employee data is used."""
    if n < 100:
        raise ValueError("Generate at least 100 records for meaningful analysis.")
    rng = np.random.default_rng(seed)
    dept = rng.choice(DEPARTMENTS, n, p=[.10, .13, .14, .20, .23, .20])
    roles = [rng.choice(ROLE_MAP[d]) for d in dept]
    experience = np.clip(np.rint(rng.gamma(2.3, 3.0, n)), 0, 35).astype(int)
    tenure = np.array([rng.integers(0, max(1, int(x)) + 1) for x in experience])
    # Some employees joined early in their careers; tenure is always <= experience.
    tenure = np.minimum(tenure, experience)
    salary = np.array([rng.normal(*ROLE_SALARY[r]) for r in roles])
    salary *= (1 + np.minimum(tenure, 15) * .012)
    salary = np.clip(np.rint(salary / 1000) * 1000, 300000, 4500000).astype(int)
    performance = np.clip(np.rint(rng.normal(3.2, .85, n)), 1, 5).astype(int)
    satisfaction = np.clip(np.rint(rng.normal(6.3, 1.9, n)), 1, 10).astype(int)
    training = np.clip(np.rint(rng.gamma(2.0, 12.0, n)), 0, 100).astype(int)
    promotion_prob = np.clip(.08 + tenure * .035 + (performance - 3) * .035, .05, .72)
    promotion = rng.random(n) < promotion_prob
    overtime_prob = np.clip(.20 + (dept == "Sales")*.18 + (dept == "IT")*.08 + (dept == "Operations")*.08, .10, .65)
    overtime = rng.random(n) < overtime_prob
    wlb = np.clip(np.rint(3.5 - overtime*.75 + rng.normal(0, .9, n)), 1, 5).astype(int)

    # Probabilistic logit: meaningful signal with overlap and random variation.
    logit = (-2.05
             + (6 - satisfaction) * .23
             + overtime * .58
             + (3 - wlb) * .27
             + (~promotion) * .42
             + (tenure <= 2) * .48
             + (training < 12) * .16
             + (performance <= 2) * .12
             + (dept == "Sales") * .18
             + rng.normal(0, .48, n))
    p_leave = 1 / (1 + np.exp(-logit))
    left = rng.random(n) < p_leave
    df = pd.DataFrame({
        "Employee ID": [f"EMP{i:04d}" for i in range(1, n+1)],
        "Department": dept, "Job Role": roles,
        "Years of Experience": experience, "Tenure": tenure,
        "Salary": salary, "Performance Rating": performance,
        "Satisfaction Score": satisfaction, "Training Hours": training,
        "Promotion History": np.where(promotion, "Yes", "No"),
        "Overtime": np.where(overtime, "Yes", "No"),
        "Work-Life Balance": wlb,
        "Attrition Status": np.where(left, "Left", "Stayed"),
    })
    return df

def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate required fields, normalize categories, and impute safe defaults."""
    required = ["Employee ID","Department","Job Role","Years of Experience","Tenure","Salary",
                "Performance Rating","Satisfaction Score","Training Hours","Promotion History",
                "Overtime","Work-Life Balance","Attrition Status"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError("Missing required columns: " + ", ".join(missing_cols))
    out = df[required].copy()
    notes = []
    out = out.drop_duplicates(subset=["Employee ID"], keep="first")
    if out.isna().any().any():
        notes.append("Missing values were imputed: numeric columns with medians; categories with mode.")
    numeric = ["Years of Experience","Tenure","Salary","Performance Rating","Satisfaction Score","Training Hours","Work-Life Balance"]
    for c in numeric:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out[c].fillna(out[c].median())
    for c in ["Department","Job Role","Promotion History","Overtime","Attrition Status","Employee ID"]:
        out[c] = out[c].astype("string").fillna(out[c].mode().iloc[0] if not out[c].mode().empty else "Unknown")
    out["Department"] = out["Department"].str.strip()
    out["Job Role"] = out["Job Role"].str.strip()
    for c in ["Promotion History","Overtime"]:
        out[c] = out[c].str.title().replace({"True":"Yes","False":"No","1":"Yes","0":"No"})
        out[c] = out[c].where(out[c].isin(["Yes","No"]), "No")
    out["Attrition Status"] = out["Attrition Status"].str.title()
    out["Attrition Status"] = out["Attrition Status"].replace({"Left":"Left","Stayed":"Stayed","Yes":"Left","No":"Stayed","1":"Left","0":"Stayed"})
    out = out[out["Attrition Status"].isin(["Left","Stayed"])]
    bounds = {"Years of Experience":(0,45),"Tenure":(0,45),"Salary":(100000,10000000),
              "Performance Rating":(1,5),"Satisfaction Score":(1,10),"Training Hours":(0,300),"Work-Life Balance":(1,5)}
    for c,(lo,hi) in bounds.items():
        out[c] = out[c].clip(lo,hi)
    out["Years of Experience"] = out["Years of Experience"].round().astype(int)
    out["Tenure"] = np.minimum(out["Tenure"].round().astype(int), out["Years of Experience"])
    out["Salary"] = out["Salary"].round().astype(int)
    for c in ["Performance Rating","Satisfaction Score","Work-Life Balance","Training Hours"]:
        out[c] = out[c].round().astype(int)
    if len(out) < 50:
        raise ValueError("Fewer than 50 valid records remain after cleaning.")
    return out.reset_index(drop=True), notes
