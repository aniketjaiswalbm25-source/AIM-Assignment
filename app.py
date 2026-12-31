from __future__ import annotations
import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import generate_employee_data, validate_and_clean
from analysis import (attrition_rate,group_attrition,descriptive_comparison,statistical_tests,
                      numeric_correlations,risk_segments,build_evidence_summary,NUMERIC)
from ml_models import train_and_evaluate,permutation_importances
from genai_recommendations import generate_recommendations
from scenario_simulator import scenario_estimate

st.set_page_config(page_title="Employee Attrition Intelligence",page_icon="📊",layout="wide")
NAVY="#102A43"; TEAL="#16A6A1"; PALE="#EAF4F4"
st.markdown(f"""<style>
.stApp {{background:#F5F8FB; color:#17324D;}}
[data-testid="stSidebar"] {{background:{NAVY};}}
[data-testid="stSidebar"] * {{color:white !important;}}
.kpi {{background:white;border:1px solid #DCE6EE;border-left:4px solid {TEAL};padding:15px 18px;border-radius:10px;min-height:100px;}}
.kpi-label {{font-size:13px;color:#526579;}} .kpi-value {{font-size:26px;font-weight:750;color:{NAVY};}}
.note {{background:#EAF4F4;padding:12px 14px;border-radius:8px;border-left:4px solid {TEAL};}}
.small {{font-size:12px;color:#60758A;}}
</style>""",unsafe_allow_html=True)

st.sidebar.title("HR Intelligence")
st.sidebar.caption("Group 9 | Human Resource Management")
page=st.sidebar.radio("Navigation",[
    "1. HR Executive Dashboard","2. Exploratory Data Analysis","3. Attrition Drivers & Statistics",
    "4. Machine Learning Risk Analysis","5. Organizational Risk Patterns",
    "6. GenAI Retention Recommendations","7. What-If Scenario Simulator","Data & Methodology"
])
st.sidebar.divider()
st.sidebar.caption("Decision support only • Synthetic data by default")

@st.cache_data(show_spinner=False)
def default_data():
    return generate_employee_data(1000,42)

@st.cache_resource(show_spinner=False)
def cached_models(data_json):
    frame=pd.read_json(io.StringIO(data_json),orient="split")
    return train_and_evaluate(frame)

def chart_layout(fig):
    fig.update_layout(template="plotly_white",font=dict(family="Arial",color=NAVY),
                      margin=dict(l=20,r=20,t=45,b=20),legend_title_text="")
    return fig

if "data" not in st.session_state:
    st.session_state.data=default_data()
    st.session_state.source="Synthetic dataset (1,000 records; seed 42)"
df=st.session_state.data.copy()

with st.sidebar.expander("Dataset controls",expanded=False):
    st.write("Current source:",st.session_state.source)
    if st.button("Restore synthetic dataset",use_container_width=True):
        st.session_state.data=default_data(); st.session_state.source="Synthetic dataset (1,000 records; seed 42)"
        st.rerun()

st.title("Employee Attrition Prediction & Retention Strategy")
st.caption("Praxis Business School • PGDM Generative AI for Managers • Group 9")
st.markdown('<div class="note"><b>Data notice:</b> The default workforce is entirely synthetic and does not represent any real organization. Upload validated, authorized data only. All findings are descriptive or predictive—not causal proof.</div>',unsafe_allow_html=True)

# Shared filters
with st.expander("Global filters",expanded=False):
    c1,c2,c3=st.columns(3)
    departments=sorted(df["Department"].dropna().unique())
    roles=sorted(df["Job Role"].dropna().unique())
    selected_dept=c1.multiselect("Department",departments,default=departments)
    selected_role=c2.multiselect("Job role",roles,default=roles)
    status=c3.multiselect("Attrition status",["Stayed","Left"],default=["Stayed","Left"])
fdf=df[df["Department"].isin(selected_dept)&df["Job Role"].isin(selected_role)&df["Attrition Status"].isin(status)].copy()
if fdf.empty:
    st.warning("No records match the selected filters. Adjust filters to continue.")
    st.stop()

def kpi(label,value):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',unsafe_allow_html=True)

def interpretation(text):
    st.markdown(f'<div class="note"><b>HR interpretation:</b> {text}</div>',unsafe_allow_html=True)

if page=="1. HR Executive Dashboard":
    st.subheader("Workforce overview")
    total=len(fdf); left=int((fdf["Attrition Status"]=="Left").sum()); stayed=total-left
    vals=st.columns(6)
    for col,(label,value) in zip(vals,[("Total employees",f"{total:,}"),("Employees left",f"{left:,}"),
        ("Employees stayed",f"{stayed:,}"),("Attrition rate",f"{left/total*100:.1f}%"),
        ("Avg. satisfaction",f"{fdf['Satisfaction Score'].mean():.1f}/10"),("Avg. tenure",f"{fdf['Tenure'].mean():.1f} yrs")]):
        with col:kpi(label,value)
    a,b=st.columns(2)
    with a:
        fig=px.pie(fdf,names="Attrition Status",hole=.55,title="Attrition distribution",
                   color="Attrition Status",color_discrete_map={"Stayed":TEAL,"Left":"#E07A5F"})
        st.plotly_chart(chart_layout(fig),use_container_width=True)
        interpretation(f"{left/total*100:.1f}% of the filtered population is marked as left. Compare this with an organization's own historical baseline before setting targets.")
    with b:
        d=group_attrition(fdf,"Department")
        fig=px.bar(d,x="Department",y="Attrition Rate",color="Attrition Rate",color_continuous_scale="Teal",
                   title="Department-wise attrition rate (%)",text_auto=".1f")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
        interpretation("Department rates are descriptive. Small departments can show volatile percentages; review headcount alongside rates.")
    a,b=st.columns(2)
    with a:
        r=group_attrition(fdf,"Job Role").sort_values("Attrition Rate")
        fig=px.bar(r,x="Attrition Rate",y="Job Role",orientation="h",title="Job-role attrition rate (%)")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    with b:
        fig=px.histogram(fdf,x="Tenure",color="Attrition Status",barmode="overlay",nbins=16,
                         title="Tenure distribution by attrition status",opacity=.75)
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    interpretation("A concentration of exits among shorter-tenure employees can motivate onboarding and early-career stay interviews. It does not establish why employees leave.")
    fig=px.histogram(fdf,x="Department",color="Attrition Status",barmode="group",title="Employee distribution by department")
    st.plotly_chart(chart_layout(fig),use_container_width=True)

elif page=="2. Exploratory Data Analysis":
    st.subheader("Exploratory data analysis")
    st.write("Explore distributions and compare employees marked Stayed versus Left.")
    c1,c2=st.columns(2)
    with c1:
        col=st.selectbox("Numerical variable",NUMERIC,index=NUMERIC.index("Satisfaction Score"))
        fig=px.histogram(fdf,x=col,color="Attrition Status",barmode="overlay",marginal="box",opacity=.65,
                         title=f"{col}: distribution by attrition")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
        means=fdf.groupby("Attrition Status")[col].mean().to_dict()
        interpretation(f"Group averages: {', '.join(f'{k}: {v:.2f}' for k,v in means.items())}. Examine spread and overlap; averages alone may hide important variation.")
    with c2:
        cat=st.selectbox("Categorical variable",["Department","Job Role","Promotion History","Overtime"])
        rates=group_attrition(fdf,cat)
        fig=px.bar(rates,x=cat,y="Attrition Rate",color="Attrition Rate",color_continuous_scale="Teal",
                   title=f"Attrition rate by {cat}",text_auto=".1f")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
        interpretation("Compare subgroup sizes before interpreting a high rate. A rate difference is a signal for investigation, not a causal explanation.")
    a,b=st.columns(2)
    with a:
        fig=px.box(fdf,x="Attrition Status",y="Salary",color="Attrition Status",points="outliers",title="Salary by attrition status")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    with b:
        fig=px.scatter(fdf,x="Tenure",y="Satisfaction Score",color="Attrition Status",size="Training Hours",
                       hover_data=[],title="Tenure vs satisfaction (bubble size = training hours)")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    corr=numeric_correlations(fdf)
    fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,title="Numeric correlation heatmap")
    st.plotly_chart(chart_layout(fig),use_container_width=True)
    interpretation("Correlation describes linear co-movement, not cause and effect. The attrition indicator is binary; categorical predictors are better examined with contingency tables and suitable tests.")
    st.subheader("Cross-tabulation")
    cross=st.selectbox("Rows",["Department","Promotion History","Overtime","Work-Life Balance"])
    tab=pd.crosstab(fdf[cross],fdf["Attrition Status"],margins=True)
    st.dataframe(tab,use_container_width=True)

elif page=="3. Attrition Drivers & Statistics":
    st.subheader("Statistical evidence")
    st.caption("Tests use the currently filtered dataset. P-values are not measures of practical importance.")
    comp=descriptive_comparison(fdf)
    st.markdown("**Descriptive comparison**")
    st.dataframe(comp.round(3),use_container_width=True)
    tests=statistical_tests(fdf)
    if tests.empty: st.info("Not enough variation or records to run the selected tests.")
    else:
        st.dataframe(tests[["Variable","Test","Statistic","P-value","Effect size","Effect value","Interpretation"]].round(4),use_container_width=True)
        variable=st.selectbox("Inspect test details",tests["Variable"].tolist())
        row=tests[tests["Variable"]==variable].iloc[0]
        st.markdown(f"**{row['Test']} — {variable}**")
        st.write("H₀:",row["H0"]); st.write("H₁:",row["H1"])
        st.write(f"Test statistic: {row['Statistic']:.4f} | p-value: {row['P-value']:.5f}")
        st.write(f"Effect size: {row['Effect size']} = {row['Effect value']:.3f}")
        interpretation(f"{row['Interpretation']} {row['Managerial implication']}")
    st.info("Numeric variables: Welch's independent-samples t-test (does not assume equal variances), with Cohen's d. Categorical variables: Pearson chi-square test of independence, with Cramér's V. For strongly non-normal small samples, consider a Mann–Whitney sensitivity check in a formal study.")
    corr=numeric_correlations(fdf)
    st.markdown("**Correlation matrix (numeric variables only)**")
    st.dataframe(corr.round(2),use_container_width=True)
    st.warning("Statistical significance can be affected by sample size and multiple comparisons. Validate findings with context, confidence intervals and repeat observations.")

elif page=="4. Machine Learning Risk Analysis":
    st.subheader("Model comparison")
    st.write("Models estimate aggregate attrition propensity patterns from a stratified 80:20 holdout split. Employee ID and target are excluded from predictors.")
    try:
        with st.spinner("Training three models..."):
            results,(Xtest,ytest)=cached_models(fdf.to_json(orient="split",date_format="iso"))
        metric_df=pd.DataFrame({name:res["metrics"] for name,res in results.items()}).T
        st.dataframe(metric_df.style.format("{:.3f}"),use_container_width=True)
        selected=st.selectbox("Model details",list(results.keys()))
        res=results[selected]
        a,b=st.columns(2)
        with a:
            cm=res["confusion_matrix"]
            fig=px.imshow(cm,text_auto=True,x=["Predicted Stayed","Predicted Left"],y=["Actual Stayed","Actual Left"],
                          color_continuous_scale="Blues",title=f"{selected}: confusion matrix")
            st.plotly_chart(chart_layout(fig),use_container_width=True)
        with b:
            fpr,tpr,_=res["roc"]
            fig=go.Figure(); fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"AUC {res['metrics']['ROC-AUC']:.3f}"))
            fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Chance",line=dict(dash="dash")))
            fig.update_layout(title="ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate")
            st.plotly_chart(chart_layout(fig),use_container_width=True)
        imp=permutation_importances(res["pipeline"],Xtest,ytest)
        fig=px.bar(imp.head(12).sort_values("Importance"),x="Importance",y="Feature",orientation="h",
                   error_x="Std",title="Permutation feature importance (holdout ROC-AUC)")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
        interpretation("Recall measures how many actual leavers are detected; precision measures how many flagged cases are truly leavers in the holdout. F1 balances both. ROC-AUC measures ranking discrimination. Accuracy alone can look high when the majority class dominates.")
        st.warning("Predictions are not proof that an employee will leave. This application deliberately does not display individual risk scores. Use model results only to inform aggregate, supportive HR interventions.")
    except Exception as e:
        st.error(f"Model training could not complete: {e}")

elif page=="5. Organizational Risk Patterns":
    st.subheader("Aggregate organizational segments")
    seg=risk_segments(fdf)
    if seg.empty: st.info("No segments meet the minimum group-size threshold of 8.")
    else:
        st.caption("Only aggregated groups with at least 8 employees are shown. No employee identifiers or individual risk scores are exposed.")
        st.dataframe(seg.head(30).round({"Attrition Rate (%)":1}),use_container_width=True)
        top=seg.head(15).copy()
        top["Segment"]=top[["Department","Tenure Band","Satisfaction Band","Overtime","Work-Life Balance","Promotion History"]].astype(str).agg(" | ".join,axis=1)
        fig=px.bar(top.sort_values("Attrition Rate (%)"),x="Attrition Rate (%)",y="Segment",orientation="h",
                   color="Attrition Rate (%)",color_continuous_scale="Teal",title="Higher observed attrition segments")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
        interpretation("Prioritize listening and work-design reviews in segments with both elevated rates and sufficient headcount. Segment rates are historical descriptions, not employee-level forecasts.")
    dept=group_attrition(fdf,"Department")
    st.plotly_chart(chart_layout(px.bar(dept,x="Department",y="Attrition Rate",title="Department comparison")),use_container_width=True)
    st.markdown("**Retention prioritization principle:** combine rate, headcount, business criticality, employee feedback and intervention feasibility—not rate rank alone.")

elif page=="6. GenAI Retention Recommendations":
    st.subheader("Evidence-grounded retention strategy")
    evidence=build_evidence_summary(fdf)
    with st.expander("Evidence passed to recommendation engine"):
        st.json(evidence)
    api_key=st.text_input("Optional OpenAI API key (used only for this session)",type="password",
                          help="Leave blank to use the built-in rule-based recommendation engine or OPENAI_API_KEY in Streamlit secrets.")
    try:
        secrets_key=st.secrets.get("OPENAI_API_KEY","")
    except Exception:
        secrets_key=""
    if st.button("Generate retention recommendations",type="primary"):
        recs,source=generate_recommendations(evidence,api_key=api_key or secrets_key or None)
        st.session_state.recommendations=recs; st.session_state.rec_source=source
    if "recommendations" in st.session_state:
        st.caption(st.session_state.rec_source)
        for i,r in enumerate(st.session_state.recommendations,1):
            with st.container(border=True):
                st.markdown(f"**{i}. {r.get('problem','Retention opportunity')}**")
                st.write("Priority:",r.get("priority","Not specified"),"| Feasibility:",r.get("feasibility","Not specified"))
                st.write("Evidence:",r.get("evidence","Not supplied"))
                st.write("Recommended action:",r.get("intervention",""))
                st.write("Why it may help:",r.get("rationale",""))
                st.write("Measure effectiveness:",r.get("measurement",""))
    else:
        st.info("Select Generate to create recommendations. Rule-based recommendations work without an API key.")
    st.warning("Recommendations are hypotheses for HR review, not guaranteed interventions. Consult employees and managers, pilot changes, and evaluate outcomes.")

elif page=="7. What-If Scenario Simulator":
    st.subheader("What-if scenario simulator")
    st.write("A predictive scenario changes workforce-level feature distributions and scores them with the selected trained model. It is not a causal impact estimate.")
    try:
        results,(Xtest,ytest)=cached_models(fdf.to_json(orient="split",date_format="iso"))
        model_name=st.selectbox("Scenario model",list(results.keys()))
        model=results[model_name]["pipeline"]
        st.markdown("**Intervention assumptions**")
        c1,c2,c3=st.columns(3)
        training=c1.slider("Average annual training hours",0,80,30)
        promotion=c2.slider("Promotion rate (%)",0,100,40)/100
        satisfaction=c3.slider("Average satisfaction (1–10)",1.0,10.0,7.0,.5)
        wlb=st.slider("Average work-life balance (1–5)",1.0,5.0,3.5,.5)
        overtime=st.slider("Overtime prevalence (%)",0,100,25)/100
        if st.button("Run scenario",type="primary"):
            result=scenario_estimate(fdf,model,training,promotion,wlb,overtime,satisfaction)
            st.session_state.scenario_result=result
        if "scenario_result" in st.session_state:
            r=st.session_state.scenario_result
            a,b,c=st.columns(3)
            with a:kpi("Baseline mean predicted propensity",f"{r['baseline']:.1f}%")
            with b:kpi("Scenario mean predicted propensity",f"{r['scenario']:.1f}%")
            with c:kpi("Difference",f"{r['difference']:+.1f} pp")
            d=r["department"].melt(id_vars="Department",var_name="Scenario",value_name="Estimated attrition (%)")
            fig=px.bar(d,x="Department",y="Estimated attrition (%)",color="Scenario",barmode="group",
                       title="Department-level predictive propensity comparison")
            st.plotly_chart(chart_layout(fig),use_container_width=True)
            interpretation("The displayed values are average model-predicted propensities, not calibrated forecasts of actual exits. They are conditional on the trained model and simulated feature assumptions; movement reflects learned associations, not a proven causal effect.")
    except Exception as e:
        st.error(f"Scenario analysis unavailable: {e}")
    st.warning("Use this as a planning sensitivity exercise. A credible causal estimate requires a designed intervention evaluation (for example, a randomized or carefully matched pilot), not slider movement alone.")

else:
    st.subheader("Dataset management & methodology")
    st.write("Current data source:",st.session_state.source)
    u=st.file_uploader("Upload employee CSV (must contain all required columns)",type=["csv"])
    if u is not None:
        try:
            uploaded=pd.read_csv(u)
            cleaned,notes=validate_and_clean(uploaded)
            if st.button("Use uploaded dataset"):
                st.session_state.data=cleaned; st.session_state.source=f"Uploaded CSV • {len(cleaned):,} valid rows"
                st.session_state.pop("recommendations",None); st.session_state.pop("scenario_result",None)
                st.rerun()
            st.success(f"Validation passed: {len(cleaned):,} rows.")
            for note in notes: st.info(note)
            st.dataframe(cleaned.head(20),use_container_width=True)
        except Exception as e: st.error(f"CSV validation failed: {e}")
    st.markdown("**Dataset preview**")
    st.dataframe(df.head(30),use_container_width=True)
    a,b=st.columns(2)
    with a:
        st.markdown("**Dataset statistics**")
        st.dataframe(df.describe(include="all").T,use_container_width=True)
    with b:
        st.markdown("**Missing values**")
        st.dataframe(df.isna().sum().rename("Missing count"),use_container_width=True)
    csv=df.to_csv(index=False).encode("utf-8")
    st.download_button("Download current dataset (CSV)",csv,"employee_attrition.csv","text/csv")
    report=f"""# Employee Attrition Analytics Report\n\nSource: {st.session_state.source}\n\nEmployees: {len(df)}\n\nAttrition rate: {attrition_rate(df):.2f}%\n\nThis report is a lightweight export of dataset metadata. Findings are descriptive, not causal.\n"""
    st.download_button("Download methodology summary (Markdown)",report,"hr_analytics_summary.md","text/markdown")
    st.markdown("### Statistical techniques")
    st.markdown("- **Attrition rate:** leavers divided by the selected employee population.\n- **Welch t-test:** compares numeric group means without assuming equal variances; Cohen's d gives standardized difference.\n- **Chi-square test:** tests independence between categorical group and attrition; Cramér's V summarizes association strength.\n- **Correlation:** describes numeric co-movement only; it does not prove causation.")
    st.markdown("### Machine-learning methodology")
    st.markdown("An 80:20 stratified train/test split is used. Numeric features are median-imputed and standardized; categorical features are mode-imputed and one-hot encoded. Preprocessing is fitted inside each pipeline on training data only. Logistic Regression, a depth-limited Decision Tree and Random Forest are compared.")
    st.markdown("### GenAI recommendation methodology")
    st.markdown("Aggregate evidence is passed to an optional LLM prompt with strict instructions to avoid unsupported claims. If no key is supplied or the API fails, transparent rule-based recommendations are used.")
    st.markdown("### Scenario methodology")
    st.markdown("The simulator constructs a hypothetical workforce-level feature frame and averages model-predicted probabilities. It is a model-conditional prediction, not an estimate of intervention-caused attrition reduction.")
    st.markdown("### Ethical AI")
    st.error("This is a decision-support tool. Do not use it to rank, monitor, penalize, deny benefits to, or make employment decisions about individual employees. Use authorized, representative data; minimize access; disclose limitations; validate findings with human judgment and employee voice.")

st.sidebar.divider()
st.sidebar.caption("Synthetic demonstration • Not for employment decisions")
