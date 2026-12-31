"""Evidence-grounded HR recommendations with optional OpenAI integration."""
from __future__ import annotations
import json
import os

def rule_based_recommendations(evidence):
    recs=[]
    if evidence["overtime_rates"]:
        rates={r["Overtime"]:r["Attrition Rate"] for r in evidence["overtime_rates"]}
        if rates.get("Yes",0)>rates.get("No",0):
            recs.append({"priority":"High","problem":"Overtime group shows a higher observed attrition rate.",
              "evidence":f"Overtime: {rates.get('Yes',0):.1f}% vs non-overtime: {rates.get('No',0):.1f}%.",
              "intervention":"Review workload allocation, peak-period staffing, overtime approval and recovery time.",
              "rationale":"Reducing sustained workload pressure may improve employee experience; validate locally.",
              "measurement":"Track overtime hours, pulse-survey work-life balance and attrition rate quarterly.",
              "feasibility":"Medium"})
    if evidence["satisfaction_left"] < evidence["satisfaction_stayed"]:
        recs.append({"priority":"High","problem":"Leavers report lower average satisfaction in this dataset.",
          "evidence":f"Mean satisfaction: leavers {evidence['satisfaction_left']:.2f}/10; stayers {evidence['satisfaction_stayed']:.2f}/10.",
          "intervention":"Run confidential pulse surveys, structured stay interviews and manager listening sessions.",
          "rationale":"Can help uncover fixable friction points and support targeted action.",
          "measurement":"Monitor response rates, satisfaction trend and department-level attrition over 2–3 quarters.",
          "feasibility":"High"})
    if evidence["wlb_left"] < evidence["wlb_stayed"]:
        recs.append({"priority":"High","problem":"Lower work-life-balance scores are observed among leavers.",
          "evidence":f"Mean work-life balance: leavers {evidence['wlb_left']:.2f}/5; stayers {evidence['wlb_stayed']:.2f}/5.",
          "intervention":"Review staffing plans, shift predictability, meeting load and flexibility options.",
          "rationale":"Addresses potential work design issues rather than placing responsibility on individuals.",
          "measurement":"Track WLB pulse scores, absence trends and attrition by comparable team groups.",
          "feasibility":"Medium"})
    if evidence["training_left"] < evidence["training_stayed"]:
        recs.append({"priority":"Medium","problem":"Leavers have lower average annual training hours.",
          "evidence":f"Mean training: leavers {evidence['training_left']:.1f} hours; stayers {evidence['training_stayed']:.1f} hours.",
          "intervention":"Create role-based learning paths, mentoring and protected learning time.",
          "rationale":"Visible development opportunities may support capability and career growth.",
          "measurement":"Track learning participation, skill progression, internal mobility and retention.",
          "feasibility":"High"})
    recs.append({"priority":"Medium","problem":f"{evidence['highest_department']} has the highest observed department attrition rate.",
      "evidence":f"Observed rate {evidence['highest_department_rate']:.1f}% across the departments in the current dataset.",
      "intervention":"Conduct a department-level diagnostic with managers and employees before selecting interventions.",
      "rationale":"Local context may explain differences that aggregate metrics cannot reveal.",
      "measurement":"Set a baseline, document interventions and compare rates over subsequent quarters.",
      "feasibility":"Medium"})
    return recs

def generate_recommendations(evidence, api_key=None, model="gpt-4.1-mini"):
    """Use OpenAI only when a key is provided; always retain a safe local fallback."""
    fallback=rule_based_recommendations(evidence)
    key=api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return fallback, "Rule-based evidence summary (no API key configured)."
    try:
        from openai import OpenAI
        client=OpenAI(api_key=key)
        prompt=("You are an ethical HR analytics advisor. Use ONLY the JSON evidence below. "
                "Return a JSON object with a recommendations array of 3-5 practical recommendations with keys priority, problem, evidence, "
                "intervention, rationale, measurement, feasibility. Do not claim causation or guaranteed impact. "
                "No individual-level decisions, employee names or scores. If evidence is insufficient, say so.\n"
                + json.dumps(evidence,ensure_ascii=False))
        response=client.chat.completions.create(model=model,temperature=0.2,
                  messages=[{"role":"system","content":"Be cautious, evidence-bound, and non-punitive."},
                            {"role":"user","content":prompt}],
                  response_format={"type":"json_object"})
        payload=json.loads(response.choices[0].message.content)
        items=payload.get("recommendations",payload if isinstance(payload,list) else [])
        if not isinstance(items,list) or not items: return fallback,"API response was not usable; fallback shown."
        return items,"OpenAI-generated recommendations grounded in supplied aggregate evidence."
    except Exception as exc:
        return fallback,f"API unavailable or response invalid; rule-based fallback shown ({type(exc).__name__})."
