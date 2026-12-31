"""Leakage-aware classification model training and evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                             roc_auc_score,confusion_matrix,roc_curve)
from sklearn.inspection import permutation_importance

TARGET="Attrition Status"
DROP=["Employee ID",TARGET]
NUM=["Years of Experience","Tenure","Salary","Performance Rating","Satisfaction Score","Training Hours","Work-Life Balance"]
CAT=["Department","Job Role","Promotion History","Overtime"]

def train_and_evaluate(df, random_state=42):
    data=df.dropna(subset=[TARGET]).copy()
    X=data.drop(columns=DROP,errors="ignore")
    y=(data[TARGET]=="Left").astype(int)
    if y.nunique()!=2 or y.value_counts().min()<2:
        raise ValueError("Both attrition classes need at least two records.")
    pre=ColumnTransformer([
        ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                         ("onehot",OneHotEncoder(handle_unknown="ignore"))]),CAT)
    ])
    models={
        "Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced"),
        "Decision Tree":DecisionTreeClassifier(max_depth=5,min_samples_leaf=12,class_weight="balanced",random_state=random_state),
        "Random Forest":RandomForestClassifier(n_estimators=350,min_samples_leaf=5,class_weight="balanced_subsample",
                                                random_state=random_state,n_jobs=-1)
    }
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=random_state)
    output={}
    for name,est in models.items():
        pipe=Pipeline([("preprocess",pre),("model",est)])
        pipe.fit(Xtr,ytr)
        pred=pipe.predict(Xte)
        prob=pipe.predict_proba(Xte)[:,1]
        output[name]={
            "pipeline":pipe,
            "metrics":{"Accuracy":accuracy_score(yte,pred),"Precision":precision_score(yte,pred,zero_division=0),
                       "Recall":recall_score(yte,pred,zero_division=0),"F1-score":f1_score(yte,pred,zero_division=0),
                       "ROC-AUC":roc_auc_score(yte,prob)},
            "confusion_matrix":confusion_matrix(yte,pred,labels=[0,1]),
            "roc":roc_curve(yte,prob),
        }
    return output, (Xte,yte)

def permutation_importances(pipeline, X_test, y_test, n_repeats=8):
    result=permutation_importance(pipeline,X_test,y_test,n_repeats=n_repeats,random_state=42,
                                  scoring="roc_auc",n_jobs=-1)
    return pd.DataFrame({"Feature":X_test.columns,"Importance":result.importances_mean,
                         "Std":result.importances_std}).sort_values("Importance",ascending=False)
