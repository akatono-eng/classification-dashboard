#Creating a dashboar for classification
import streamlit as st
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(r"D:\PDGP\MODEULE 4\ML\heart.csv")  

X = df.drop("target", axis=1)   # features
y = df["target"]                # target (1 = disease, 0 = no disease)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train models
# -----------------------------
nb_model = GaussianNB().fit(X_train, y_train)
log_model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
knn_model = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
svm_model = SVC(kernel='rbf', probability=True).fit(X_train, y_train)

models = {
    "Naïve Bayes": nb_model,
    "Logistic Regression": log_model,
    "k-Nearest Neighbors": knn_model,
    "Support Vector Machine": svm_model
}

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("❤️ Heart Disease Classification Dashboard")

# Sidebar model selection
model_choice = st.sidebar.selectbox("Select Classifier", list(models.keys()))

# Input fields for patient features
st.write("### Enter Patient Details")
inputs = {}
for col in X.columns:
    inputs[col] = st.number_input(f"{col}", value=float(X[col].mean()))

input_df = pd.DataFrame([inputs])

# Prediction
if st.button("Classify"):
    selected_model = models[model_choice]
    prediction = selected_model.predict(input_df)[0]
    st.write(f"### Prediction: {'Heart Disease' if prediction==1 else 'No Heart Disease'}")

# -----------------------------
# -----------------------------
# Evaluation metrics + visuals
# -----------------------------
results = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()
    results.append([name, acc, prec, rec, f1, roc, tn, fp, fn, tp])

    # --- Confusion Matrix Heatmap ---
    st.write(f"### Confusion Matrix: {name}")
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # --- ROC Curve ---
    st.write(f"### ROC Curve: {name}")
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:,1])
    fig2, ax2 = plt.subplots()
    ax2.plot(fpr, tpr, label=f"{name} (AUC = {roc:.2f})")
    ax2.plot([0,1],[0,1],'k--')
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right")
    st.pyplot(fig2)

# --- Metrics Table ---
results_df = pd.DataFrame(
    results,
    columns=["Model","Accuracy","Precision","Recall","F1","ROC-AUC","TN","FP","FN","TP"]
)
st.write("### Model Evaluation Metrics")
st.dataframe(results_df)