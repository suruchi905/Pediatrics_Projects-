import streamlit as st
from catboost import CatBoostClassifier
import pandas as pd
import zipfile
import os

# ------------------------------
# 🧠 Streamlit Setup
# ------------------------------
st.set_page_config(page_title="Adaptive Pediatric Disease Detection", page_icon="🩺", layout="centered")

st.title("👶 Adaptive ML System for Pediatric Disease Detection")
st.caption("Real-time learning model with doctor feedback loop (CatBoost + Streamlit)")
st.divider()

# ------------------------------
# 📦 Load dataset (optional)
# ------------------------------
DATA_PATH = "Synthetic-Infant-Health-Data.csv.zip"

if os.path.exists(DATA_PATH):
    with zipfile.ZipFile(DATA_PATH, "r") as z:
        z.extractall("data")
    csv_path = os.path.join("data", "Synthetic-Infant-Health-Data.csv")
    df = pd.read_csv(csv_path)
    st.success(f"✅ Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns.")
else:
    st.warning("⚠️ Dataset not found — only manual input mode will work.")

# ------------------------------
# 🧩 Initialize Model and Data Storage
# ------------------------------
if "cat_model" not in st.session_state:
    model = CatBoostClassifier(
        iterations=100,
        learning_rate=0.1,
        depth=6,
        verbose=False,
        loss_function="Logloss",
        random_seed=42
    )
    st.session_state.cat_model = model
    st.session_state.training_data = pd.DataFrame(columns=["age_months", "weight_kg", "temperature_c", "symptom", "label"])
    st.session_state.trained = False

model = st.session_state.cat_model

# ------------------------------
# 🧾 Patient Input Form
# ------------------------------
with st.form("patient_form"):
    st.subheader("🩺 Enter Patient Information")
    age = st.number_input("Age (in months)", min_value=0, max_value=240, value=12, step=1)
    weight = st.number_input("Weight (kg)", min_value=1.0, max_value=100.0, value=10.0, step=0.1)
    temp = st.number_input("Temperature (°C)", min_value=30.0, max_value=45.0, value=37.0, step=0.1)
    symptom = st.selectbox("Primary Symptom", ["Cough", "Fever", "Rash", "Vomiting", "Other"])
    submitted = st.form_submit_button("Predict Disease Risk")

# ------------------------------
# 🔍 Model Prediction
# ------------------------------
if submitted:
    x = pd.DataFrame([{
        "age_months": age,
        "weight_kg": weight,
        "temperature_c": temp,
        "symptom": symptom,
    }])

    if st.session_state.trained:
        y_pred_prob = model.predict_proba(x)[0][1]
        y_pred_label = model.predict(x)[0]
        st.subheader("🧩 Predicted Disease Risk:")
        st.write(f"**Predicted Probability:** {y_pred_prob:.2%}")
        st.write(f"**Prediction (Label):** {'Disease (1)' if y_pred_label == 1 else 'Healthy (0)'}")
    else:
        st.info("⚠️ Model not trained yet. Please provide feedback to start training.")

    st.divider()
    st.info("💡 Provide doctor feedback to improve model adaptively.")
    feedback = st.radio(
        "Doctor Feedback (actual diagnosis)",
        options=["Healthy (0)", "Disease (1)"],
        horizontal=True,
    )

    if st.button("Update Model with Feedback"):
        y_true = 1 if "1" in feedback else 0
        new_row = {
            "age_months": age,
            "weight_kg": weight,
            "temperature_c": temp,
            "symptom": symptom,
            "label": y_true,
        }
        st.session_state.training_data = pd.concat(
            [st.session_state.training_data, pd.DataFrame([new_row])],
            ignore_index=True
        )

        data = st.session_state.training_data
        X = data[["age_months", "weight_kg", "temperature_c", "symptom"]]
        y = data["label"]

        model.fit(X, y, cat_features=["symptom"], verbose=False)
        st.session_state.trained = True

        st.success("✅ Model retrained with new feedback!")
        st.write(f"**Total Training Samples:** {len(data)}")

st.divider()
st.caption("Built with ❤️ using Streamlit and CatBoost")
