
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
import dice_ml
from dice_ml import Dice

st.set_page_config(page_title="Liver Disease XAI App", page_icon="🩸", layout="wide")

# ---------------------------
# Helper: sanitize dataframe
# ---------------------------
def sanitize_df(df):
    """
    Convert boolean-like strings to 0/1, numeric-like strings to numbers,
    and leave other categorical columns as compact integer codes only if necessary.
    """
    df = df.copy()
    for col in df.columns:
        # First handle obvious True/False strings
        if df[col].dropna().astype(str).str.lower().isin(['true', 'false']).all():
            df[col] = df[col].map({'True': 1, 'False': 0, 'true': 1, 'false': 0, True: 1, False: 0})
            df[col] = df[col].astype(int)
            continue

        # Try convert to numeric (safe)
        coerced = pd.to_numeric(df[col], errors='coerce')
        if coerced.notna().any():
            # If a majority can be coerced to number, use numeric conversion
            if coerced.notna().sum() / max(1, len(coerced)) > 0.5:
                df[col] = coerced
                continue

        # Otherwise, map other object categories to integer codes (deterministic)
        if df[col].dtype == 'object' or pd.api.types.is_categorical_dtype(df[col]):
            df[col], _ = pd.factorize(df[col])
    return df

# ---------------------------
# Load assets
# ---------------------------
@st.cache_resource
def load_assets():
    model = joblib.load("liver_model.joblib")        # your saved model
    schema = pd.read_csv("x_test_schema.csv")       # saved sample/features used in training
    return model, schema

model, schema_raw = load_assets()

# sanitize schema -> ensure booleans & numeric types are proper
schema = sanitize_df(schema_raw)

st.title("🩸 Liver Disease Prediction with Explainable AI (SHAP + LIME + DiCE)")
st.markdown("Enter patient values on the left, then press **Predict and Explain**.")

# ---------------------------
# Sidebar: user input
# ---------------------------
st.sidebar.header("Patient data")

def user_input_features():
    gender_choice = st.sidebar.selectbox("Gender", ["Male", "Female"])
    Age = st.sidebar.slider("Age", 18, 90, 40)
    Total_Bilirubin = st.sidebar.number_input("Total Bilirubin (mg/dL)", 0.1, 10.0, 1.0, step=0.1)
    Direct_Bilirubin = st.sidebar.number_input("Direct Bilirubin (mg/dL)", 0.0, 5.0, 0.3, step=0.1)
    Alkaline_Phosphotase = st.sidebar.number_input("Alkaline Phosphotase (U/L)", 50, 2000, 250, step=1)
    Alamine_Aminotransferase = st.sidebar.number_input("Alamine Aminotransferase (U/L)", 5, 2000, 30, step=1)
    Aspartate_Aminotransferase = st.sidebar.number_input("Aspartate Aminotransferase (U/L)", 5, 2000, 40, step=1)
    Total_Protiens = st.sidebar.number_input("Total Proteins (g/dL)", 4.0, 9.0, 6.5, step=0.1)
    Albumin = st.sidebar.number_input("Albumin (g/dL)", 2.0, 6.0, 3.5, step=0.1)
    Albumin_and_Globulin_Ratio = st.sidebar.number_input("Albumin/Globulin Ratio", 0.3, 2.5, 1.0, step=0.1)
    # If your model used missing-flag column:
    Albumin_and_Globulin_Ratio_is_missing = st.sidebar.checkbox("Albumin/Globulin Ratio missing?", value=False)

    # deterministic encoding consistent with training:
    Gender = 1 if gender_choice == "Male" else 0
    Albumin_and_Globulin_Ratio_is_missing = 1 if Albumin_and_Globulin_Ratio_is_missing else 0

    data = {
        "Age": Age,
        "Gender": Gender,
        "Total_Bilirubin": Total_Bilirubin,
        "Direct_Bilirubin": Direct_Bilirubin,
        "Alkaline_Phosphotase": Alkaline_Phosphotase,
        "Alamine_Aminotransferase": Alamine_Aminotransferase,
        "Aspartate_Aminotransferase": Aspartate_Aminotransferase,
        "Total_Protiens": Total_Protiens,
        "Albumin": Albumin,
        "Albumin_and_Globulin_Ratio": Albumin_and_Globulin_Ratio,
        "Albumin_and_Globulin_Ratio_is_missing": Albumin_and_Globulin_Ratio_is_missing,
    }

    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Important: ensure input columns match schema order and types
# If schema contains any extra columns (e.g., other _is_missing flags), add default 0s
for col in schema.columns:
    if col not in input_df.columns and col != 'Target':
        # add a sensible default
        input_df[col] = 0

# Reorder input to schema column order (exclude Target if present)
model_features = [c for c in schema.columns if c != 'Target']
input_df = input_df[model_features]

# sanitize input_df as well (convert any 'False' strings etc.)
input_df = sanitize_df(input_df)

st.subheader("Input")
st.write(input_df)

# ---------------------------
# Prediction + XAI
# ---------------------------
if st.button("Predict and Explain"):
    try:
        pred = model.predict(input_df)[0]
        pred_proba = model.predict_proba(input_df)[0]
    except Exception as e:
        st.error(f"Model prediction failed: {e}")
        raise

    st.success(f"Prediction: {'Liver Disease' if pred == 1 else 'No Liver Disease'}")
    st.write("Probabilities (model output):")
    st.write(dict(zip(model.classes_.astype(str), np.round(pred_proba, 4))))

    # ---------------------------
    # SHAP
    # ---------------------------
    st.markdown("### SHAP explanation (waterfall for this instance)")
    try:
        explainer = shap.Explainer(model, schema[model_features])  # use sanitized schema as background
        shap_values = explainer(input_df)
        fig, ax = plt.subplots()
        shap.waterfall_plot(shap_values[0], show=False)
        st.pyplot(fig)
    except Exception as e:
        st.error(f"SHAP failed: {e}")

    # ---------------------------
    # LIME
    # ---------------------------
    st.markdown("### LIME explanation (local)")
    try:
        lime_explainer = LimeTabularExplainer(
            training_data=schema[model_features].values,
            feature_names=model_features,
            class_names=[str(c) for c in model.classes_],
            discretize_continuous=True
        )
        lime_exp = lime_explainer.explain_instance(input_df.values[0], model.predict_proba)
        st.components.v1.html(lime_exp.as_html(), height=600, scrolling=True)
    except Exception as e:
        st.error(f"LIME failed: {e}")

    # ---------------------------
    # DiCE
    # ---------------------------
    st.markdown("### DiCE (counterfactuals)")
    try:
        # define continuous ranges (your medically meaningful ranges)
        feature_ranges = {
            'Age': [18, 90],
            'Total_Bilirubin': [0.1, 10.0],
            'Direct_Bilirubin': [0.0, 5.0],
            'Alkaline_Phosphotase': [50, 1000],
            'Alamine_Aminotransferase': [5, 500],
            'Aspartate_Aminotransferase': [5, 500],
            'Total_Protiens': [4.0, 9.0],
            'Albumin': [2.0, 6.0],
            'Albumin_and_Globulin_Ratio': [0.3, 2.5]
        }

        # Prepare data_for_dice from sanitized schema and add random Target (DiCE needs outcome column)
        data_for_dice = schema.copy()
        data_for_dice['Target'] = np.random.randint(0, 2, size=len(data_for_dice))

        # Ensure Gender and missing-flags are numeric (0/1)
        if 'Gender' in data_for_dice.columns:
            data_for_dice['Gender'] = data_for_dice['Gender'].apply(lambda x: 1 if str(x).lower() in ['1', 'male', 'true'] else 0)
        # if your model had other boolean flags, ensure they are numeric
        bool_flag_cols = [c for c in data_for_dice.columns if c.endswith('_is_missing')]
        for c in bool_flag_cols:
            data_for_dice[c] = data_for_dice[c].apply(lambda x: 1 if str(x).lower() in ['1','true'] else 0)

        # DiCE: specify categorical_features if any
        categorical_features = []
        if 'Gender' in data_for_dice.columns:
            categorical_features.append('Gender')
        categorical_features += bool_flag_cols

        data_dice = dice_ml.Data(
            dataframe=data_for_dice,
            continuous_features=list(feature_ranges.keys()),
            categorical_features=categorical_features if categorical_features else None,
            outcome_name='Target',
            data_type="tabular"
        )

        model_dice = dice_ml.Model(model=model, backend="sklearn")
        exp = Dice(data_dice, model_dice, method="random")

        # Build query_instance: ensure numeric, clip ranges, ensure categorical values valid
        query_instance = input_df.copy()
        # clip continuous values
        for col, (low, high) in feature_ranges.items():
            if col in query_instance.columns:
                query_instance[col] = np.clip(query_instance[col].astype(float), low, high)
        # ensure gender and flags are ints (0/1)
        if 'Gender' in query_instance.columns:
            query_instance['Gender'] = query_instance['Gender'].apply(lambda x: int(x)).clip(0,1)
        for c in bool_flag_cols:
            if c in query_instance.columns:
                query_instance[c] = int(query_instance[c]) if str(query_instance[c].iloc[0]).lower() in ['1','true'] else 0

        # Finally generate counterfactuals
        dice_exp = exp.generate_counterfactuals(query_instance, total_CFs=3, desired_class="opposite")
        cf_df = dice_exp.cf_examples_list[0].final_cfs_df
        st.dataframe(cf_df)
    except Exception as e:
        st.error(f"⚠️ Could not generate counterfactuals: {e}")

st.caption("Built with Streamlit • SHAP • LIME • DiCE")
