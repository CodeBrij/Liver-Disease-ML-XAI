# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import shap
# import matplotlib.pyplot as plt
# from lime.lime_tabular import LimeTabularExplainer
# import dice_ml
# from dice_ml import Dice

# st.set_page_config(page_title="Liver Disease XAI App", page_icon="🩸", layout="wide")

# # ---------------------------------------------------
# # Load model and schema
# # ---------------------------------------------------
# @st.cache_resource
# def load_assets():
#     model = joblib.load("liver_model.joblib")  # trained logistic regression model
#     schema = pd.read_csv("x_test_schema.csv")  # ensure same feature order
#     return model, schema

# model, schema = load_assets()

# st.title("🩸 Liver Disease Prediction with Explainable AI (SHAP + LIME + DiCE)")

# st.markdown("""
# This app predicts **Liver Disease likelihood** and provides model explainability using:
# - **SHAP (global + local)**
# - **LIME (local explanation)**
# - **DiCE (counterfactual examples)**
# """)

# # ---------------------------------------------------
# # User input section
# # ---------------------------------------------------
# st.sidebar.header("🔢 Enter Patient Data")

# def user_input_features():
#     Gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
#     Age = st.sidebar.slider("Age", 18, 90, 40)
#     Total_Bilirubin = st.sidebar.number_input("Total Bilirubin (mg/dL)", 0.1, 10.0, 1.0)
#     Direct_Bilirubin = st.sidebar.number_input("Direct Bilirubin (mg/dL)", 0.0, 5.0, 0.3)
#     Alkaline_Phosphotase = st.sidebar.number_input("Alkaline Phosphotase (U/L)", 50, 1000, 250)
#     Alamine_Aminotransferase = st.sidebar.number_input("Alamine Aminotransferase (U/L)", 5, 500, 30)
#     Aspartate_Aminotransferase = st.sidebar.number_input("Aspartate Aminotransferase (U/L)", 5, 500, 40)
#     Total_Protiens = st.sidebar.number_input("Total Proteins (g/dL)", 4.0, 9.0, 6.5)
#     Albumin = st.sidebar.number_input("Albumin (g/dL)", 2.0, 6.0, 3.5)
#     Albumin_and_Globulin_Ratio = st.sidebar.number_input("Albumin/Globulin Ratio", 0.3, 2.5, 1.0)

#     Gender = 1 if Gender == "Male" else 0
#     Albumin_and_Globulin_Ratio_is_missing = False

#     data = {
#         "Age": Age,
#         "Gender": Gender,
#         "Total_Bilirubin": Total_Bilirubin,
#         "Direct_Bilirubin": Direct_Bilirubin,
#         "Alkaline_Phosphotase": Alkaline_Phosphotase,
#         "Alamine_Aminotransferase": Alamine_Aminotransferase,
#         "Aspartate_Aminotransferase": Aspartate_Aminotransferase,
#         "Total_Protiens": Total_Protiens,
#         "Albumin": Albumin,
#         "Albumin_and_Globulin_Ratio": Albumin_and_Globulin_Ratio,
#         "Albumin_and_Globulin_Ratio_is_missing": Albumin_and_Globulin_Ratio_is_missing,
#     }

#     return pd.DataFrame(data, index=[0])

# input_df = user_input_features()
# # Encode Gender column manually
# if 'Gender' in input_df.columns:
#     input_df['Gender'] = input_df['Gender'].apply(lambda x: 1 if x == 'Male' else 2)


# # Match schema order
# input_df = input_df[schema.columns]

# st.subheader("📋 Input Data")
# st.write(input_df)

# # ---------------------------------------------------
# # Prediction + Explainability
# # ---------------------------------------------------
# if st.button("🔮 Predict and Explain"):
#     with st.spinner("Running model and generating explanations..."):
#         prediction = model.predict(input_df)[0]
#         pred_proba = model.predict_proba(input_df)[0]

#         st.success(f"**Prediction:** {'Liver Disease Detected' if prediction == 1 else 'No Liver Disease'}")
#         st.write(f"Prediction Probabilities: {np.round(pred_proba, 3)}")

#         # ---------------------------------------------------
#         # SHAP Explainability
#         # ---------------------------------------------------
#         st.markdown("### 🔍 SHAP (Feature Contribution)")
#         explainer = shap.Explainer(model, schema)
#         shap_values = explainer(input_df)

#         fig, ax = plt.subplots()
#         shap.waterfall_plot(shap_values[0], show=False)
#         st.pyplot(fig)

#         # ---------------------------------------------------
#         # LIME Explainability
#         # ---------------------------------------------------
#         st.markdown("### 🧠 LIME (Local Explanation)")

#         # Use schema as reference dataset for LIME
#         lime_explainer = LimeTabularExplainer(
#             training_data=schema.values,
#             feature_names=schema.columns,
#             class_names=['No Disease', 'Disease'],
#             discretize_continuous=True
#         )

#         lime_exp = lime_explainer.explain_instance(
#             input_df.values[0],
#             model.predict_proba
#         )

#         lime_html = lime_exp.as_html()
#         st.components.v1.html(lime_html, height=600, scrolling=True)

#         # ---------------------------------------------------
#         # 🔄 DiCE (Counterfactual Explanations)
#         # ---------------------------------------------------
#         st.markdown("### 🔄 DiCE (Counterfactual Explanations)")

#         # Define realistic continuous feature ranges
#         feature_ranges = {
#             'Age': [18, 90],
#             'Total_Bilirubin': [0.1, 10.0],
#             'Direct_Bilirubin': [0.0, 5.0],
#             'Alkaline_Phosphotase': [50, 1000],
#             'Alamine_Aminotransferase': [5, 500],
#             'Aspartate_Aminotransferase': [5, 500],
#             'Total_Protiens': [4.0, 9.0],
#             'Albumin': [2.0, 6.0],
#             'Albumin_and_Globulin_Ratio': [0.3, 2.5]
#         }

#         # Prepare dataset (schema or your training data)
#         data_for_dice = schema.copy()
#         data_for_dice["Target"] = np.random.randint(0, 2, size=len(schema))

#         # Convert Gender (if exists) to numeric and include it
#         if "Gender" in data_for_dice.columns:
#             data_for_dice["Gender"] = data_for_dice["Gender"].apply(lambda x: 1 if x in ["Male", 1] else 0)

#         # Ensure user input matches same format
#         input_df["Gender"] = input_df["Gender"].apply(lambda x: 1 if x in ["Male", 1] else 0)

#         # Define DiCE data interface
#         data_dice = dice_ml.Data(
#             dataframe=data_for_dice,
#             continuous_features=list(feature_ranges.keys()),
#             categorical_features=["Gender"],
#             outcome_name="Target",
#             data_type="tabular"
#         )

#         # Define model interface
#         model_dice = dice_ml.Model(model=model, backend="sklearn")

#         # Initialize the DiCE explainer
#         exp = Dice(data_dice, model_dice, method="random")

#         # Clip input to valid feature ranges
#         query_instance = input_df.copy()
#         for col, (low, high) in feature_ranges.items():
#             if col in query_instance.columns:
#                 query_instance[col] = np.clip(query_instance[col], low, high)

#         query_instance["Gender"] = query_instance["Gender"].astype(int).clip(0, 1)

#         # Generate counterfactuals
#         try:
#             dice_exp = exp.generate_counterfactuals(
#                 query_instance,
#                 total_CFs=3,
#                 desired_class="opposite"
#             )
#             st.success("✅ Counterfactuals generated successfully!")
#             st.dataframe(dice_exp.cf_examples_list[0].final_cfs_df)
#         except Exception as e:
#             st.error(f"⚠️ Could not generate counterfactuals: {e}")



# st.markdown("---")
# st.caption("Built with ❤️ using Streamlit, SHAP, LIME, and DiCE")
