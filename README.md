## 🩸 Liver Disease Prediction with Explainable AI (SHAP + LIME + DiCE)

### 📖 Overview

This project is a **Streamlit-based web application** that predicts whether a person is likely to have **liver disease** based on their biochemical test results and demographic information.

Beyond prediction, the app uses **Explainable AI (XAI)** methods — **SHAP**, **LIME**, and **DiCE** — to show **why** the model made a specific prediction, what features influenced it most, and what small changes could flip the prediction.

---

### ⚙️ Key Features

| Method                  | Description                                                                         |
| ----------------------- | ----------------------------------------------------------------------------------- |
| **Model**               | Logistic Regression model trained on the *Indian Liver Patient Dataset (UCI)*       |
| **SHAP**                | Shows feature contributions visually (global + local explanations)                  |
| **LIME**                | Provides local interpretable model explanations (feature-wise)                      |
| **DiCE**                | Generates *counterfactual explanations* — “What should change to flip the outcome?” |
| **Interactive Input**   | Users can input lab values and demographic details to get instant predictions       |
| **Interpretation Text** | Automatic, human-readable medical-style summaries of model explanations             |

---

### 🧠 Machine Learning Model

* **Dataset:** [UCI Indian Liver Patient Dataset](https://www.kaggle.com/datasets/uciml/indian-liver-patient-records)
* **Algorithms Used:** Logistic Regression, KNN, Random Forest (best performing: Logistic Regression)
* **Preprocessing Steps:**

  * Label encoding for categorical columns (`Gender`)
  * Imputation of missing values using median
  * Creation of binary missing-indicator columns (`Albumin_and_Globulin_Ratio_is_missing`)
  * Train/test split (80/20)
* **Model File:** `liver_model.joblib`
* **Schema File:** `x_test_schema.csv` (used to keep consistent feature ordering and types)

---

### 🧩 Installation & Setup

#### Step 1: Clone the repository

```bash
git clone https://github.com/CodeBrij/Liver-Disease-ML-XAI.git
cd Liver-Disease-ML-XAI
```

#### Step 2: Create a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Mac/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

---

### 🧬 Step 4: Add the model & schema files

Ensure these files exist in your project root:

* `liver_model.joblib` — trained logistic regression model
* `x_test_schema.csv` — the same columns used during training

*(You can generate these from your Jupyter/Colab notebook where you trained the model.)*

---

### ▶️ Step 5: Run the Streamlit app

```bash
streamlit run app.py
```

Once it starts, Streamlit will open a local browser tab

---

### 🖥️ App Walkthrough

#### **1. Input Patient Data**

* On the sidebar, enter:

  * Gender
  * Age
  * Bilirubin levels
  * Enzyme values (ALT, AST, ALP)
  * Proteins, Albumin, and Albumin/Globulin ratio

#### **2. Prediction**

* The app uses the trained model to predict:

  * `1` = Liver Disease
  * `0` = No Liver Disease
* Displays probability scores for both classes.

#### **3. SHAP Explanation**

* A **waterfall plot** shows how each feature influenced the final prediction.
* Red = increased risk, Blue = reduced risk.

#### **4. LIME Explanation**

* Highlights **which feature ranges** led to the decision.
* Useful for local, per-patient interpretability.

#### **5. DiCE Counterfactuals**

* Suggests **what minimal feature changes** (like lowering enzyme values) would flip the prediction from “Disease” to “No Disease.”
* Helps understand the model’s decision boundary and actionable insights.

---

### 👨‍⚕️ Author & Credits

Developed by **Brijesh Sharma**
Built with ❤️ using **Python, Streamlit, SHAP, LIME, DiCE, and scikit-learn**

Dataset Source: [UCI Machine Learning Repository – Indian Liver Patient Dataset](https://archive.ics.uci.edu/ml/datasets/ILPD+%28Indian+Liver+Patient+Dataset%29)

---