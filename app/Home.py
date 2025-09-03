import streamlit as st

st.set_page_config(
    page_title="Liver Cancer Anaysis and Clasifier",
    layout="wide"
)

st.title("Exploratory Analysis and Classification of Liver Cancer")

st.markdown("""

This project has three main goals:

1. **Exploratory Data Analysis (EDA)**  
   - Explore the liver cancer dataset and visualize the distributions of demographic, lifestyle, and clinical features.  
   - Investigate correlations, outliers, and potential risk patterns across different subgroups.  

2. **Classification using Machine Learning**  
   - Apply and compare multiple algorithms (Logistic Regression, Random Forest, XGBoost, etc.)  
   - Evaluate models based on accuracy, ROC-AUC, F1-score, and other relevant metrics.  
   - Identify which approach provides the most reliable predictions.  

3. **Interpretability and Feature Analysis**  
   - Discuss the role of each variable (age, BMI, hepatitis history, AFP levels, etc.) in relation to liver cancer risk.  
   - Use explainability methods (e.g., SHAP) to highlight the most influential features in the classification.  

---

## 🔹 Dataset

- **Name**: Synthetic Liver Cancer Dataset  
- **Size**: 5,000 records, 14 variables  
- **Target**: `liver_cancer` (0 = No Cancer, 1 = Cancer)  

### 🔹 Columns
- `age`: Patient’s age in years (30–85)  
- `gender`: Male/Female  
- `bmi`: Body Mass Index (16–45)  
- `alcohol_consumption`: Never, Occasional, Regular  
- `smoking_status`: Never, Former, Current  
- `hepatitis_b`: Presence of Hepatitis B (0/1)  
- `hepatitis_c`: Presence of Hepatitis C (0/1)  
- `liver_function_score`: Simulated liver function score (0–100)  
- `alpha_fetoprotein_level`: AFP biomarker levels (ng/mL)  
- `cirrhosis_history`: Past history of liver cirrhosis (0/1)  
- `family_history_cancer`: Family history of cancer (0/1)  
- `physical_activity_level`: Low, Moderate, High  
- `diabetes`: Presence of diabetes (0/1)  
- `liver_cancer`: **Target variable** (0/1)  

---

## 🔹 Source

This dataset is fully synthetic and medically realistic.  
[Liver Cancer Dataset on Kaggle](https://www.kaggle.com/datasets/miadul/predict-liver-cancer-from-and-clinical-features?resource=download)  
Note: No real patient data is used — this dataset is intended for educational and research purposes.

            """)