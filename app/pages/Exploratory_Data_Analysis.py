import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.append("./utils/")
from plots import boxplot, liver_cancer_rate_by_variable, categorical_vs_target, target_variable_distribution

st.set_page_config(page_title="EDA — Liver Cancer", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/synthetic_liver_cancer_dataset.csv")

data = load_data()

st.title("Exploratory Data Analysis (EDA)")
st.markdown("""
#### Here we explore the dataset, check distributions, correlations, and subgroup patterns.
---
""")

st.subheader("🔹 Data preview")
st.dataframe(data.head(10))

st.markdown("---")

st.subheader("🔹 KPIs")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{len(data):,}")
col2.metric("Columns", data.shape[1])
cancer_rate = round(100 * data["liver_cancer"].sum() / data["liver_cancer"].count(), 1)
col3.metric("Cancer prevalence", f"{cancer_rate}%")
col4.metric("Average age", f"{round(data['age'].mean())}")

st.markdown("---")

st.subheader("🔹 Variable explorer")
cols = [col for col in data.columns if col != "liver_cancer"]
col = st.selectbox("**Choose a variable**", cols, index=0)

is_numeric = True if col in ['age', 'bmi', 'liver_function_score', 'alpha_fetoprotein_level'] else False

if is_numeric:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(data[col], edgecolor="black", color="#6a91d9ff")
    ax.set_title(f"Distribution of {col}")
    st.pyplot(fig, clear_figure=True)

else:
    stratify = st.checkbox("Stratify by target", value=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    if stratify:
        sns.countplot(data=data, x=col, hue="liver_cancer", ax=ax,palette={"#6a91d9ff", "#2e69d9ff"})
        ax.legend(title="liver_cancer", labels=["No", "Yes"])
    else:
        sns.countplot(data=data, x=col, ax=ax, color="#6a91d9ff")
    ax.set_title(f"Number of patients by {col}")
    ax.tick_params(axis="x", rotation=15)
    st.pyplot(fig, clear_figure=True)

st.markdown("---")

st.subheader("🔹 Distribution of Target (Liver Cancer)")
fig = target_variable_distribution(data)
st.pyplot(fig)

st.markdown("---")

st.subheader("🔹 Boxplots for Numeric Features")
num_cols = ["age","bmi","liver_function_score","alpha_fetoprotein_level"]
fig, axes = plt.subplots(len(num_cols), 1, figsize=(10, 3*len(num_cols)))
for ax, col in zip(axes, num_cols):
    ax.boxplot(data[col], vert=False)
    ax.set_title(col)
st.pyplot(fig)

st.markdown("""
Based on the boxplots:

- **Age**: Values are within expected range (30–85). No true outliers - we keep them. 

- **BMI**: Extremes are clinically plausible - we keep them.  

- **Liver Function Score**: Very low/high values reflect real conditions - we keep them.  

- **AFP**: Highly skewed with large extremes. We keep all values, but add a log-transformed version (*log_afp*) for linear models.  

---
            """)


st.subheader("🔹 AFP Distribution (Raw vs. Log)")
fig, axes = plt.subplots(1, 2, figsize=(12,5))
data["log_afp"] = np.log1p(data["alpha_fetoprotein_level"])
axes[0].hist(data["alpha_fetoprotein_level"], bins=50, color="skyblue", edgecolor="black")
axes[0].set_title("AFP (original)")
axes[1].hist(data["log_afp"], bins=50, color="salmon", edgecolor="black")
axes[1].set_title("AFP (log-transformed)")
st.pyplot(fig)

st.markdown("---")

st.subheader("🔹 Correlation Heatmap (Spearman)")
corr = data.corr(method="spearman", numeric_only=True)
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap="coolwarm", ax=ax)
st.pyplot(fig)

st.markdown("""
*There are no significant correlation between variables.*

---
            """)

st.subheader("🔹 Liver Cancer Rate by Categories")
categorical_vars = ["gender","alcohol_consumption","smoking_status","physical_activity_level"]
fig, axes = plt.subplots(2, 2, figsize=(14,10))
axes = axes.ravel()
for i, col in enumerate(categorical_vars):
    sns.barplot(data=data, x=col, y="liver_cancer",
                estimator="mean", errorbar=None, palette={"#ff9999", "#6a91d9ff", "#6ad9c3ff"}, ax=axes[i])
    axes[i].set_title(f"Rate by {col}")
    axes[i].set_ylabel("Proportion with cancer")
    axes[i].set_xlabel("")
    axes[i].set_ylim(0,1)
    axes[i].tick_params(axis="x", rotation=20)
st.pyplot(fig)

st.markdown("""
### Interpretation of categorical variables

From the barplots we can observe the following patterns:
- **Gender**: The proportion of liver cancer cases is very similar between males and females, suggesting no strong gender bias in this dataset.  
- **Alcohol consumption**: Patients with **regular alcohol use** show a higher rate of liver cancer compared to occasional or non-drinkers.  
- **Smoking status**: The **current smokers** group has a noticeably higher rate of liver cancer compared to former smokers or those who never smoked.  
- **Physical activity level**: Patients with **low physical activity** tend to have a slightly higher proportion of liver cancer compared to those with moderate or high activity.  
           
---            
             """)


st.subheader("Cancer Rate by Age Groups")
data["age_group"] = pd.cut(data["age"], bins=[30,40,50,60,70,80,90])
fig, ax = plt.subplots()
sns.barplot(data=data, x="age_group", y="liver_cancer",
            estimator="mean", errorbar=None, palette={"#ff9999", "#6a91d9ff", "#6debceff", "#ce9ed7ff", "#9398e7ff", "#84dae9ff"}, ax=ax)
ax.set_title("Liver cancer rate by age group")
ax.set_ylabel("Proportion with cancer")
st.pyplot(fig)

st.markdown("""
- **Age**: The rate of liver cancer increases with age.  
  Patients in their 30s–50s show relatively low rates (<15%),  
  while the proportion rises clearly after age 60,  
  reaching the highest values in the **70–80 and 80–90 groups**.  
  This shows that older patients are more likely to develop liver cancer.

---
            """)

st.subheader("Cancer Rate by BMI Groups")
bins = [0, 18.5, 25, 30, 35, 40, 100]
labels = ["Underweight","Normal","Overweight","Obese I","Obese II","Obese III"]
data["bmi_group"] = pd.cut(data["bmi"], bins=bins, labels=labels)
fig, ax = plt.subplots()
sns.barplot(data=data, x="bmi_group", y="liver_cancer",
            estimator="mean", errorbar=None, palette={"#ff9999", "#6a91d9ff", "#6debceff", "#ce9ed7ff", "#9398e7ff", "#84dae9ff"}, ax=ax)
ax.set_title("Liver cancer rate by BMI group")
ax.set_ylabel("Proportion with cancer")
st.pyplot(fig)

st.markdown("""
- **BMI**: Patients with normal weight or overweight show relatively low cancer rates (~15–20%).  
  The rate becomes much higher among patients with obesity.  
  The **Obese II and Obese III categories** have the highest proportions,  
  suggesting that higher BMI is linked with higher risk of liver cancer.

---
            """)