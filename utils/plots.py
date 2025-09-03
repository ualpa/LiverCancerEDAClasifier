import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def boxplot(data: pd.DataFrame):
    figure, axes = plt.subplots(4, 1, figsize = (8, 10))
    figure.suptitle("Variables boxplots", fontsize = 16)
    for ax, col in zip(axes, data.columns):
        ax.boxplot(data[col], vert = False)
        ax.set_ylabel(col)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def liver_cancer_rate_by_variable(data: pd.DataFrame, variable):
    plt.figure(dpi=100)
    sns.barplot(
        data=data,
        x=variable,
        y="liver_cancer",
        estimator="mean",
        errorbar=None,
    )
    plt.title(f"Liver cancer rate by {variable} group")
    plt.ylabel("Proportion with liver cancer")
    plt.xlabel(f"{variable} group")
    plt.show()

def categorical_vs_target(data: pd.DataFrame):
    categorical_vars = ["gender", "alcohol_consumption", "smoking_status", "physical_activity_level"]
    
    for col in categorical_vars:
        plt.figure(dpi=80)
        sns.barplot(
            data=data,
            x=col,
            y="liver_cancer",
            estimator="mean",
            errorbar=None,
        )
        plt.title(f"Liver cancer rate by {col}")
        plt.ylabel("Proportion with liver cancer")
        plt.xlabel(col)
        plt.show()

def target_variable_distribution(data: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.pie(
        data['liver_cancer'].value_counts(),
        labels=['Has liver cancer', 'Does not have liver cancer'],
        autopct='%.1f%%',
        shadow=True,
        colors=["#557dc7ff", "#f35656"] 
    )
    ax.set_title('Outcome Proportionality')
    return fig