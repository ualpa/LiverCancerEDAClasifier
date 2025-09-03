import pandas as pd
from schema import TARGET
from sklearn.model_selection import train_test_split

data = pd.read_csv("../data/synthetic_liver_cancer_dataset.csv")

X = data.drop(columns=[TARGET])
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y # it means to have the same ratio between classes in train and test
)

print("Train shape:", X_train.shape, " Test shape:", X_test.shape)
print("Train class ratio:", y_train.mean().round(4))
print("Test  class ratio:", y_test.mean().round(4))