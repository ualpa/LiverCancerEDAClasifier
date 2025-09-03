from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from preprocess import preprocessor_B
from data_split import X_train, X_test, y_train, y_test
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix


pipe = Pipeline([
    ("prep", preprocessor_B),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

print("Accuracy: ", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))