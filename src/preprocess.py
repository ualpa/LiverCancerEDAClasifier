from schema import NUMERIC, CATEGORICAL, BINARY, AFP

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer

numeric_transformer = Pipeline([("scaler", StandardScaler())])

categorical_transformer = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])

binary_transformer = "passthrough"

afp_transformer_A = Pipeline([("scaler", StandardScaler())])

afp_transformer_B = Pipeline([
    ("log", FunctionTransformer(np.log1p, validate=False)),
    ("scaler", StandardScaler())
])

preprocessor_A = ColumnTransformer(
    transformers= [
        ("num", numeric_transformer, NUMERIC),
        ("bin", binary_transformer, BINARY),
        ("cat", categorical_transformer, CATEGORICAL),
        ("afp", afp_transformer_A, AFP)
    ]
)

preprocessor_B = ColumnTransformer(
    transformers= [
        ("num", numeric_transformer, NUMERIC),
        ("bin", binary_transformer, BINARY),
        ("cat", categorical_transformer, CATEGORICAL),
        ("afp", afp_transformer_B, AFP)
    ]
)