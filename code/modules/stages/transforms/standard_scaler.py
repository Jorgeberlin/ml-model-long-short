from sklearn.preprocessing import StandardScaler
import pandas as pd


class StandardScalerTransform:
    def __init__(self, **kwargs):
        self.scaler = StandardScaler()

    def fit(self, X, y=None, metadata=None, **kwargs):
        metadata = metadata or {}
        self.scaler.fit(X)
        return X, y, metadata

    def transform(self, X, y=None, metadata=None, **kwargs):
        metadata = metadata or {}

        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index,
        )

        return X_scaled, y, metadata