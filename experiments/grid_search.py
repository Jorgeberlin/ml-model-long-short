from itertools import product

import pandas as pd

from code.apps.time_series_model.utils import ConfigLoader
from code.apps.time_series_model.orchestrators.ml_pipeline import MLPipeline


def run_grid_search(param_grid):

    results = []

    keys = list(param_grid.keys())

    total = 1
    for i, values in enumerate(product(*param_grid.values()), start=1):
        total *= len(values)

        config = ConfigLoader.load(
        "code/apps/time_series_model/configs/time_series_model.yaml"
        )

        params = dict(zip(keys, values))

        # Actualizar los hiperparámetros del modelo
        config["pipeline"]["model"]["params"].update(params)

        # Crear e inicializar el pipeline
        pipeline = MLPipeline(config)
        pipeline.initialize()

        # Entrenar
        print(f"[{i}/{total}] Probando: {params}")
        score = pipeline.train()
        
        results.append({
            **params,
            "sharpe": score["sharpe_ratio"].iloc[0],
            "annual_return": score["annualized_return"].iloc[0],
            "max_drawdown": score["max_drawdown"].iloc[0],
            "win_rate": score["win_rate"].iloc[0]})
            
    return pd.DataFrame(results)

if __name__ == "__main__":

    df = run_grid_search(
        {
        "learning_rate": [0.005, 0.01, 0.02, 0.05],
        "max_depth": [3, 4, 5, 6, 7],
        "n_estimators": [50, 100, 200, 300],
        }
    )
    df = df.sort_values("sharpe", ascending=False)

    print("\nTop 10 configuraciones:\n")
    print(df.head(10))
    print("\nMejor configuración:")
    print(df.iloc[0])

    df.to_csv("experiments/results.csv", index=False)