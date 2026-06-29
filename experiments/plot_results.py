import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


# este es el csv de donde saco todo el grid search (solo lo saco una vez, por eso lo
#tengo en .csv)
df = pd.read_csv("experiments/results.csv")

# ordeno, pero no es necesario, ya que con esto exporto las imagenes de los heatmaps
# y ahí las comparo.
learning_rates = sorted(df["learning_rate"].unique())


output_dir = Path(__file__).parent
for lr in learning_rates:

    subset = df[df["learning_rate"] == lr]

    pivot = subset.pivot(
        index="max_depth",
        columns="n_estimators",
        values="sharpe",
    )

    plt.figure(figsize=(7, 5))

    plt.imshow(
        pivot,
        origin="lower",
        aspect="auto",
    )

    plt.colorbar(label="Sharpe Ratio")

    plt.xticks(
        range(len(pivot.columns)),
        pivot.columns,
    )

    plt.yticks(
        range(len(pivot.index)),
        pivot.index,
    )

    plt.xlabel("n_estimators")
    plt.ylabel("max_depth")
    plt.title(f"Learning rate = {lr}")

    # Escribir el Sharpe en cada celda
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            plt.text(
                j,
                i,
                f"{pivot.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    plt.tight_layout()

    plt.savefig(
        output_dir / f"heatmap_lr_{lr}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()