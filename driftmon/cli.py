"""Command line: driftmon compare | train | serve"""

import argparse
from pathlib import Path

import mlflow

from .data import TARGET, load
from .experiment import BATCH, WINDOW, run_all, summary
from .model import train

# MLflow refuses to load types it does not know. These three are what this model is made of.
TRUSTED_TYPES = [
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
]


def compare() -> None:
    results = run_all(load())
    for name, rows in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"rule": name, "window": WINDOW, "batch": BATCH})
            for i, row in rows.iterrows():
                metrics = {k: float(row[k]) for k in ("brier", "auc", "predicted_rate")}
                mlflow.log_metrics(metrics, step=int(i))
    text = summary(results)
    Path("RESULTS.md").write_text("# Results\n\n" + text, encoding="utf-8")
    print(text)


def train_latest() -> None:
    from .service import categories_of

    calls = load()
    rows = calls.iloc[-WINDOW:]
    model = train(rows)
    with mlflow.start_run(run_name="train"):
        mlflow.log_params({"rows": len(rows), "first_row": len(calls) - WINDOW})
        mlflow.log_dict(categories_of(calls), "categories.json")
        logged = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=rows.drop(columns=TARGET).head(1),
            skops_trusted_types=TRUSTED_TYPES,
        )
    print(f"Saved {logged.model_id}")


def serve() -> None:
    import uvicorn

    from .service import app_from_mlflow

    uvicorn.run(app_from_mlflow(), host="127.0.0.1", port=8000)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="driftmon", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compare", help="compare the retraining rules")
    commands.add_parser("train", help="train on the newest calls and save the model")
    commands.add_parser("serve", help="serve the saved model at http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("driftmon")
    {"compare": compare, "train": train_latest, "serve": serve}[args.command]()
