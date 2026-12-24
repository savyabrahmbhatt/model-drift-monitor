"""HTTP service for the newest tracked model."""

from typing import Annotated, Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from .data import TARGET

Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


class Customer(BaseModel):
    """One planned call. Names with dots are the dataset's own."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    age: Annotated[int, Field(ge=17, le=120)]
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: Literal["cellular", "telephone"]
    month: Month
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"]
    campaign: Annotated[int, Field(ge=1)]
    pdays: Annotated[int, Field(ge=0)]
    previous: Annotated[int, Field(ge=0)]
    poutcome: str
    emp_var_rate: Annotated[float, Field(alias="emp.var.rate")]
    cons_price_idx: Annotated[float, Field(alias="cons.price.idx")]
    cons_conf_idx: Annotated[float, Field(alias="cons.conf.idx")]
    euribor3m: float
    nr_employed: Annotated[float, Field(alias="nr.employed")]


class Prediction(BaseModel):
    probability: float
    model_id: str


def create_app(model, model_id: str, categories: dict[str, list[str]]) -> FastAPI:
    app = FastAPI(title="Bank marketing model")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_id": model_id}

    @app.post("/predict")
    def predict_one(customer: Customer) -> Prediction:
        row = pd.DataFrame([customer.model_dump(by_alias=True)])
        for column, names in categories.items():
            # A name the model has never seen becomes missing, which it can handle.
            known = row[column].where(row[column].isin(names))
            row[column] = pd.Categorical(known, categories=names)
        probability = model.predict_proba(row[list(model.feature_names_in_)])[0, 1]
        return Prediction(probability=float(probability), model_id=model_id)

    return app


def categories_of(calls: pd.DataFrame) -> dict[str, list[str]]:
    columns = calls.drop(columns=TARGET).select_dtypes("category")
    return {name: list(columns[name].cat.categories) for name in columns}


def app_from_mlflow() -> FastAPI:
    found = mlflow.search_logged_models(
        experiment_ids=[mlflow.get_experiment_by_name("driftmon").experiment_id],
        order_by=[{"field_name": "creation_time", "ascending": False}],
        max_results=1,
        output_format="list",
    )
    if not found:
        raise SystemExit("No model yet. Run: driftmon train")
    model = mlflow.sklearn.load_model(found[0].model_uri)
    categories = mlflow.artifacts.load_dict(f"runs:/{found[0].source_run_id}/categories.json")
    return create_app(model, found[0].model_id, categories)
