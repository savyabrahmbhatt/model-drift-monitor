import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from driftmon import cli
from driftmon.data import load
from driftmon.service import app_from_mlflow


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    calls = load()  # before changing folder, so the download is reused
    folder = tmp_path_factory.mktemp("mlflow")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        patch.setattr(cli, "load", lambda: calls)
        cli.main(["train"])
        yield TestClient(app_from_mlflow())
    mlflow.set_tracking_uri(None)


@pytest.fixture
def customer():
    row = load().drop(columns="y").iloc[-1]
    return {k: v.item() if hasattr(v, "item") else v for k, v in row.items()}


def test_predicts_with_the_saved_model(client, customer):
    reply = client.post("/predict", json=customer)
    assert reply.status_code == 200, reply.text
    assert 0 <= reply.json()["probability"] <= 1
    assert reply.json()["model_id"] == client.get("/health").json()["model_id"]


def test_a_new_job_title_is_accepted_but_bad_input_is_not(client, customer):
    assert client.post("/predict", json=customer | {"job": "astronaut"}).status_code == 200
    assert client.post("/predict", json=customer | {"month": "Smarch"}).status_code == 422
    assert client.post("/predict", json=customer | {"duration": 300}).status_code == 422


def test_call_length_is_not_a_feature():
    assert "duration" not in load()
    assert isinstance(load()["job"].dtype, pd.CategoricalDtype)
