# model-drift-monitor

[![CI](https://github.com/savyabrahmbhatt/model-drift-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/savyabrahmbhatt/model-drift-monitor/actions/workflows/ci.yml)
![scikit-learn 1.6+](https://img.shields.io/badge/scikit--learn-1.6+-c2620e?logo=scikitlearn&logoColor=white)
![MLflow 3.x](https://img.shields.io/badge/MLflow-3.x-0194e2?logo=mlflow&logoColor=white)
![FastAPI service](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab?logo=python&logoColor=white)
[![MIT licence](https://img.shields.io/badge/licence-MIT-555)](LICENSE)

**Retraining policies compared under real distribution drift, with experiment tracking in MLflow and a FastAPI inference service.**

Drift monitors tend to watch the inputs. This project asks whether that is the right signal. It replays 41,188 bank marketing calls from May 2008 to November 2010 in time order, using prequential (test-then-train) evaluation. A gradient-boosted classifier is trained on the first 8,000 calls, then scored on each batch of 2,000 before it may learn from it.

## Results

![The share of customers saying yes rises to 48.7%. The model that is never retrained keeps predicting about 2%, and the one retrained when its predictions are off reaches 25.6%](docs/drift.svg)

| Retraining policy | Retrains | Brier score (lower is better) | Last 3 batches |
|---|---|---|---|
| Never retrain | 0 | 0.115 | 0.299 |
| Every batch | 15 | 0.099 | 0.220 |
| Input drift (PSI above 0.25) | 15 | 0.099 | 0.220 |
| Calibration trigger | 9 | 0.099 | 0.221 |

- **PSI had no discriminating power here.** At the conventional 0.25 threshold, at least one of 19 features had always shifted, so the policy collapsed into retraining on every batch.
- **The calibration trigger matched it with 40% fewer retrains.** It fires when the mean predicted rate differs from the observed rate by more than three standard errors, assuming independent Bernoulli outcomes.
- **Stale models fail silently.** In the final batch the positive rate reached 48.7%. The frozen model predicted 2.0%.
- **Retraining lags the drift.** Even the best policy predicted 25.6% for that batch, because a rolling window still holds mostly pre-shift data.

[Every batch](RESULTS.md)

### Limits

- **Discrimination is weak.** AUC is 0.50 to 0.53, close to chance, so this is a study of calibration under drift, not a useful lead-scoring model. I excluded call duration as target leakage, because it is only known after the call ends.
- **One dataset, one threshold per trigger.** Other data could favour PSI, and tuning its threshold would reduce false alarms.
- **Labels arrive one batch late here.** When label delay is months, as in credit risk, input drift may be the only early signal.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

driftmon compare     # downloads 470 KB of data; takes under a minute
driftmon train       # trains on the newest calls and saves the model in MLflow
driftmon serve       # http://127.0.0.1:8000/docs
pytest
```

See every run with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Architecture

| File | Job |
|---|---|
| `data.py` | Downloads the data, checks its hash, and drops the leaking feature |
| `alarms.py` | The two triggers: PSI on input features, and a calibration test on predicted against observed rates |
| `experiment.py` | Prequential replay with a rolling 8,000-row training window |
| `service.py` | FastAPI service that loads the newest logged model from MLflow and validates requests with Pydantic |

## Next

- [ ] Add hysteresis: require several breaches before retraining, then compare the retrain count
- [ ] Sweep training windows from 2,000 to 16,000 rows on a common evaluation range
- [ ] Log live requests from the service and run the triggers on them

Data: [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), S. Moro, P. Rita and P. Cortez, UCI Machine Learning Repository, CC BY 4.0. Code: [MIT](LICENSE).
