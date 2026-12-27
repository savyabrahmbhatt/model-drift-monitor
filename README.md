# model-drift-monitor

[![CI](https://github.com/savyabrahmbhatt/model-drift-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/savyabrahmbhatt/model-drift-monitor/actions/workflows/ci.yml)
![scikit-learn 1.6+](https://img.shields.io/badge/scikit--learn-1.6+-c2620e?logo=scikitlearn&logoColor=white)
![MLflow 3.x](https://img.shields.io/badge/MLflow-3.x-0194e2?logo=mlflow&logoColor=white)
![FastAPI service](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab?logo=python&logoColor=white)
[![MIT licence](https://img.shields.io/badge/licence-MIT-555)](LICENSE)

**A deployed model gets worse as the world changes. When should you retrain it?**

This project replays 41,188 real bank marketing calls from May 2008 to November 2010, in order, through the financial crisis. A model is trained on the first 8,000 calls and then meets the rest in batches. Four retraining rules are compared.

## Results

![The share of customers saying yes rises to 48.7%. The model that is never retrained keeps predicting about 2%, and the one retrained when its predictions are off reaches 25.6%](docs/drift.svg)

| Retraining rule | Retrains | Brier score (lower is better) | Last 3 batches |
|---|---|---|---|
| Never retrain | 0 | 0.115 | 0.299 |
| Every batch | 15 | 0.099 | 0.220 |
| Inputs moved (PSI above 0.25) | 15 | 0.099 | 0.220 |
| Predictions off | 9 | 0.099 | 0.221 |

- **The popular alarm was no alarm at all.** PSI is widely used to detect drift. Here some input had always moved past the usual 0.25 limit, so the rule retrained after every batch.
- **Checking predictions against real answers did as well with 9 retrains instead of 15.** It retrains when the predicted and actual yes rates differ by more than chance explains.
- **A stale model fails quietly.** In the last batch, 48.7% of customers said yes. The model that was never retrained predicted 2.0%.
- **Retraining is not a cure.** Even the best rule predicted 25.6% for that batch, because it can only learn from a change after seeing it.

[Every batch](RESULTS.md)

### Limits

- **The model ranks customers poorly.** Its AUC is 0.50 to 0.53, close to guessing. I left out call length, which many published results on this data include, because nobody knows it before making the call. The comparison is about the predicted *rate*, not about picking customers.
- **This is one dataset and one threshold per alarm.** Other data could favour PSI, and tuning its limit would reduce the false alarms.
- **Answers arrive one batch late here.** When they take months, as with loan defaults, input alarms may be all you have.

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

## How it fits together

| File | Job |
|---|---|
| `data.py` | Downloads the data, checks its hash, and drops the column that leaks the answer |
| `alarms.py` | The two alarms: PSI on inputs, and predicted against actual rates |
| `experiment.py` | Replays the calls. Each batch is predicted before any model can learn from it |
| `service.py` | FastAPI service that loads the newest model from MLflow and validates every request |

## Next

- [ ] Alarm on several quiet batches in a row, not one, and compare the number of retrains
- [ ] Try window sizes from 2,000 to 16,000 calls
- [ ] Log live requests from the service and run the alarms on them

Data: [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), S. Moro, P. Rita and P. Cortez, UCI Machine Learning Repository, CC BY 4.0. Code: [MIT](LICENSE).
