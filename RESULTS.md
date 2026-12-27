# Results

16 batches of 2,000 calls. Lower Brier score is better; higher AUC is better.

| Retraining policy | Retrains | Brier score | AUC | Brier, last 3 batches |
|---|---|---|---|---|
| Never retrain | 0 | 0.115 | 0.497 | 0.299 |
| Every batch | 15 | 0.099 | 0.533 | 0.220 |
| Input drift (PSI) | 15 | 0.099 | 0.533 | 0.220 |
| Calibration trigger | 9 | 0.099 | 0.531 | 0.221 |

| Batch | Said yes | Never retrained model predicted | Calibration trigger |
|---|---|---|---|
| 1 | 4.2% | 3.5% | 3.5% |
| 2 | 4.3% | 3.6% | 3.6% |
| 3 | 5.7% | 3.1% | 3.1% |
| 4 | 7.4% | 2.8% | 4.9% (retrained) |
| 5 | 5.7% | 2.8% | 5.5% (retrained) |
| 6 | 5.9% | 3.1% | 4.3% |
| 7 | 6.0% | 3.0% | 6.8% (retrained) |
| 8 | 3.7% | 2.9% | 6.6% |
| 9 | 6.8% | 1.9% | 4.1% (retrained) |
| 10 | 11.3% | 2.0% | 2.5% (retrained) |
| 11 | 12.3% | 2.0% | 12.5% (retrained) |
| 12 | 16.8% | 1.9% | 6.9% |
| 13 | 6.2% | 2.0% | 7.5% (retrained) |
| 14 | 10.7% | 1.8% | 8.2% |
| 15 | 33.7% | 2.2% | 13.2% (retrained) |
| 16 | 48.7% | 2.0% | 25.6% (retrained) |
