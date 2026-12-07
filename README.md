# Freight Rate Prediction

Predicts the posted rate for a truckload from its lane, distance, equipment, weight, date, market index and quote signal. Built for the Spotter Machine Learning Engineer assessment.

## Quick start

Run everything with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_figures.py
```

On macOS, LightGBM needs OpenMP. Install it first with `brew install libomp`, or `import lightgbm` fails.

`train.py` runs the backtests, fits the final model on all of `data/train_test.csv`, writes `validation_predictions.csv`, fills `data/december_chart_inputs.csv`, and saves metrics to `reports/metrics.json`. The full run takes about 5 minutes. Add `--skip-evaluation` to fit and predict only (about 45 seconds). That keeps the backtest results already in `reports/metrics.json`.

## Results

Forward-in-time backtests, clean labels:

| Train window | Test window | Model MAE | Model MAPE | Baseline MAE |
|---|---|---|---|---|
| Jan–Apr | May–Jun | $49 | 1.8% | $154 |
| Jan–Jun | Jul–Aug | $65 | 2.8% | $172 |
| Jan–Aug | Sep–Oct | $45 | 1.8% | $175 |

Baseline = median $/mile per equipment type × distance. A model test on 8 held-out cities (Sep–Oct) gives $48 MAE, so unseen cities in `validation.csv` are handled through coordinates.

## Layout

| Path | Purpose |
|---|---|
| `src/features.py` | Cleaning (weight sign fix, market-index imputation, city coordinates) and feature engineering |
| `src/model.py` | `FreightRateModel`: trimmed linear pre-fit that flags outliers and estimates the time effect, then a LightGBM ensemble on log rate |
| `src/evaluation.py` | Metrics and time-based split helpers |
| `train.py` | Validation, final training and prediction files |
| `make_figures.py` | Report figures in `reports/figures/` |
| `score.py` | Provided scorer (unchanged) |

## Approach

1. Cleaning: 437 negative weights are sign errors, so the pipeline takes their absolute value. Missing market index gets that day's median across all loads. Missing weight stays missing, and LightGBM handles it natively. December rows get coordinates from the city lookup and their market index from the matching dates in `validation.csv`.
2. Label outliers: about 1.4% of rates are roughly 2–5× too high or 0.2–0.45× too low. A trimmed log-linear fit flags rows more than 0.30 log-points (~35%) off, and training skips them.
3. Time: rates drift up about 6% from January to October after controlling for everything else. Trees can't extrapolate that. The model removes a fortnightly time effect before boosting and carries the mean of the last 8 weeks into November–December.
4. Model: LightGBM, Huber loss on log(rate), no city IDs (coordinates only), averaged over 3 seeds.
5. Split: forward in time, because the validation set is November–December and training ends October 31. A random 5-fold split reports $33 MAE, but that's optimistic.
