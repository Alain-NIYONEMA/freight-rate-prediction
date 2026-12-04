# Loom script (about 2.5 minutes, camera on)

## 0:00 Intro (10 s)

Hi, I'm Alain. This is my freight rate model. It predicts all 12,000 validation loads with about 2% error on held-out months.

## 0:10 Key findings (35 s)
Show: report section 1

- Distance drives almost everything: rate scales with distance to the power 0.88.
- Reefer costs about 12% more than Dry Van, Flatbed about 8% more.
- The market index matters per load and has a seasonal swing plus a 7-day cycle.
- Quote signal has a U-shape: rates go up when it's far from about 2.05.
- Two things shaped the whole design: validation is November–December while training stops on October 31, and 8 validation cities never appear in training.

## 0:45 Data quality (30 s)
Show: the rate-per-mile histogram

- About 1.4% of rates are corrupted, roughly 2 to 5 times too high or a fifth to half of what they should be. You can see the clean gap here. A trimmed log-linear fit flags them and I drop them from training.
- Negative weights are sign errors, so I take the absolute value. Missing market index gets the same-day median. December rows get coordinates from the city lookup and their market index from validation.csv.

## 1:15 Model choice (30 s)
Show: the time-effect chart

- LightGBM on log rate with a Huber loss, so errors scale with load size and leftover outliers don't dominate.
- No city IDs, only coordinates, so new cities still work. I tested that by holding out 8 cities and got nearly the same error ($48 vs $45).
- Trees can't extrapolate time, and rates drift up about 6% over the year. So I remove a fortnightly time effect first and carry the last 8 weeks forward. I tested linear-trend and no-trend options too, and this was the most stable.

## 1:45 Training and validation (30 s)
Show: the backtest chart

- The split is forward in time because the real task is forecasting: train up to a cut-off, test on the next two months, three times.
- MAE is $45–65 against $154–175 for a $/mile baseline. A random split shows $33, but that's optimistic because it leaks same-day information.

## 2:15 Code walkthrough (30 s)
Show: open the repo

- `src/features.py`: cleaning and features.
- `src/model.py`: the `fit` method runs the trimmed linear pre-fit, removes the time effect, and trains three LightGBM seeds.
- `train.py`: runs the backtests, fits on all data, and writes both prediction files. Then score.py validates them and draws the December chart, which sits around $830 with the weekly market-index wave.

Thanks for watching.
