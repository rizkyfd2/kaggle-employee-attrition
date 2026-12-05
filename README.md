# kaggle-employee-attrition

Predict which employees leave a company. Entry in Kaggle's
[Playground Series S6E12: Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12)
(synthetic tabular data, metric: ROC AUC, 700k training rows, 28 features).
The prize is Kaggle merchandise; I entered to practise a clean tabular workflow and to write down what I learned.

## Result

| Model | 5-fold CV AUC | Public leaderboard AUC |
|---|---|---|
| Logistic regression | 0.8311 | not submitted |
| LightGBM baseline | 0.8352 | not submitted |
| LightGBM + interaction features | 0.8358 | 0.83718 |
| LightGBM + XGBoost + CatBoost, rank average | 0.8360 | **0.83736** |

On 6 Dec 2026 the 0.83736 entry sat at roughly rank 439 of 782 teams. The median was 0.83759 and the top score was 0.83945.
The public leaderboard scores only part of the test set, so the final ranking may move.

## What I did

1. **Baselines.** Logistic regression and a LightGBM model with default-ish settings, scored with stratified 5-fold CV.
2. **Features.** A few hand-made interactions, for example `burnout_score - engagement_score`,
   `burnout_score * overtime_hours_per_week` and `income / working years`. This gave about +0.0005 AUC.
3. **Ensemble.** LightGBM, XGBoost and CatBoost trained on the same folds, then rank-averaged. This gave about +0.0002 CV AUC.

## What I learned

- Local CV tracked the public leaderboard closely (CV 0.8358 vs 0.8372), so the validation setup was trustworthy.
- Blending the logistic regression into LightGBM lowered the score. A weaker model does not help just because it is different.
- The ensemble gain was tiny. The scores at the top of the leaderboard are within about 0.004 AUC of each other,
  which suggests most of the easy signal is already captured and the remaining differences are small.
- Not tried: hyper-parameter search, target encoding, neural networks, or adding the original (non-synthetic) dataset.

## Run it

```sh
pip install -r requirements.txt
kaggle competitions download playground-series-s6e12 -p data && unzip data/playground-series-s6e12.zip -d data/raw
python src/04_three_model_ensemble.py   # writes oof3.npy and test3.npy
python src/05_make_submission.py        # writes submission.csv
```

The competition data is not included in this repository (Kaggle's rules do not allow redistributing it).
XGBoost and CatBoost use the GPU in `04_three_model_ensemble.py`; change `device`/`task_type` to run on CPU.
