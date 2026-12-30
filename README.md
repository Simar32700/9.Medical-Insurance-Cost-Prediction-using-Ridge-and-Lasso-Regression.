# Medical Insurance Cost Prediction using Ridge and Lasso Regression

An end-to-end educational machine learning project predicting medical insurance **charges** from age, sex, BMI, number of children, smoking status, and region. Ridge and Lasso are trained separately and compared on identical data. The target represents recorded charges, not a verified future policy premium or a clinical outcome.

## Quick start

Run these commands inside this project folder with Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train.py
python -m unittest discover -s tests -v
python src/predict.py --model ridge --input example_input.csv --output results/example_ridge_predictions.csv
python src/predict.py --model lasso --input example_input.csv --output results/example_lasso_predictions.csv
```

The dataset, trained artifacts and results are already included. Training works offline using the bundled CSV. Re-running training overwrites generated artifacts. `requirements-observed.txt` records the package versions used for the included run; `requirements.txt` gives supported version ranges. Only load trusted joblib artifacts and use the recorded scikit-learn version when loading the bundled models.

## Dataset and provenance

Public source: [insurance.csv on GitHub](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv), from the repository of datasets associated with *Machine Learning with R*. [Raw download](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv). Retrieved on 2026-12-30. The repository provides a copy of the dataset; it is not evidence of clinical validation or a production insurance pricing source. Upstream licensing and original collection details should be checked before redistribution or commercial use; no dataset license is asserted here.

The raw CSV has 1,338 rows and seven columns. The cleaning audit records actual counts, missing values and the SHA-256 fingerprint of the downloaded snapshot. No data is fabricated. To download a new snapshot explicitly:

```powershell
python src/download_data.py --overwrite
# Only if an environment proxy is unavailable:
python src/download_data.py --overwrite --no-proxy
```

| Field | Meaning | Role |
|---|---|---|
| age | Adult age in years | Numeric predictor |
| sex | Recorded female/male category | Categorical predictor |
| bmi | Body mass index | Numeric predictor |
| children | Number of dependents | Numeric predictor |
| smoker | Recorded yes/no smoking category | Categorical predictor |
| region | Northeast, northwest, southeast, southwest | Categorical predictor |
| charges | Recorded individual medical charges | Continuous target |

Charge values are commonly presented as USD for this teaching dataset; outputs retain the source's numeric units and have no currency conversion or inflation adjustment.

## Detailed workflow

1. **Acquire and preserve:** keep the original CSV under `data/raw`; fingerprint it in `results/data_quality.json`.
2. **Validate and clean:** verify the exact schema, normalize category whitespace/case, parse numeric values, reject unexpected categories, infinite values and invalid domains. Drop missing targets and exact duplicate records before splitting so identical rows cannot leak across train and test. Do not remove legitimate high-cost observations as outliers. Save cleaned data separately.
3. **Split:** use a reproducible 80/20 random holdout with seed 42. `split_manifest.csv` stores cleaned row IDs and assignments. This is an individual-row random split, not a temporal or patient-group split; no patient identifiers are available.
4. **Preprocess inside each fold:** median imputation and standard scaling for numeric predictors; most-frequent imputation and one-hot encoding with a reference category for categorical predictors. Fit all learned preprocessing only inside training folds. No target scaling, engineered interactions or test-driven feature selection are used.
5. **Train Ridge separately:** minimize squared error with an L2 coefficient penalty. Search 40 logarithmically spaced alpha values from 0.001 to 10,000 with shuffled five-fold CV.
6. **Train Lasso separately:** minimize squared error with an L1 penalty. Use the same alpha grid, folds, predictors and RMSE scoring. Lasso may shrink coefficients exactly to zero. Alpha magnitudes are not directly comparable across the two estimators because their objective normalizations differ.
7. **Select and refit:** choose alpha by lowest mean CV RMSE for each model, refit on the full training portion, and select the recommended algorithm using training CV RMSE. Save complete preprocessing/model pipelines independently.
8. **Evaluate once on holdout:** report MAE, RMSE and R? alongside a training-mean baseline. Save row-level predictions, residual/actual-versus-predicted charts, coefficients and CV scores. Test results describe performance; they do not choose alpha.
9. **Secondary high-cost diagnostic:** define high cost using the training target's 75th percentile. Apply that fixed cutoff to actual and predicted test charges. Report accuracy, precision, recall, F1, ROC AUC and confusion matrices for this derived binary task. No separate classifier is trained.
10. **Inference:** load either saved pipeline and submit a CSV with the six predictor fields. Example commands above produce independent Ridge and Lasso outputs. Outputs are raw linear predictions; negative estimates can occur and are not silently clipped.

## Understanding the metrics

- **MAE:** average absolute prediction error in charge units; lower is better.
- **RMSE:** penalizes large errors more heavily; lower is better. Used for cross-validation model selection.
- **R?:** variance explained relative to the test mean; higher is better, and negative values are possible. **R? is not percentage accuracy.**
- **Accuracy:** fraction of correctly identified low/high-cost records in the secondary task.
- **Precision:** fraction of predicted high-cost cases that truly have high cost.
- **Recall:** fraction of actual high-cost cases detected.
- **F1:** harmonic mean of precision and recall.
- **ROC AUC:** ranking performance using continuous predicted costs as scores, not probability estimates. AOC is interpreted here as the standard ROC AUC metric.
- **Confusion matrix:** rows = actual low/high, columns = predicted low/high, so entries are `[[TN, FP], [FN, TP]]`.

Classification metrics depend on the chosen cost threshold and do not replace regression evaluation. The threshold is estimated only from training targets. Precision and recall use zero when no positive predictions exist, which is especially relevant for the mean baseline.

## Results and review

See [the complete numerical report](results/RESULTS.md), [comparison CSV](results/model_comparison.csv), [run metadata](results/run_metadata.json), and [data-quality audit](results/data_quality.json). Values in these files are computed from the actual bundled dataset by the training script.

![Regression comparison](results/figures/model_comparison.png)
![ROC curves for the secondary task](results/figures/roc_curves.png)
![Ridge diagnostics](results/figures/ridge_diagnostics.png)
![Lasso diagnostics](results/figures/lasso_diagnostics.png)
![Ridge confusion matrix](results/figures/ridge_confusion_matrix.png)
![Lasso confusion matrix](results/figures/lasso_confusion_matrix.png)

## Project structure

```text
data/raw/insurance.csv              Original downloaded snapshot
data/processed/insurance_clean.csv  Cleaned dataset
data/processed/split_manifest.csv   Reproducible split assignment
src/download_data.py                Optional explicit snapshot refresh
src/train.py                        Cleaning, training, tuning and evaluation
src/predict.py                      CSV inference with either saved model
models/ridge_pipeline.joblib        Ridge with fitted preprocessing
models/lasso_pipeline.joblib        Lasso with fitted preprocessing
results/RESULTS.md                   Generated comparison report
results/model_comparison.csv        Regression and binary diagnostic metrics
results/*_cross_validation.csv      Every alpha's fold scores
results/*_coefficients.csv          Encoded feature coefficients
results/*_confusion_matrix.csv      Binary outcome counts
results/test_predictions.csv        Holdout actuals and predictions
results/figures/                     Exploration and evaluation figures
tests/test_pipeline.py              Data validation and inference checks
example_input.csv                   Sample prediction input
project_walkthrough.ipynb           Notebook entry point
```

## Interpretation and limitations

Both methods fit linear additive effects and can miss nonlinear relationships and smoking/BMI interactions. Numeric coefficients refer to a one-standard-deviation change; categorical coefficients compare with the dropped reference category, conditional on other predictors. These are associations, not causal effects. Lasso's zero coefficients should not be interpreted as proof that a variable has no real-world importance.

This small teaching dataset and one random holdout do not establish generalization to contemporary patients, other countries or future costs. The source does not provide sufficient provenance to substantiate representativeness. No confidence interval, fairness evaluation, temporal validation or calibrated uncertainty model is included. Sex, region and smoking may raise fairness and regulatory concerns for real pricing. This project is for learning and demonstration, not medical advice, underwriting or production pricing. Further work could use repeated nested evaluation, interaction features, subgroup error analysis and external validation.

The checks verify duplicate cleaning, rejection of invalid BMI, and finite predictions with missing numeric values and unknown encoded regions. Unknown categories at the public prediction interface are rejected by the schema validator; the encoder's fallback is tested directly for pipeline robustness.
