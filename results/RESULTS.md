# Experiment results

Train: 1069; test: 268. Recommended model by training CV RMSE: **lasso**.

High-cost threshold = training-set 75th percentile = **16450.89** charge units.

| Model | MAE | RMSE | R? | Accuracy* | Precision* | Recall* | F1* | ROC AUC* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 9861.7979 | 13612.4260 | -0.0084 | 0.7351 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| ridge | 4179.4589 | 5958.5335 | 0.8068 | 0.9179 | 0.8551 | 0.8310 | 0.8429 | 0.9311 |
| lasso | 4219.8185 | 6022.8579 | 0.8026 | 0.9179 | 0.8657 | 0.8169 | 0.8406 | 0.9285 |

*Classification metrics describe a secondary threshold-based high-cost task, not regression accuracy. AUC uses continuous predicted costs, not probabilities.

Best alpha: {'ridge': 0.1425102670302998, 'lasso': 46.41588833612782}. Mean five-fold CV RMSE: {'ridge': 6123.640547258337, 'lasso': 6119.401705952652}.

Ridge uses an L2 penalty; Lasso uses L1 and can set coefficients to zero. Both use identical raw features, splits, preprocessing and tuning grids.

Inspect residual plots for nonlinearity and heteroscedasticity. A single random holdout does not establish deployment performance. Training CV selects the recommendation; the test set is reserved for final reporting.