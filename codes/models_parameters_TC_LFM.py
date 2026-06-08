'''
File: models_parameters_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: json, Path

This file contains the function 'save_results' to save the scores and parameters found
during the execution of the main code. The code saves the best hyperparameters values
and scores for each combination of horizon, data augmentation and iter (h,DA,iter).
(the scores and hyperparameters values for model_real are the same for each DA and iter)


Brief explanation of saved files structure

Directory/
│
├── MODEL/
│   ├── parameters/
│   │   └── REAL/
│   │       └── horizon_H/
│   │           └── aug_DA/
│   │               └── iter_0.json
│   │   └── GEN/
│   │       └── horizon_H/
│   │           └── aug_DA/
│   │               └── iter_0.json
│   │
│   └── scores/
│       └── horizon_H/
│           └── aug_H/
│               └── iter_0.json
'''

# Importing dependencies
import json
from pathlib import Path


def save_results(directory: str, ticker: str, model_name: str, side :str, horizon: int, data_aug: int, iter_num: int, best_params=None, metrics=None):
    '''
    Saves model parameters and evaluation metrics for a specific configuration of prediction horizon 'horizon',
    data augmentation level 'data_aug' and iteration training 'iter_num' .

    This function is called during the model training and evaluation loop in MAIN_TC_LFM.
    It stores:
    - The best hyperparameters obtained during tuning
    - The evaluation metrics for the test predictions

    Parameters:
    directory : Path to the directory to store results.
    ticker : 'SPY'.
    model_name : The name of the model ['HAR','ELASTIC','XGB','MLP'] .
    side : 'REAL' (model trained only on real data) or 'GEN' (model trained with real + generated data).
    horizon : Forecasting horizon [5,22,75,100]
    data_aug : The number of synthetic time series used to augment training [1,5,10] .
    iter_num : The current training iteration  [1,...,10].
    best_params : Dictionary containing the best hyperparameters found during tuning.
    metrics : Dictionary containing evaluation metrics.
    '''

    # Construct path
    base_path = Path(directory) / model_name / ticker

    # Save hyperparameters values
    if best_params is not None and side is not None:
        param_path = base_path / "parameters" / side / f"horizon_{horizon}" / f"aug_{data_aug}"
        # Create directory if not present
        param_path.mkdir(parents=True, exist_ok=True)
        # Open and (over)write results
        with open(param_path / f"iter_{iter_num}.json", "w") as f:
            json.dump(best_params, f, indent=4)

    # Save scores values
    if metrics is not None:
        metric_path = base_path / "scores" / f"horizon_{horizon}" / f"aug_{data_aug}"
        # Create directory if not present
        metric_path.mkdir(parents=True, exist_ok=True)
        # Open and (over)write results
        with open(metric_path / f"iter_{iter_num}.json", "w") as f:
            json.dump(metrics, f, indent=4)



