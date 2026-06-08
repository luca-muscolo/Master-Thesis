'''
File: main_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: pandas, numpy, csv, json, torch, sklearn

This code regulates the main methodology of the analysis proposed in my master thesis.
The main components are data loading/processing and model training/testing.
The real and generated data are loaded and daily realized variance is calculated and used as
input in the models functions. For each model class and prediction horizon two main instances,
model_real and model_gen, are created.

Model_real uses real data only and performs hyperparameter tuning and is fit on real data
only. Model_gen uses the best parameter found by model_real and is fit on real and generated data.
The model_gen is trained multiple times given the data augmentation level and an iteration within the
data augmentation level (DA * n_iter in total for horizon H).

Both models return predictions against a test set, the score metrics are calculated using the
imported Diebold_Mariano_Test function that returns for both models the R² scores and the RMSE, in
addition it performs the one-sided Diebold Mariano test.
'''


# Import relevant modules
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import csv
import json
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from models_volatility_TC_LFM import HARregressor, XGBregressor, MLPregressor, ElasticNetRegressor
from Evaluation_DB_test_TC_LFM import Diebold_Mariano_Test, Bootstrap
from models_parameters_TC_LFM import save_results
import warnings
import random
import torch
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")


# Helper function to load the parameters
def load_best_params(base_dir: str,model_name: str,ticker: str,side: str, horizon: int,aug_i: int,iter_i: int) -> dict:
    # Define the path. More info on folder structure is found at models_parameters_TC_LFM.py
    path = Path(base_dir) / model_name / ticker / "parameters" / side / f"horizon_{horizon}" / f"aug_{aug_i}" / f"iter_{iter_i}.json"
    # Assert existence of the path
    if not path.exists():
        raise FileNotFoundError(f"No file found at {path}")
    # Load the json file containing parameters
    with open(path, "r") as f:
        params = json.load(f)
    # Removing CV related values, to load only the relevant model params
    # CV data evaluates performance.
    cv_keys = {"CV_train_loss", "CV_validation_loss", "CV_RATIO_VT"}
    params = {k: v for k, v in params.items() if k not in cv_keys}
    return params


# Set environment variables for maximum CPU utilization
torch.set_num_threads(1)

# Specify directory containing real and generated data
directory = '/path/to/project/'

# Prediction horizons according standard trading days
# Respectively: weekly, monthly, quarterly, 100 days (long term)
horizons = [5,22,75,100]


# Perform the analysis for the specified TICKER - SPY (S&P500)
ticker = 'SPY'

###################################
######### DATA PROCESSING #########
###################################

#This section loads the data

# Loading daily log return data
data = pd.read_csv(f'{directory}/data/{ticker}/data/{ticker}_log_ret_2000_2024.csv')
data['date'] = pd.to_datetime(data['date'])


# Train/test data split and numpy array conversion
# Train (2000-2020) - train set of daily log returns
real_train = data['log_returns'][data['date'].dt.year <= 2020]
real_train = np.array(real_train)


# Test (2021-2024)  - test set of daily log returns
real_test = data['log_returns'][data['date'].dt.year > 2020]
real_test = np.array(real_test)

# Plot both train and test data
plot_returns = False
if plot_returns:
    plt.plot(real_train, c='black', linewidth=0.5)
    plt.plot(real_test, c='red', linewidth=0.5)
    plt.show()


# Copying datetime column for later use in generated data, to mimic real data structure
datetime_train = data['date'][data['date'].dt.year <= 2020]


# Loading generated data - 100 time series of the same length as real data (2000-2020)
# Generated from the ticker asset daily frequency over years 2000 - 2020
with open(f'{directory}/data/{ticker}/gen_data/{ticker}_gen_log_ret_2000_2020.csv', mode='r') as file:
    reader = csv.reader(file)
    gen_train = [np.array([float(item) for item in row]) for row in reader]


# Data for cross validation - predefined 5 folds
cv_splits = 5
cv_count=0
# Load the CV synthetic data for each fold
gen_CV = {i: None for i in range(1, cv_splits + 1, 1)}
for cv in range(cv_splits):
    cv_count+=1
    with open(f'{directory}/data/{ticker}/gen_cv_data/{ticker}_gen_cv_log_ret_2000_2020_CV_FOLD_{cv_count}.csv',mode='r') as file:
        reader = csv.reader(file)
        # Each gen_CV[fold] contains 100 synthetic time series of the SPY generated only on data
        # from the relative fold
        gen_CV[cv_count] = [np.array([float(item) for item in row]) for row in reader]



# Real test annualized cumulative realized volatility for each h in horizons
RV_true = {h:None for h in horizons}
for h in horizons:
    # calculate true test values of annualized realized volatility over the horizon h
    real_RV_test = real_test ** 2
    true = pd.Series(real_RV_test).rolling(h).sum().dropna()
    # Annualize
    RV_true[h] = np.sqrt(true) * np.sqrt(252/h)


# Benchmark: lagged past true annualized realized volatility over past h horizon
RV_bench = {h: None for h in horizons}
for h in horizons:
    real_RV_train = real_train ** 2
    real_RV_test = real_test ** 2
    # calculate benchmark
    bench = pd.Series(np.concatenate([real_RV_train[-h:], real_RV_test[:-h]]))
    bench = bench.rolling(h).sum().dropna()
    # Annualize
    RV_bench[h] = np.sqrt(bench) * np.sqrt(252/h)



#################################
######### MODEL TESTING #########
#################################

# For each model below the following holds:
# MODEL_NAME (bool)        : If True the model performs training (and tuning) and prediction.
# tune_hyperparams (bool)  : If True the model performs hyperparameter tuning and returns the best parameters found
#                            and trains itself on those given the available data. If False, it loads and uses the
#                            best parameter found in the model's folder in the directory (the params must be in the folder).
# plot_results (bool)      : If True both predictions, benchmark and true values are plotted.
# Diebold_Mariano_Test     : Returns a summary for p-value, R² scores and RMSE.
# Save (bool)              : If True it saves the best parameter found during training in the directory




# Setting seed for reproducibility
seed = 42
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


# HAR model
HAR = False
plot_results = False
save = True
if HAR:
    print('-' * 200)
    print('HAR model')
    completion_count=0
    # For each horizon h train model_real once, and model_gen DA*n_iter times
    for h in horizons:
        print('Training Real')

        # Initialize HAR model instance - real data only
        model_real = HARregressor(real_data_train=real_train,
                                  test_data=real_test,
                                  horizon=h)

        # Train HAR model with real data for horizon h
        _ = model_real.fit()
        # Get predictions for real test set (real_test)
        predictions_real = model_real.predict()

        # Values to augment the real dataset with DataAugmentation (DA) more time series
        data_augmentation = [1,5,10] # DA set
        for data_aug in data_augmentation:
            sub_samples = data_aug
            # Number of iterations to perform gen model retraining for robustness
            n_iters = 10
            tot = sub_samples*n_iters
            # Sample data_aug * n_iters indices to select randomly gen data
            all_indices = random.sample(range(len(gen_train)), tot)
            # Groups indices for each iteration in n_iter
            gen_sub_indices = [all_indices[i * sub_samples: (i + 1) * sub_samples] for i in range(n_iters)]
            for iter in range(n_iters):
                # Extract gen data with sampled indices from the whole list of 100 gen data series
                gen_sub = [gen_train[i] for i in gen_sub_indices[iter]]

                print('Training Gen')
                # Initialize HAR model instance - real data + sampled gen data
                model_gen = HARregressor(real_data_train=real_train,
                                         test_data=real_test,
                                         horizon=h,
                                         gen_data=gen_sub)
                # Train HAR model with augmented data for horizon h
                _ = model_gen.fit()
                # Get predictions for real test set (real_test)
                predictions_gen = model_gen.predict()
                # Get 95% CI for RMSE improvement (Real - Real+Gen)
                conf_inv_95 = Bootstrap(predictions_real=predictions_real,predictions_gen=predictions_gen,true_values=RV_true[h])
                # Print prediction statistics
                print('-'*50)
                print(f'HAR - R² scores for horizon {h}')
                r2_bench = r2_score(RV_true[h], RV_bench[h])
                # Perform DM test and calculate RMSE
                metrics_dict = Diebold_Mariano_Test(RV_bench[h].values,predictions_real, predictions_gen, RV_true[h], conf_inv_95)

                # Print progress during tuning
                completion_count += 1
                progress = 100 * (completion_count / (len(horizons) * len(data_augmentation) * n_iters))
                print(f'Progress: {completion_count}/{len(horizons) * len(data_augmentation) * n_iters} ({progress:.2f}%) - H: {h}, DA: {data_aug}, ITER: {iter}')

                # Save Scores and Parameters in directory
                if save:
                    save_results(directory=directory, ticker=ticker, model_name='HAR', horizon=h,best_params=None, side='Real', metrics=metrics_dict,data_aug=data_aug, iter_num=iter+1)

                # Plot results
                if plot_results:
                    plt.figure(figsize=(12, 6))
                    plt.plot(RV_true[h].values, label='Actual Volatility', color='black', alpha=0.4)
                    plt.plot(RV_bench[h].values, label='Lagged', color='blue', alpha=0.2)
                    plt.plot(predictions_real, label='Real', color='red', alpha=0.4)
                    plt.plot(predictions_gen, label='Real + Gen', color='green')
                    plt.legend()
                    plt.show()



# ElasticNet Regression
ELASTIC = False
plot_results = False
tune_hyperparams = True
save = True
if ELASTIC:
    print('-' * 200)
    print('ElasticNet model')
    completion_count=0
    # For each horizon h train model_real once, and model_gen DA*n_iter times
    for h in horizons:
        print('Training Real')
        # Load optimal hyperparameters for model_real if not tuning
        best_real_params = load_best_params(directory,'ELASTIC','SPY','REAL',h,1,1) if not tune_hyperparams else None
        # Initialize ElasticNet model instance - real data only
        model_real = ElasticNetRegressor(real_data_train=real_train,
                                         test_data=real_test,
                                         horizon=h,
                                         params=best_real_params)
        # Train ElasticNet model with real data for horizon h
        best_real_params = model_real.fit(tune_hyperparams=tune_hyperparams)
        # Get predictions for real test set (real_test)
        predictions_real = model_real.predict()
        # Values to augment the real dataset with DataAugmentation (DA) more time series
        data_augmentation = [1, 5, 10]
        for data_aug in data_augmentation:
            sub_samples = data_aug
            # Number of iterations to perform gen model retraining for robustness
            n_iters = 10
            tot = sub_samples * n_iters
            # Sample data_aug * n_iters indices to select randomly gen data
            all_indices = random.sample(range(len(gen_train)), tot)
            # Groups indices for each iteration in n_iter
            gen_sub_indices = [all_indices[i * sub_samples: (i + 1) * sub_samples] for i in range(n_iters)]
            for iter in range( n_iters ):
                # Extract gen data with sampled indices from the whole list of 100 gen data series
                gen_sub = [gen_train[i] for i in gen_sub_indices[iter]]
                # Extract gen data for cross validation with sampled indices from the whole list of 100 gen data series per fold
                gen_cv_sub = {i: [gen_CV[i][sub_i] for sub_i in gen_sub_indices[iter]] for i in range(1, cv_splits + 1, 1)}
                print('Training Gen')
                # Load optimal hyperparameters for model_gen if not tuning
                best_gen_params = load_best_params(directory, 'ELASTIC', 'SPY', 'GEN', h, data_aug ,iter+1) if not tune_hyperparams else None
                # Initialize ElasticNet model instance - real data + sampled gen data
                model_gen = ElasticNetRegressor(real_data_train=real_train,
                                                test_data=real_test,
                                                horizon=h,
                                                params=best_gen_params,
                                                gen_data=gen_sub,
                                                gen_CV=gen_cv_sub)
                # Train ElasticNet model with augmented data for horizon h
                best_gen_params = model_gen.fit(tune_hyperparams=tune_hyperparams)
                # Get predictions for real test set (real_test)
                predictions_gen = model_gen.predict()
                # Get 95% CI for RMSE improvement (Real - Real+Gen)
                conf_inv_95 = Bootstrap(predictions_real=predictions_real, predictions_gen=predictions_gen,true_values=RV_true[h])
                # Print prediction statistics
                print('-' * 60)
                print(f'ElasticNet - R² scores for horizon {h}')
                r2_bench = r2_score(RV_true[h], RV_bench[h])
                # Perform DM test and calculate RMSE
                metrics_dict = Diebold_Mariano_Test(RV_bench[h].values,predictions_real, predictions_gen, RV_true[h],conf_inv_95)
                # Print progress during tuning
                completion_count += 1
                progress = 100 * (completion_count / (len(horizons) * len(data_augmentation) * n_iters))
                print(f'Progress: {completion_count}/{len(horizons) * len(data_augmentation) * n_iters} ({progress:.2f}%) - H: {h}, DA: {data_aug}, ITER: {iter}')
                # Save Scores and Parameters in directory
                if save and tune_hyperparams:
                    save_results(directory=directory, ticker=ticker, model_name='ELASTIC', horizon=h,
                                 best_params=best_real_params, side='REAL', metrics=None, data_aug=data_aug,
                                 iter_num=iter+1)
                    save_results(directory=directory, ticker=ticker, model_name='ELASTIC', horizon=h,
                                 best_params=best_gen_params, side='GEN', metrics=metrics_dict, data_aug=data_aug,
                                 iter_num=iter+1)

                # Plot results
                if plot_results:
                    plt.figure(figsize=(12, 6))
                    plt.plot(RV_true[h].values, label='Actual Volatility', color='black', alpha=0.4)
                    plt.plot(RV_bench[h].values, label='Lagged', color='blue', alpha=0.2)
                    plt.plot(predictions_real, label='Real', color='red', alpha=0.4)
                    plt.plot(predictions_gen, label='Real + Gen', color='green')
                    plt.legend()
                    plt.show()



# XGB Regressor model
XGB = False
plot_results = False
tune_hyperparams = True
save = True
if XGB:
    print('-' * 200)
    print('XGB model')
    completion_count=0
    # For each horizon h train model_real once, and model_gen DA*n_iter times
    for h in horizons:
        print('Training Real')
        # Load optimal hyperparameters for model_real if not tuning
        best_real_params = load_best_params(directory, 'XGB', 'SPY', 'REAL', h, 1,1) if not tune_hyperparams else None
        # Initialize XGB model instance - real data only
        model_real = XGBregressor(real_data_train=real_train,
                                  test_data=real_test,
                                  horizon=h,
                                  params=best_real_params)
        # Train XGB model with real data for horizon h
        best_real_params = model_real.fit(tune_hyperparams=tune_hyperparams)
        # Get predictions for real test set (real_test)
        predictions_real = model_real.predict()
        # Values to augment the real dataset with DataAugmentation (DA) more time series
        data_augmentation = [1, 5, 10]
        for data_aug in data_augmentation:
            sub_samples = data_aug
            # Number of iterations to perform gen model retraining for robustness
            n_iters = 10
            tot = sub_samples * n_iters
            # Sample data_aug * n_iters indices to select randomly gen data
            all_indices = random.sample(range(len(gen_train)), tot)
            # Groups indices for each iteration in n_iter
            gen_sub_indices = [all_indices[i * sub_samples: (i + 1) * sub_samples] for i in range(n_iters)]
            for iter in range(n_iters):
                # Extract gen data with sampled indices from the whole list of 100 gen data series
                gen_sub = [gen_train[i] for i in gen_sub_indices[iter]]
                # Extract gen data for cross validation with sampled indices from the whole list of 100 gen data series per fold
                gen_cv_sub = {i: [gen_CV[i][sub_i] for sub_i in gen_sub_indices[iter]] for i in range(1, cv_splits + 1, 1)}
                print('Training Gen')
                # Load optimal hyperparameters for model_gen if not tuning
                best_gen_params = load_best_params(directory, 'XGB', 'SPY', 'GEN', h, data_aug, iter+1) if not tune_hyperparams else None
                # Initialize XGB model instance - real data + sampled gen data
                model_gen = XGBregressor(real_data_train=real_train,
                                         test_data=real_test,
                                         horizon=h,
                                         params=best_gen_params,
                                         gen_data=gen_sub,
                                         gen_CV=gen_cv_sub)
                # Get predictions for real test set (real_test)
                best_gen_params = model_gen.fit(tune_hyperparams=tune_hyperparams)
                # Get predictions for real test set (real_test)
                predictions_gen = model_gen.predict()
                # Get 95% CI for RMSE improvement (Real - Real+Gen)
                conf_inv_95 = Bootstrap(predictions_real=predictions_real, predictions_gen=predictions_gen, true_values=RV_true[h])
                # Print prediction statistics
                print('-' * 60)
                print(f'XGB - R² scores for horizon {h}')
                r2_bench = r2_score(RV_true[h], RV_bench[h])
                print(f"Out-of-sample R² Bench: {r2_bench:.4f}")
                # Perform DM test and calculate RMSE
                metrics_dict = Diebold_Mariano_Test(RV_bench[h].values,predictions_real, predictions_gen, RV_true[h],conf_inv_95)
                # Print progress during tuning
                completion_count += 1
                progress = 100 * (completion_count / (len(horizons) * len(data_augmentation) * n_iters))
                print(f'Progress: {completion_count}/{len(horizons) * len(data_augmentation) * n_iters} ({progress:.2f}%) - H: {h}, DA: {data_aug}, ITER: {iter}')
                # Save Scores and Parameters in directory
                if save and tune_hyperparams:
                    save_results(directory=directory, ticker=ticker, model_name='XGB', horizon=h,
                                 best_params=best_real_params, side='REAL', metrics=None, data_aug=data_aug,
                                 iter_num=iter+1)
                    save_results(directory=directory, ticker=ticker, model_name='XGB', horizon=h,
                                 best_params=best_gen_params, side='GEN', metrics=metrics_dict, data_aug=data_aug,
                                 iter_num=iter+1)
                # Plot results
                if plot_results:
                    plt.figure(figsize=(12, 6))
                    plt.plot(RV_true[h].values, label='Actual Volatility', color='black', alpha=0.4)
                    plt.plot(RV_bench[h].values, label='Lagged', color='blue', alpha=0.2)
                    plt.plot(predictions_real, label='Real', color='red', alpha=0.4)
                    plt.plot(predictions_gen, label='Real + Gen', color='green')
                    plt.legend()
                    plt.show()



# MLP Regressor model
MLP = True
plot_results = False
tune_hyperparams = True
save = True
if MLP:
    print('-' * 200)
    print('MLP model')
    completion_count=0
    # For each horizon h train model_real once, and model_gen DA*n_iter times
    for h in horizons:
        print('Training Real')
        # Load optimal hyperparameters for model_real if not tuning
        best_real_params = load_best_params(directory, 'MLP', 'SPY', 'REAL', h, 1, 1) if not tune_hyperparams else None
        # Initialize MLP model instance - real data only
        model_real = MLPregressor(real_data_train=real_train,
                                  test_data=real_test,
                                  horizon=h,
                                  params=best_real_params)
        # Train MLP model with real data for horizon h
        best_real_params = model_real.fit(tune_hyperparams=tune_hyperparams)
        # Get predictions for real test set (real_test)
        predictions_real = model_real.predict()
        # Values to augment the real dataset with DataAugmentation (DA) more time series
        data_augmentation = [1, 5, 10]
        for data_aug in data_augmentation:
            sub_samples = data_aug
            # Number of iterations to perform gen model retraining for robustness
            n_iters = 10
            tot = sub_samples * n_iters
            # Sample data_aug * n_iters indices to select randomly gen data
            all_indices = random.sample(range(len(gen_train)), tot)
            # Groups indices for each iteration in n_iter
            gen_sub_indices = [all_indices[i * sub_samples: (i + 1) * sub_samples] for i in range(n_iters)]
            for iter in range(n_iters):
                # Extract gen data with sampled indices from the whole list of 100 gen data series
                gen_sub = [gen_train[i] for i in gen_sub_indices[iter]]
                # Extract gen data for cross validation with sampled indices from the whole list of 100 gen data series per fold
                gen_cv_sub = {i: [gen_CV[i][sub_i] for sub_i in gen_sub_indices[iter]] for i in
                              range(1, cv_splits + 1, 1)}
                print('Training Gen')
                # Load optimal hyperparameters for model_gen if not tuning
                best_gen_params = load_best_params(directory, 'MLP', 'SPY', 'GEN', h, data_aug,
                                                   iter + 1) if not tune_hyperparams else None
                # Initialize MLP model instance - real data + sampled gen data
                model_gen = MLPregressor(real_data_train=real_train,
                                         test_data=real_test,
                                         horizon=h,
                                         params=best_gen_params,
                                         gen_data=gen_sub,
                                         gen_CV=gen_cv_sub)
                # Get predictions for real test set (real_test)
                best_gen_params = model_gen.fit(tune_hyperparams=tune_hyperparams)
                # Get predictions for real test set (real_test)
                predictions_gen = model_gen.predict()
                # Get 95% CI for RMSE improvement (Real - Real+Gen)
                conf_inv_95 = Bootstrap(predictions_real=predictions_real, predictions_gen=predictions_gen,
                                        true_values=RV_true[h])
                # Print prediction statistics
                print('-' * 60)
                print(f'MLP - R² scores for horizon {h}')
                r2_bench = r2_score(RV_true[h], RV_bench[h])
                print(f"Out-of-sample R² Bench: {r2_bench:.4f}")
                # Perform DM test and calculate RMSE
                metrics_dict = Diebold_Mariano_Test(RV_bench[h].values, predictions_real, predictions_gen, RV_true[h],
                                                    conf_inv_95)
                # Print progress during tuning
                completion_count += 1
                progress = 100 * (completion_count / (len(horizons) * len(data_augmentation) * n_iters))
                print(
                    f'Progress: {completion_count}/{len(horizons) * len(data_augmentation) * n_iters} ({progress:.2f}%) - H: {h}, DA: {data_aug}, ITER: {iter}')
                # Save Scores and Parameters in directory
                if save and tune_hyperparams:
                    save_results(directory=directory, ticker=ticker, model_name='MLP', horizon=h,
                                 best_params=best_real_params, side='REAL', metrics=None, data_aug=data_aug,
                                 iter_num=iter + 1)
                    save_results(directory=directory, ticker=ticker, model_name='MLP', horizon=h,
                                 best_params=best_gen_params, side='GEN', metrics=metrics_dict, data_aug=data_aug,
                                 iter_num=iter + 1)
                # Plot results
                if plot_results:
                    plt.figure(figsize=(12, 6))
                    plt.plot(RV_true[h].values, label='Actual Volatility', color='black', alpha=0.4)
                    plt.plot(RV_bench[h].values, label='Lagged', color='blue', alpha=0.2)
                    plt.plot(predictions_real, label='Real', color='red', alpha=0.4)
                    plt.plot(predictions_gen, label='Real + Gen', color='green')
                    plt.legend()
                    plt.show()




































