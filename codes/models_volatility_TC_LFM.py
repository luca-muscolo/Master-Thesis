'''
File: models_volatility_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: sklearn, numpy, scipy, torch, xgboost, optuna

This code defines the predictive models classes. The classes are constructed using
similar methods across the models. The methods can be grouped in 3 main categories,
that is, data-preparation, fitting and prediction methods.
'''

# Importing relevant packages
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import torch.fft
from sklearn.model_selection import TimeSeriesSplit
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
import optuna
from optuna.samplers import TPESampler
import gc




# HAR model
class HARregressor:
    '''
    This class implements the Heterogeneous AutoRegressive model proposed by Corsi (2009) for volatility prediciton.
    It aims at capturing relationships of volatility components constructed at different horizons to capture long
    term and short term memory of volatility using OLS estimates. The main components are annualized realized volatility
    over a daily, weekly, monthly, quarterly and yearly horizons.
    '''

    def __init__(self, real_data_train, test_data, horizon, gen_data=None, seed=42):
        '''
        __init__ method defining main initial variables.

        :param real_data_train: Real training data (daily log returns of the SP500 from 2000 to 2020)
        :param test_data:  Real test data (daily log returns of the SP500 from 2021 to 2024)
        :param horizon: Prediction horizon
        :param gen_data: Generated dataset, each element is a time series of the same length as real training data
        :param seed: seed for reproducibility
        '''

        # Defining data variables
        self.real_data_train = real_data_train
        # Checking if generated data is present
        self.has_gen_data = gen_data is not None
        if self.has_gen_data:
            self.gen_data = gen_data

        self.test_data = test_data.copy()

        # Horizon to predict
        self.horizon = horizon

        # HAR regressand values
        self.daily_lag = 1
        self.weekly_lag = 5
        self.monthly_lag = 22
        self.quarterly_lag = 75
        self.yearly_lag = 252
        self.max_lag = max(self.daily_lag, self.weekly_lag, self.monthly_lag,self.quarterly_lag, self.yearly_lag)

        # model initialization
        self.model = LinearRegression()

        # Utils
        self.seed = seed
        self.has_gen_data = gen_data is not None
        self.cv_splits = 5
        # Assert model is fitted later
        self.is_fitted = False

    def _prepare_data(self, data):
        '''
        This method creates features and targets for which the model will be trained on later.
        It calculated the HAR components to use as features.

        :param data: Daily log returns used to compute features (list of lists).
        :return: Return features and target arrays (X,y).
        '''

        # Defining max window of past data to consider
        max_lag = self.yearly_lag

        # Initialize empty arrays
        X, y = [], []
        # Each row is a time series of daily log returns (whether real or synthetic)
        for row in data:
            row_X, row_y = [], []
            # Calculate features and target using a rolling window approach.
            for i in range(max_lag, len(row) - self.horizon):
                # Create features for the current snippet of data
                row_X.append(self._create_lag_features(row[i - max_lag:i]))
                # Create target variable for the current snippet of data (annualized cumulative
                row_y.append(np.sqrt(252 / self.horizon) * np.sqrt(np.sum(row[i + 1:i + 1 + self.horizon]**2)))
            # Extending dataset
            X.extend(row_X)
            y.extend(row_y)

        return np.array(X), np.array(y)

    def _create_lag_features(self, data):
        '''
        Creates the HAR components features.
        The main components of the HAR model, the realized annualized mean volatility over the period j.
        mean(RV_{t-j:t}) * np.sqrt(252/j)  for j in [1,5,22,75,252] for 252 trading days.
        (Daily, Weekly, Monthly, Quarterly, Yearly)

        :returns Array of features
        '''

        daily_RV = data ** 2

        daily = np.sqrt(daily_RV[-self.daily_lag]) * np.sqrt(self.yearly_lag / self.daily_lag)
        weekly = np.sqrt(np.mean(daily_RV[-self.weekly_lag:])) * np.sqrt(self.yearly_lag / self.weekly_lag)
        monthly = np.sqrt(np.mean(daily_RV[-self.monthly_lag:])) * np.sqrt(self.yearly_lag / self.monthly_lag)
        quarterly = np.sqrt(np.mean(daily_RV[-self.quarterly_lag:])) * np.sqrt(self.yearly_lag / self.quarterly_lag)
        yearly = np.sqrt(np.mean(daily_RV[-self.yearly_lag:])) * np.sqrt(self.yearly_lag / self.yearly_lag)
        return [daily, weekly, monthly, quarterly, yearly]

    def fit(self):
        '''
        Fits the HAR regressor model using OLS to the training data.
        No hyperparameter tuning is performed.
        '''

        X_full, y_full = self._prepare_data([self.real_data_train])
        # If gen data is available use it to extend dataset
        if self.has_gen_data:
            X_gen, y_gen = self._prepare_data(self.gen_data)
            X_full = np.concatenate([X_full,X_gen])
            y_full = np.concatenate([y_full, y_gen])

        self.model.fit(X_full, y_full)
        self.is_fitted = True
        return self

    def predict(self):
        """
        Predicts the cumulative annualized volatility  over a horizon of `h` days ahead for each position in the test data,
        iteratively updating the history with ground truth test values after each prediction.

        For each test point starting at test[0]:
           - Uses the most recent `window` days of history to compute features.
           - Predicts the mean annualized volatility over the next `h` days using the trained model.
           - Update the history with the true test value daily log return for the current timestep to the
             history, ensuring subsequent predictions always use the latest available ground truth data.

        Each prediction is a standalone h-day-ahead forecast conditioned on the latest available data from which
        features are calculated.

        :returns predictions (list): Forecasted cumulative annualized volatility values for each `h`-day window in the test data.
        """

        # Asserts model is fitted first.
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        # Collects predictions
        predictions = []
        # Initialize history of past values
        history = list(self.real_data_train)
        # Calculates the number of predictions to perform given horizon and test data size
        test_length = len(self.test_data)
        num_predictions = test_length - self.horizon + 1
        # Prediction Loop
        for i in range(num_predictions):
            # Using the most recent data, calculates features
            history_RV = np.array(history) ** 2
            # Calculate features
            daily = np.sqrt(history_RV[-self.daily_lag]) * np.sqrt(self.yearly_lag / self.daily_lag)
            weekly = np.sqrt(np.mean(history_RV[-self.weekly_lag:])) * np.sqrt(self.yearly_lag / self.weekly_lag)
            monthly = np.sqrt(np.mean(history_RV[-self.monthly_lag:])) * np.sqrt(self.yearly_lag / self.monthly_lag)
            quarterly = np.sqrt(np.mean(history_RV[-self.quarterly_lag:])) * np.sqrt(self.yearly_lag / self.quarterly_lag)
            yearly = np.sqrt(np.mean(history_RV[-self.yearly_lag:])) * np.sqrt(self.yearly_lag / self.yearly_lag)
            X = np.array([[daily, weekly, monthly,quarterly, yearly]])
            # Performs forecast
            pred = self.model.predict(X)[0]
            predictions.append(pred)
            # Update history with most recent realized value
            history.append(self.test_data[i])

        return predictions


# ElasticNet model
class ElasticNetRegressor:

    def __init__(self, real_data_train, test_data, horizon, gen_data=None, gen_CV=None, params=None, seed=42):
        '''
        __init__ method defining main initial variables.

        :param real_data_train: Real training data (daily log returns of the SP500 from 2000 to 2020)
        :param test_data:  Real test data (daily log returns of the SP500 from 2021 to 2024)
        :param horizon: Prediction horizon
        :param gen_data: Generated dataset, each element is a time series of the same length as real training data
        :param seed: seed for reproducibility
        '''

        # Defining data variables
        self.real_data_train = real_data_train
        # Checking if generated data (and generated data for CV) is present
        self.has_gen_data = gen_data is not None
        if self.has_gen_data:
            self.gen_data = gen_data
            # gen_CV is a dict containing generated data for each fold (5 folds)
            self.gen_CV = gen_CV

        self.test_data =  test_data

        # Utils
        self.seed = seed
        self.horizon = horizon
        self.params = params
        self.scaler = None
        self.model = None
        self.scaler = StandardScaler()
        # Maximum iterations for ElasticNet
        self.max_iter = 5000

        # Number of folds for time series cross validation
        self.cv_splits = 5

        # Bayesian hyperparameter search (Optuna TPE)
        self.guided_calls = 45
        # Number of random hyperparameter combinations before optimizing parameters
        self.explore_random_calls = 15

    def _create_lag_features(self, ret_data, params=None):
        """
        Computes lagged volatility features based on rolling realized volatility.
        These features are used as input for forecasting future volatility.

        Steps:
        1. Square the log returns to obtain a proxy for daily realized variance.
        2. Compute a rolling average of the squared returns using a fixed window.
        3. Convert the rolling average variance into annualized volatility.
        4. Downsample the resulting volatility series to reduce feature dimensionality.

        :param ret_data: Daily log returns of the selected window.
        :param params: hyperparameter dict (unused here)
        :return: Downsampled vector of lagged volatility features.
        """
        # Rolling window size (5 days)
        window = 5
        # Step 1: Square returns to get daily realized variance
        daily_squared = ret_data ** 2

        # Step 2: Faster rolling mean using cumulative sums with numpy
        cumsum = np.cumsum(np.insert(daily_squared, 0, 0))
        roll_mean_sq = (cumsum[window:] - cumsum[:-window]) / window

        # Step 3: Annualized volatility over 252 trading days
        roll_std = np.sqrt(roll_mean_sq) * np.sqrt(252)

        # Step 4: Downsample to every 5th value to reduce feature dimensionality
        downsampled = roll_std[::5]

        # Store feature names for reference
        self.feature_names = [f"vol_lag_{i}" for i in range(len(downsampled), 0, -1)]
        return downsampled

    def _prepare_data(self, data, params):
        """
        Constructs the feature matrix and target vector for model training.

        For each time series in the data list:
        - Uses a sliding window approach to calculate features and targets for the current window.
        - Computes the target variable as the cumulative annualized volatility over the forecast horizon.

        :param data: List of lists of log return time series (real or synthetic).
                     if real only data = [[real]]
                     if gen is present data = [[real],[gen_1],...,[gen_da]]
        :param params: Dictionary of model parameters.
        :return: Feature 2D array and Target 1D array.
        """

        # Initialize lists for storage
        X, y = [], []

        # Max window of past data to consider
        max_lag = params['window']

        # Iterate for each row of daily log returns, whether real or generated.
        for row in data:
            # Daily log return values
            log_ret_series = row
            # Sliding window to calculate features and target
            for i in range(max_lag, len(log_ret_series) - self.horizon):
                # Current window values
                log_ret_window = log_ret_series[i - max_lag:i]
                # Create and append features
                features = self._create_lag_features(log_ret_window, params)
                X.append(features)
                # Future window to calculate targets (cumulative realized variance)
                target_rv = np.sum(log_ret_series[i + 1: i + 1 + self.horizon] ** 2)
                # Annualize variance
                annualized_vol = np.sqrt(252 / self.horizon) * np.sqrt(target_rv)
                y.append(annualized_vol)
        return np.array(X), np.array(y)

    def _train_model(self, X_train, y_train, params):
        '''
        Method to returns a fitted Elastic Net Regressor model given features, target variables
        and hyperparameters chosen.
        :param X_train: Feature array
        :param y_train: Target array
        :param params: Chosen params of the model
        :return: Fitted model
        '''
        return ElasticNet(
            alpha=params['alpha'],
            l1_ratio=params['l1_ratio'],
            max_iter=self.max_iter,
            fit_intercept=params['fit_intercept'],
            random_state=self.seed
        ).fit(X_train, y_train)

    def fit(self, tune_hyperparams=True):
        '''
        Fits the ElasticNet regressor model to the training data. If hyperparameter tuning is enabled
        it performs time-series cross-validation Bayesian Search with the optuna module
        to select and return the best hyperparameters.

        If generated data is available it is used in the model tuning and training.

        :param tune_hyperparams (bool) flag to perform or not hyperparameter search, if False it trains on given self.params
        :returns The best combination of parameters found if tune_hyperparams, else nothing.
        '''

        #############################
        ### HYPERPARAMETER TUNING ###
        #############################
        # Perform hyperparameter tuning with Bayesian search.
        if tune_hyperparams:
            # Specify the window boundaries for the bayesian search choices
            param_bound = {5: {'min_window': 5, 'max_window': 50},
                           22: {'min_window': 25, 'max_window': 150},
                           75: {'min_window': 75, 'max_window': 200},
                           100: {'min_window': 100, 'max_window': 300}}


            ###############################################
            ### OBJECTIVE FUNCTION AND CROSS VALIDATION ###
            ###############################################
            # Defining objective function to minimize.
            def objective(trial):
                '''
                This nested function performs time series cross validation using real data folds as validation set only.
                If generated data is available it uses the respective fold cross validation generated data in addition
                to real data only in the training fold. (genCV is used only in the training fold phase.)

                :param params, the parameter chosen by the Optuna TPE search.
                :return: mean validation score across folds given a choosen parameter set.
                '''

                # Define param grid for TPE sampler to navigate
                params = {
                    # the window is sampled/chosen in steps of 5.
                    'window': trial.suggest_int('window', param_bound[self.horizon]['min_window'],param_bound[self.horizon]['max_window'], step=5),
                    # Logarithmic scale allows to sample values proportionally for a balanced
                    # exploration since they differ by orders of magnitude.
                    'alpha': trial.suggest_float('alpha', 1e-5, 5.0, log=True),
                    'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0),
                    # whether to fit the intercept.
                    'fit_intercept': trial.suggest_categorical('fit_intercept', [True, False]),
                }


                # Initialization
                val_scores = []
                train_losses = []
                real_data_train = self.real_data_train

                # Define the cross validation type, we use TimeSeriesSplit that maintains temporal structure.
                tscv = TimeSeriesSplit(n_splits=self.cv_splits)
                # initialize fold count for gen_CV if present
                cv_count=0

                # For each fold train the model and get validation score.
                # tscv returns a list of indexes that correspond to the current fold.
                for train_val_idx, test_val_idx in tscv.split(real_data_train):
                    cv_count+=1

                    # Get validation train and test set for the current fold
                    real_train_val = real_data_train[train_val_idx]
                    real_test_val = real_data_train[test_val_idx]

                    # Prepare unscaled real training dataset to fit the scaler (real data only)
                    X_real_train_val_unscaled, y_real_train_val = self._prepare_data([real_train_val], params)

                    # Prepare unscaled real validation test dataset
                    X_real_test_val_unscaled, y_real_test_val = self._prepare_data([real_test_val],params)


                    # Fit a Standard scaler only on training set.
                    scaler = self.scaler
                    scaler.fit(X_real_train_val_unscaled)

                    # Use the respective fold's generated data if available
                    if self.has_gen_data:
                        # extract generated data
                        gen_cv = self.gen_CV[cv_count]
                        # augment training dataset
                        train_data = [real_train_val] + gen_cv
                        # create features and target validation dataset
                        X_train_val_unscaled, y_train_val = self._prepare_data(train_data,params)
                    else:
                        # Do nothing, just rename
                        X_train_val_unscaled, y_train_val =  X_real_train_val_unscaled, y_real_train_val


                    # Scale features dataset for both train set and test validation set.
                    X_train_val_scaled = scaler.transform(X_train_val_unscaled)
                    X_real_test_val_scaled = scaler.transform(X_real_test_val_unscaled)

                    # Train the model
                    model = self._train_model(X_train_val_scaled, y_train_val, params)
                    # Predict and calculate loss score
                    val_loss = np.sqrt(mean_squared_error(y_real_test_val, model.predict(X_real_test_val_scaled)))
                    # Update validation scores
                    val_scores.append(val_loss)
                    # Log train losses
                    train_loss = np.sqrt(mean_squared_error(y_train_val, model.predict(X_train_val_scaled)))
                    train_losses.append(train_loss)


                # Return mean loss after cross validation.
                mean_val_loss = np.mean(val_scores)
                mean_train_loss = np.mean(train_losses)
                overfit_ratio = mean_val_loss / mean_train_loss
                # Attaching variables to Optuna study for later extraction
                trial.set_user_attr("train_rmse", mean_train_loss)
                trial.set_user_attr("val_rmse", mean_val_loss)
                trial.set_user_attr("overfit_ratio", overfit_ratio)

                return mean_val_loss

            #############################
            ### BAYESIAN OPTIMIZATION ###
            #############################
            # Perform Bayesian Search with Optuna module
            sampler = TPESampler(
                seed=self.seed,
                # it performs first 'explore_random_calls' random combinations of parameters
                # to build an initial model of the search space before switching to Bayesian optimization.
                n_startup_trials=self.explore_random_calls
            )
            # Start optimization
            study = optuna.create_study(direction='minimize', sampler=sampler)
            study.optimize(
                objective,
                # after random combinations of parameters perform 'guided_calls' optimization calls
                n_trials=self.explore_random_calls + self.guided_calls,
                show_progress_bar=False
            )

            # Assigning the best parameters found
            best_params = study.best_params
            best_params['seed'] = self.seed
            self.params = best_params

            # Quick overfitting diagnostic:
            # Evaluate the best trial's train and validation RMSE.
            # A large overfit_ratio (val_rmse / train_rmse) may indicate overfitting.
            best_trial = study.best_trial
            print(f"Train RMSE: {best_trial.user_attrs['train_rmse']:.4f}")
            print(f"Val RMSE:   {best_trial.user_attrs['val_rmse']:.4f}")
            print(f"Ratio (val/train): {best_trial.user_attrs['overfit_ratio']:.2f}")
            # Saving CV diagnostics in params dict
            best_params['CV_train_loss'] = best_trial.user_attrs['train_rmse']
            best_params['CV_validation_loss'] = best_trial.user_attrs['val_rmse']
            best_params['CV_RATIO_VT'] = best_trial.user_attrs['overfit_ratio']

            ############################
            ### FINAL MODEL TRAINING ###
            ############################

            # Final model training with all the data available and the best combination of parameters found

            # Fit scaler on real features only
            X_real_scaler, _ = self._prepare_data([self.real_data_train],self.params)
            self.scaler.fit(X_real_scaler)


            # If generated data is available augment the dataset
            if self.has_gen_data:
                train_data = [self.real_data_train] + self.gen_data
                # prepare features and target arrays with augmented dataset
                X_full_unscaled, y_full = self._prepare_data(train_data,self.params)
            else:
                # prepare features and target arrays with real data only
                X_full_unscaled, y_full = self._prepare_data([self.real_data_train],self.params)

            # Scaling features with scaler fit only on real data.
            X_full_scaled = self.scaler.transform(X_full_unscaled)

            # Training the model.
            self.model = self._train_model(X_full_scaled, y_full, best_params)
            # Assign, print and return best parameters.
            self.params = best_params
            print(f'Best Params: {best_params}')
            return best_params


        ######################
        ### MODEL TRAINING ###
        ######################
        # If no hyperparameter tuning is required, the provided parameters (self.params)
        # are used to train the model on all data available.
        else:
            # Fit scaler on real features only
            X_real_scaler, _ = self._prepare_data([self.real_data_train],self.params)
            self.scaler.fit(X_real_scaler)

            # If generated data is available augment the dataset.
            if self.has_gen_data:
                train_data = [self.real_data_train, self.gen_data]
                # Create features and target arrays
                X_full_unscaled, y_full = self._prepare_data(train_data,self.params)

            else:
                # Create features and target arrays
                X_full_unscaled, y_full = self._prepare_data([self.real_data_train],self.params)

            # Scaling features.
            X_full_scaled = self.scaler.transform(X_full_unscaled)

            # Training the model.
            self.model = self._train_model(X_full_scaled, y_full, self.params)
            return self

    def predict(self):
        """
        Predicts the cumulative annualized volatility  over a horizon of `h` days ahead for each position in the test data,
        iteratively updating the history with ground truth test values after each prediction.

        For each test point starting at test[0]:
           - Uses the most recent `window` days of history to compute features.
           - Predicts the mean annualized volatility over the next `h` days using the trained model.
           - Update the history with the true test value daily log return for the current timestep to the
             history, ensuring subsequent predictions always use the latest available ground truth data.

        Each prediction is a standalone h-day-ahead forecast conditioned on the latest available data from which
        features are calculated.

        :returns predictions (list): Forecasted cumulative annualized volatility values for each `h`-day window in the test data.
        """

        # Check the model is fitted first.
        if self.model is None:
            raise ValueError("Model must be trained before prediction")

        # Collects predictions.
        predictions = []
        # past window of data to construct features from.
        window_size = self.params['window']
        # Initialize history of (real) past values.
        raw_train_log_ret = np.array(self.real_data_train)
        # Initialize history with proper 1D arrays
        history = raw_train_log_ret[-window_size:]

        # Loop though the test
        for i in range(len(self.test_data) - self.horizon + 1):
            # Using the most recent data, calculate and scale features.
            ret_window = history[-window_size:]
            # Create and scale features with the scaler fit during training
            features = self._create_lag_features(ret_window, self.params)
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            # Predict and collect prediction. (scalar value)
            pred = self.model.predict(features_scaled)[0]
            predictions.append(pred)
            # Update history
            history = np.append(history,self.test_data[i])
        return predictions


# XGBoost model
class XGBregressor:

    def __init__(self, real_data_train, test_data, horizon, gen_data=None, gen_CV=None, params=None, seed=42):
        '''
        __init__ method defining main initial variables.

        :param real_data_train: Real training data (daily log returns of the SP500 from 2000 to 2020)
        :param test_data:  Real test data (daily log returns of the SP500 from 2021 to 2024)
        :param horizon: Prediction horizon
        :param gen_data: Generated dataset, each element is a time series of the same length as real training data
        :param seed: seed for reproducibility
        '''

        # Defining data variables
        self.real_data_train = real_data_train
        # Checking if generated data (and generated data for CV) is present
        self.has_gen_data = gen_data is not None
        if self.has_gen_data:
            self.gen_data = gen_data
            # gen_CV is a dict containing generated data for each fold (5 folds)
            self.gen_CV = gen_CV

        self.test_data = test_data

        # Utils
        self.seed = seed
        self.horizon = horizon
        self.params = params
        self.scaler = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names=None

        # Number of folds for time series cross validation
        self.cv_splits = 5

        # Bayesian hyperparameter search
        self.guided_calls = 100
        # Number of random hyperparameter samples before starting bayesian search
        self.explore_random_calls = 50

    def _create_lag_features(self, ret_data, params=None):
        """
        Computes lagged volatility features based on rolling realized volatility.
        These features are used as input for forecasting future volatility.

        Steps:
        1. Square the log returns to obtain a proxy for daily realized variance.
        2. Compute a rolling average of the squared returns using a fixed window.
        3. Convert the rolling average variance into annualized volatility.
        4. Downsample the resulting volatility series to reduce feature dimensionality.

        :param ret_data: Daily log returns of the selected window.
        :param params: hyperparameter dict (unused here)
        :return: Downsampled vector of lagged volatility features.
        """
        # Rolling window size (5 days)
        window = 5
        # Step 1: Square returns to get daily realized variance
        daily_squared = ret_data ** 2

        # Step 2: Faster rolling mean using cumulative sums with numpy
        cumsum = np.cumsum(np.insert(daily_squared, 0, 0))
        roll_mean_sq = (cumsum[window:] - cumsum[:-window]) / window

        # Step 3: Annualized volatility over 252 trading days
        roll_std = np.sqrt(roll_mean_sq) * np.sqrt(252)

        # Step 4: Downsample to every 5th value to reduce feature dimensionality
        downsampled = roll_std[::5]

        # Store feature names for reference
        self.feature_names = [f"vol_lag_{i}" for i in range(len(downsampled), 0, -1)]
        return downsampled

    def plot_feature_importance(self, top_k=10, kind="gain"):
        """
        Diagnostic plot to plot top_k most important features based on the fitted XGBoost model.
        :param top_k: Number of top features to display
        :param kind: 'gain' -> Average gain of splits which use the feature.
        """
        if self.model is None:
            raise ValueError("Model must be trained before plotting feature importance.")

        # Get the feature names and trained model
        trained_model = self.model.get_booster()
        feature_names = self.feature_names
        # Get the score for each feature name
        score = trained_model.get_score(importance_type=kind)
        # sort tuple of feature name and score e.g.("f1", 0.221)
        sorted_items = sorted(score.items(), key=lambda x: x[1], reverse=True)[:top_k]

        names, values = zip(*sorted_items)
        # Rename features with feature names we have already
        names = [feature_names[int(name[1:])] if name.startswith("f") else name for name in names]

        plt.figure(figsize=(10, 6))
        plt.barh(np.arange(len(names)), values)
        plt.yticks(np.arange(len(names)), names)
        plt.title(f"Top {top_k} Feature Importances")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

    def _prepare_data(self, data, params):
        """
        Constructs the feature matrix and target vector for model training.

        For each time series in the data list:
        - Uses a sliding window approach to calculate features and targets for the current window.
        - Computes the target variable as the cumulative annualized volatility over the forecast horizon.

        :param data: List of lists of log return time series (real or synthetic).
                     if real only data = [[real]]
                     if gen is present data = [[real],[gen_1],...,[gen_da]]
        :param params: Dictionary of model parameters.
        :return: Feature 2D array and Target 1D array.
        """

        # Initialize lists for storage
        X, y = [], []

        # Max window of past data to consider
        max_lag = params['window']

        # Iterate for each row of daily log returns, whether real or generated.
        for row in data:
            # Daily log return values
            log_ret_series = row
            # Sliding window to calculate features and target
            for i in range(max_lag, len(log_ret_series) - self.horizon):
                # Current window values
                log_ret_window = log_ret_series[i - max_lag:i]
                # Create and append features
                features = self._create_lag_features(log_ret_window, params)
                X.append(features)
                # Future window to calculate targets (cumulative realized variance)
                target_rv = np.sum(log_ret_series[i + 1: i + 1 + self.horizon] ** 2)
                # Annualize variance
                annualized_vol = np.sqrt(252 / self.horizon) * np.sqrt(target_rv)
                y.append(annualized_vol)
        return np.array(X), np.array(y)

    def _train_model(self, X_train, y_train, params):
        '''
        Method to returns a fitted XGBOOST Regressor model given features and target variables.
        :param X_train: Feature array
        :param y_train: Target array
        :param params: Chosen params of the model
        :return: Fitted model
        '''

        # Select GPU acceleration if available. (CUDA not accessible in the current environment)
        use_gpu = torch.cuda.is_available()
        tree_method = 'gpu_hist' if use_gpu else 'hist'
        predictor = 'gpu_predictor' if use_gpu else 'auto'

        return XGBRegressor(
            learning_rate=params['learning_rate'],
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            subsample=params['subsample'],
            colsample_bytree=params['colsample_bytree'],
            gamma=params['gamma'],
            reg_lambda=params['reg_lambda'],
            reg_alpha=params['reg_alpha'],
            min_child_weight = params['min_child_weight'],
            random_state=self.seed,
            tree_method = tree_method,
            predictor=predictor
        ).fit(X_train, y_train)

    def fit(self, tune_hyperparams=True):
        '''
        Fits the XGBoost model to the training data. If hyperparameter tuning is enabled
        it performs time-series cross-validation Bayesian Search with the optuna module
        to select and return the best hyperparameters.

        If generated data is available it is used in the model tuning and training.

        :param tune_hyperparams (bool) flag to perform or not hyperparameter search, if False it trains on given self.params
        :returns The best combination of parameters found if tune_hyperparams, else nothing.
        '''

        #############################
        ### HYPERPARAMETER TUNING ###
        #############################
        # Perform hyperparameter tuning with Bayesian search.
        if tune_hyperparams:
            # Specify the boundaries for the bayesian search choices
            param_bound = {5: {'min_window': 5, 'max_window': 50, 'n_estimators': 1000, 'max_depth': 4},
                           22: {'min_window': 25, 'max_window': 150, 'n_estimators': 3000, 'max_depth': 5},
                           75: {'min_window': 75, 'max_window': 200, 'n_estimators': 5000, 'max_depth': 6},
                           100: {'min_window': 100, 'max_window': 300, 'n_estimators': 5000, 'max_depth': 6}}


            ###############################################
            ### OBJECTIVE FUNCTION AND CROSS VALIDATION ###
            ###############################################
            # Defining objective function to minimize.
            def objective(trial):
                '''
                This nested function performs time series cross validation using real data folds as validation set only.
                If generated data is available it uses the respective fold cross validation generated data in addition
                to real data only in the training fold. (genCV is used only in the training fold phase.)

                :param params, the parameter chosen by the Optuna TPE search.
                :return: mean validation score across folds given a choosen parameter set..
                '''

                # Define param grid for TPE sampler to navigate
                params = {
                    # window chosen in steps of 5
                    'window': trial.suggest_int('window', param_bound[self.horizon]['min_window'],
                                                param_bound[self.horizon]['max_window'], step=5),
                    # estimators are chosen in steps of 50
                    'n_estimators': trial.suggest_int('n_estimators', 50, param_bound[self.horizon]['n_estimators'],
                                                      step=50),
                    'max_depth': trial.suggest_int('max_depth', 2, param_bound[self.horizon]['max_depth']),
                    'subsample': trial.suggest_float('subsample', 0.3, 1.0),
                    # Logarithmic scale allows to sample values proportionally for a balanced
                    # exploration since they differ by orders of magnitude.
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.001, 1.0, log=True),
                    'gamma': trial.suggest_float('gamma', 0.05, 0.5, log=True),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 5.0, log=True),
                    'min_child_weight': trial.suggest_float('min_child_weight', 1e-3, 20.0, log=True)
                }


                # Initialization
                val_scores = []
                train_losses = []
                real_data_train = self.real_data_train

                # Define the cross validation type, we use TimeSeriesSplit that maintains temporal structure.
                tscv = TimeSeriesSplit(n_splits=self.cv_splits)
                # Initialize fold count for gen_CV if present
                cv_count=0

                # For each fold train the model and get validation score.
                # tscv returns a list of indexes that correspond to the current fold.
                for train_val_idx, test_val_idx in tscv.split(real_data_train):
                    cv_count+=1

                    # Get validation train and test set for the current fold
                    real_train_val = real_data_train[train_val_idx]
                    real_test_val = real_data_train[test_val_idx]

                    # Prepare unscaled real training dataset to fit the scaler (real data only)
                    X_real_train_val_unscaled, y_real_train_val = self._prepare_data([real_train_val], params)

                    # Prepare unscaled real validation test dataset
                    X_real_test_val_unscaled, y_real_test_val = self._prepare_data([real_test_val],params)


                    # Fit a Standard scaler only on training set.
                    scaler = self.scaler
                    scaler.fit(X_real_train_val_unscaled)

                    # Use the respective fold's generated data if available
                    if self.has_gen_data:
                        # extract generated data
                        gen_cv = self.gen_CV[cv_count]
                        # augment training dataset
                        train_data = [real_train_val] + gen_cv
                        # create features and target validation dataset
                        X_train_val_unscaled, y_train_val = self._prepare_data(train_data,params)
                    else:
                        # Do nothing, just rename
                        X_train_val_unscaled, y_train_val =  X_real_train_val_unscaled, y_real_train_val


                    # Scale features dataset for both train set and test validation set.
                    X_train_val_scaled = scaler.transform(X_train_val_unscaled)
                    X_real_test_val_scaled = scaler.transform(X_real_test_val_unscaled)

                    # Train the model
                    model = self._train_model(X_train_val_scaled, y_train_val, params)
                    # Predict and calculate loss score
                    val_loss = np.sqrt(mean_squared_error(y_real_test_val, model.predict(X_real_test_val_scaled)))

                    # Update validation scores
                    val_scores.append(val_loss)

                    train_loss = np.sqrt(mean_squared_error(y_train_val, model.predict(X_train_val_scaled)))
                    train_losses.append(train_loss)


                # Return mean loss after cross validation.
                mean_val_loss = np.mean(val_scores)
                mean_train_loss = np.mean(train_losses)
                overfit_ratio = mean_val_loss / mean_train_loss
                # Attaching variables to Optuna study for later extraction
                trial.set_user_attr("train_rmse", mean_train_loss)
                trial.set_user_attr("val_rmse", mean_val_loss)
                trial.set_user_attr("overfit_ratio", overfit_ratio)


                # Freeing up memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    del model
                    del X_real_train_val_unscaled, y_real_train_val
                    del X_real_test_val_unscaled, y_real_test_val
                    del X_train_val_unscaled, y_train_val
                    del X_train_val_scaled, X_real_test_val_scaled
                    del train_data
                    del params
                except:
                    pass

                gc.collect()

                return mean_val_loss

            #############################
            ### BAYESIAN OPTIMIZATION ###
            #############################
            # Perform Bayesian Search with Optuna module
            sampler = TPESampler(
                seed=self.seed,
                # it performs first 'explore_random_calls' random combinations of parameters
                # to build an initial model of the search space before switching to Bayesian optimization.
                n_startup_trials=self.explore_random_calls
            )
            # Start optimization
            study = optuna.create_study(direction='minimize', sampler=sampler)
            study.optimize(
                objective,
                # after random combinations of parameters perform 'guided_calls' optimization calls
                n_trials=self.explore_random_calls + self.guided_calls,
                show_progress_bar=False
            )

            # Assigning best parameters found
            best_params = study.best_params
            best_params['seed'] = self.seed
            self.params = best_params

            # Quick overfitting diagnostic:
            # Evaluate the best trial's train and validation RMSE.
            # A large overfit_ratio (val_rmse / train_rmse) may indicate overfitting.
            best_trial = study.best_trial
            print(f"Train RMSE: {best_trial.user_attrs['train_rmse']:.4f}")
            print(f"Val RMSE:   {best_trial.user_attrs['val_rmse']:.4f}")
            print(f"Ratio (val/train): {best_trial.user_attrs['overfit_ratio']:.2f}")
            # Saving CV diagnostics in params dict
            best_params['CV_train_loss'] = best_trial.user_attrs['train_rmse']
            best_params['CV_validation_loss'] = best_trial.user_attrs['val_rmse']
            best_params['CV_RATIO_VT'] = best_trial.user_attrs['overfit_ratio']

            ############################
            ### FINAL MODEL TRAINING ###
            ############################

            # Final model training with all the data available and the best combination of parameters found

            # Fit scaler on real features only
            X_real_scaler, _ = self._prepare_data([self.real_data_train],self.params)
            self.scaler.fit(X_real_scaler)

            # If generated data is available augment the dataset
            if self.has_gen_data:
                train_data = [self.real_data_train] + self.gen_data
                # prepare features and target arrays with augmented dataset
                X_full_unscaled, y_full = self._prepare_data(train_data,self.params)
            else:
                # prepare features and target arrays with real data only
                X_full_unscaled, y_full = self._prepare_data([self.real_data_train],self.params)

            # Scaling features with scaler fit only on real data.
            X_full_scaled = self.scaler.transform(X_full_unscaled)

            # Training the model.
            self.model = self._train_model(X_full_scaled, y_full, best_params)
            # Assign, print and return best parameters.
            self.params = best_params
            print(f'Best Params: {best_params}')

            # Plot feature importance
            plot_f_imp= False
            if plot_f_imp:
                self.plot_feature_importance()
            return best_params


        ######################
        ### MODEL TRAINING ###
        ######################
        # If no hyperparameter tuning is required, the provided parameters (self.params)
        # are used to train the model on all data available.
        else:
            # Fit scaler on real features only
            X_real_scaler, _ = self._prepare_data([self.real_data_train],self.params)
            self.scaler.fit(X_real_scaler)

            # If generated data is available augment the dataset.
            if self.has_gen_data:
                train_data = [self.real_data_train, self.gen_data]
                # Create features and target arrays
                X_full_unscaled, y_full = self._prepare_data(train_data,self.params)

            else:
                # Create features and target arrays
                X_full_unscaled, y_full = self._prepare_data([self.real_data_train],self.params)

            # Scaling features.
            X_full_scaled = self.scaler.transform(X_full_unscaled)

            # Training the model.
            self.model = self._train_model(X_full_scaled, y_full, self.params)
            return self

    def predict(self):
        """
        Predicts the cumulative annualized volatility  over a horizon of `h` days ahead for each position in the test data,
        iteratively updating the history with ground truth test values after each prediction.

        For each test point starting at test[0]:
           - Uses the most recent `window` days of history to compute features.
           - Predicts the mean annualized volatility over the next `h` days using the trained model.
           - Update the history with the true test value daily log return for the current timestep to the
             history, ensuring subsequent predictions always use the latest available ground truth data.

        Each prediction is a standalone h-day-ahead forecast conditioned on the latest available data from which
        features are calculated.

        :returns predictions (list): Forecasted cumulative annualized volatility values for each `h`-day window in the test data.
        """

        # Check the model is fitted first.
        if self.model is None:
            raise ValueError("Model must be trained before prediction")

        # Collects predictions.
        predictions = []
        # past window of data to construct features from.
        window_size = self.params['window']
        # Initialize history of (real) past values.
        raw_train_log_ret = np.array(self.real_data_train)
        # Initialize history with proper 1D arrays
        history = raw_train_log_ret[-window_size:]

        # Loop though the test
        for i in range(len(self.test_data) - self.horizon + 1):
            # Using the most recent data, calculate and scale features.
            ret_window = history[-window_size:]
            # Create and scale features with the scaler fit during training
            features = self._create_lag_features(ret_window, self.params)
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            # Predict and collect prediction. (scalar value)
            pred = self.model.predict(features_scaled)[0]
            predictions.append(pred)
            # Update history
            history = np.append(history,self.test_data[i])

        return predictions



# MLP model
class MLPregressor:
    '''
    This model introduces a simple Multilayer Perceptron (MLP) for time series volatility forecasting.
    '''
    def __init__(self, real_data_train, test_data, horizon, gen_data=None, gen_CV=None, params=None, seed=42):
        '''
        __init__ method defining main initial variables.

        :param real_data_train: Real training data (daily log returns of the SP500 from 2000 to 2020)
        :param test_data:  Real test data (daily log returns of the SP500 from 2021 to 2024)
        :param horizon: Prediction horizon
        :param gen_data: Generated dataset, each element is a time series of the same length as real training data
        :param seed: seed for reproducibility
        '''

        # Defining data variables
        self.real_data_train = real_data_train
        # Checking if generated data (and generated data for CV) is present
        self.has_gen_data = gen_data is not None
        if self.has_gen_data:
            self.gen_data = gen_data
            # gen_CV is a dict containing generated data for each fold (5 folds)
            self.gen_CV = gen_CV

        self.test_data = test_data

        # Utils
        self.seed = seed
        self.horizon = horizon
        self.params = params

        # Setting seed for torch
        self.seed = seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.scaler = StandardScaler()

        self.model = None
        self.max_epochs = 5000
        # Initializing epoch count for the final train
        self.epochs_count = []
        self.best_loss = np.inf
        self.best_epoch = None


        # Number of folds for time series cross validation
        self.cv_splits = 5

        # Bayesian hyperparameter search
        self.guided_calls = 60
        # Number of random hyperparameter samples before starting bayesian search
        self.explore_random_calls = 40

        # Setting device for torch to significantly speed up computation times
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f'Torch available device: {self.device}')
        # Defining loss for MLP
        self.criterion = nn.MSELoss()

    def _build_model(self, input_size, params):
        '''
        This method dynamically builds the MLP model according to the specified input size
        and the parameters chosen governing its architecture.

        :param input_size: Size of input layer, length of past window of data.
        :param params: The parameters for the architecture.
        :return: A built MLP model.
        '''

        # Extracting construction parameters
        # hidden layers size and number
        layer_sizes = [params[f'layer_{i}_size'] for i in range(1, params['num_layers'] + 1)]
        dropout_rate = params['dropout_rate']
        # Extracting the activation function
        if params['activation'] == 'leaky_relu':
            activation = nn.LeakyReLU(negative_slope=params['leaky_slope'])
        elif params['activation'] == 'elu':
            activation = nn.ELU(alpha=params['elu_alpha'])
        else:
            activation = nn.ReLU()

        # Layer storage initialization
        layers = []
        # Dynamically build model
        for i in range(1, len(layer_sizes) - 1):
            # Adding layer
            layers.append(nn.Linear(input_size, layer_sizes[i]))
            # Adding Batch Normalization
            layers.append(nn.BatchNorm1d(layer_sizes[i]))
            # Specify layer dropout rate
            layers.append(nn.Dropout(dropout_rate))
            # Specify layer activation function
            layers.append(activation)
            # Updating input size for the next layer
            input_size = layer_sizes[i]

        # Finally adding output layer for regression
        layers.append(nn.Linear(input_size, 1))
        # Creates and return a Sequential model on device
        return nn.Sequential(*layers).to(self.device)

    def _create_lag_features(self, ret_data, params=None):
        """
        Computes lagged volatility features based on rolling realized volatility.
        These features are used as input for forecasting future volatility.

        Steps:
        1. Square the log returns to obtain a proxy for daily realized variance.
        2. Compute a rolling average of the squared returns using a fixed window.
        3. Convert the rolling average variance into annualized volatility.
        4. Downsample the resulting volatility series to reduce feature dimensionality.

        :param ret_data: Daily log returns of the selected window.
        :param params: hyperparameter dict (unused here)
        :return: Downsampled vector of lagged volatility features.
        """
        # Rolling window size (5 days)
        window = 5
        # Step 1: Square returns to get daily realized variance
        daily_squared = ret_data ** 2

        # Step 2: Faster rolling mean using cumulative sums with numpy
        cumsum = np.cumsum(np.insert(daily_squared, 0, 0))
        roll_mean_sq = (cumsum[window:] - cumsum[:-window]) / window

        # Step 3: Annualized volatility over 252 trading days
        roll_std = np.sqrt(roll_mean_sq) * np.sqrt(252)

        # Step 4: Downsample to every 5th value to reduce feature dimensionality
        downsampled = roll_std[::5]

        # Store feature names for reference
        self.feature_names = [f"vol_lag_{i}" for i in range(len(downsampled), 0, -1)]
        return downsampled

    def _prepare_data(self, data, params):
        """
        Constructs the feature matrix and target vector for model training.

        For each time series in the data list:
        - Uses a sliding window approach to calculate features and targets for the current window.
        - Computes the target variable as the cumulative annualized volatility over the forecast horizon.

        :param data: List of lists of log return time series (real or synthetic).
                     if real only data = [[real]]
                     if gen is present data = [[real],[gen_1],...,[gen_da]]
        :param params: Dictionary of model parameters.
        :return: Feature 2D array and Target 1D array.
        """

        # Initialize lists for storage
        X, y = [], []

        # Max window of past data to consider
        max_lag = params['window']

        # Iterate for each row of daily log returns, whether real or generated.
        for row in data:
            # Daily log return values
            log_ret_series = row
            # Sliding window to calculate features and target
            for i in range(max_lag, len(log_ret_series) - self.horizon):
                # Current window values
                log_ret_window = log_ret_series[i - max_lag:i]
                # Create and append features
                features = self._create_lag_features(log_ret_window, params)
                X.append(features)
                # Future window to calculate targets (cumulative realized variance)
                target_rv = np.sum(log_ret_series[i + 1: i + 1 + self.horizon] ** 2)
                # Annualize variance
                annualized_vol = np.sqrt(252 / self.horizon) * np.sqrt(target_rv)
                y.append(annualized_vol)
        return np.array(X), np.array(y)

    def _evaluate(self, model, X_val, y_val):
        '''
        A simple method to calculate the loss (MSE) for the model.

        :param model: instance of model that outputs prediction
        :param X_val: Feature set for loss calculation
        :param y_val: Target set for loss calculation
        :return: Loss score
        '''
        # Setting the model to evaluation mode
        model.eval()
        # Switching to no gradient torch to disable gradient computation
        with torch.no_grad():
            # Convert validation features and targets to tensors and move to the correct device (CPU or GPU)
            X_val_t = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(self.device)
            # Get model prediction
            outputs = model(X_val_t)
            # The criteria is the chosen loss MSE in the __init__ class
            loss = self.criterion(outputs, y_val_t)
            return loss.item()

    def _train_model(self, X_train, y_train, params, X_val=None, y_val=None, final=False):
        '''
        This method trains the MLP model with the specified parameters. It handles the chosen
        optimizer and the number of training epochs. If a validation set is given, it allows for
        early stopping. If 'final' is True it trains the model for all specified epochs in
        self.params['train_epochs'] (the 90th percentile of the early stopping during tuning).

        :param X_train: Feature train set.
        :param y_train: Target train set.
        :param params: Params of the model.
        :param X_val: Feature validation set.
        :param y_val: Target validation set.
        :return: Trained model.
        '''

        # Builds the model according to input size (size of features vector) of train data
        input_size = X_train.shape[1]
        # Builds the model according to given params
        model = self._build_model(input_size, params)
        # Specifies the correct chosen optimizer
        if params['optimizer'] == 'adam':
            optimizer = optim.AdamW(
                model.parameters(),
                lr=params['learning_rate'],
                weight_decay=params['l2_lambda']
            )
        elif params['optimizer'] == 'rmsprop':
            optimizer = optim.RMSprop(
                model.parameters(),
                lr=params['learning_rate'],
                weight_decay=params['l2_lambda'],
                momentum=0.9
            )
        elif params['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                model.parameters(),
                lr=params['learning_rate'],
                weight_decay=params['l2_lambda'],
                momentum=0.9
            )

        # Convert to tensors to device for torch operations
        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(self.device)

        # Initialize early stopping and epochs params
        best_val_loss = float('inf')
        # Initialize best model state
        best_model_state = None
        # Patience for early stopping
        patience = 10
        no_improv_count = 0
        # maximum epochs limit or if final training the epochs train amount
        epochs = self.max_epochs if not final else self.params['train_epochs']

        # Create dataset for batch training using DataLoader module for the specified batch size
        train_data = TensorDataset(X_train_t, y_train_t)

        generator = torch.Generator().manual_seed(self.seed)
        data_loader = DataLoader(train_data, batch_size=params['batch_size'],shuffle=True, generator=generator)

        # Epoch loop
        for epoch in range(epochs):
            # Train the model
            model.train()
            for batch_X, batch_y in data_loader:
                # Resetting gradients from previous iterations before the backward pass to
                # prevent gradient accumulation
                optimizer.zero_grad()
                # Get outputs from model
                outputs = model(batch_X)
                # Loss calculation
                loss = self.criterion(outputs, batch_y)
                # Compute gradients of loss function (back propagation)
                loss.backward()
                # Clipping gradients to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                # Update parameters using gradient of loss
                optimizer.step()

            # Early stopping logic if validation set is provided
            if X_val is not None:
                # Evalutate model on validation data and get loss
                val_loss = self._evaluate(model, X_val, y_val)
                # Check for improvements
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    no_improv_count = 0
                    # Save best model state for current improvement
                    best_model_state = model.state_dict()
                else:
                    no_improv_count += 1
                # Break loop after patience threshold
                if no_improv_count >= patience:
                    break

        # Log training epoch for final training.
        self.epochs_count.append(epoch)

        # Extract the best model state during the train epochs
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        return model

    def fit(self, tune_hyperparams=True):
        '''
        Fits the MLP model to the training data. If hyperparameter tuning is enabled
        it performs time-series cross-validation Bayesian Search with the optuna module
        to select and return the best hyperparameters.

        If generated data is available it is used in the model tuning and training.

        :param tune_hyperparams (bool) flag to perform or not hyperparameter search, if False it trains on given self.params
        :returns The best combination of parameters found if tune_hyperparams, else nothing.
        '''

        #############################
        ### HYPERPARAMETER TUNING ###
        #############################
        # Perform hyperparameter tuning with Bayesian search.
        if tune_hyperparams:
            # Specify the boundaries for the bayesian search choices
            param_bound = {
                5: { 'min_window': 5,'max_window':50 ,'num_layers': 2, 'layer_size': 32},
                22: {'min_window': 25, 'max_window':150 ,'num_layers': 3, 'layer_size': 32},
                75: { 'min_window': 75,'max_window':200 ,'num_layers': 3, 'layer_size': 32},
                100: {'min_window': 100, 'max_window':300 ,'num_layers': 3, 'layer_size': 32}
            }

            ###############################################
            ### OBJECTIVE FUNCTION AND CROSS VALIDATION ###
            ###############################################
            # Defining objective function to minimize.

            def objective(trial):
                '''
                This nested function performs time series cross validation using real data folds as validation set only.
                If generated data is available it uses the respective fold cross validation generated data in addition
                to real data only in the training fold. (genCV is used only in the training fold phase.)

                :param params, the parameter chosen by the Optuna TPE search.
                :return: mean validation score across folds given a choosen parameter set..
                '''

                # Reset CV epoch count
                self.epochs_count = []

                # Define param grid for TPE sampler to navigate
                activation = trial.suggest_categorical('activation', ['elu', 'relu', 'leaky_relu'])

                if torch.cuda.is_available():
                    batch_sizes = [64, 128, 256]
                else:
                    batch_sizes = [16, 32, 64]

                params = {
                    # window chosen in steps of 5
                    'window': trial.suggest_int('window', param_bound[self.horizon]['min_window'], param_bound[self.horizon]['max_window'], step=5),
                    'num_layers': trial.suggest_int('num_layers', 1, param_bound[self.horizon]['num_layers']),
                    'batch_size': trial.suggest_categorical('batch_size', batch_sizes),
                    # Logarithmic scale allows to sample values proportionally for a balanced
                    # exploration since they differ by orders of magnitude.
                    'learning_rate': trial.suggest_float('learning_rate', 1e-4, 0.1, log=True),
                    'l2_lambda': trial.suggest_float('l2_lambda', 1e-5, 0.5, log=True),
                    'optimizer': trial.suggest_categorical('optimizer', ['adam', 'rmsprop']),
                    'activation': activation,
                    'dropout_rate': trial.suggest_float('dropout_rate', 0.0, 0.8)
                    }
                # Choose specific params for activation functions selected
                if activation == 'leaky_relu':
                    params['leaky_slope'] = trial.suggest_float('leaky_slope', 0.01, 0.5)
                elif activation == 'elu':
                    params['elu_alpha'] = trial.suggest_float('elu_alpha', 0.1, 1.0)
                # Given the amount of layers chosen, choose the size
                for i in range(1,params['num_layers']+1):
                    params[f'layer_{i}_size'] = trial.suggest_int(f'layer_{i}_size', 4, param_bound[self.horizon]['layer_size'])


                # Initialization
                val_scores = []
                train_losses = []
                real_data_train = self.real_data_train

                # Define the cross validation type, TimeSeriesSplit maintains temporal structure.
                tscv = TimeSeriesSplit(n_splits=self.cv_splits)
                cv_count = 0

                # For each train and validation train the model and get validation score.
                for train_val_idx, test_val_idx in tscv.split(real_data_train):
                    cv_count += 1

                    # Get validation train and test set for the current fold
                    real_train_val = real_data_train[train_val_idx]
                    real_test_val = real_data_train[test_val_idx]

                    # Prepare unscaled real training dataset to fit the scaler (real data only)
                    X_real_train_val_unscaled, y_real_train_val = self._prepare_data([real_train_val], params)

                    # Prepare unscaled real validation test dataset
                    X_real_test_val_unscaled, y_real_test_val = self._prepare_data([real_test_val], params)

                    # Fit a Standard scaler only on training set.
                    scaler = self.scaler
                    scaler.fit(X_real_train_val_unscaled)

                    # Use the respective fold's generated data if available
                    if self.has_gen_data:
                        # extract generated data
                        gen_cv = self.gen_CV[cv_count]
                        # augment training dataset
                        train_data = [real_train_val] + gen_cv
                        # create features and target validation dataset
                        X_train_val_unscaled, y_train_val = self._prepare_data(train_data, params)
                    else:
                        # Do nothing, just rename
                        X_train_val_unscaled, y_train_val = X_real_train_val_unscaled, y_real_train_val

                    # Scale features dataset for both train set and test validation set.
                    X_train_val_scaled = scaler.transform(X_train_val_unscaled)
                    X_real_test_val_scaled = scaler.transform(X_real_test_val_unscaled)

                    # Train and evaluate
                    model = self._train_model(X_train_val_scaled, y_train_val, params, X_real_test_val_scaled, y_real_test_val)
                    # Get loss and append to scores.
                    mse = self._evaluate(model, X_real_test_val_scaled, y_real_test_val)
                    val_loss = np.sqrt(mse)

                    # Update validation scores
                    val_scores.append(val_loss)

                    train_loss = np.sqrt(self._evaluate(model,X_train_val_scaled,y_train_val))
                    train_losses.append(train_loss)


                # Return mean loss after cross validation.
                mean_val_loss = np.mean(val_scores)
                mean_train_loss = np.mean(train_losses)
                overfit_ratio = mean_val_loss / mean_train_loss
                # Attaching variables to Optuna study for later extraction
                trial.set_user_attr("train_rmse", mean_train_loss)
                trial.set_user_attr("val_rmse", mean_val_loss)
                trial.set_user_attr("overfit_ratio", overfit_ratio)


                # Save CV epoch amount for final training
                if mean_val_loss <= self.best_loss:
                    self.best_loss = mean_val_loss
                    # assign the epoch for final training
                    self.best_epoch = int(np.percentile(self.epochs_count, 90))

                # Freeing memory buildup
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()

                if 'model' in locals():
                    del model
                if 'X_train_scaled' in locals() or 'X_val_scaled' in locals():
                    del X_train_val_unscaled, y_train_val, X_real_test_val_unscaled, y_real_test_val

                try:
                    del model
                    del X_real_train_val_unscaled, y_real_train_val
                    del X_real_test_val_unscaled, y_real_test_val
                    del X_train_val_unscaled, y_train_val
                    del X_train_val_scaled, X_real_test_val_scaled
                    del train_data
                    del params
                except:
                    pass

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return mean_val_loss


            #############################
            ### BAYESIAN OPTIMIZATION ###
            #############################
            # Perform Bayesian Search with Optuna module
            sampler = TPESampler(
                seed=self.seed,
                # it performs first 'explore_random_calls' random combinations of parameters
                # to build an initial model of the search space before switching to Bayesian optimization.
                n_startup_trials=self.explore_random_calls
            )
            # Start optimization
            study = optuna.create_study(direction='minimize', sampler=sampler)
            study.optimize(
                objective,
                # after random combinations of parameters perform 'guided_calls' optimization calls
                n_trials=self.explore_random_calls + self.guided_calls,
                show_progress_bar=False
            )

            # Assign best parameters found
            best_params = study.best_params
            best_params['seed'] = self.seed
            best_params['train_epochs'] = self.best_epoch
            # Assign params
            self.params = best_params

            # OVERFITTING CHECK
            best_trial = study.best_trial
            print(f"Train RMSE: {best_trial.user_attrs['train_rmse']:.4f}")
            print(f"Val RMSE:   {best_trial.user_attrs['val_rmse']:.4f}")
            print(f"Ratio (val/train): {best_trial.user_attrs['overfit_ratio']:.2f}")
            # Saving CV diagnostics in params dict
            best_params['CV_train_loss'] = best_trial.user_attrs['train_rmse']
            best_params['CV_validation_loss'] = best_trial.user_attrs['val_rmse']
            best_params['CV_RATIO_VT'] = best_trial.user_attrs['overfit_ratio']



            ############################
            ### FINAL MODEL TRAINING ###
            ############################

            # Final model training with all the data available and the best combination of parameters found

            # Fit scaler on real features only
            X_real_scaler, _ = self._prepare_data([self.real_data_train], self.params)
            self.scaler.fit(X_real_scaler)

            # If generated data is available augment the dataset
            if self.has_gen_data:
                train_data = [self.real_data_train] + self.gen_data
                # prepare features and target arrays with augmented dataset
                X_full_unscaled, y_full = self._prepare_data(train_data, self.params)
            else:
                # prepare features and target arrays with real data only
                X_full_unscaled, y_full = self._prepare_data([self.real_data_train], self.params)

            # Scaling features with scaler fit only on real data.
            X_full_scaled = self.scaler.transform(X_full_unscaled)

            # Training the model.
            self.model = self._train_model(X_full_scaled, y_full, best_params, final=True)

            print(f'Best Params: {best_params}')
            return best_params

        ######################
        ### MODEL TRAINING ###
        ######################
        # If no hyperparameter tuning is required, the provided parameters (self.params)
        # are used to train the model on all data available.
        else:
            # Fit scaler on real features only
            X_real_scaler, _ = self._prepare_data([self.real_data_train], self.params)
            self.scaler.fit(X_real_scaler)

            # If generated data is available augment the dataset.
            if self.has_gen_data:
                train_data = [self.real_data_train, self.gen_data]
                # Create features and target arrays
                X_full_unscaled, y_full = self._prepare_data(train_data, self.params)

            else:
                # Create features and target arrays
                X_full_unscaled, y_full = self._prepare_data([self.real_data_train], self.params)

            # Scaling features.
            X_full_scaled = self.scaler.transform(X_full_unscaled)

            # Training the model. Final = True trains the model using the best_epochs amount
            self.model = self._train_model(X_full_scaled, y_full, self.params, final=True)

        return self

    def predict(self):
        """
        Predicts the cumulative annualized volatility  over a horizon of `h` days ahead for each position in the test data,
        iteratively updating the history with ground truth test values after each prediction.

        For each test point starting at test[0]:
           - Uses the most recent `window` days of history to compute features.
           - Predicts the mean annualized volatility over the next `h` days using the trained model.
           - Update the history with the true test value daily log return for the current timestep to the
             history, ensuring subsequent predictions always use the latest available ground truth data.

        Each prediction is a standalone h-day-ahead forecast conditioned on the latest available data from which
        features are calculated.

        :returns predictions (list): Forecasted cumulative annualized volatility values for each `h`-day window in the test data.
        """

        # Check the model is fitted first.
        if self.model is None:
            raise ValueError("Model must be trained before prediction")

        # Collects predictions.
        predictions = []
        # past window of data to construct features from.
        window_size = self.params['window']
        # Initialize history of (real) past values.
        raw_train_log_ret = np.array(self.real_data_train)
        # Initialize history with proper 1D arrays
        history = raw_train_log_ret[-window_size:]

        for i in range(len(self.test_data) - self.horizon + 1):
            #  Using the most recent data, calculate and scale features.
            ret_window = history[-window_size:]
            # Create and scale features with the scaler fit during training
            features = self._create_lag_features(ret_window, self.params)
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            # Switch to tensor for compatibility
            features_tensor = torch.tensor(features_scaled, dtype=torch.float32).to(self.device)
            # Get and log prediction
            pred = self.model(features_tensor).item()
            predictions.append(pred)
            # Update history
            history = np.append(history, self.test_data[i])

        return predictions
















