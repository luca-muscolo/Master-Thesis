'''
File: Evaluation_DB_test_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: sklearn, numpy, scipy

The main purpose of this code is to define a function that performs a one-sided statistical test
to assess statistical significance of any improvement of generated data over real data trained models.

It also presents a method to perform bootstrapping for a confidence interval estimation of RMSE improvements
from synthetic data augmentation.
'''

# Importing dependencies
from sklearn.metrics import r2_score
import numpy as np
from scipy.stats import norm
from statsmodels.graphics.tsaplots import plot_acf
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
import statsmodels.api as sm


# Define Bootstrap function
def Bootstrap(predictions_real,predictions_gen,true_values):
    '''
    This function performs bootstrap sampling to calculate the confidence interval
    at the 95% level for the difference of the RMSE between the model trained with
    real data and that with real + generated data.

    :param predictions_real: Predictions of the Real Model
    :param predictions_gen:  Predictions of the Real + Gen Model
    :param true_values: The array containing true values
    :return: Confidence interval, positive values indicate Real + Gen Model > Real Model
    '''
    # Collect RMSE
    bootstrap_rmse = []
    # Iterations
    n_iterations = 1000
    # Calculate directly the squared errors
    real_se = (true_values.values - predictions_real) ** 2
    gen_se = (true_values.values - predictions_gen) ** 2
    # Sample at each iteration
    for _ in range(n_iterations):
        # Get a sample of indexes of the specified size
        idx = np.random.choice(len(true_values), size=len(true_values), replace=True)
        # Calculate RMSE for both
        rmse_real = np.sqrt(np.mean(real_se[idx]))
        rmse_gen = np.sqrt(np.mean(gen_se[idx]))
        # Add the delta of the two
        bootstrap_rmse.append(rmse_real - rmse_gen)
    # Calculate confidence interval
    ci_lower = np.percentile(bootstrap_rmse, 2.5)
    ci_upper = np.percentile(bootstrap_rmse, 97.5)
    conf_inv_95 = [ci_lower,ci_upper]
    return conf_inv_95


# Define the DM function
def Diebold_Mariano_Test(bench_predictions, model_real_predictions, model_gen_predictions, test_values, conf_int_95, print_r2=True):
    '''
    This function performs the two-sided Diebold-Mariano (DB) test to compare predictive accuracy
    between model_real (real only data) and model_gen (real+gen data).

    The test is computed as follows:
    1) Square loss for both models against the true test values
    2) Calculates the difference of these losses
    3) Calculates the mean of these losses through OLS regression on constant value of 1.
    4) Estimate the corrected HAC standard error (via statsmodels' OLS with cov_type='HAC' and maxlags=5)
    5) Calculate the DM statistic as the t-value of the intercept coefficient.
    6) Perform a two-sided hypothesis test under the standard normal distribution.
       A p-value < 0.05 indicates that the predictive performance of the two models differs significantly.
       The sign of the DM statistic indicates the direction of the difference:
       if DM>0 then (gen > real), if DM<0 then (real > gen)


    It also returns a set of evaluation metrics including R², RMSE, and MAE for each model and the benchmark.

    :param bench_predictions: benchmark predictions (lagged values)
    :param model_real_predictions: prediction form the model with real data
    :param model_gen_predictions: prediction form the model with real and generated data
    :param test_values: true values
    :param print_r2: (bool) to print main statistics
    :param conf_int_95: The bootstrap CI calculated with Boostrap()
    :return: A dictionary containing the score metrics
    '''

    # Calculates the loss for both models, squared difference
    loss_real = (test_values - model_real_predictions) ** 2
    loss_gen = (test_values - model_gen_predictions) ** 2
    # Null hypothesis: Loss_real <= Loss_gen (Real_model performs equally or better than the Gen_model)
    loss_diff = loss_real - loss_gen


    # Two-tailed p-value - HAC corrected DM test
    X = np.ones((len(loss_diff), 1))
    ols = sm.OLS(loss_diff, X).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
    dm_statistic = ols.tvalues[0]
    p_value = 2 * (1 - norm.cdf(abs(dm_statistic)))

    # RMSE for real and generated models
    rmse_real = np.sqrt(np.mean((test_values - model_real_predictions) ** 2))
    rmse_gen = np.sqrt(np.mean((test_values - model_gen_predictions) ** 2))


    # MAE
    mae_real = np.mean(np.abs(test_values- model_real_predictions))
    mae_gen = np.mean(np.abs(test_values- model_gen_predictions))
    mae_bench = np.mean(np.abs(test_values- bench_predictions))


    # R² scores for Real_model and Gen_model
    r2Real = r2_score(test_values, model_real_predictions)
    r2Gen = r2_score(test_values, model_gen_predictions)

    # R² score and RMSE for the benchmark
    r2Bench = r2_score(test_values, bench_predictions)
    rmse_bench = np.sqrt(np.mean((test_values - bench_predictions) ** 2))

    # Print summary results
    if print_r2:
        # Define tabular layout and presents results
        col_width = 25
        header = f"+{'-' * col_width}+{'-' * col_width}+{'-' * col_width}+{'-' * col_width}+"
        print(header)
        print(f"|{'Metric':^{col_width}}|{'Benchmark':^{col_width}}|{'Real':^{col_width}}|{'Real + Gen':^{col_width}}|")
        print(header)
        print(f"|{'Out-of-sample R²':<{col_width}}|{r2Bench:^{col_width}.4f}|{r2Real:^{col_width}.4f}|{r2Gen:^{col_width}.4f}|")
        print(f"|{'RMSE':<{col_width}}|{np.round(rmse_bench, 7):^{col_width}}|{np.round(rmse_real, 7):^{col_width}}|{np.round(rmse_gen, 7):^{col_width}}|")
        print(f"|{'MAE':<{col_width}}|{mae_bench:^{col_width}.7f}|{mae_real:^{col_width}.7f}|{mae_gen:^{col_width}.7f}|")
        print(header)
        res = 'OK' if p_value < 0.05 and dm_statistic > 0 else 'FAIL'
        dm_header = f"+{'-' * col_width}+{'-' * col_width}+"
        print(dm_header)
        print(f"|{'DM Test Statistic':^{col_width}}|{np.round(dm_statistic, 5):^{col_width}}|")
        print(f"|{'P-value':^{col_width}}|{np.round(p_value, 5):^{col_width}}|")
        print(f"|{'Result (gen>real) ':^{col_width}}|{res:^{col_width}}|")
        print(dm_header)
        print(f"|{'95%CI (RMSE_r - RMSE_g)':^{col_width}}|  [ {conf_int_95[0]:.5f} , {conf_int_95[1]:.5f} ]  |")
        print(dm_header)

    metrics_dict = {'r2Real': r2Real,
                    'r2Gen': r2Gen,
                    'r2Bench': r2Bench,
                    'dm_statistic' : dm_statistic,
                    'p_value_two_sided': p_value,
                    'rmse_real': rmse_real,
                    'rmse_gen': rmse_gen,
                    'rmse_bench': rmse_bench,
                    'mae_real': mae_real,
                    'mae_gen': mae_gen,
                    'mae_bench': mae_bench,
                    'conf_int_95': conf_int_95
                    }

    # Diagnostics for correlation lag in the HAC correction
    check_loss_corr = False
    if check_loss_corr:
        print(acf(loss_diff, nlags=10))
        plt.figure(figsize=(8, 4))
        plot_acf(loss_diff, lags=10, title='Autocorrelation of Loss Differential')
        plt.tight_layout()
        plt.show()

    return metrics_dict


