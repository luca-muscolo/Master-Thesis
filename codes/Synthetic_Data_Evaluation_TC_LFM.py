'''
File: Synthetic_Data_Evaluation_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: pandas, numpy, csv, scipy, powerlaw (Alstott et al., 2014: https://doi.org/10.1371/journal.pone.0085777)

This code evaluates the quality of the synthetic time series data obtained with the gradient
descent by comparing common stylized facts between real and generated log return series.
Specifically, it tests for three major empirical properties observed in financial time series:

1) Heavy tails — power law fitting and Complementary CDF (CCDF) plots to estimate alpha tail exponents
2) Volatility clustering — autocorrelation of squared returns across lags
3) Leverage effect — lagged correlations between returns and future volatility
'''
# Import relevant dependencies
import pandas as pd
import numpy as np
import csv
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import powerlaw


#######################################
### Stylized Facts helper functions ###
#######################################


# Heavy Tails
def heavy_tails(real_log_rets, list_gen_log_rets, tail_quantile=0.95, n_plot=10):
    '''
    Function to plot tail data and estimate the alpha coefficient of the powerlaw.

    :param real_log_rets: real data daily log returns
    :param list_gen_log_rets: List of gen data daily log returns
    :param tail_quantile: 5% tail level
    :param n_plot: Number of generated time series to plot
    :return:
    '''
    def plot_ccdf(real_data, gen_data_list, tail_quantile, n_plot):
        '''
        Plots the CCDF for quality assessment.

        :param real_data: Real data
        :param gen_data_list: Gen data
        :param tail_quantile: Heuristic fixed at 50th for clarity
        :param n_plot: Number of generated time series to plot
        :return:
        '''
        def tail_ccdf(data):
            # plot 50th percentile for clarity
            # absolute returns sorted in ascending order
            abs_ret = np.sort(np.abs(data))
            N = len(abs_ret)
            # threshold index
            q = int(N*0.5)
            tail_data = abs_ret[q:]
            # Calculate the empirical survival function P(|r| > x)
            # Get index positions for the values in the quantile
            quant_indexes = np.arange(q, N)
            # Estimate prob P(|r| > x)
            S_prob = 1.0 - quant_indexes / N
            return tail_data, S_prob

        # Plot loglog plots for tail values and survival probability
        plt.figure(figsize=(8, 5))
        x_tail_real, y_prob_real = tail_ccdf(real_data)
        plt.loglog(x_tail_real, y_prob_real, 'r.', label='Real tail', linewidth=2)

        # Generated tails
        for i, gen in enumerate(gen_data_list[:n_plot]):
            x_tail_gen, y_prob_gen = tail_ccdf(gen)
            if i == 0:
                plt.loglog(x_tail_gen, y_prob_gen, 'k.', alpha=0.1, label='Gen tails')
            else:
                plt.loglog(x_tail_gen, y_prob_gen, 'k.', alpha=0.1, label=None)

        plt.xlabel(r'$|r|$')
        plt.ylabel(r'$P(|r| > x)$')
        plt.title(r'Empirical Tail Probability: $P(|r| > x)$ ($50^{\mathrm{th}}$ percentile)')
        plt.legend()
        plt.tight_layout()
        plt.show()
    def alpha_calc(log_ret):
        # Sort the absolute returns
        abs_ret = np.abs(log_ret)
        abs_ret.sort()
        # Calculate quantile
        q = int(len(abs_ret) * tail_quantile)
        tail_data = abs_ret[q:]
        # Fit powerlaw to estimate alpha
        fit = powerlaw.Fit(tail_data, xmin=tail_data.min(), discrete=False, verbose=False)
        return fit.alpha

    # Plot tail data and survival probabilities
    plot_ccdf(real_log_rets, list_gen_log_rets, tail_quantile, n_plot)
    # Estimate alphas
    alpha_real = alpha_calc(real_log_rets)
    print(f"Real:  α ≈ {alpha_real:.2f}")
    gen_alphas = [alpha_calc(g) for g in list_gen_log_rets]
    gen_alpha_mean = np.mean(gen_alphas)
    gen_alpha_std  = np.std(gen_alphas)
    print(f"Mean Gen:  α ≈ {gen_alpha_mean:.4f} ± {gen_alpha_std:.4f}")
    return alpha_real, gen_alphas

# Volatility Clustering
def volatility_clustering(real_log_rets, list_gen_log_rets):
    '''
    Function to plot ACF and estimate autocorrelation coefficients of volatility.

    :param real_log_rets: real daily log returns
    :param list_gen_log_rets: list of gen daily log returns
    :return:
    '''
    def plot_acfs(acf_real, list_acf_gen, max_lag=100):
        plt.figure(figsize=(8, 5))
        # Maximum autocorrelation lag to consider
        lags = np.arange(1, max_lag + 1)

        # Real ACF in red
        plt.plot(lags, acf_real[:max_lag], color='red', label='Real', linewidth=1)

        # Generated ACFs: compute mean and std
        acf_gen_arr = np.array(list_acf_gen)
        mean_gen = np.mean(acf_gen_arr[:, :max_lag], axis=0)
        std_gen = np.std(acf_gen_arr[:, :max_lag], axis=0)

        # Plot mean of generated ACFs
        plt.plot(lags, mean_gen, color='black', label='Generated (mean)', linewidth=1)

        # Plot ± std as vertical bars
        plt.errorbar(lags, mean_gen, yerr=std_gen, fmt='none', ecolor='gray', elinewidth=1, capsize=2, alpha=0.7)

        # Formatting
        plt.title("Volatility Clustering: ACF of Squared Daily Log Returns")
        plt.xlabel("Lag")
        plt.ylabel("Autocorrelation")
        plt.legend()
        plt.tight_layout()
        plt.show()
    def volatility_acf(log_returns, max_lag=100):
        # Get squared log returns
        r2 = log_returns ** 2
        # Initialize collector for coefficients
        corrs = []
        for lag in range(1, max_lag + 1):
            r2_lagged = r2[:-lag]  # r²_t
            r2_forward = r2[lag:]  # r²_{t+lag}
            # Calculate autocorrelation coefficients
            corr = np.corrcoef(r2_lagged, r2_forward)[0, 1]
            corrs.append(corr)
        return np.array(corrs)
    # Get acf coefficients for both real and gen data
    acf_coeffs_real = volatility_acf(real_log_rets)
    acf_gen=[]
    for i, g in enumerate(list_gen_log_rets):
        acf_coeffs_gen = volatility_acf(g)
        acf_gen.append(acf_coeffs_gen)

    acf_gen_arr= np.array(acf_gen)
    print(f"{'LAGS':<12} {'REAL':<12}     {'GEN':<26}")
    for lag in range(len(acf_coeffs_real)):
        real = acf_coeffs_real[lag]
        gen_vals = acf_gen_arr[:, lag]
        gen_mean = np.mean(gen_vals)
        gen_std = np.std(gen_vals)
        print(f'Lag {lag + 1:<3}   {real:>8.4f}     {gen_mean:>8.4f} ±{gen_std:>7.4f}')

    # Plot for qualitative assessment
    plot_coeffs=True
    if plot_coeffs:
        plot_acfs(acf_coeffs_real,acf_gen)

    return

# Leverage Effect
def leverage_effect(real_log_rets, list_gen_log_rets):
    '''
    Calculates the negative correlation between past returns and future volatility, that is,
    the leverage effect.

    For each time lag, the function computes the correlation between rₜ and r²ₜ₊lag,
    for both real and generated time series, then visualizes and prints the results.

    :param real_log_rets:
    :param list_gen_log_rets:
    :return:
    '''
    def plot_leverage_corrs(lev_real, list_lev_gen, max_lag=50):
        lags = np.arange(1, max_lag + 1)

        # Mean and std of generated
        gen_arr = np.array(list_lev_gen)
        mean_gen = np.mean(gen_arr[:, :max_lag], axis=0)
        std_gen = np.std(gen_arr[:, :max_lag], axis=0)

        plt.figure(figsize=(8, 5))
        plt.plot(lags, lev_real[:max_lag], color='red', label='Real', linewidth=1)
        plt.plot(lags, mean_gen, color='black', label='Generated (mean)', linewidth=1)
        plt.errorbar(lags, mean_gen, yerr=std_gen, fmt='none', ecolor='gray', elinewidth=1, capsize=2, alpha=0.7)

        plt.axhline(0, color='gray', linestyle='dotted', linewidth=1)
        plt.title("Leverage Effect")
        plt.xlabel("Lag")
        plt.ylabel("Correlation")
        plt.legend()
        plt.tight_layout()
        plt.show()
    def compute_leverage_corr(log_returns, max_lag=50):
        r = log_returns
        r2 = r**2
        corrs = []
        for lag in range(1, max_lag + 1):
            r_lagged = r[:-lag]
            r2_forward = r2[lag:]
            corr = np.corrcoef(r_lagged, r2_forward)[0, 1]
            corrs.append(corr)
        return np.array(corrs)

    max_lag = 50
    lev_real = compute_leverage_corr(real_log_rets, max_lag)
    lev_gen = []
    for g in list_gen_log_rets:
        lev = compute_leverage_corr(g, max_lag)
        lev_gen.append(lev)

    lev_gen_arr = np.array(lev_gen)
    print(f"{'LAGS':<12} {'REAL':<12}     {'GEN':<26}")
    for lag in range(max_lag):
        real = np.round(lev_real[lag], 4)
        gen_vals = lev_gen_arr[:, lag]
        gen_mean = np.round(np.mean(gen_vals), 4)
        gen_std = np.round(np.std(gen_vals), 4)
        print(f'Lag {lag + 1:<3}   {real:>8.4f}     {gen_mean:>8.4f} ±{gen_std:>7.4f}')
    # Plot for qualitative assessment
    plot_leverage = True
    if plot_leverage:
        plot_leverage_corrs(lev_real, lev_gen, max_lag=max_lag)
    return



# Specify directory containing real and generated data
directory = '/path/to/project/'

TICKERS = ['SPY']
# Perform the analysis for each ticker/asset specified
for ticker in TICKERS:
    # Loading hourly price data
    data = pd.read_csv(f'{directory}data/{ticker}/data/{ticker}_log_ret_2000_2024.csv')
    data['date'] = pd.to_datetime(data['date'])

    # Extracting the same log return data as in the generation step
    real_train_log_ret = np.array(data['log_returns'][data['date'].dt.year <= 2020])
    # Loading generated data - 100 time series of the same length as real data (2000-2020)
    # Generated from the ticker asset at daily frequency over years 2000 - 2020
    with open(f'{directory}data/{ticker}/gen_data/{ticker}_gen_log_ret_2000_2020.csv', mode='r') as file:
        reader = csv.reader(file)
        gen_data_log_returns = [np.array([float(item) for item in row]) for row in reader]

    # plot data
    show_plots = True
    if show_plots:
        # Plotting data
        data_train = data[data['date'].dt.year <= 2020].copy()
        dates = pd.to_datetime(data_train['date'].dt.date)

        # plot 1 real + 3 gen for clarity
        n_subplots = 1 + 3

        fig, axes = plt.subplots(n_subplots, 1, figsize=(12, n_subplots * 3), sharex=True)

        # First plot is real data
        axes[0].plot(dates, real_train_log_ret,color='black', linewidth=1)
        axes[0].set_title('Daily Log Returns - Real Data')
        axes[0].set_ylabel('Log Returns')
        axes[0].legend()

        # Iteratively plot the gen_i data
        for i, daily_gen in enumerate(gen_data_log_returns[:3]):
            axes[i + 1].plot(dates, daily_gen, color='black', alpha=1, linewidth=1)
            axes[i + 1].set_title(f'Daily Log Returns - Generated Data {i + 1}')
            axes[i + 1].set_ylabel('Log Returns')
        axes[-1].set_xlabel('Date')
        axes[-1].xaxis.set_major_locator(mdates.YearLocator())
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        for ax in axes:
            ax.set_xlim(pd.Timestamp('2000-01-01'), pd.Timestamp('2020-12-31'))

        plt.tight_layout()
        plt.show()


    # Perform Stylized facts evaluation

    # Heavy Tails Check
    print('------ Alpha Values for Heavy Tails ------')
    heavy_tails(real_train_log_ret,gen_data_log_returns)

    print('------ ACF Values for Volatility Clustering ------')
    volatility_clustering(real_train_log_ret,gen_data_log_returns)

    print('------ ACF Values for Leverage Effect ------')
    leverage_effect(real_train_log_ret,gen_data_log_returns)











