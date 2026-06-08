'''
File: Weak_Self_Similarity_Check_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: pandas, numpy, csv, torch, scatspectra (Copyright © 2022 Rudy Morel)

This code performs the analysis to check that the financial time series doesn't deviate
significantly from wide-sense self similarity, a concept introduced by Morel, Mallat, and co-authors
in the context of wavelet scattering transforms that generalizes the idea of self-similarity.

We calculate multiscale statistics, in particular wavelet power spectrum and sparsity coefficients,
and perform OLS regression to assess the presence of power-law scaling.

The wavelet scales are plotted using the same scale ordering in the paper Morel et al., 2023
("Maximum Entropy Scattering Models for Financial Time Series"). The wavelet scales are plotted
from coarse to fine (−J to −1). As a result, the OLS slope from regressing log2(spectrum) on these
negative scales will be negative. We flip the sign when computing the exponent ζ (C_exp) to
match the positive power-law exponent reported in the theoretical model. The resulting exponent
C_exp_w = −slope / log2(2) gives the correct positive ζ₂ value associated with energy decay across scales.

The multiscale statistics are calculated using the code provided by Rudy Morel
(https://github.com/RudyMorel/scattering_spectra) licensed under the MIT License (Copyright © 2022 Rudy Morel).

Particularly it makes use of the functions: analyze, compute_sigma2, format_np .

This code is publicly available on https://github.com/RudyMorel/scattering_spectra/tree/master
'''

# Importing relevant packages
import torch.fft
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scatspectra.frontend import (
    analyze,
    compute_sigma2,
    format_np
)

np.random.seed(42)

# Define asset list and directory
TICKERS = ['SPY']
directory = '/path/to/project/'

ticker = 'SPY'
data = pd.read_csv(f'{directory}data/{ticker}/data/{ticker}_log_ret_2000_2024.csv')
# creating date column to split train data used to generate log returns later
data['date'] = pd.to_datetime(data['date'])
data_train = data[data['date'].dt.year <= 2020]
log_ret = np.array(data['log_returns'][data['date'].dt.year <= 2020])


# Define maximum scale J
# J = int(np.log2(len(log_ret))) - 3  is the maximum scale used to assess the original data properties.
max_scale = int(np.log2(len(log_ret))) - 3
# Define array containing all scales.
scales = -np.arange(1, max_scale + 1)

# Helper function to calculate wavelet spectrum
def wavelet_spectrum(x, J=max_scale):
    '''
    wavelet power spectrum
    :param x: time series list of log returns ( or gaussian noise )
    :return: array of wavelet spectrum, one for each scale j = 1...J
    '''
    # convert x into tensor (format_np creates the correct instance
    # of tensor to be passed on the function compute_sigma2)
    x = torch.tensor(format_np(x))
    # calculate wavelet spectrum using predefined parameters
    wav_spctr = compute_sigma2(x=x,
                               J=J,
                               Q=1,
                               wav_type="battle_lemarie",
                               high_freq=0.425,
                               reflection_pad=True,
                               cuda=False,
                               nchunks=1,
                               histogram_moments=False)

    # remove last scale (Low_pass filter at scale (J+1), captures remaining information outside of the given scales)
    # the last coefficient is a low-pass residual (capturing all scales coarser than the last wavelet)
    wav_spctr_vals = wav_spctr.numpy().flatten()[:-1]
    return wav_spctr_vals[::-1]
# Helper function to calculate sparsity coefficients
def sparsity_coeffs(x, J=max_scale):
    # use the analyze function to yield a described tensor ( containing coefficients and information )
    described_tensor = analyze(x, J=J, model_type='scat_spectra', normalize='batch_ps')
    # Extracting array of sparsity coefficients
    sparsity_mask = described_tensor.df['coeff_type'] == 'spars'
    sparsity_values = described_tensor.y[:, sparsity_mask.values, :]
    sparsity_values = np.real(sparsity_values.numpy()).flatten()
    return sparsity_values

# Initialize dicts for collection
wav_spctr_dict = {ticker:None for ticker in TICKERS}
spars_coeffs_dict = {ticker:None for ticker in TICKERS}


# Fill dicts with values
wav_spctr_dict[ticker] = wavelet_spectrum(log_ret)
spars_coeffs_dict[ticker] = sparsity_coeffs(log_ret)


# length, mean and std for gaussian noise for later use
len_gauss_noise = len(log_ret)
std_gauss_noise = np.std(log_ret)
mean_gauss_noise = np.mean(log_ret)


# Generate gaussian time series for comparison (Brownian motion is considered a benchmark for self similarity)
gaussian_noise = np.random.normal(loc=0, scale=std_gauss_noise, size=len_gauss_noise)
# Populate the dicts with gaussian coefficients for both
wav_spctr_dict['NOISE'] = wavelet_spectrum(gaussian_noise)
spars_coeffs_dict['NOISE']= sparsity_coeffs(gaussian_noise)
# Initialize dicts for OLS coefficients ( slope and intercept )
wav_spctr_OLS_coeffs={ticker: {'c_w':None ,'C_exp_w':None} for ticker in TICKERS}
spars_coeffs_OLS_coeffs={ticker:{'c_s':None ,'C_exp_s':None}  for ticker in TICKERS}
# Perform OLS regression on log values

# Wavelet spectrum
# Transform values in the log2 space
log2_wav_coeffs = np.log2(wav_spctr_dict[ticker])
# Fit ols
slope, intercept = np.polyfit(scales, log2_wav_coeffs, 1)

# Calculate power law coefficients
# Exponent coefficient
C_exp_w = -slope/np.log2(2) # = slope
# Scale coefficient
c_w = 2**intercept
# update dict
wav_spctr_OLS_coeffs[ticker]['c_w'], wav_spctr_OLS_coeffs[ticker]['C_exp_w'] = c_w, C_exp_w

# Sparsity
# Transform values in the log2 space
log2_spars_coeffs = np.log2(spars_coeffs_dict[ticker])
# Fit ols
slope, intercept = np.polyfit( scales, log2_spars_coeffs, 1)

# Calculate power law coefficients
# Exponent coefficient
C_exp_s = -slope / np.log2(2)  # = slope
# Scale coefficient
c_s = 2 ** intercept
# update dict
spars_coeffs_OLS_coeffs[ticker]['c_s'], spars_coeffs_OLS_coeffs[ticker]['C_exp_s'] = c_s, C_exp_s


# Gaussian Noise Benchmark
wav_spctr_OLS_coeffs['NOISE'] = {'c_w': None, 'C_exp_w': None}
spars_coeffs_OLS_coeffs['NOISE'] = {'c_s': None, 'C_exp_s': None}

# Wavelet spectrum
# Transform values in the log2 space
log2_wav_coeffs = np.log2(wav_spctr_dict['NOISE'])
# fit OLS
slope, intercept = np.polyfit(scales, log2_wav_coeffs, 1)
# Calculate power law coefficients
# Exponent coefficient
C_exp_w = -slope/np.log2(2) # = slope
# Scale coefficient
c_w = 2**intercept
# update dict
wav_spctr_OLS_coeffs['NOISE']['c_w'], wav_spctr_OLS_coeffs['NOISE']['C_exp_w'] = c_w, C_exp_w

# Sparsity
# Transform values in the log2 space
log2_spars_coeffs = np.log2(spars_coeffs_dict['NOISE'])
# fit OLS
slope, intercept = np.polyfit( scales,log2_spars_coeffs, 1)
# Calculate power law coefficients
# Exponent coefficient
C_exp_s = -slope / np.log2(2)  # = slope
# Scale coefficient
c_s = 2 ** intercept
# update dict
spars_coeffs_OLS_coeffs['NOISE']['c_s'], spars_coeffs_OLS_coeffs['NOISE']['C_exp_s'] = c_s, C_exp_s


# Show results and plots
# Plots power law coefficients and the Gaussian Noise benchmark
# If the tickers' coefficients don't deviate much from the gaussian benchmark it can be
# assumed the presence of wide-sense self similarity
tickers_with_noise = [ticker] + ['NOISE']
table_data = []
for ticker in tickers_with_noise:
    row = {
        'Ticker': ticker,
        'c_w': np.round(wav_spctr_OLS_coeffs[ticker]['c_w'],3),
        'C_exp_w': np.round(wav_spctr_OLS_coeffs[ticker]['C_exp_w'],3),
        'c_s': np.round(spars_coeffs_OLS_coeffs[ticker]['c_s'],3),
        'C_exp_s': np.round(spars_coeffs_OLS_coeffs[ticker]['C_exp_s'],3)
    }
    table_data.append(row)


df_results = pd.DataFrame(table_data)
print("Power Coeffs OLS:")
print(df_results.to_string(index=False))



# Plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
for ticker in wav_spctr_dict:
    color = 'red' if ticker == 'NOISE' else None
    marker = 'o' if ticker != 'NOISE' else None
    ax1.plot(
        scales,
        np.log2(wav_spctr_dict[ticker]),
        label=ticker,
        color=color,
        marker=marker,
        markersize=3,
        linewidth=1
    )
ax1.set_xlabel('Scale')
ax1.set_ylabel('log2(Wavelet Coefficient)')
ax1.set_title('Wavelet Spectrum Coefficients vs Scale')
ax1.legend()
ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

for ticker in spars_coeffs_dict:
    color = 'red' if ticker == 'NOISE' else None
    marker = 'o' if ticker != 'NOISE' else None
    ax2.plot(
        scales,
        np.log2(spars_coeffs_dict[ticker]),
        label=ticker,
        color=color,
        marker=marker,
        markersize=3,
        linewidth=1
    )
ax2.set_xlabel('Scale')
ax2.set_ylabel('log2(Sparsity Coefficient)')
ax2.set_title('Sparsity Coefficients vs Scale')
ax2.legend()
ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

plt.tight_layout()
plt.show()




