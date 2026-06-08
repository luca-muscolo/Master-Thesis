'''
File: Data_Generation_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: pandas, numpy, csv, torch, scatspectra (Copyright © 2022 Rudy Morel)

This code generated data from an original time series data of log returns.

The code implements functions, specifically the 'generate' function, of the scattering_spectra
repository of which author is Rudy Morel (https://github.com/RudyMorel/scattering_spectra),
licensed under the MIT License (Copyright © 2022 Rudy Morel).
This code is publicly available on https://github.com/RudyMorel/scattering_spectra/tree/master

The original data is daily log returns for the SPY asset (SP500), for the given ticker specified, from 2000 to 2024.
Only data from 2000 to 2020 is used to generate data, the rest is used as a holdout test set.
'''

import torch.fft
import pandas as pd
import numpy as np
import csv
from sklearn.model_selection import TimeSeriesSplit
from scatspectra.frontend import (
    analyze,
    generate,
)

# CUDA, NVIDIA GPU acceleration, significantly speeds up computation.
# current environment doesn't have CUDA (or any general GPU ).
CUDA = torch.cuda.is_available()
torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(8)

# specify directory to save the generated data
directory = '/path/to/project/'

TICKERS = ['SPY']

# Loading daily log returns for the specified ticker and date. ( 2000..2024 )
for ticker in TICKERS:
    # loading original time series log return values
    data = pd.read_csv(f'{directory}data/{ticker}/data/{ticker}_log_ret_2000_2024.csv')
    # creating date column to split train data used to generate log returns later
    data['date'] = pd.to_datetime(data['date'])
    # only using train data (2000-2020)
    data_train = data[data['date'].dt.year <= 2020]

    # Get daily log returns values only for the training data (2000-2020)
    log_ret_train = np.array(data_train['log_returns'])

    # Using the analyze function from the scatspectra package, we calculate the Phi vector of
    # scattering spectra for real daily log returns, for scale J = ⌊log₂(T)⌋ − 3
    phi_vector = analyze(log_ret_train, J=int(np.log2(len(log_ret_train))) - 3).y
    # Calculate the norm of the Phi vector
    norm_phi = np.linalg.norm(phi_vector)
    # Following Morel et al. (2023), tolerance is set to 0.1% of ||phi|| to balance fidelity and convergence
    tolerance = 1e-3 * norm_phi
    print(f'tolerance:{tolerance}')

    # Specify the amount of time series of len(log_ret) to generate.
    generate_amount = 100

    for i in range(generate_amount):
        '''
        This function was imported from https://github.com/RudyMorel/scattering_spectra/blob/master/scatspectra/frontend.py
        The 'generate' function (Copyright © 2022 Rudy Morel) allows use to generate data by input the original time series
        of log returns. The function minimizes a loss function that makes use of multiscale statistics using convolutions
        of wavelet functions on the original log returns and initial gaussian noise. The function goal is to minimize the
        difference of the original data statistics and initial gaussian noise time series.
        '''

        gen_data = generate(
            x=log_ret_train,  # original time series to which statistics need to match
            R=1,  # number of time series to generate
            model_type="scat_spectra",  # model type
            tol_optim=tolerance,  # minimum tolerance value to accept results
            wav_type='battle_lemarie',  # (complex) wavelet function specification
            cache_path=None,
            max_iterations=5000,
            cuda=False,  # CUDA availability (not in current environment)
            gen_length=len(log_ret_train),  # length of generated data (initial gaussian noise length)
            J=int(np.log2(len(log_ret_train))) - 3  # default scale : J = int(np.log2(len(log_ret))) - 3
        )

        # Converting to list to save in csv
        gen_data_list = [g[0].tolist() for g in gen_data.dlnx]

        # Each iteration saves the data, opening the file in the directory specified and writing a row on it.
        with open(f'{directory}/data/{ticker}/gen_data/{ticker}_gen_log_ret_2000_2020.csv', mode='a',
                  newline='') as file:
            writer = csv.writer(file)
            writer.writerows(gen_data_list)

    # Additional step to generate data for cross_validation ( 5 Folds Time Series CV )
    # 6 splits in total, but only the first 5 are used to generate data, we validate on real data only

    cv_splits = 5
    cv_count = 0
    generate_amount = 100

    tscv = TimeSeriesSplit(n_splits=cv_splits)
    for train_idx, val_idx in tscv.split(log_ret_train):
        cv_count += 1
        # Get current fold daily log returns
        log_ret_val = log_ret_train[train_idx]
        # Calculating tolerance as in the previous case.
        phi_vector = analyze(log_ret_val, J=int(np.log2(len(log_ret_val))) - 3).y
        norm_phi = np.linalg.norm(phi_vector)
        tolerance = 1e-3 * norm_phi
        print(f'tolerance:{tolerance}')

        # Generate for each fold
        for i in range(generate_amount):
            print(f'CV:{cv_count}   GA:{i + 1}')

            gen_data = generate(
                x=log_ret_val,  # original time series to which statistics need to match
                R=1,  # number of time series to generate
                model_type="scat_spectra",  # model type
                tol_optim=tolerance,  # minimum tolerance value to accept results
                wav_type='battle_lemarie',  # wavelet function specification
                cache_path=None,
                cuda=False,  # CUDA availability
                gen_length=len(log_ret_val),  # length of generated data (initial gaussian noise length)
                J=int(np.log2(len(log_ret_val))) - 3  # keep maximum scale to original J-3, for computational capacity
            )

            # Converting to list to save in csv
            gen_data_list = [g[0].tolist() for g in gen_data.dlnx]

            # Each iteration saves the data, opening the file in the directory specified and writing a row on it.
            with open(f'{directory}/data/{ticker}/gen_cv_data/{ticker}_gen_cv_log_ret_2000_2020_CV_FOLD_{cv_count}.csv',
                      mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(gen_data_list)












