'''
File: Data_Cleaning_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: pandas, numpy

Code to clean data and check for missing values using true trading days of the NYSE
'''

import pandas as pd
import numpy as np
import pandas_market_calendars as mcal




# Get true valid trading days to check for missing data
nyse = mcal.get_calendar('NYSE')
# Get trading days schedule for the date range
schedule = nyse.schedule(start_date='2000-01-01', end_date='2024-12-31')
# Extracts the datetime index
trading_days = schedule.index


directory = '/path/to/project'
TICKERS = ['SPY']
for ticker in TICKERS:
    # loading data from predefined directory
    data = pd.read_csv(f'{directory}/data/{ticker}/data/{ticker}_log_ret_2000_2024.csv')

    # Assigning date, convert string to datetime
    data['date'] = pd.to_datetime(data['date'])
    # Sort days as a check
    data.sort_values('date', inplace=True)
    # 'date' is now the index
    data.set_index('date', inplace=True)
    # Match ticker date column with trading days
    data = data.reindex(trading_days, fill_value=np.nan)
    # Check for missing trading days values
    missing_mask = data['log_returns'].isnull()
    print("Number of missing official trading days:", missing_mask.sum())

    # finally saving data
    save = True
    if save:
        data.reset_index(inplace=True)
        data.rename(columns={'index': 'date'}, inplace=True)
        data.to_csv(f'{directory}/data/{ticker}/data/{ticker}_log_ret_2000_2024.csv', index=False)








