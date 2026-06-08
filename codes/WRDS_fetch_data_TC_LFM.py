'''
File: WRDS_fetch_data_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: March 2025
Dependencies: wrds, pandas

This code is used to fetch DAILY CRSP data (close-to-close returns) from the WRDS database
under the academic subscription of Erasmus University Rotterdam. Specifically it fetches
the CRSP daily returns of the SPY ticker over the time frame 2000-2024 included, converting
them to log returns and then saving them in csv.
'''

import wrds
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)


# Connecting to WRDS
conn = wrds.Connection(wrds_username='your_username', wrds_password='your_password')
# Defining datetime boundaries
start_date = '2000-01-01'
end_date   = '2024-12-31'

# Directory to save files
directory = '/path/to/project'
# Ticker list
TICKERS = ['SPY']

for ticker in TICKERS:
    # CSPR query where we select the date and raw return of the current day
    # with the previous day.
    query = f"""
        SELECT a.date,
               a.ret
        FROM crsp.dsf AS a
        JOIN crsp.dsenames AS b
             ON a.permno = b.permno
        WHERE b.ticker = '{ticker}'
          AND a.date BETWEEN '{start_date}' AND '{end_date}'
          AND b.namedt <= a.date
          AND a.date <= b.nameendt
        ORDER BY a.date
        """
    # Connect to wrds database
    res = conn.raw_sql(query)
    # Name the csv file and path
    path = f'{directory}/data/{ticker}/data/{ticker}_log_ret_2000_2024.csv'
    # Calculate log returns
    res['log_returns'] = np.log(1.0 + res['ret'])
    # Save only date and log returns
    df_final = res[['date', 'log_returns']].copy()
    # Save csv data
    save = True
    if save:
        df_final.to_csv(path, index=False)






