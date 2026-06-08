'''
File: Results_Box_Plots_TC_LFM.py
Author: Luca Francesco Muscolo, Erasmus University Rotterdam
Last Modified: April 2025
Dependencies: os, json, matplotlib, pandas, numpy

This script loads and visualizes the final forecasting results of different models (HAR, ELASTIC, XGB, MLP)
across multiple prediction horizons and levels of synthetic data augmentation (DA). It compares the RMSE
obtained from models trained with real data only and models trained with additional generated data.

For each model and forecast horizon, the code generates box plots of the generated RMSEs for different DA levels,
with a horizontal red line indicating the real-data RMSE values.
'''

# Import dependencies
import os
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)


# Init vars
directory = "/path/to/results"
models   = ['HAR', 'ELASTIC', 'XGB']#, 'MLP']
horizons = [5, 22, 75, 100]
das      = [1, 5, 10]
n_iters  = 10

for model in models:
    # collecting saved metrics.
    real_rmse = {}
    gen_rmse = {h: {da: [] for da in das} for h in horizons}
    dm_stats = {h: {da: [] for da in das} for h in horizons}
    pvals = {h: {da: [] for da in das} for h in horizons}


    pval_table = pd.DataFrame(index=horizons, columns=das)
    stat_table = pd.DataFrame(index=horizons, columns=das)

    # Extract scores from directory
    for h in horizons:
        for da in das:
            aug_dir = os.path.join(directory, model, "SPY", "scores", f"horizon_{h}", f"aug_{da}")
            if not os.path.isdir(aug_dir):
                continue
            for i in range(1, n_iters + 1):
                path = os.path.join(aug_dir, f"iter_{i}.json")
                if not os.path.isfile(path):
                    continue
                with open(path) as f:
                    data = json.load(f)
                # Store the RMSEs for each horizon and DA level
                real_rmse[h]=data["rmse_real"]
                gen_rmse[h][da].append(data["rmse_gen"])
                dm_stats[h][da].append(data["dm_statistic"])
                pvals[h][da].append(data["p_value_two_sided"])


    summary_rows = []
    for h in horizons:
        for da in das:
            gen_rmses = gen_rmse[h][da]
            real = real_rmse[h]

            diffs = [real - gen for gen in gen_rmses]

            dm_stat_list = dm_stats[h][da]
            pval_list = pvals[h][da]

            sig_improve = sum((p < 0.05) and (s > 0) for p, s in zip(pval_list, dm_stat_list))
            sig_worsen = sum((p < 0.05) and (s < 0) for p, s in zip(pval_list, dm_stat_list))
            no_diff = sum((p >= 0.05) for p in pval_list)


            summary_rows.append({
                "Horizon": h,
                "DA": da,
                "Real_RMSE": round(real, 6),
                "Gen_RMSE_Median": round(np.mean(gen_rmses), 6),
                "Gen_RMSE_Std": round(np.std(gen_rmses), 6),
                "Median Diff %": round(100*np.median(diffs)/real, 3),
                "Sig. Improvements": sig_improve,
                "Sig. Worsenings": sig_worsen,
                "No Sig. Difference": no_diff
            })

    summary_df = pd.DataFrame(summary_rows)

    print(f"\n=== Summary for {model} ===")
    print(summary_df)


    # Plotting
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    axs = axs.flatten()

    for i, h in enumerate(horizons):
        box_data = [gen_rmse[h][da] for da in das]
        axs[i].boxplot(box_data, widths=0.6)

        for idx, da in enumerate(das, start=1):
            y = gen_rmse[h][da]
            x = [idx] * len(y)
            # Plot each gen RMSE dot for each DA level ( 10 * DA levels )
            axs[i].scatter(x, y, color='blue', s=7)

        # Red line indicates the model_real RMSE
        axs[i].hlines(real_rmse[h], 1, len(das),
                      colors='red', label='Real RMSE')

        axs[i].set_xticks(range(1, len(das) + 1))
        axs[i].set_xticklabels([str(da) for da in das])
        axs[i].set_title(f"Horizon = {h}")
        axs[i].set_xlabel("DA Level")
        axs[i].set_ylabel("RMSE")

    fig.suptitle(f"RMSE Comparison for {model} Across Horizons", fontsize=16)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

