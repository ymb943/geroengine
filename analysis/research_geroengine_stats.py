from __future__ import annotations

# ================================================================================
# research_geroengine_stats.py
# Statistical/analysis helper functions ported from
# aging_simulation_model_gene_selection.py. Free functions with light
# dependencies (numpy/pandas/scipy) shared by the bio/ML apps, so any app
# can import them without pulling in torch or scanpy.

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.stats import pearsonr

def calculate_r_square(old_pred, old_real):
    mean_old_pred = old_pred.mean(axis=0)
    mean_old_real = old_real.mean(axis=0)
    pcc, p_val = stats.pearsonr(mean_old_pred, mean_old_real)
    pcc_squared = pcc ** 2
    return pcc_squared, p_val

def calculate_r_shift(old_pred, old_real, young_real):
    mean_old_pred = old_pred.mean(axis=0)
    mean_old_real = old_real.mean(axis=0)
    mean_young_real = young_real.mean(axis=0)
    shift_pred = mean_old_pred - mean_young_real
    shift_real = mean_old_real - mean_young_real
    pcc, p_val = stats.pearsonr(shift_pred, shift_real)
    return pcc, p_val

def get_mouse_balanced_ambient_mean(adata_sub):
    mouse_means = []
    for m_id in adata_sub.obs['mouse.id'].unique():
        m_data = adata_sub[adata_sub.obs['mouse.id'] == m_id]
        if m_data.n_obs == 0: continue

        x_arr = m_data.X.toarray() if sp.issparse(m_data.X) else m_data.X
        mouse_means.append(x_arr.mean(axis=0))

    if len(mouse_means) > 0:
        return np.mean(mouse_means, axis=0)
    return None

def save_pred_expression(old_pred, pred_obs_names, gene_names, csv_dir, simulation_name, test_young, test_old, fold_id=""):
    os.makedirs(csv_dir, exist_ok=True)
    df_old_pred = pd.DataFrame(old_pred, index=pred_obs_names, columns=gene_names)
    file_suffix = f"_model_{fold_id}" if fold_id else ""
    df_old_pred.to_csv(f"{csv_dir}/{simulation_name}_{test_young}_to_{test_old}{file_suffix}.csv")

def get_mouse_balanced_pca_mean(z_pca, adata_subset):
    mouse_means = []
    for m_id in adata_subset.obs['mouse.id'].unique():
        # Get the row indices for the current mouse
        idx = np.where(adata_subset.obs['mouse.id'] == m_id)[0]
        if len(idx) == 0: continue
        # Calculate the mean latent vector for this specific mouse
        mouse_means.append(np.mean(z_pca[idx], axis=0))

    if len(mouse_means) > 0:
        # Calculate the mean of the mouse means
        return np.mean(np.stack(mouse_means), axis=0)
    return None

def variance_analysis(old_pred, x_young_raw):
    mean_of_old_pred_gene_variances = np.mean(np.var(old_pred, axis=0))
    transcriptomic_shift = old_pred - x_young_raw
    mean_of_gene_shift_variances = np.mean(np.var(transcriptomic_shift, axis=0))
    return mean_of_old_pred_gene_variances, mean_of_gene_shift_variances

def calc_r_square(pred, real):
    # Single-value R^2 of mean expression vectors (ported from
    # AgingInferenceEngine.calc_r_square; calculate_r_square above returns
    # the (r2, p) pair instead).
    pcc, _ = stats.pearsonr(pred.mean(axis=0), real.mean(axis=0))
    return pcc ** 2

def gene_gene_correlation(old_pred, old_real):
    corr_real_old = np.corrcoef(old_real, rowvar=False)
    corr_model = np.corrcoef(old_pred, rowvar=False)

    # Safely replace any NaNs (from zero-variance genes) with 0
    corr_real_old = np.nan_to_num(corr_real_old)
    corr_model = np.nan_to_num(corr_model)

    # 2. Extract the upper triangle of the matrices (the actual unique gene-gene edges)
    triu_indices = np.triu_indices_from(corr_real_old, k=1)
    edges_real_old = corr_real_old[triu_indices]
    edges_model = corr_model[triu_indices]

    # 3. Measure alignment: How well do the predicted networks match the true old network?
    return pearsonr(edges_model, edges_real_old)

def format_pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
