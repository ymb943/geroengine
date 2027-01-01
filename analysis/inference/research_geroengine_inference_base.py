from __future__ import annotations

import ast
import os

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import pearsonr

import research_geroengine_data
import research_geroengine_stats
from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)
from research_geroengine_env import (
    set_global_seed,
    set_plt_rcparams,
    setup_compute_environment,
)
from research_geroengine_models import LowLevelSCGEN

# ================================================================================
# Common base command for the inference app.
# Ported from AgingInferenceEngine in aging_simulation_model_inference_base.py
# (validated 2026_09_05). All second modes of this app share it:
#   base / (future) ood_male / ood_female / reverse.
# Data loading delegates to the shared VALIDATED loader in
# research_geroengine_data.py; numpy/scipy metrics live in
# research_geroengine_stats.py; torch-dependent helpers (get_latent_mean,
# compute_mmd, model loading) and the figure methods live here.
# All outputs go under self.config.output_dir.

class ResearchGeroengineInferenceCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineInferenceConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)
        # Numbers -> int/float, list literals -> ast.literal_eval.
        # "True"/"False" remain strings on purpose.

        self.time_label = self.config.time_label
        self.code_name = app.code_name
        self.model_name = app.model_name
        self.cell_types_to_include = [app.cell_type_name]
        self.tissues_to_include = [app.tissue_type_name]
        self.gene_names_file = app.gene_names_file

        self.model_path_dir = app.model_path_dir
        self.model_epoch = int(app.model_epoch)
        self.clamp = app.clamp  # "True"/"False" string
        self.n_latent = int(app.n_latent)
        self.pca_n_components = int(app.pca_n_components)

        self.target_platform = app.target_platform
        self.young_val = app.young_val
        self.old_val = app.old_val
        self.ood_val = app.ood_val
        self.sex_info = app.sex_info
        self.excluded_mouse_ids = ast.literal_eval(app.excluded_mouse_ids)
        self.seed = int(app.seed)

        self.save_manifold_plots = app.save_manifold_plots  # "True"/"False" string
        self.save_scatter_plots = app.save_scatter_plots    # "True"/"False" string

        self.path_input_h5ad = app.path_input_h5ad
        self.pca_als_model_dir = app.pca_als_model_dir  # used by the OOD second modes

        # alpha_ood (original: (18 - 3) / (24 - 3)); parsed from the 'Xm' age
        # strings so it follows young_val/old_val/ood_val automatically.
        try:
            young_num = float(self.young_val.rstrip('m'))
            old_num = float(self.old_val.rstrip('m'))
            ood_num = float(self.ood_val.rstrip('m'))
            self.alpha_ood = (ood_num - young_num) / (old_num - young_num)
        except (ValueError, ZeroDivisionError):
            self.alpha_ood = None

        # ================================================================================
        # Runtime environment (seed / numba / device / scanpy / plt rcParams)

        set_global_seed(self.seed)
        self.device, self.num_gpus = setup_compute_environment(app.cuda_visible_devices)
        set_plt_rcparams()

        # ================================================================================
        # Output directory from --output_dir

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)

        # Data slots (parity with AgingInferenceEngine.__init__)
        self.adata_main = None
        self.adata_ood = None
        self.gene_names = None
        self.pred_obs_names = None

    # ================================================================================
    # Data loading (shared root-level loader — see research_geroengine_data.py)

    def load_and_preprocess_data(self, ood_sex=""):
        self.adata_main, self.adata_ood, self.gene_names = research_geroengine_data.load_and_preprocess_tms(
            path_input_h5ad=self.path_input_h5ad,
            target_platform=self.target_platform,
            sex_info=self.sex_info,
            excluded_mouse_ids=self.excluded_mouse_ids,
            young_val=self.young_val,
            old_val=self.old_val,
            cell_types_to_include=self.cell_types_to_include,
            tissues_to_include=self.tissues_to_include,
            gene_names_file=self.gene_names_file,
            ood_sex=ood_sex,
            ood_val=self.ood_val,
        )
        return self.adata_main

    # ================================================================================
    # Trained model loading

    def load_trained_model(self, test_old, test_young):
        model = LowLevelSCGEN(n_input=self.adata_main.n_vars, n_latent=self.n_latent)
        model_path = f"{self.model_path_dir}/trained_model_ep{self.model_epoch}_test_mouse_{test_old}_{test_young}.pth"
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device).eval()
        real_model = model.module if hasattr(model, 'module') else model
        return real_model

    # ================================================================================
    # Torch-dependent helpers (ported from AgingInferenceEngine)

    def get_latent_mean(self, model, adata_sub):
        means = []
        for m_id in adata_sub.obs['mouse.id'].unique():
            m_data = adata_sub[adata_sub.obs['mouse.id'] == m_id]
            if m_data.n_obs > 0:
                with torch.no_grad():
                    t_x = torch.tensor(m_data.X.toarray() if sp.issparse(m_data.X) else m_data.X, dtype=torch.float32).to(self.device)
                    means.append(model.encoder(t_x)[0].mean(dim=0))
        return torch.stack(means).mean(dim=0) if means else None

    def compute_mmd(self, x, y):
        x, y = torch.tensor(x, dtype=torch.float32).to(self.device), torch.tensor(y, dtype=torch.float32).to(self.device)
        xx, yy, xy = torch.cdist(x, x, p=2)**2, torch.cdist(y, y, p=2)**2, torch.cdist(x, y, p=2)**2
        sigma = torch.sqrt(torch.median(xy) / 2.0)
        if sigma == 0: sigma = torch.tensor(1.0).to(self.device)
        mmd = 0
        for s in [sigma * 0.5, sigma, sigma * 2.0]:
            gamma = 1.0 / (2 * s**2)
            mmd += (torch.exp(-gamma * xx).mean() + torch.exp(-gamma * yy).mean() - 2 * torch.exp(-gamma * xy).mean())
        return mmd.item()

    # ================================================================================
    # Shared metrics (root-level stats module)

    def calc_r_square(self, pred, real):
        return research_geroengine_stats.calc_r_square(pred, real)

    def calculate_r_shift(self, old_pred, old_real, young_real):
        return research_geroengine_stats.calculate_r_shift(old_pred, old_real, young_real)

    def variance_analysis(self, old_pred, x_young_raw):
        return research_geroengine_stats.variance_analysis(old_pred, x_young_raw)

    def gene_gene_correlation(self, old_pred, old_real):
        return research_geroengine_stats.gene_gene_correlation(old_pred, old_real)

    def get_mouse_balanced_ambient_mean(self, adata_sub):
        return research_geroengine_stats.get_mouse_balanced_ambient_mean(adata_sub)

    def get_mouse_balanced_pca_mean(self, z_pca, adata_subset):
        return research_geroengine_stats.get_mouse_balanced_pca_mean(z_pca, adata_subset)

    def save_pred_expression(self, old_pred, pred_obs_names, gene_names, csv_dir, simulation_name, test_young, test_old, fold_id=""):
        return research_geroengine_stats.save_pred_expression(old_pred, pred_obs_names, gene_names, csv_dir, simulation_name, test_young, test_old, fold_id=fold_id)

    def format_pval(self, p):
        return research_geroengine_stats.format_pval(p)

    def return_pred_df(self, old_pred):
        return pd.DataFrame(old_pred, index=self.pred_obs_names, columns=self.gene_names)

    # ================================================================================
    # GSEA (used by the further-analysis stages)

    def _run_gsea(self, sim, raw, name):
        import gseapy as gp
        print(f"Running GSEA for {name}...")
        effect = np.mean(sim, axis=0) - np.mean(raw, axis=0)
        up_genes = pd.DataFrame({'Gene': self.gene_names, 'Effect': effect}).sort_values(by='Effect', ascending=False).head(150)['Gene'].tolist()
        try:
            res = gp.enrichr(gene_list=up_genes, gene_sets='GO_Biological_Process_2021', organism='mouse', outdir=None).results
            res[res['P-value'] < 0.05].head(10).to_csv(f"{self.config.output_dir}/{name}_Up_pathways.csv", index=False)
        except Exception as e: print("GSEA Failed:", e)

    # ================================================================================
    # Figures (ported from AgingInferenceEngine; output under config.output_dir)

    def visualize_manifolds(self, x_sim, adata_young_vis, adata_old_vis, test_young, test_old, model_name_tag="VAE", fold_id=""):
        """Generates and saves PCA, t-SNE, and UMAP overlays for the simulated data."""
        # 1. Create a new AnnData object for the Simulated Cells
        adata_pred_vis = ad.AnnData(X=x_sim, var=adata_young_vis.var)

        # 2. Label the groups explicitly
        adata_young_vis.obs['Simulation_Status'] = 'Young Real'
        adata_old_vis.obs['Simulation_Status'] = 'Old Real'
        adata_pred_vis.obs['Simulation_Status'] = 'Old Predicted'

        # 3. Concatenate
        adata_combined = ad.concat([adata_young_vis, adata_old_vis, adata_pred_vis], join='inner')
        adata_combined.obs_names_make_unique()

        # 4. Dimensionality Reductions
        sc.tl.pca(adata_combined, svd_solver='arpack')
        sc.pp.neighbors(adata_combined, n_pcs=30, n_neighbors=15)
        sc.tl.tsne(adata_combined, use_rep='X_pca')
        sc.tl.umap(adata_combined)

        # 5. Plotting Setup
        color_palette = {
            'Young Real': '#1f77b4',
            'Old Real': '#d62728',
            'Old Predicted': '#2ca02c'
        }

        fig, axs = plt.subplots(1, 3, figsize=(20, 5))
        sc.pl.pca(adata_combined, color='Simulation_Status', palette=color_palette, ax=axs[0], show=False, size=50, alpha=0.5)
        sc.pl.tsne(adata_combined, color='Simulation_Status', palette=color_palette, ax=axs[1], show=False, size=50, alpha=0.5)
        sc.pl.umap(adata_combined, color='Simulation_Status', palette=color_palette, ax=axs[2], show=False, size=50, alpha=0.5)

        plt.tight_layout()

        vis_dir = f"{self.config.output_dir}/dim_reduction"
        os.makedirs(vis_dir, exist_ok=True)
        file_suffix = f"_model_{fold_id}" if fold_id else ""
        plt.savefig(f"{vis_dir}/manifold_vis_{test_young}_to_{test_old}_{model_name_tag}{file_suffix}.png", dpi=300, bbox_inches='tight')
        plt.close()

    def correlation_scatter_plot(self, df_young, df_old_real, df_old_sim, test_young, test_old, model_name_tag, fold_id=""):
        mean_young = df_young.mean(axis=0)
        mean_old_real = df_old_real.mean(axis=0)
        mean_old_sim = df_old_sim.mean(axis=0)

        # Use a standard 2-column width figure size (e.g., ~7.5 inches wide)
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))

        # ---------------------------------------------------------
        # Left Plot: Young vs Old Real
        # ---------------------------------------------------------
        r_1, p_1 = pearsonr(mean_young, mean_old_real)

        # Alpha 0.4 with no edgecolor prevents "muddy" overlapping points
        axes[0].scatter(mean_young, mean_old_real, color='black', alpha=0.4, edgecolors='none', s=20)
        axes[0].set_xlabel('Mean Young')
        axes[0].set_ylabel('Mean Old Real')

        # Clean text without bounding box
        text_1 = f"$r$ = {r_1:.2f}\n{self.format_pval(p_1)}"
        axes[0].text(0.05, 0.95, text_1, transform=axes[0].transAxes,
                    fontsize=14, verticalalignment='top')

        r_2, p_2 = pearsonr(mean_old_sim, mean_old_real)

        axes[1].scatter(mean_old_sim, mean_old_real, color='black', alpha=0.4, edgecolors='none', s=20)
        axes[1].set_xlabel('Mean Old Predicted')
        axes[1].set_ylabel('Mean Old Real')

        # Clean text without bounding box
        text_2 = f"$r$ = {r_2:.2f}\n{self.format_pval(p_2)}"
        axes[1].text(0.05, 0.95, text_2, transform=axes[1].transAxes,
                    fontsize=14, verticalalignment='top')

        for ax in axes:
            # Despine top and right
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            # Line weights
            ax.spines['bottom'].set_linewidth(1.0)
            ax.spines['left'].set_linewidth(1.0)

            # Inward ticks (Standard for physical/biological sciences)
            ax.tick_params(axis='both', direction='in', width=1.0, length=4)

            # Force axes to have the same minimum and maximum limits for accurate comparison
            min_val = min(ax.get_xlim()[0], ax.get_ylim()[0])
            max_val = max(ax.get_xlim()[1], ax.get_ylim()[1])

            # Apply symmetric limits
            ax.set_xlim(min_val, max_val)
            ax.set_ylim(min_val, max_val)

            # Force square aspect ratio so y=x is visually 45 degrees
            ax.set_aspect('equal', adjustable='box')

            # Reference line (y=x)
            ax.plot([min_val, max_val], [min_val, max_val], color='#777777', linestyle='--', linewidth=1.0, zorder=0)

        plt.tight_layout()

        cor_scatter_dir = f"{self.config.output_dir}/scatter_correlation_plots"
        os.makedirs(cor_scatter_dir, exist_ok=True)
        file_suffix = f"_model_{fold_id}" if fold_id else ""
        plt.savefig(f"{cor_scatter_dir}/manifold_vis_{test_young}_to_{test_old}_{model_name_tag}{file_suffix}.png", dpi=300, bbox_inches='tight')
        plt.close()
