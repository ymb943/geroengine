from __future__ import annotations

import glob
import itertools
import os
import pickle
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from research_geroengine_base import ResearchGeroengineConfig
from inference.research_geroengine_inference_base import (
    ResearchGeroengineInferenceCommand,
)

# ================================================================================
# Ported from AgingInferenceEngineMain.run() in
# aging_simulation_model_inference_main.py: main LOPO validation of
# the trained VAE against PCA and ambient-linear-shift (ALS) baselines.
# Per fold — load the ep{model_epoch} checkpoint, simulate old from young via
# the mouse-balanced latent delta, save real/simulated expression CSVs, save
# the fitted PCA model and ALS vector for later OOD usage, and accumulate
# r2/r_shift, MMD (vs noised and VAE-denoised old), variance, and gene-gene
# network alignment metrics into four summary CSVs.

class InferenceBaseCommand(ResearchGeroengineInferenceCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Base inference over all LOPO folds

    def run_base_inference(self) -> dict[str, Any]:
        self.load_and_preprocess_data(ood_sex="")

        old_mice = self.adata_main[self.adata_main.obs['age'] == self.old_val].obs['mouse.id'].unique()
        young_mice = self.adata_main[self.adata_main.obs['age'] == self.young_val].obs['mouse.id'].unique()
        combinations = list(itertools.product(old_mice, young_mice))

        res_r2, res_mmd, res_variance, gene_gene_cor = [], [], [], []
        fold_number = 1

        # Directories for saving baseline models for OOD
        pca_dir = f"{self.config.output_dir}/pca_models"
        als_dir = f"{self.config.output_dir}/als_vectors"
        os.makedirs(pca_dir, exist_ok=True)
        os.makedirs(als_dir, exist_ok=True)

        for enum_i, (test_old, test_young) in enumerate(combinations):
            print(f"\n>>> Main Validation Fold {enum_i+1}/{len(combinations)} | Target: {test_old} & {test_young}")

            is_test = self.adata_main.obs['mouse.id'].isin([test_old, test_young])
            test_sub, train_sub = self.adata_main[is_test], self.adata_main[~is_test]
            train_young, train_old = train_sub[train_sub.obs['age'] == self.young_val], train_sub[train_sub.obs['age'] == self.old_val]

            real_model = self.load_trained_model(test_old, test_young)

            delta_global = self.get_latent_mean(real_model, train_old) - self.get_latent_mean(real_model, train_young)

            x_young_raw = test_sub[test_sub.obs['mouse.id'] == test_young].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_young].X
            expr_old = test_sub[test_sub.obs['mouse.id'] == test_old].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_old].X
            test_young_adata = test_sub[test_sub.obs['mouse.id'] == test_young].copy()
            test_old_adata = test_sub[test_sub.obs['mouse.id'] == test_old].copy()

            # ================================================================================
            # VAE model

            with torch.no_grad():
                z_young = real_model.encoder(torch.tensor(x_young_raw, dtype=torch.float32).to(self.device))[0]
                if self.clamp == 'True':
                    x_sim = torch.clamp(real_model.final_layer(real_model.decoder_layers(z_young + delta_global)), min=0).cpu().numpy()
                    x_old_denoised = torch.clamp(real_model.final_layer(real_model.decoder_layers(real_model.encoder(torch.tensor(expr_old, dtype=torch.float32).to(self.device))[0])), min=0).cpu().numpy()
                elif self.clamp == 'False':
                    x_sim = real_model.final_layer(real_model.decoder_layers(z_young + delta_global)).cpu().numpy()
                    x_old_denoised = real_model.final_layer(real_model.decoder_layers(real_model.encoder(torch.tensor(expr_old, dtype=torch.float32).to(self.device))[0])).cpu().numpy()

            # ================================================================================
            # Linear shift model

            ambient_mean_young = self.get_mouse_balanced_ambient_mean(train_young)
            ambient_mean_old = self.get_mouse_balanced_ambient_mean(train_old)

            if ambient_mean_young is None or ambient_mean_old is None:
                print("Could not calculate ambient training means. Skipping.")
                continue

            delta_ambient = ambient_mean_old - ambient_mean_young
            if self.clamp == 'True':
                old_pred_als = np.clip(x_young_raw + delta_ambient, a_min=0, a_max=None)
            elif self.clamp == 'False':
                old_pred_als = x_young_raw + delta_ambient

            # ================================================================================
            # PCA model

            train_young_X = train_young.X.toarray() if sp.issparse(train_young.X) else train_young.X
            train_old_X = train_old.X.toarray() if sp.issparse(train_old.X) else train_old.X
            pca = PCA(n_components=self.pca_n_components, svd_solver='arpack').fit(np.vstack([train_young_X, train_old_X]))
            delta_pca = self.get_mouse_balanced_pca_mean(pca.transform(train_old_X), train_old) - self.get_mouse_balanced_pca_mean(pca.transform(train_young_X), train_young)
            if self.clamp == 'True':
                old_pred_pca = np.clip(pca.inverse_transform(pca.transform(x_young_raw) + delta_pca), a_min=0, a_max=None)
            elif self.clamp == 'False':
                old_pred_pca = pca.inverse_transform(pca.transform(x_young_raw) + delta_pca)

            # ================================================================================
            # Save simulated expression to CSV

            csv_dir = f"{self.config.output_dir}/expression_data"
            os.makedirs(csv_dir, exist_ok=True)
            fold_number_3_digits = str(fold_number).zfill(3)

            pred_obs_names = [f"{barcode}_simulated" for barcode in test_young_adata.obs_names]
            self.pred_obs_names = pred_obs_names
            df_young = pd.DataFrame(x_young_raw, index=test_young_adata.obs_names, columns=self.gene_names)
            df_old = pd.DataFrame(expr_old, index=test_old_adata.obs_names, columns=self.gene_names)
            df_young.to_csv(f"{csv_dir}/real_young_{test_young}_{fold_number_3_digits}.csv")
            df_old.to_csv(f"{csv_dir}/real_old_{test_old}_{fold_number_3_digits}.csv")
            self.save_pred_expression(x_sim, pred_obs_names, self.gene_names, csv_dir, "vae_simulated_old", test_young, test_old, fold_id=fold_number_3_digits)
            self.save_pred_expression(old_pred_pca, pred_obs_names, self.gene_names, csv_dir, "pca_simulated_old", test_young, test_old, fold_id=fold_number_3_digits)
            self.save_pred_expression(old_pred_als, pred_obs_names, self.gene_names, csv_dir, "als_simulated_old", test_young, test_old, fold_id=fold_number_3_digits)

            # ================================================================================
            # Save Baseline Models for OOD Usage (ALS Vector and PCA Model + Shift Vector)

            # Save ALS vector
            np.save(f"{als_dir}/gerovector_als_{test_young}_to_{test_old}_model.npy", delta_ambient)

            # Save PCA model and PCA shift vector
            with open(f"{pca_dir}/gerosimulator_pca_{test_young}_to_{test_old}_model.pkl", 'wb') as f:
                pickle.dump(pca, f)

            # ================================================================================
            # Dimensionality reduction plot by PCA (enable via --inference__save_manifold_plots "True")

            if self.save_manifold_plots == "True":
                self.visualize_manifolds(x_sim, test_young_adata.copy(), test_old_adata.copy(), test_young, test_old, model_name_tag="VAE", fold_id=fold_number_3_digits)
                self.visualize_manifolds(old_pred_pca, test_young_adata.copy(), test_old_adata.copy(), test_young, test_old, model_name_tag="PCA", fold_id=fold_number_3_digits)
                self.visualize_manifolds(old_pred_als, test_young_adata.copy(), test_old_adata.copy(), test_young, test_old, model_name_tag="LS", fold_id=fold_number_3_digits)

            # ================================================================================
            # Correlation scatter plot (enable via --inference__save_scatter_plots "True")

            if self.save_scatter_plots == "True":
                self.correlation_scatter_plot(df_young, df_old, self.return_pred_df(x_sim), test_young, test_old, model_name_tag="VAE", fold_id=fold_number_3_digits)
                self.correlation_scatter_plot(df_young, df_old, self.return_pred_df(old_pred_pca), test_young, test_old, model_name_tag="PCA", fold_id=fold_number_3_digits)
                self.correlation_scatter_plot(df_young, df_old, self.return_pred_df(old_pred_als), test_young, test_old, model_name_tag="LS", fold_id=fold_number_3_digits)

            # ================================================================================
            # Accumulate fold data

            r_shift_vae, p_r_shift_vae = self.calculate_r_shift(x_sim, expr_old, x_young_raw)
            r_shift_pca, p_r_shift_pca = self.calculate_r_shift(old_pred_pca, expr_old, x_young_raw)
            r_shift_ls, p_r_shift_ls = self.calculate_r_shift(old_pred_als, expr_old, x_young_raw)
            res_r2.append({'fold': fold_number, 'test_old': test_old, 'test_young': test_young,
                           'r2_vae': self.calc_r_square(x_sim, expr_old),
                           'r2_pca': self.calc_r_square(old_pred_pca, expr_old),
                           'r2_ls': self.calc_r_square(old_pred_als, expr_old),
                           'r_shift_vae': r_shift_vae, 'p_r_shift_vae': p_r_shift_vae,
                           'r_shift_pca': r_shift_pca, 'p_r_shift_pca': p_r_shift_pca,
                           'r_shift_ls': r_shift_ls, 'p_r_shift_ls': p_r_shift_ls})
            res_mmd.append({'fold': fold_number, 'test_old': test_old, 'test_young': test_young,
                            'mmd_base_vs_noised': self.compute_mmd(x_young_raw, expr_old),
                            'mmd_vae_vs_noised': self.compute_mmd(x_sim, expr_old),
                            'mmd_pca_vs_noised': self.compute_mmd(old_pred_pca, expr_old),
                            'mmd_ls_vs_noised': self.compute_mmd(old_pred_als, expr_old) if old_pred_als is not None else np.nan,
                            'mmd_base_vs_denoised': self.compute_mmd(x_young_raw, x_old_denoised),
                            'mmd_vae_vs_denoised': self.compute_mmd(x_sim, x_old_denoised),
                            'mmd_pca_vs_denoised': self.compute_mmd(old_pred_pca, x_old_denoised),
                            'mmd_ls_vs_denoised': self.compute_mmd(old_pred_als, x_old_denoised) if old_pred_als is not None else np.nan})

            mean_of_young_real_gene_variances = np.mean(np.var(x_young_raw, axis=0))
            mean_of_old_real_gene_variances = np.mean(np.var(expr_old, axis=0))
            mean_of_old_pred_gene_variances_VAE, mean_of_gene_shift_variances_VAE = self.variance_analysis(x_sim, x_young_raw)
            mean_of_old_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = self.variance_analysis(old_pred_pca, x_young_raw)
            mean_of_old_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = self.variance_analysis(old_pred_als, x_young_raw)

            res_variance.append({'fold': fold_number, 'test_old': test_old, 'test_young': test_young,
                                 'mean_of_young_real_gene_variances': mean_of_young_real_gene_variances, 'mean_of_old_real_gene_variances': mean_of_old_real_gene_variances,
                                 'mean_of_old_pred_gene_variances_VAE': mean_of_old_pred_gene_variances_VAE, 'mean_of_gene_shift_variances_VAE': mean_of_gene_shift_variances_VAE,
                                 'mean_of_old_pred_gene_variances_PCA': mean_of_old_pred_gene_variances_PCA, 'mean_of_gene_shift_variances_PCA': mean_of_gene_shift_variances_PCA,
                                 'mean_of_old_pred_gene_variances_LS': mean_of_old_pred_gene_variances_LS, 'mean_of_gene_shift_variances_LS': mean_of_gene_shift_variances_LS})

            gg_cor_vae, p_gg_cor_vae = self.gene_gene_correlation(x_sim, expr_old)
            gg_cor_pca, p_gg_cor_pca = self.gene_gene_correlation(old_pred_pca, expr_old)
            gg_cor_als, p_gg_cor_als = self.gene_gene_correlation(old_pred_als, expr_old)
            gene_gene_cor.append({'fold': fold_number, 'test_old': test_old, 'test_young': test_young,
                                  "gg_cor_vae": gg_cor_vae, "p_gg_cor_vae": p_gg_cor_vae,
                                  "gg_cor_pca": gg_cor_pca, "p_gg_cor_pca": p_gg_cor_pca,
                                  "gg_cor_als": gg_cor_als, "p_gg_cor_als": p_gg_cor_als})

            fold_number += 1

        pd.DataFrame(res_r2).to_csv(f"{self.config.output_dir}/r_square_main.csv", index=False)
        pd.DataFrame(res_mmd).to_csv(f"{self.config.output_dir}/mmd_main.csv", index=False)
        pd.DataFrame(res_variance).to_csv(f"{self.config.output_dir}/variance_main.csv", index=False)
        pd.DataFrame(gene_gene_cor).to_csv(f"{self.config.output_dir}/gene_gene_cor.csv", index=False)
        print("Main validation complete.")

        return {
            "output_dir": self.config.output_dir,
            "r_square_csv": f"{self.config.output_dir}/r_square_main.csv",
            "mmd_csv": f"{self.config.output_dir}/mmd_main.csv",
            "variance_csv": f"{self.config.output_dir}/variance_main.csv",
            "gene_gene_cor_csv": f"{self.config.output_dir}/gene_gene_cor.csv",
            "num_folds": len(combinations),
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_base_inference()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for inference/base. "
            "Add a branch for it in InferenceBaseCommand.execute()."
        )


# ================================================================================
# Ported from AgingInferenceEngineOod18male.run() in
# aging_simulation_model_inference_OOD_18_male.py: out-of-distribution
# validation against the 18-month male mice. Per 24m/3m LOPO fold — reuse the
# trained ep{model_epoch} VAE, load the frozen ALS vector and PCA model saved
# by the BASE inference run (pca_als_model_dir), recompute the PCA GeroVector
# through the frozen basis with the same training cohort, scale all three
# deltas by alpha_ood (=(18-3)/(24-3)), and evaluate each simulated profile
# against EVERY 18m male mouse individually (12 models x 2 mice = 24
# evaluations), with the same expression CSVs and four metric tables as the
# base run (suffixed _ood_18m_male). Missing baseline artifacts degrade to
# NaN columns instead of aborting, exactly as the original.

class InferenceOod18maleCommand(ResearchGeroengineInferenceCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # OOD validation over all LOPO folds x 18m male targets

    def run_ood_18male(self) -> dict[str, Any]:
        self.load_and_preprocess_data(ood_sex='male')
        ood_mice_18m = self.adata_ood[self.adata_ood.obs['age'] == self.ood_val].obs['mouse.id'].unique()
        print(f"Identified {len(ood_mice_18m)} distinct 18m male targets for separate evaluation.")
        print("self.adata_ood[self.adata_ood.obs['age'] == self.ood_val]", self.adata_ood[self.adata_ood.obs['age'] == self.ood_val].shape)

        # Model training combinations (24m/3m pairs)
        old_mice_24m = self.adata_main[self.adata_main.obs['age'] == self.old_val].obs['mouse.id'].unique()
        young_mice_3m = self.adata_main[self.adata_main.obs['age'] == self.young_val].obs['mouse.id'].unique()
        combinations = list(itertools.product(old_mice_24m, young_mice_3m))

        res_r2, res_mmd, res_variance, gene_gene_cor = [], [], [], []
        fold_number = 1

        # Frozen baseline artifacts saved by the BASE inference run
        pca_dir = f"{self.pca_als_model_dir}/pca_models"
        als_dir = f"{self.pca_als_model_dir}/als_vectors"

        for enum_i, (test_old_24m, test_young_3m) in enumerate(combinations):
            print(f"\n>>> OOD Validation Fold {enum_i+1}/{len(combinations)} | Model: {test_old_24m}/{test_young_3m}")

            # 1. Isolate the exact training cohort used for this LOPO model
            is_test = self.adata_main.obs['mouse.id'].isin([test_old_24m, test_young_3m])
            test_sub, train_sub = self.adata_main[is_test], self.adata_main[~is_test]
            train_young, train_old = train_sub[train_sub.obs['age'] == self.young_val], train_sub[train_sub.obs['age'] == self.old_val]

            # 2. Load the trained VAE model
            real_model = self.load_trained_model(test_old_24m, test_young_3m)

            # 3. Calculate FULL 24m VAE Delta
            delta_global_24m = self.get_latent_mean(real_model, train_old) - self.get_latent_mean(real_model, train_young)

            x_young_raw = test_sub[test_sub.obs['mouse.id'] == test_young_3m].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_young_3m].X
            test_young_adata = test_sub[test_sub.obs['mouse.id'] == test_young_3m].copy()

            # ================================================================================
            fold_number_3_digits = str(fold_number).zfill(3)

            # --- Load ALS ---
            als_pattern = f"{als_dir}/gerovector_als_{test_young_3m}_to_{test_old_24m}_model.npy"
            als_files = glob.glob(als_pattern)

            if als_files:
                try:
                    delta_ambient_24m = np.load(als_files[0])
                except Exception as e:
                    print(f"Error loading ALS: {e}")
                    delta_ambient_24m = None
            else:
                print(f"Warning: No ALS vector found matching {als_pattern}")
                delta_ambient_24m = None

            # --- Load PCA Model and Delta ---
            pca_model_pattern = f"{pca_dir}/gerosimulator_pca_{test_young_3m}_to_{test_old_24m}_model.pkl"
            pca_model_files = glob.glob(pca_model_pattern)

            pca = None
            delta_pca_24m = None

            if pca_model_files:
                try:
                    with open(pca_model_files[0], 'rb') as f:
                        pca = pickle.load(f)

                    # Recompute the PCA GeroVector through the FROZEN basis,
                    # using the SAME training cohort the VAE delta uses.
                    train_young_X = train_young.X.toarray() if sp.issparse(train_young.X) else train_young.X
                    train_old_X = train_old.X.toarray() if sp.issparse(train_old.X) else train_old.X
                    delta_pca_24m = (
                        self.get_mouse_balanced_pca_mean(pca.transform(train_old_X), train_old)
                        - self.get_mouse_balanced_pca_mean(pca.transform(train_young_X), train_young)
                    )
                except Exception as e:
                    print(f"Error loading/computing PCA: {e}")
            else:
                print(f"Warning: PCA model not found matching {test_young_3m} to {test_old_24m}")

            # ================================================================================
            # Model Inferences (OOD SHIFT: Multiply by alpha_ood = 0.714)
            # ================================================================================

            # VAE
            with torch.no_grad():
                z_young = real_model.encoder(torch.tensor(x_young_raw, dtype=torch.float32).to(self.device))[0]
                x_sim = torch.clamp(real_model.final_layer(real_model.decoder_layers(z_young + (delta_global_24m * self.alpha_ood))), min=0).cpu().numpy()

            # ALS
            if delta_ambient_24m is not None:
                old_pred_als = np.clip(x_young_raw + (delta_ambient_24m * self.alpha_ood), a_min=0, a_max=None)
            else:
                old_pred_als = None

            # PCA
            if pca is not None and delta_pca_24m is not None:
                old_pred_pca = np.clip(pca.inverse_transform(pca.transform(x_young_raw) + (delta_pca_24m * self.alpha_ood)), a_min=0, a_max=None)
            else:
                old_pred_pca = None

            # ================================================================================
            # INDIVIDUAL 18M MOUSE EVALUATION LOOP (12 Models * 2 Mice = 24 Evaluations)
            # ================================================================================
            for test_old_18m in ood_mice_18m:
                print(f"    -> Evaluating against Target Mouse: {test_old_18m}")

                # Extract the specific target mouse data
                target_18m_adata = self.adata_ood[self.adata_ood.obs['mouse.id'] == test_old_18m].copy()
                expr_target_18m = target_18m_adata.X.toarray() if sp.issparse(target_18m_adata.X) else target_18m_adata.X

                if expr_target_18m.shape[0] < 10:
                    print(f"expr_target_18m.shape: {expr_target_18m.shape}, expr_target_18m.shape[0]<10")
                    continue

                # Denoise the specific 18m target for fair VAE MMD
                with torch.no_grad():
                    x_ood_denoised = torch.clamp(real_model.final_layer(real_model.decoder_layers(real_model.encoder(torch.tensor(expr_target_18m, dtype=torch.float32).to(self.device))[0])), min=0).cpu().numpy()

                # --- 1. Save expression to CSV per paired evaluation ---
                csv_dir = f"{self.config.output_dir}/expression_data"
                os.makedirs(csv_dir, exist_ok=True)

                pred_obs_names = [f"{barcode}_simulated" for barcode in test_young_adata.obs_names]
                self.pred_obs_names = pred_obs_names
                df_young = pd.DataFrame(x_young_raw, index=test_young_adata.obs_names, columns=self.gene_names)
                df_old_target = pd.DataFrame(expr_target_18m, index=target_18m_adata.obs_names, columns=self.gene_names)

                df_young.to_csv(f"{csv_dir}/real_young_{test_young_3m}_{fold_number_3_digits}.csv")
                df_old_target.to_csv(f"{csv_dir}/real_old_{test_old_18m}_{fold_number_3_digits}.csv")

                self.save_pred_expression(x_sim, pred_obs_names, self.gene_names, csv_dir, "vae_simulated_old", test_young_3m, test_old_18m, fold_id=fold_number_3_digits)
                if old_pred_pca is not None:
                    self.save_pred_expression(old_pred_pca, pred_obs_names, self.gene_names, csv_dir, "pca_simulated_old", test_young_3m, test_old_18m, fold_id=fold_number_3_digits)
                if old_pred_als is not None:
                    self.save_pred_expression(old_pred_als, pred_obs_names, self.gene_names, csv_dir, "als_simulated_old", test_young_3m, test_old_18m, fold_id=fold_number_3_digits)

                # --- 2. Accumulate R-Squared ---

                r_shift_vae, p_r_shift_vae = self.calculate_r_shift(x_sim, expr_target_18m, x_young_raw)

                r_shift_pca, p_r_shift_pca = (np.nan, np.nan)
                if old_pred_pca is not None:
                    r_shift_pca, p_r_shift_pca = self.calculate_r_shift(old_pred_pca, expr_target_18m, x_young_raw)

                r_shift_ls, p_r_shift_ls = (np.nan, np.nan)
                if old_pred_als is not None:
                    r_shift_ls, p_r_shift_ls = self.calculate_r_shift(old_pred_als, expr_target_18m, x_young_raw)

                res_r2.append({
                    'fold': fold_number, 'test_old_24m': test_old_24m, 'test_old_18m': test_old_18m, 'test_young': test_young_3m,
                    'r2_vae': self.calc_r_square(x_sim, expr_target_18m),
                    'r2_pca': self.calc_r_square(old_pred_pca, expr_target_18m) if old_pred_pca is not None else np.nan,
                    'r2_ls': self.calc_r_square(old_pred_als, expr_target_18m) if old_pred_als is not None else np.nan,
                    'r_shift_vae': r_shift_vae, 'p_r_shift_vae': p_r_shift_vae,
                    'r_shift_pca': r_shift_pca, 'p_r_shift_pca': p_r_shift_pca,
                    'r_shift_ls': r_shift_ls, 'p_r_shift_ls': p_r_shift_ls})

                # --- 3. Accumulate MMD ---
                res_mmd.append({
                    'fold': fold_number, 'test_old_24m': test_old_24m, 'test_old_18m': test_old_18m, 'test_young': test_young_3m,
                    'mmd_base_vs_noised': self.compute_mmd(x_young_raw, expr_target_18m),
                    'mmd_vae_vs_noised': self.compute_mmd(x_sim, expr_target_18m),
                    'mmd_pca_vs_noised': self.compute_mmd(old_pred_pca, expr_target_18m) if old_pred_pca is not None else np.nan,
                    'mmd_ls_vs_noised': self.compute_mmd(old_pred_als, expr_target_18m) if old_pred_als is not None else np.nan,
                    'mmd_base_vs_denoised': self.compute_mmd(x_young_raw, x_ood_denoised),
                    'mmd_vae_vs_denoised': self.compute_mmd(x_sim, x_ood_denoised),
                    'mmd_pca_vs_denoised': self.compute_mmd(old_pred_pca, x_ood_denoised) if old_pred_pca is not None else np.nan,
                    'mmd_ls_vs_denoised': self.compute_mmd(old_pred_als, x_ood_denoised) if old_pred_als is not None else np.nan
                })

                # --- 4. Accumulate Variance ---
                mean_of_young_real_gene_variances = np.mean(np.var(x_young_raw, axis=0))
                mean_of_old_real_gene_variances = np.mean(np.var(expr_target_18m, axis=0))

                mean_of_old_pred_gene_variances_VAE, mean_of_gene_shift_variances_VAE = self.variance_analysis(x_sim, x_young_raw)

                if old_pred_pca is not None:
                    mean_of_old_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = self.variance_analysis(old_pred_pca, x_young_raw)
                else:
                    mean_of_old_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = (np.nan, np.nan)

                if old_pred_als is not None:
                    mean_of_old_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = self.variance_analysis(old_pred_als, x_young_raw)
                else:
                    mean_of_old_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = (np.nan, np.nan)

                res_variance.append({
                    'fold': fold_number, 'test_old_24m': test_old_24m, 'test_old_18m': test_old_18m, 'test_young': test_young_3m,
                    'mean_of_young_real_gene_variances': mean_of_young_real_gene_variances, 'mean_of_old_real_gene_variances': mean_of_old_real_gene_variances,
                    'mean_of_old_pred_gene_variances_VAE': mean_of_old_pred_gene_variances_VAE, 'mean_of_gene_shift_variances_VAE': mean_of_gene_shift_variances_VAE,
                    'mean_of_old_pred_gene_variances_PCA': mean_of_old_pred_gene_variances_PCA, 'mean_of_gene_shift_variances_PCA': mean_of_gene_shift_variances_PCA,
                    'mean_of_old_pred_gene_variances_LS': mean_of_old_pred_gene_variances_LS, 'mean_of_gene_shift_variances_LS': mean_of_gene_shift_variances_LS
                })

                gg_cor_vae, p_gg_cor_vae = self.gene_gene_correlation(x_sim, expr_target_18m)

                gg_cor_pca, p_gg_cor_pca = (np.nan, np.nan)
                if old_pred_pca is not None:
                    gg_cor_pca, p_gg_cor_pca = self.gene_gene_correlation(old_pred_pca, expr_target_18m)

                gg_cor_als, p_gg_cor_als = (np.nan, np.nan)
                if old_pred_als is not None:
                    gg_cor_als, p_gg_cor_als = self.gene_gene_correlation(old_pred_als, expr_target_18m)

                gene_gene_cor.append({
                    'fold': fold_number, 'test_old_24m': test_old_24m, 'test_old_18m': test_old_18m, 'test_young': test_young_3m,
                    "gg_cor_vae": gg_cor_vae, "p_gg_cor_vae": p_gg_cor_vae,
                    "gg_cor_pca": gg_cor_pca, "p_gg_cor_pca": p_gg_cor_pca,
                    "gg_cor_als": gg_cor_als, "p_gg_cor_als": p_gg_cor_als})

                fold_number += 1

        # Save Final Metrics
        pd.DataFrame(res_r2).to_csv(f"{self.config.output_dir}/r_square_ood_18m_male.csv", index=False)
        pd.DataFrame(res_mmd).to_csv(f"{self.config.output_dir}/mmd_ood_18m_male.csv", index=False)
        pd.DataFrame(res_variance).to_csv(f"{self.config.output_dir}/variance_ood_18m_male.csv", index=False)
        pd.DataFrame(gene_gene_cor).to_csv(f"{self.config.output_dir}/gene_gene_cor_ood_18m_male.csv", index=False)
        print("OOD validation for 18m Male complete. Generated 24 specific evaluations.")

        return {
            "output_dir": self.config.output_dir,
            "pca_als_model_dir": self.pca_als_model_dir,
            "alpha_ood": self.alpha_ood,
            "num_folds": len(combinations),
            "num_ood_targets": len(ood_mice_18m),
            "num_evaluations": len(res_r2),
            "r_square_csv": f"{self.config.output_dir}/r_square_ood_18m_male.csv",
            "mmd_csv": f"{self.config.output_dir}/mmd_ood_18m_male.csv",
            "variance_csv": f"{self.config.output_dir}/variance_ood_18m_male.csv",
            "gene_gene_cor_csv": f"{self.config.output_dir}/gene_gene_cor_ood_18m_male.csv",
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_ood_18male()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for inference/ood_18male. "
            "Add a branch for it in InferenceOod18maleCommand.execute()."
        )


# ================================================================================
# Ported from AgingInferenceEngineOod18female.run() in
# aging_simulation_model_inference_OOD_18_female.py: CROSS-SEX
# out-of-distribution validation. Young FEMALE inputs are aged with the
# MALE-trained clocks (VAE delta and the frozen ALS/PCA baselines from the
# base run, all scaled by alpha_ood) and evaluated against every 18m FEMALE
# mouse (12 male models x young females x old females). Per fold the scaled
# male latent vector is also compared to the true female aging vector
# (latent mean of all 18m females minus all 3m females through the same
# encoder) via cosine similarity, recorded in the r2 table.

class InferenceOod18femaleCommand(ResearchGeroengineInferenceCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Cross-sex OOD validation

    def run_ood_18female(self) -> dict[str, Any]:
        self.load_and_preprocess_data(ood_sex='female')

        # Identify specific cross-sex mice
        young_mice_f = self.adata_ood[self.adata_ood.obs['age'] == self.young_val].obs['mouse.id'].unique()
        old_mice_18m_f = self.adata_ood[self.adata_ood.obs['age'] == self.ood_val].obs['mouse.id'].unique()
        print(f"Cross-Sex Targets: Young Females {young_mice_f} | Old Females {old_mice_18m_f}")

        # Male Model training combinations (24m/3m pairs)
        old_mice_24m_m = self.adata_main[self.adata_main.obs['age'] == self.old_val].obs['mouse.id'].unique()
        young_mice_3m_m = self.adata_main[self.adata_main.obs['age'] == self.young_val].obs['mouse.id'].unique()
        combinations = list(itertools.product(old_mice_24m_m, young_mice_3m_m))

        res_r2, res_mmd, res_variance, gene_gene_cor = [], [], [], []
        fold_number = 1

        # Frozen baseline artifacts saved by the BASE inference run
        pca_dir = f"{self.pca_als_model_dir}/pca_models"
        als_dir = f"{self.pca_als_model_dir}/als_vectors"

        for enum_i, (test_old_24m_m, test_young_3m_m) in enumerate(combinations):
            print(f"\n>>> Cross-Sex Validation Fold {enum_i+1}/{len(combinations)} | Male Model: {test_old_24m_m}/{test_young_3m_m}")

            # 1. Load the LOPO Male Model
            is_test = self.adata_main.obs['mouse.id'].isin([test_old_24m_m, test_young_3m_m])
            test_sub, train_sub = self.adata_main[is_test], self.adata_main[~is_test]
            train_young_m, train_old_m = train_sub[train_sub.obs['age'] == self.young_val], train_sub[train_sub.obs['age'] == self.old_val]

            real_model = self.load_trained_model(test_old_24m_m, test_young_3m_m)

            # 2. Calculate MALE Delta Vector and Scale it
            delta_global_24m_m = self.get_latent_mean(real_model, train_old_m) - self.get_latent_mean(real_model, train_young_m)
            delta_male_scaled = delta_global_24m_m * self.alpha_ood

            # 3. Calculate True FEMALE Vector for Cosine Similarity
            all_young_f = self.adata_ood[self.adata_ood.obs['age'] == self.young_val]
            all_old_f = self.adata_ood[self.adata_ood.obs['age'] == self.ood_val]

            latent_young_f = self.get_latent_mean(real_model, all_young_f)
            latent_old_f = self.get_latent_mean(real_model, all_old_f)

            if latent_old_f is not None and latent_young_f is not None:
                delta_female_true = latent_old_f - latent_young_f
                cos_sim = F.cosine_similarity(delta_male_scaled.unsqueeze(0), delta_female_true.unsqueeze(0)).item()
                print(f"    -> Latent Cosine Similarity (Male 18m Vector vs Female 18m Vector): {cos_sim:.4f}")
            else:
                print("    -> Warning: Could not calculate True Female Vector (missing 3m or 18m female cells after QC).")
                cos_sim = np.nan

            # ================================================================================
            # LOAD SAVED LINEAR BASELINES (ALS & PCA) USING WILDCARDS
            # ================================================================================

            # --- Load ALS ---
            als_pattern = f"{als_dir}/gerovector_als_{test_young_3m_m}_to_{test_old_24m_m}_model.npy"
            als_files = glob.glob(als_pattern)

            if als_files:
                try:
                    delta_ambient_24m = np.load(als_files[0])
                    delta_ambient_scaled = delta_ambient_24m * self.alpha_ood
                except Exception as e:
                    print(f"Error loading ALS: {e}")
                    delta_ambient_scaled = None
            else:
                print(f"Warning: No ALS vector found matching {als_pattern}")
                delta_ambient_scaled = None

            # --- Load PCA Model and Delta ---
            pca_model_pattern = f"{pca_dir}/gerosimulator_pca_{test_young_3m_m}_to_{test_old_24m_m}_model.pkl"
            pca_model_files = glob.glob(pca_model_pattern)

            pca = None
            delta_pca_scaled = None

            if pca_model_files:
                try:
                    with open(pca_model_files[0], 'rb') as f:
                        pca = pickle.load(f)

                    train_young_X = train_young_m.X.toarray() if sp.issparse(train_young_m.X) else train_young_m.X
                    train_old_X = train_old_m.X.toarray() if sp.issparse(train_old_m.X) else train_old_m.X

                    delta_pca_24m = (
                        self.get_mouse_balanced_pca_mean(pca.transform(train_old_X), train_old_m)
                        - self.get_mouse_balanced_pca_mean(pca.transform(train_young_X), train_young_m)
                    )
                    delta_pca_scaled = delta_pca_24m * self.alpha_ood
                except Exception as e:
                    print(f"Error loading/computing PCA: {e}")
            else:
                print(f"Warning: PCA model not found matching {test_young_3m_m} to {test_old_24m_m}")

            # ================================================================================
            # CROSS-SEX EVALUATION LOOP
            # ================================================================================
            for young_f in young_mice_f:
                # Isolate the young female input
                young_f_adata = self.adata_ood[self.adata_ood.obs['mouse.id'] == young_f].copy()
                x_young_raw_f = young_f_adata.X.toarray() if sp.issparse(young_f_adata.X) else young_f_adata.X

                if x_young_raw_f.shape[0] < 10: continue

                # Predict 18m using the MALE clocks
                with torch.no_grad():
                    z_young_f = real_model.encoder(torch.tensor(x_young_raw_f, dtype=torch.float32).to(self.device))[0]
                    x_sim_vae = torch.clamp(real_model.final_layer(real_model.decoder_layers(z_young_f + delta_male_scaled)), min=0).cpu().numpy()

                old_pred_als = np.clip(x_young_raw_f + delta_ambient_scaled, a_min=0, a_max=None) if delta_ambient_scaled is not None else None

                if pca is not None and delta_pca_scaled is not None:
                    old_pred_pca = np.clip(pca.inverse_transform(pca.transform(x_young_raw_f) + delta_pca_scaled), a_min=0, a_max=None)
                else:
                    old_pred_pca = None

                for old_18m_f in old_mice_18m_f:
                    print(f"    -> Testing: Input({young_f}) + Male_Clock -> Target({old_18m_f})")

                    target_18m_adata = self.adata_ood[self.adata_ood.obs['mouse.id'] == old_18m_f].copy()
                    expr_target_18m_f = target_18m_adata.X.toarray() if sp.issparse(target_18m_adata.X) else target_18m_adata.X

                    if expr_target_18m_f.shape[0] < 10: continue

                    # Denoise Female Target
                    with torch.no_grad():
                        x_ood_denoised = torch.clamp(real_model.final_layer(real_model.decoder_layers(real_model.encoder(torch.tensor(expr_target_18m_f, dtype=torch.float32).to(self.device))[0])), min=0).cpu().numpy()

                    # Save Files & Visualize (Only plot once per Target to avoid clutter)
                    if fold_number <= len(combinations) * len(young_mice_f) * len(old_mice_18m_f):
                        fold_number_3_digits = str(fold_number).zfill(3)
                        csv_dir = f"{self.config.output_dir}/expression_data"
                        os.makedirs(csv_dir, exist_ok=True)
                        pred_obs_names = [f"{barcode}_simulated" for barcode in young_f_adata.obs_names]
                        self.pred_obs_names = pred_obs_names
                        df_young = pd.DataFrame(x_young_raw_f, index=young_f_adata.obs_names, columns=self.gene_names)
                        df_old_target = pd.DataFrame(expr_target_18m_f, index=target_18m_adata.obs_names, columns=self.gene_names)
                        df_young.to_csv(f"{csv_dir}/real_young_{young_f}_{fold_number_3_digits}.csv")
                        df_old_target.to_csv(f"{csv_dir}/real_old_{old_18m_f}_{fold_number_3_digits}.csv")

                        self.save_pred_expression(x_sim_vae, pred_obs_names, self.gene_names, csv_dir, "vae_simulated_old", young_f, old_18m_f, fold_id=fold_number_3_digits)
                        if old_pred_pca is not None:
                            self.save_pred_expression(old_pred_pca, pred_obs_names, self.gene_names, csv_dir, "pca_simulated_old", young_f, old_18m_f, fold_id=fold_number_3_digits)
                        if old_pred_als is not None:
                            self.save_pred_expression(old_pred_als, pred_obs_names, self.gene_names, csv_dir, "als_simulated_old", young_f, old_18m_f, fold_id=fold_number_3_digits)

                    # ================================================================================
                    # Accumulate Metrics

                    r_shift_vae, p_r_shift_vae = self.calculate_r_shift(x_sim_vae, expr_target_18m_f, x_young_raw_f)

                    r_shift_pca, p_r_shift_pca = (np.nan, np.nan)
                    if old_pred_pca is not None:
                        r_shift_pca, p_r_shift_pca = self.calculate_r_shift(old_pred_pca, expr_target_18m_f, x_young_raw_f)

                    r_shift_ls, p_r_shift_ls = (np.nan, np.nan)
                    if old_pred_als is not None:
                        r_shift_ls, p_r_shift_ls = self.calculate_r_shift(old_pred_als, expr_target_18m_f, x_young_raw_f)

                    res_r2.append({
                        'fold': fold_number, 'Male_Model_Fold': f"{test_old_24m_m}/{test_young_3m_m}", 'Input_Young_Female': young_f, 'Target_Old_Female': old_18m_f,
                        'Vector_Cosine_Sim': cos_sim,
                        'r2_vae': self.calc_r_square(x_sim_vae, expr_target_18m_f),
                        'r2_pca': self.calc_r_square(old_pred_pca, expr_target_18m_f) if old_pred_pca is not None else np.nan,
                        'r2_ls': self.calc_r_square(old_pred_als, expr_target_18m_f) if old_pred_als is not None else np.nan,
                        'r_shift_vae': r_shift_vae, 'p_r_shift_vae': p_r_shift_vae,
                        'r_shift_pca': r_shift_pca, 'p_r_shift_pca': p_r_shift_pca,
                        'r_shift_ls': r_shift_ls, 'p_r_shift_ls': p_r_shift_ls})

                    res_mmd.append({
                        'fold': fold_number, 'Male_Model_Fold': f"{test_old_24m_m}/{test_young_3m_m}", 'Input_Young_Female': young_f, 'Target_Old_Female': old_18m_f,
                        'mmd_base_vs_noised': self.compute_mmd(x_young_raw_f, expr_target_18m_f),
                        'mmd_vae_vs_noised': self.compute_mmd(x_sim_vae, expr_target_18m_f),
                        'mmd_pca_vs_noised': self.compute_mmd(old_pred_pca, expr_target_18m_f) if old_pred_pca is not None else np.nan,
                        'mmd_ls_vs_noised': self.compute_mmd(old_pred_als, expr_target_18m_f) if old_pred_als is not None else np.nan,
                        'mmd_base_vs_denoised': self.compute_mmd(x_young_raw_f, x_ood_denoised),
                        'mmd_vae_vs_denoised': self.compute_mmd(x_sim_vae, x_ood_denoised),
                        'mmd_pca_vs_denoised': self.compute_mmd(old_pred_pca, x_ood_denoised) if old_pred_pca is not None else np.nan,
                        'mmd_ls_vs_denoised': self.compute_mmd(old_pred_als, x_ood_denoised) if old_pred_als is not None else np.nan
                    })

                    mean_of_young_real_gene_variances = np.mean(np.var(x_young_raw_f, axis=0))
                    mean_of_old_real_gene_variances = np.mean(np.var(expr_target_18m_f, axis=0))
                    mean_of_old_pred_gene_variances_VAE, mean_of_gene_shift_variances_VAE = self.variance_analysis(x_sim_vae, x_young_raw_f)

                    if old_pred_pca is not None:
                        mean_of_old_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = self.variance_analysis(old_pred_pca, x_young_raw_f)
                    else:
                        mean_of_old_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = (np.nan, np.nan)

                    if old_pred_als is not None:
                        mean_of_old_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = self.variance_analysis(old_pred_als, x_young_raw_f)
                    else:
                        mean_of_old_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = (np.nan, np.nan)

                    res_variance.append({
                        'fold': fold_number, 'Male_Model_Fold': f"{test_old_24m_m}/{test_young_3m_m}", 'Input_Young_Female': young_f, 'Target_Old_Female': old_18m_f,
                        'mean_of_young_real_gene_variances': mean_of_young_real_gene_variances, 'mean_of_old_real_gene_variances': mean_of_old_real_gene_variances,
                        'mean_of_old_pred_gene_variances_VAE': mean_of_old_pred_gene_variances_VAE, 'mean_of_gene_shift_variances_VAE': mean_of_gene_shift_variances_VAE,
                        'mean_of_old_pred_gene_variances_PCA': mean_of_old_pred_gene_variances_PCA, 'mean_of_gene_shift_variances_PCA': mean_of_gene_shift_variances_PCA,
                        'mean_of_old_pred_gene_variances_LS': mean_of_old_pred_gene_variances_LS, 'mean_of_gene_shift_variances_LS': mean_of_gene_shift_variances_LS
                    })

                    gg_cor_vae, p_gg_cor_vae = self.gene_gene_correlation(x_sim_vae, expr_target_18m_f)

                    gg_cor_pca, p_gg_cor_pca = (np.nan, np.nan)
                    if old_pred_pca is not None:
                        gg_cor_pca, p_gg_cor_pca = self.gene_gene_correlation(old_pred_pca, expr_target_18m_f)

                    gg_cor_als, p_gg_cor_als = (np.nan, np.nan)
                    if old_pred_als is not None:
                        gg_cor_als, p_gg_cor_als = self.gene_gene_correlation(old_pred_als, expr_target_18m_f)

                    gene_gene_cor.append({
                        'fold': fold_number, 'Male_Model_Fold': f"{test_old_24m_m}/{test_young_3m_m}", 'Input_Young_Female': young_f, 'Target_Old_Female': old_18m_f,
                        "gg_cor_vae": gg_cor_vae, "p_gg_cor_vae": p_gg_cor_vae,
                        "gg_cor_pca": gg_cor_pca, "p_gg_cor_pca": p_gg_cor_pca,
                        "gg_cor_als": gg_cor_als, "p_gg_cor_als": p_gg_cor_als})

                    fold_number += 1

        pd.DataFrame(res_r2).to_csv(f"{self.config.output_dir}/r_square_ood_18m_female_cross_sex.csv", index=False)
        pd.DataFrame(res_mmd).to_csv(f"{self.config.output_dir}/mmd_ood_18m_female_cross_sex.csv", index=False)
        pd.DataFrame(res_variance).to_csv(f"{self.config.output_dir}/variance_ood_18m_female_cross_sex.csv", index=False)
        pd.DataFrame(gene_gene_cor).to_csv(f"{self.config.output_dir}/gene_gene_cor_ood_18m_female_cross_sex.csv", index=False)
        print("Cross-Sex OOD Validation Complete.")

        return {
            "output_dir": self.config.output_dir,
            "pca_als_model_dir": self.pca_als_model_dir,
            "alpha_ood": self.alpha_ood,
            "num_male_model_folds": len(combinations),
            "num_young_females": len(young_mice_f),
            "num_old_females": len(old_mice_18m_f),
            "num_evaluations": len(res_r2),
            "r_square_csv": f"{self.config.output_dir}/r_square_ood_18m_female_cross_sex.csv",
            "mmd_csv": f"{self.config.output_dir}/mmd_ood_18m_female_cross_sex.csv",
            "variance_csv": f"{self.config.output_dir}/variance_ood_18m_female_cross_sex.csv",
            "gene_gene_cor_csv": f"{self.config.output_dir}/gene_gene_cor_ood_18m_female_cross_sex.csv",
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_ood_18female()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for inference/ood_18female. "
            "Add a branch for it in InferenceOod18femaleCommand.execute()."
        )


# ================================================================================
# Ported from AgingInferenceEngineMainRejuvenation.run() in
# aging_simulation_model_inference_main_rejuvenation.py: REVERSE
# (rejuvenation) validation over the same LOPO folds as the base run. The
# forward young->old GeroVectors are reused — the VAE delta is recomputed from
# the training cohort while the ALS vector and PCA model come frozen from the
# BASE run (pca_als_model_dir) — and SUBTRACTED from the old cells to
# simulate young: VAE encodes Old, subtracts delta, decodes; ALS/PCA subtract
# in ambient/PC space. Metrics are evaluated against the real YOUNG cells
# (variance against the old source state), rows carry source_old/target_young
# columns, expression CSVs are saved as {vae,pca,als}_simulated_young_
# {old}_to_{young}_model_XXX (matching the gero_targets rejuvenation parser),
# and the four summary tables get the _rejuvenation suffix.

class InferenceReverseCommand(ResearchGeroengineInferenceCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Rejuvenation over all LOPO folds

    def run_reverse(self) -> dict[str, Any]:
        self.load_and_preprocess_data(ood_sex="")

        old_mice = self.adata_main[self.adata_main.obs['age'] == self.old_val].obs['mouse.id'].unique()
        young_mice = self.adata_main[self.adata_main.obs['age'] == self.young_val].obs['mouse.id'].unique()
        combinations = list(itertools.product(old_mice, young_mice))

        res_r2, res_mmd, res_variance, gene_gene_cor = [], [], [], []
        fold_number = 1

        # Frozen baseline artifacts saved by the BASE inference run
        pca_dir = f"{self.pca_als_model_dir}/pca_models"
        als_dir = f"{self.pca_als_model_dir}/als_vectors"

        for enum_i, (test_old, test_young) in enumerate(combinations):
            print(f"\n>>> Main Validation Fold {enum_i+1}/{len(combinations)} | Target Rejuvenation: {test_old} -> {test_young}")

            is_test = self.adata_main.obs['mouse.id'].isin([test_old, test_young])
            test_sub, train_sub = self.adata_main[is_test], self.adata_main[~is_test]
            train_young, train_old = train_sub[train_sub.obs['age'] == self.young_val], train_sub[train_sub.obs['age'] == self.old_val]

            real_model = self.load_trained_model(test_old, test_young)

            delta_global = self.get_latent_mean(real_model, train_old) - self.get_latent_mean(real_model, train_young)

            x_young_raw = test_sub[test_sub.obs['mouse.id'] == test_young].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_young].X
            expr_old = test_sub[test_sub.obs['mouse.id'] == test_old].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_old].X
            test_young_adata = test_sub[test_sub.obs['mouse.id'] == test_young].copy()
            test_old_adata = test_sub[test_sub.obs['mouse.id'] == test_old].copy()

            fold_number_3_digits = str(fold_number).zfill(3)

            # ================================================================================
            # Load saved GeroVectors (forward young->old direction) from disk

            # --- Load ALS GeroVector (delta_ambient = ambient_old - ambient_young) ---
            als_pattern = f"{als_dir}/gerovector_als_{test_young}_to_{test_old}_model.npy"
            als_files = glob.glob(als_pattern)

            if als_files:
                try:
                    delta_ambient = np.load(als_files[0])
                except Exception as e:
                    print(f"Error loading ALS: {e}")
                    delta_ambient = None
            else:
                print(f"Warning: No ALS vector found matching {als_pattern}")
                delta_ambient = None

            # --- Load PCA model and PCA GeroVector (delta_pca = pca_mean_old - pca_mean_young) ---
            pca_model_pattern = f"{pca_dir}/gerosimulator_pca_{test_young}_to_{test_old}_model.pkl"
            pca_model_files = glob.glob(pca_model_pattern)

            pca = None
            delta_pca = None

            if pca_model_files:
                try:
                    with open(pca_model_files[0], 'rb') as f:
                        pca = pickle.load(f)

                    # Recompute the PCA GeroVector through the FROZEN basis,
                    # using the SAME training cohort the VAE delta uses.
                    train_young_X = train_young.X.toarray() if sp.issparse(train_young.X) else train_young.X
                    train_old_X = train_old.X.toarray() if sp.issparse(train_old.X) else train_old.X
                    delta_pca = (
                        self.get_mouse_balanced_pca_mean(pca.transform(train_old_X), train_old)
                        - self.get_mouse_balanced_pca_mean(pca.transform(train_young_X), train_young)
                    )
                except Exception as e:
                    print(f"Error loading/computing PCA: {e}")
            else:
                print(f"Warning: PCA model not found matching {test_young} to {test_old}")

            # ================================================================================
            # Model Inferences (REVERSE / REJUVENATION: subtract the forward GeroVector)
            # ================================================================================

            # VAE (REJUVENATION: Encode Old -> Subtract Delta -> Decode Young)
            with torch.no_grad():
                z_old = real_model.encoder(torch.tensor(expr_old, dtype=torch.float32).to(self.device))[0]
                if self.clamp == 'True':
                    x_sim = torch.clamp(real_model.final_layer(real_model.decoder_layers(z_old - delta_global)), min=0).cpu().numpy()
                    x_young_denoised = torch.clamp(real_model.final_layer(real_model.decoder_layers(real_model.encoder(torch.tensor(x_young_raw, dtype=torch.float32).to(self.device))[0])), min=0).cpu().numpy()
                elif self.clamp == 'False':
                    x_sim = real_model.final_layer(real_model.decoder_layers(z_old - delta_global)).cpu().numpy()
                    x_young_denoised = real_model.final_layer(real_model.decoder_layers(real_model.encoder(torch.tensor(x_young_raw, dtype=torch.float32).to(self.device))[0])).cpu().numpy()

            # ALS (REJUVENATION: Old - Delta)
            if delta_ambient is not None:
                if self.clamp == 'True':
                    young_pred_als = np.clip(expr_old - delta_ambient, a_min=0, a_max=None)
                elif self.clamp == 'False':
                    young_pred_als = expr_old - delta_ambient
            else:
                young_pred_als = None

            # PCA (REJUVENATION: Old - Delta)
            if pca is not None and delta_pca is not None:
                if self.clamp == 'True':
                    young_pred_pca = np.clip(pca.inverse_transform(pca.transform(expr_old) - delta_pca), a_min=0, a_max=None)
                elif self.clamp == 'False':
                    young_pred_pca = pca.inverse_transform(pca.transform(expr_old) - delta_pca)
            else:
                young_pred_pca = None

            # ================================================================================
            # Save simulated expression to CSV

            csv_dir = f"{self.config.output_dir}/expression_data"
            os.makedirs(csv_dir, exist_ok=True)

            # Target cells are now the Old cells acting as the source
            pred_obs_names = [f"{barcode}_simulated_young" for barcode in test_old_adata.obs_names]
            self.pred_obs_names = pred_obs_names

            df_young = pd.DataFrame(x_young_raw, index=test_young_adata.obs_names, columns=self.gene_names)
            df_old = pd.DataFrame(expr_old, index=test_old_adata.obs_names, columns=self.gene_names)
            df_young.to_csv(f"{csv_dir}/real_young_{test_young}_{fold_number_3_digits}.csv")
            df_old.to_csv(f"{csv_dir}/real_old_{test_old}_{fold_number_3_digits}.csv")

            # Save format: "simulated_young_from_old_to_young"
            self.save_pred_expression(x_sim, pred_obs_names, self.gene_names, csv_dir, "vae_simulated_young", test_old, test_young, fold_id=fold_number_3_digits)
            if young_pred_pca is not None:
                self.save_pred_expression(young_pred_pca, pred_obs_names, self.gene_names, csv_dir, "pca_simulated_young", test_old, test_young, fold_id=fold_number_3_digits)
            if young_pred_als is not None:
                self.save_pred_expression(young_pred_als, pred_obs_names, self.gene_names, csv_dir, "als_simulated_young", test_old, test_young, fold_id=fold_number_3_digits)

            # ================================================================================
            # Accumulate fold data (Targeting x_young_raw instead of expr_old)

            r_shift_vae, p_r_shift_vae = self.calculate_r_shift(x_sim, x_young_raw, expr_old)

            r_shift_pca, p_r_shift_pca = (np.nan, np.nan)
            if young_pred_pca is not None:
                r_shift_pca, p_r_shift_pca = self.calculate_r_shift(young_pred_pca, x_young_raw, expr_old)

            r_shift_ls, p_r_shift_ls = (np.nan, np.nan)
            if young_pred_als is not None:
                r_shift_ls, p_r_shift_ls = self.calculate_r_shift(young_pred_als, x_young_raw, expr_old)

            res_r2.append({'fold': fold_number, 'source_old': test_old, 'target_young': test_young,
                           'r2_vae': self.calc_r_square(x_sim, x_young_raw),
                           'r2_pca': self.calc_r_square(young_pred_pca, x_young_raw) if young_pred_pca is not None else np.nan,
                           'r2_ls': self.calc_r_square(young_pred_als, x_young_raw) if young_pred_als is not None else np.nan,
                           'r_shift_vae': r_shift_vae, 'p_r_shift_vae': p_r_shift_vae,
                           'r_shift_pca': r_shift_pca, 'p_r_shift_pca': p_r_shift_pca,
                           'r_shift_ls': r_shift_ls, 'p_r_shift_ls': p_r_shift_ls})

            res_mmd.append({'fold': fold_number, 'source_old': test_old, 'target_young': test_young,
                            'mmd_base_vs_noised': self.compute_mmd(expr_old, x_young_raw),
                            'mmd_vae_vs_noised': self.compute_mmd(x_sim, x_young_raw),
                            'mmd_pca_vs_noised': self.compute_mmd(young_pred_pca, x_young_raw) if young_pred_pca is not None else np.nan,
                            'mmd_ls_vs_noised': self.compute_mmd(young_pred_als, x_young_raw) if young_pred_als is not None else np.nan,
                            'mmd_base_vs_denoised': self.compute_mmd(expr_old, x_young_denoised),
                            'mmd_vae_vs_denoised': self.compute_mmd(x_sim, x_young_denoised),
                            'mmd_pca_vs_denoised': self.compute_mmd(young_pred_pca, x_young_denoised) if young_pred_pca is not None else np.nan,
                            'mmd_ls_vs_denoised': self.compute_mmd(young_pred_als, x_young_denoised) if young_pred_als is not None else np.nan})

            mean_of_young_real_gene_variances = np.mean(np.var(x_young_raw, axis=0))
            mean_of_old_real_gene_variances = np.mean(np.var(expr_old, axis=0))

            # Variance shift compared against the source state (expr_old)
            mean_of_young_pred_gene_variances_VAE, mean_of_gene_shift_variances_VAE = self.variance_analysis(x_sim, expr_old)

            if young_pred_pca is not None:
                mean_of_young_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = self.variance_analysis(young_pred_pca, expr_old)
            else:
                mean_of_young_pred_gene_variances_PCA, mean_of_gene_shift_variances_PCA = (np.nan, np.nan)

            if young_pred_als is not None:
                mean_of_young_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = self.variance_analysis(young_pred_als, expr_old)
            else:
                mean_of_young_pred_gene_variances_LS, mean_of_gene_shift_variances_LS = (np.nan, np.nan)

            res_variance.append({'fold': fold_number, 'source_old': test_old, 'target_young': test_young,
                                 'mean_of_young_real_gene_variances': mean_of_young_real_gene_variances, 'mean_of_old_real_gene_variances': mean_of_old_real_gene_variances,
                                 'mean_of_young_pred_gene_variances_VAE': mean_of_young_pred_gene_variances_VAE, 'mean_of_gene_shift_variances_VAE': mean_of_gene_shift_variances_VAE,
                                 'mean_of_young_pred_gene_variances_PCA': mean_of_young_pred_gene_variances_PCA, 'mean_of_gene_shift_variances_PCA': mean_of_gene_shift_variances_PCA,
                                 'mean_of_young_pred_gene_variances_LS': mean_of_young_pred_gene_variances_LS, 'mean_of_gene_shift_variances_LS': mean_of_gene_shift_variances_LS})

            # Gene-Gene Correlation compared against Real Young
            gg_cor_vae, p_gg_cor_vae = self.gene_gene_correlation(x_sim, x_young_raw)

            gg_cor_pca, p_gg_cor_pca = (np.nan, np.nan)
            if young_pred_pca is not None:
                gg_cor_pca, p_gg_cor_pca = self.gene_gene_correlation(young_pred_pca, x_young_raw)

            gg_cor_als, p_gg_cor_als = (np.nan, np.nan)
            if young_pred_als is not None:
                gg_cor_als, p_gg_cor_als = self.gene_gene_correlation(young_pred_als, x_young_raw)

            gene_gene_cor.append({'fold': fold_number, 'source_old': test_old, 'target_young': test_young,
                                  "gg_cor_vae": gg_cor_vae, "p_gg_cor_vae": p_gg_cor_vae,
                                  "gg_cor_pca": gg_cor_pca, "p_gg_cor_pca": p_gg_cor_pca,
                                  "gg_cor_als": gg_cor_als, "p_gg_cor_als": p_gg_cor_als})

            fold_number += 1

        pd.DataFrame(res_r2).to_csv(f"{self.config.output_dir}/r_square_rejuvenation.csv", index=False)
        pd.DataFrame(res_mmd).to_csv(f"{self.config.output_dir}/mmd_rejuvenation.csv", index=False)
        pd.DataFrame(res_variance).to_csv(f"{self.config.output_dir}/variance_rejuvenation.csv", index=False)
        pd.DataFrame(gene_gene_cor).to_csv(f"{self.config.output_dir}/gene_gene_cor_rejuvenation.csv", index=False)
        print("Rejuvenation simulation complete.")

        return {
            "output_dir": self.config.output_dir,
            "pca_als_model_dir": self.pca_als_model_dir,
            "num_folds": len(combinations),
            "r_square_csv": f"{self.config.output_dir}/r_square_rejuvenation.csv",
            "mmd_csv": f"{self.config.output_dir}/mmd_rejuvenation.csv",
            "variance_csv": f"{self.config.output_dir}/variance_rejuvenation.csv",
            "gene_gene_cor_csv": f"{self.config.output_dir}/gene_gene_cor_rejuvenation.csv",
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_reverse()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for inference/reverse. "
            "Add a branch for it in InferenceReverseCommand.execute()."
        )
