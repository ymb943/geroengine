from __future__ import annotations

import itertools
import os
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import kl_divergence
from torch.utils.data import DataLoader, TensorDataset

from research_geroengine_base import ResearchGeroengineConfig
from research_geroengine_models import LowLevelSCGEN
from hyperparameter_search.research_geroengine_hyperparameter_search_base import (
    ResearchGeroengineHyperparameterSearchCommand,
)

# ================================================================================
# Ported from AgingHyperparameterSearchEngine in
# aging_simulation_hyperparameter_search.py.

class HyperparameterSearchCommand(ResearchGeroengineHyperparameterSearchCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)
        self.results = []

    # ================================================================================
    # Training

    def _train_model(self, train_subset, test_subset, n_latent, kl_beta):
        """Internal method to handle the VAE training loop for a specific HP combination."""
        model = LowLevelSCGEN(n_input=train_subset.n_vars, n_latent=n_latent)
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model.to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.lr)

        # Weight Sampler
        train_stratify_label = (train_subset.obs['mouse.id'].astype(str) + "_" + train_subset.obs['age'].astype(str)).values
        unique_strat, counts_strat = np.unique(train_stratify_label, return_counts=True)
        strat_weight_dict = dict(zip(unique_strat, 1.0 / counts_strat))
        sample_weights = torch.DoubleTensor([strat_weight_dict[l] for l in train_stratify_label])
        sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

        loader = DataLoader(
            TensorDataset(torch.tensor(train_subset.X.toarray() if sp.issparse(train_subset.X) else train_subset.X, dtype=torch.float32).to(self.device)),
            batch_size=self.batch_size, sampler=sampler, shuffle=False
        )

        for epoch in range(self.epochs):
            model.train()
            for batch in loader:
                x = batch[0].to(self.device)
                optimizer.zero_grad()
                recon_x, qz_m, qz_v, z = model(x)

                recon_loss = ((x - recon_x) ** 2).sum(dim=1).mean()
                kl_loss = kl_beta * kl_divergence(torch.distributions.Normal(qz_m, torch.sqrt(qz_v + 1e-8)), torch.distributions.Normal(0, 1)).sum(dim=1).mean()
                loss = recon_loss + kl_loss

                loss.backward()
                optimizer.step()

        return model.module if hasattr(model, 'module') else model

    # ================================================================================
    # Grid search

    def run_grid_search(self) -> dict[str, Any]:
        self.load_and_preprocess_data()

        old_mice = self.adata_main[self.adata_main.obs['age'] == self.old_val].obs['mouse.id'].unique()
        young_mice = self.adata_main[self.adata_main.obs['age'] == self.young_val].obs['mouse.id'].unique()
        lopo_combinations = list(itertools.product(old_mice, young_mice))

        # Build the 2D Grid
        grid = list(itertools.product(self.latent_dims, self.betas))
        print(f"\nStarting Grid Search. Total Combinations: {len(grid)} | Folds per combination: {len(lopo_combinations)}")

        for n_latent, kl_beta in grid:
            # print(f"\n{'='*50}\nEvaluating Architecture: latent_dim={n_latent}, beta={kl_beta}\n{'='*50}")

            for enum_i, (test_old, test_young) in enumerate(lopo_combinations):
                is_test = self.adata_main.obs['mouse.id'].isin([test_old, test_young])
                test_sub, train_sub = self.adata_main[is_test], self.adata_main[~is_test]
                train_young = train_sub[train_sub.obs['age'] == self.young_val]
                train_old = train_sub[train_sub.obs['age'] == self.old_val]

                # 1. Train Model
                model = self._train_model(train_sub, test_sub, n_latent, kl_beta)
                model.eval()

                # 2. Extract Data
                x_young_raw = test_sub[test_sub.obs['mouse.id'] == test_young].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_young].X
                expr_old = test_sub[test_sub.obs['mouse.id'] == test_old].X.toarray() if sp.issparse(test_sub.X) else test_sub[test_sub.obs['mouse.id'] == test_old].X

                # 3. Predict Shift
                with torch.no_grad():
                    # Get Delta
                    z_old_mean = model.encoder(torch.tensor(train_old.X.toarray() if sp.issparse(train_old.X) else train_old.X, dtype=torch.float32).to(self.device))[0].mean(dim=0)
                    z_young_mean = model.encoder(torch.tensor(train_young.X.toarray() if sp.issparse(train_young.X) else train_young.X, dtype=torch.float32).to(self.device))[0].mean(dim=0)
                    delta_global = z_old_mean - z_young_mean

                    # Simulate Target
                    z_young_target = model.encoder(torch.tensor(x_young_raw, dtype=torch.float32).to(self.device))[0]
                    x_sim = torch.clamp(model.final_layer(model.decoder_layers(z_young_target + delta_global)), min=0).cpu().numpy()

                # 4. Calculate Core Metrics (Pearson R and Variance)
                r_shift, p_val = self.calculate_r_shift(x_sim, expr_old, x_young_raw)

                self.results.append({
                    'fold_name': f'{test_old}_{test_young}',
                    'fold_number': f'{enum_i + 1}',
                    'fold_identifier': f'{test_old}_{test_young}_n_latent{n_latent}_kl_beta{kl_beta}',
                    'mean_r_shift': r_shift,
                    'n_latent': n_latent,
                    'kl_beta': kl_beta,
                    'model_name': self.model_name
                })

        # Save and Rank the Results
        df_results = pd.DataFrame(self.results)

        # We sort BY Pearson R Shift (Descending) to find the undisputed winner
        df_results = df_results.sort_values(by='mean_r_shift', ascending=False)

        save_path = os.path.join(self.config.output_dir, 'hyperparameter_ablation_results.csv')
        df_results.to_csv(save_path, index=False)

        return {
            "output_dir": self.config.output_dir,
            "results_csv": save_path,
            "num_grid_combinations": len(grid),
            "num_folds_per_combination": len(lopo_combinations),
            "num_result_rows": len(df_results),
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_grid_search()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for hyperparameter_search/grid_search. "
            "Add a branch for it in HyperparameterSearchCommand.execute()."
        )
