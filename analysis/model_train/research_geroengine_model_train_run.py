from __future__ import annotations

import itertools
import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import kl_divergence
from torch.utils.data import DataLoader, TensorDataset

from research_geroengine_base import ResearchGeroengineConfig
from research_geroengine_models import LowLevelSCGEN
from model_train.research_geroengine_model_train_base import (
    ResearchGeroengineModelTrainCommand,
)

# ================================================================================
# Ported from the active MAIN LOOP of aging_simulation_model.py:
# per LOPO fold (old mouse x young mouse) — train/test split, VAE training
# with a mouse_age-stratified WeightedRandomSampler, per-epoch validation on
# the held-out test mice, loss-spike diagnostics, periodic model checkpoints,
# and a train/validation loss-curve plot. The commented-out inference /
# baseline / metric sections of the original belong to the future
# simulation app and are NOT ported here.

class ModelTrainCommand(ResearchGeroengineModelTrainCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Training of one LOPO fold

    def train_one_fold(self, adata_hvg, test_old, test_young, enum_i, num_combinations):
        print(f"\n{'='*50}")
        print(f">>> Fold {enum_i+1}/{num_combinations} | Analyzing Target: {test_old} & {test_young}")

        # ================================================================================
        # Split Train/Test
        test_mice = [test_old, test_young]
        is_test_mouse = adata_hvg.obs['mouse.id'].isin(test_mice)

        test_subset = adata_hvg[is_test_mouse].copy()
        train_subset = adata_hvg[~is_test_mouse].copy()

        print(f"Train cells: {train_subset.n_obs} | Test cells: {test_subset.n_obs}")

        # ================================================================================
        model = LowLevelSCGEN(n_input=adata_hvg.n_vars, n_latent=self.n_latent)

        if torch.cuda.device_count() > 1:
            print(f"  Enabling DataParallel on {torch.cuda.device_count()} GPUs.")
            model = nn.DataParallel(model)
        model.to(self.device)

        optimizer = optim.Adam(model.parameters(), lr=self.rl_value)

        # ================================================================================
        # Weight sampler

        train_stratify_label = (
            train_subset.obs['mouse.id'].astype(str) + "_" +
            train_subset.obs['age'].astype(str)
        ).values

        unique_strat, counts_strat = np.unique(train_stratify_label, return_counts=True)
        strat_weight_dict = dict(zip(unique_strat, 1.0 / counts_strat))
        sample_weights = torch.DoubleTensor([strat_weight_dict[l] for l in train_stratify_label])

        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        train_X = train_subset.X.toarray() if sp.issparse(train_subset.X) else train_subset.X
        loader = DataLoader(
            TensorDataset(torch.tensor(train_X, dtype=torch.float32).to(self.device)),
            batch_size=self.train_batchsize,
            sampler=sampler,
            shuffle=False
        )

        # Create a simple test loader for validation
        test_X = test_subset.X.toarray() if sp.issparse(test_subset.X) else test_subset.X
        test_tensor = torch.tensor(test_X, dtype=torch.float32)
        test_loader = DataLoader(TensorDataset(test_tensor), batch_size=self.train_batchsize, shuffle=False)

        # ================================================================================
        # Training epoch start

        # Lists to store the average epoch losses
        train_losses = []
        val_losses = []
        checkpoint_paths = []

        for epoch in range(self.train_epochs):
            model.train()
            running_train_loss = 0.0

            for batch in loader:
                # It's safer for GPU memory to move x to device here, rather than the whole dataset at once
                x = batch[0].to(self.device)

                optimizer.zero_grad()
                recon_x, qz_m, qz_v, z = model(x)

                # Calculate Loss (Reconstruction + KL Divergence)
                recon_loss = ((x - recon_x) ** 2).sum(dim=1).mean()
                kl_loss = self.kl_beta * kl_divergence(torch.distributions.Normal(qz_m, torch.sqrt(qz_v + 1e-8)),
                                                       torch.distributions.Normal(0, 1)).sum(dim=1).mean()
                loss = recon_loss + kl_loss

                if loss.item() > self.spike_loss_threshold:
                    print(f"\n⚠️ SPIKE DETECTED in Epoch {epoch + 1} ⚠️")
                    print(f"Total Loss: {loss.item():.4f}")
                    print(f"-> Recon Loss: {recon_loss.item():.4f}")
                    print(f"-> KL Loss (Scaled): {kl_loss.item():.4f}")

                    # Check for exploding predictions or bad data
                    print(f"Input x       | Min: {x.min().item():.4f}, Max: {x.max().item():.4f}")
                    print(f"Output recon_x| Min: {recon_x.min().item():.4f}, Max: {recon_x.max().item():.4f}")
                    print(f"Latent Mean   | Min: {qz_m.min().item():.4f}, Max: {qz_m.max().item():.4f}")
                    print(f"Latent Var    | Min: {qz_v.min().item():.4f}, Max: {qz_v.max().item():.4f}")
                    print("=====================================================================\n")

                loss.backward()
                optimizer.step()

                running_train_loss += loss.item() * x.size(0)

            # Average training loss for the epoch
            epoch_train_loss = running_train_loss / train_subset.n_obs
            train_losses.append(epoch_train_loss)

            # --------------------------------------------------------------------------------
            # Validation Phase
            model.eval()
            running_val_loss = 0.0

            with torch.no_grad():  # Don't track gradients during validation
                for val_batch in test_loader:
                    val_x = val_batch[0].to(self.device)
                    val_recon_x, val_qz_m, val_qz_v, val_z = model(val_x)

                    val_recon_loss = ((val_x - val_recon_x) ** 2).sum(dim=1).mean()
                    val_kl_loss = self.kl_beta * kl_divergence(torch.distributions.Normal(val_qz_m, torch.sqrt(val_qz_v + 1e-8)),
                                                               torch.distributions.Normal(0, 1)).sum(dim=1).mean()
                    val_loss = val_recon_loss + val_kl_loss

                    running_val_loss += val_loss.item() * val_x.size(0)

            # Average validation loss for the epoch
            epoch_val_loss = running_val_loss / test_subset.n_obs
            val_losses.append(epoch_val_loss)

            # Print progress and save a checkpoint at epoch 1 and every checkpoint_every epochs
            if (epoch + 1) % self.checkpoint_every == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{self.train_epochs} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

                save_dir = f'{self.config.output_dir}/trained_model'
                os.makedirs(save_dir, exist_ok=True)
                checkpoint_path = f'{save_dir}/trained_model_ep{str(epoch+1)}_test_mouse_{test_old}_{test_young}.pth'
                torch.save(model.state_dict(), checkpoint_path)
                checkpoint_paths.append(checkpoint_path)

        # ================================================================================
        # Plotting the Loss Curve for this iteration

        if self.save_loss_plot == "True":
            self.plot_loss_curve(train_losses, val_losses, test_old, test_young)

        return {
            "fold": enum_i + 1,
            "test_old": test_old,
            "test_young": test_young,
            "final_train_loss": train_losses[-1],
            "final_val_loss": val_losses[-1],
            "num_checkpoints": len(checkpoint_paths),
        }

    def plot_loss_curve(self, train_losses, val_losses, test_old, test_young):
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, self.train_epochs + 1), train_losses, label='Train Loss')
        plt.plot(range(1, self.train_epochs + 1), val_losses, label='Validation Loss (Test Subset)')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title(f'VAE Training Loss: {test_old} & {test_young}')
        plt.legend()
        plt.grid(True)
        save_dir = f'{self.config.output_dir}/loss_plot'
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(f"{save_dir}/loss_plot_{test_old}_{test_young}.png")
        plt.close()

    # ================================================================================
    # Train all LOPO folds

    def train_all_folds(self) -> dict[str, Any]:
        adata_hvg = self.load_and_preprocess_data()

        cell_types = adata_hvg.obs['cell_ontology_class'].unique()
        print(f"Starting Robust LOCTO validation on {len(cell_types)} cell types...")

        old_mice = adata_hvg[adata_hvg.obs['age'] == self.old_val].obs['mouse.id'].unique()
        young_mice = adata_hvg[adata_hvg.obs['age'] == self.young_val].obs['mouse.id'].unique()

        combinations = list(itertools.product(old_mice, young_mice))

        fold_summaries = []
        for enum_i, (test_old, test_young) in enumerate(combinations):
            fold_summary = self.train_one_fold(adata_hvg, test_old, test_young, enum_i, len(combinations))
            fold_summaries.append(fold_summary)

        return {
            "output_dir": self.config.output_dir,
            "trained_model_dir": f"{self.config.output_dir}/trained_model",
            "num_folds": len(combinations),
            "final_val_losses": {f"{s['test_old']}_{s['test_young']}": round(s["final_val_loss"], 4) for s in fold_summaries},
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.train_all_folds()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for model_train/train. "
            "Add a branch for it in ModelTrainCommand.execute()."
        )
