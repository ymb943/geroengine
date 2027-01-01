from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns

from research_geroengine_base import ResearchGeroengineConfig
from gene_selection.research_geroengine_gene_selection_base import (
    ResearchGeroengineGeneSelectionCommand,
)
# Statistical helpers for downstream apps live in research_geroengine_stats.py,
# model definitions (LowLevelSCGEN) in research_geroengine_models.py (root level).

class GeneSelectionCommand(ResearchGeroengineGeneSelectionCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Global data loading

    def load_raw_data(self):
        print("model_name", self.model_name)

        adata_raw = sc.read(self.path_input_h5ad)
        print("adata_raw.shape after load", adata_raw.shape)
        # microglial cell Brain_Myeloid
        # adata_raw.shape
        # (110824, 22966)

        if self.path_compartment_csv != "":
            self.df_compartment = self.load_csv_by_pandas(self.path_compartment_csv)
            # print(self.df_compartment)

        return adata_raw

    # ================================================================================
    # QC

    def apply_qc(self, adata_raw):
        adata_raw.var['mt'] = adata_raw.var_names.str.startswith('mt-')
        sc.pp.calculate_qc_metrics(adata_raw, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)

        total_counts = adata_raw.obs['total_counts']
        total_counts_mad = (total_counts - total_counts.mean()).abs().mean()
        sc.pp.filter_cells(adata_raw, max_counts=adata_raw.obs['total_counts'].median() + 5 * total_counts_mad)
        # Common
        print("adata_raw.shape after total_counts", adata_raw.shape)
        # (108521, 22966)

        n_genes_by_counts = adata_raw.obs['n_genes_by_counts']
        n_genes_by_counts_mad = (n_genes_by_counts - n_genes_by_counts.mean()).abs().mean()
        sc.pp.filter_cells(adata_raw, max_genes=adata_raw.obs['n_genes_by_counts'].median() + 5 * n_genes_by_counts_mad)
        # Common
        print("adata_raw.shape after n_genes_by_counts", adata_raw.shape)
        # adata_raw.shape
        # (108306, 22966)

        return adata_raw

    # ================================================================================
    # Data filtering

    def filter_data(self, adata_raw):
        adata_platform = adata_raw[adata_raw.obs["method"] == self.target_platform].copy()

        if self.sex_info == 'male':
            adata_platform = adata_platform[adata_platform.obs['sex'] == 'male']
        elif self.sex_info == 'female':
            adata_platform = adata_platform[adata_platform.obs['sex'] == 'female']
        # Common
        print("adata_platform.shape after method and sex filtering", adata_platform.shape)
        # adata_platform.shape
        # (69664, 22966)

        adata_platform = adata_platform[adata_platform.obs["mouse.id"] != self.excluded_mouse_ids[0]]
        # Common
        print("adata_platform.shape after mouse.id filtering", adata_platform.shape)
        # adata_platform.shape
        # (69601, 22966)

        adata = adata_platform[adata_platform.obs['age'].isin([self.young_val, self.old_val])].copy()
        # Common
        print("adata.shape after age filtering", adata.shape)
        # adata.shape
        # (55403, 22966)

        adata = adata[adata.obs['cell_ontology_class'].isin(self.cell_types_to_include)].copy()
        # Microglial brain myeloid
        print("adata.shape after cell_ontology_class filtering", adata.shape)
        # adata.shape
        # (6435, 22966)
        # HSC
        # adata.shape
        # (2113, 22966)

        adata = adata[adata.obs['tissue'].isin(self.tissues_to_include)].copy()
        # Microglial brain myeloid
        print("adata.shape after tissue filtering", adata.shape)
        # adata.shape
        # (6434, 22966)
        # HSC
        # adata.shape
        # (2113, 22966)

        return adata

    # ================================================================================
    # Data preprocessing

    def preprocess_genes(self, adata):
        # print(len([g for g in adata.var_names if (g.startswith('Olfr'))]))
        # print(len([g for g in adata.var_names if (g.startswith('Vmn'))]))
        # 1109
        # 309

        genes_to_keep = [g for g in adata.var_names if not (g.startswith('Olfr') or g.startswith('Vmn'))]
        adata = adata[:, genes_to_keep].copy()
        print(f"Filtered out Olfr/Vmn genes. Remaining genes: {adata.n_vars}")

        if "counts" not in adata.layers:
            adata.layers["counts"] = adata.X.copy()
        # Microglial brain myeloid
        print("adata.shape after Olfr/Vmn filtering", adata.shape)
        # adata.shape
        # (6434, 21548)
        # HSC
        # adata.shape
        # (2113, 21548)

        return adata

    def select_hvg(self, adata):
        sc.pp.highly_variable_genes(
            adata,
            flavor='seurat_v3',
            layer='counts',
            n_top_genes=adata.n_vars,
            subset=False
        )

        if self.save_variance_plot == "True":
            self.plot_gene_variance_distribution(adata)

        adata.var['highly_variable'] = adata.var['variances_norm'] > self.variance_cutoff
        num_hvgs = adata.var['highly_variable'].sum()
        print(f"Statistical selection (cutoff={self.variance_cutoff}) flagged {num_hvgs} genes.")

        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        print("adata.shape after normalize_total/log1p", adata.shape)
        # Microglial brain myeloid
        # adata_hvg.shape
        # (6434, 3182)
        # HSC
        # adata_hvg.shape
        # (2113, 2908)

        adata_hvg = adata[:, adata.var['highly_variable']].copy()
        print(f"Final training data shape: {adata_hvg.shape}")
        print("adata_hvg.shape after HGV filtering", adata_hvg.shape)

        print(f"Ready for LOCTO on {self.target_platform}: {adata_hvg.n_obs} cells.")

        # print("adata_hvg.obs['age']", adata_hvg.obs['age'].value_counts())
        # Microglial brain myeloid
        # 24m    4182
        # 3m     2252
        # HSC
        # 24m    1157
        # 3m      956

        # Data counts
        # adata_hvg.shape
        # adata_hvg[adata_hvg.obs['age']=='3m'].shape
        # adata_hvg[adata_hvg.obs['age']=='24m'].shape
        # adata_hvg.obs['mouse.id'].value_counts()
        # (adata_hvg[adata_hvg.obs['age']=='3m']).obs['cell_ontology_class'].value_counts()
        # (adata_hvg[adata_hvg.obs['age']=='24m']).obs['cell_ontology_class'].value_counts()
        # adata_hvg.obs['cell_ontology_class'].value_counts()
        # (adata_hvg[adata_hvg.obs['age']=='3m']).obs['tissue'].value_counts()
        # (adata_hvg[adata_hvg.obs['age']=='24m']).obs['tissue'].value_counts()
        # adata_hvg.obs['tissue'].unique()

        return adata_hvg

    def plot_gene_variance_distribution(self, adata):
        save_dir = f"{self.config.output_dir}/gene_variance"
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(8, 6))
        sns.histplot(adata.var['variances_norm'], bins=100, log_scale=(False, True), color='black', edgecolor='black', linewidth=2)
        plt.axvline(self.variance_cutoff, color='red', linestyle='--', linewidth=2, label=f'Cutoff ({self.variance_cutoff})')
        plt.legend(fontsize=14)
        plt.xlabel("Normalized variance", fontsize=14)
        plt.ylabel("Counts", fontsize=14)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.savefig(os.path.join(save_dir, f"gene_variance_distribution_{self.model_name}.png"), dpi=300, bbox_inches='tight')
        plt.close()

    # ================================================================================
    # Save gene names

    def save_gene_names(self, adata_hvg):
        d_gene_names = {'gene_names': list(adata_hvg.var_names)}
        df_gene_names = pd.DataFrame(d_gene_names)
        save_dir_gene_names = f"{self.config.output_dir}/gene_names"
        if not os.path.exists(save_dir_gene_names): os.makedirs(save_dir_gene_names)
        fn = f"{save_dir_gene_names}/gene_names.csv"
        df_gene_names.to_csv(fn, sep=',', encoding='utf-8', index=False)
        return fn

    # ================================================================================
    # Flow distribution by --mode_run

    def run_all(self) -> dict[str, Any]:
        adata_raw = self.load_raw_data()
        adata_raw = self.apply_qc(adata_raw)
        adata = self.filter_data(adata_raw)
        adata = self.preprocess_genes(adata)
        adata_hvg = self.select_hvg(adata)
        fn_gene_names = self.save_gene_names(adata_hvg)

        return {
            "output_dir": self.config.output_dir,
            "gene_names_csv": fn_gene_names,
            "num_cells": adata_hvg.n_obs,
            "num_hvgs": adata_hvg.n_vars,
        }

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_all()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gene_selection/select_hvg. "
            "Add a branch for it in GeneSelectionCommand.execute()."
        )
