from __future__ import annotations

import glob
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import natsort
import numpy as np
import pandas as pd

from research_geroengine_base import ResearchGeroengineConfig
from gero_targets.research_geroengine_gero_targets_base import (
    ResearchGeroengineGeroTargetsCommand,
)

# ================================================================================
# Ported from concensus_genes_for_master_regulator.py:
# aggregate the inference app's simulated-expression CSVs across LOPO folds,
# compute the per-fold simulated log2 fold change, take the top-N up/down
# genes per fold, and keep the genes reaching the consensus fold count
# (default: 100% of folds) as the consensus aging genes (gerotargets input).

class GeroTargetsConsensusCommand(ResearchGeroengineGeroTargetsCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # CSV discovery

    def obtain_all_csv_list(self, expression_dir):
        csv_list = glob.glob(f'{expression_dir}/*.csv', recursive=True)
        return natsort.natsorted(csv_list, reverse=False)

    def obtain_target_csv_list(self, csv_list, data_marker):
        pattern = re.compile(rf"^{re.escape(data_marker)}")

        return [
            Path(one_csv).name
            for one_csv in csv_list
            if pattern.match(Path(one_csv).name)
        ]

    # ================================================================================
    # Per-fold simulated log2 fold change

    def compute_fold_lfc(self, one_sim_name):
        one_sim_name_for_output_file = one_sim_name.replace(".csv", "")
        print(one_sim_name_for_output_file)
        # vae_simulated_old_3_8_M_to_24_58_M_model_007
        # vae_simulated_young_24_58_M_to_3_8_M_model_007 (rejuvenation)

        fold_number = one_sim_name_for_output_file.split("_model_")[-1].split(".")[0]

        if self.rejuvenation == 'False':
            id_young = one_sim_name_for_output_file.split("_to_")[0].split("_old_")[-1]
            id_old = one_sim_name_for_output_file.split("_to_")[-1].split("_model_")[0]
            df_young = pd.read_csv(f"{self.expression_dir}/real_young_{id_young}_{fold_number}.csv", index_col=0)
            df_old_sim = pd.read_csv(f"{self.expression_dir}/{one_sim_name}", index_col=0)
            # Calculate Shift (Simulated Log2 Fold Change)
            delta_sim = (df_old_sim.mean(axis=0) - df_young.mean(axis=0)) / np.log(2)
        elif self.rejuvenation == 'True':
            id_young = one_sim_name_for_output_file.split("_to_")[-1].split("_model_")[0]
            id_old = one_sim_name_for_output_file.split("_to_")[0].split("_young_")[-1]
            df_young_sim = pd.read_csv(f"{self.expression_dir}/{one_sim_name}", index_col=0)
            df_old = pd.read_csv(f"{self.expression_dir}/real_old_{id_old}_{fold_number}.csv", index_col=0)
            # Calculate Shift (Simulated Log2 Fold Change)
            delta_sim = (df_old.mean(axis=0) - df_young_sim.mean(axis=0)) / np.log(2)

        return delta_sim, fold_number

    def save_fold_lfc(self, delta_sim, fold_number, one_sim_name):
        df_delta_sim = delta_sim.to_frame().reset_index()
        df_delta_sim['Fold'] = fold_number
        df_delta_sim.columns = ['Gene', 'LFC', 'Fold']
        lfc_output_directory = f"{self.config.output_dir}/LFC"
        if not os.path.exists(lfc_output_directory): os.makedirs(lfc_output_directory)
        path_df_delta_sim = f"{lfc_output_directory}/Reverse{self.rejuvenation}_Clamp{self.clamp}_{one_sim_name}"
        df_delta_sim.to_csv(path_df_delta_sim, sep=',', encoding='utf-8', index=False)

    # ================================================================================
    # Consensus table helpers

    def df_aging_genes(self, model_name, data_marker, direction, consensus_genes, threshold):
        len_consensus_genes = len(consensus_genes)
        d_gene = {'model_name': [model_name] * len_consensus_genes,
                  'data_marker': [data_marker] * len_consensus_genes,
                  'direction': [direction] * len_consensus_genes,
                  'consensus_genes': consensus_genes,
                  'threshold': [threshold] * len_consensus_genes}
        return pd.DataFrame(d_gene)

    def save_aging_genes(self, df_aging_genes, data_marker):
        path_dir = f"{self.config.output_dir}/consensus_aging_genes_{data_marker}.csv"
        df_aging_genes.to_csv(path_dir, sep=',', encoding='utf-8', index=False)
        return path_dir

    # ================================================================================
    # Consensus pipeline

    def run_consensus(self) -> dict[str, Any]:
        csv_list = self.obtain_all_csv_list(self.expression_dir)
        sim_names = self.obtain_target_csv_list(csv_list, self.data_marker)
        # print(sim_names)
        # ['vae_simulated_old_3_8_M_to_24_58_M_model_007.csv', ..., 'vae_simulated_old_3_10_M_to_24_61_M_model_012.csv']

        if not sim_names:
            raise ValueError(
                f"No CSVs matching data_marker={self.data_marker!r} found in {self.expression_dir!r}."
            )

        all_sim_up = []
        all_sim_down = []

        for one_sim_name in sim_names:
            delta_sim, fold_number = self.compute_fold_lfc(one_sim_name)
            self.save_fold_lfc(delta_sim, fold_number, one_sim_name)

            # ==============================================================================
            # MODEL DISCOVERY (Extract Top N for this fold)
            # ==============================================================================

            # Simulated Data: Top N UP
            sim_positive = delta_sim[delta_sim > self.threshold_val[0]]
            sim_up = list(sim_positive.nlargest(min(self.top_n_genes, len(sim_positive))).index)

            # Simulated Data: Top N DOWN
            sim_negative = delta_sim[delta_sim < self.threshold_val[1]]
            sim_down = list(sim_negative.nsmallest(min(self.top_n_genes, len(sim_negative))).index)

            # Aggregate the lists across all folds
            all_sim_up.extend(sim_up)
            all_sim_down.extend(sim_down)

        # Count how many folds each gene appeared in the Top N
        up_counts = Counter(all_sim_up)
        down_counts = Counter(all_sim_down)

        # Consensus fold count: "all" = 100% of the discovered folds (the
        # original hardcoded 12 equals "all" for the 12-fold LOPO setup)
        if self.consensus_threshold_folds == "all":
            threshold = len(sim_names)
        else:
            threshold = int(self.consensus_threshold_folds)

        consensus_up = [gene for gene, count in up_counts.items() if count >= threshold]
        consensus_down = [gene for gene, count in down_counts.items() if count >= threshold]

        df_consensus_up = self.df_aging_genes(self.model_name, self.data_marker, 'up', consensus_up, threshold)
        df_consensus_down = self.df_aging_genes(self.model_name, self.data_marker, 'down', consensus_down, threshold)
        df_consensus_genes = pd.concat([df_consensus_up, df_consensus_down])
        path_consensus_csv = self.save_aging_genes(df_consensus_genes, self.data_marker)

        print(f"Consensus complete. Folds: {len(sim_names)} | threshold: {threshold} | up: {len(consensus_up)} | down: {len(consensus_down)}")

        return {
            "output_dir": self.config.output_dir,
            "consensus_csv": path_consensus_csv,
            "lfc_dir": f"{self.config.output_dir}/LFC",
            "num_folds": len(sim_names),
            "consensus_threshold": threshold,
            "num_consensus_up": len(consensus_up),
            "num_consensus_down": len(consensus_down),
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_consensus()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_targets/consensus. "
            "Add a branch for it in GeroTargetsConsensusCommand.execute()."
        )


# ================================================================================
# Ported from gsea.py: Enrichr pathway enrichment of the consensus
# gerotargets. For each [label, data_marker] spec (default ls/pca/vae), the
# consensus gene list is tested against the configured gene-set libraries
# with the model's HVG list as BACKGROUND, results are concatenated with a
# Hit_Count and -log10(adjusted p) column, filtered to FDR-significant
# pathways, and saved as {label}_full.csv / {label}_significant.csv plus a
# top-N barplot PNG. gseapy and matplotlib are imported lazily so the other
# stages of this app stay import-light.

class GeroTargetsGseaCommand(ResearchGeroengineGeroTargetsCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Inputs

    def load_background_genes(self):
        all_genes = list(pd.read_csv(self.gene_names_file, encoding='utf-8')['gene_names'])
        return all_genes

    def load_gero_targets(self, data_marker):
        csv_path = f"{self.consensus_dir}/consensus_aging_genes_{data_marker}.csv"
        gero_targets = pd.read_csv(csv_path)['consensus_genes'].tolist()
        return gero_targets

    # ================================================================================
    # Enrichment for one modeling label

    def run_enrichment(self, gero_targets, all_genes):
        import gseapy as gp

        all_res = []
        for gs in self.gene_sets:
            res = gp.enrichr(gene_list=gero_targets,
                             gene_sets=gs,
                             background=all_genes,
                             organism=self.organism,
                             cutoff=self.enrichr_cutoff,
                             outdir=None)
            df = res.res2d
            if not df.empty:
                df['Source'] = gs
                all_res.append(df)
        return all_res

    def gsea_one_marker(self, modeling_name, data_marker):
        import matplotlib.pyplot as plt
        from gseapy.plot import barplot

        print(f"Running GSEA for {modeling_name}...")
        gero_targets = self.load_gero_targets(data_marker)
        all_genes = self.all_genes

        all_res = self.run_enrichment(gero_targets, all_genes)

        if not all_res:
            print(f"No significant pathways for {modeling_name}")
            return None

        results_df = pd.concat(all_res, ignore_index=True)
        results_df['Hit_Count'] = results_df['Genes'].apply(lambda x: len(str(x).split(';')))

        # Ensure numeric and compute -log10
        results_df['Adjusted P-value'] = pd.to_numeric(results_df['Adjusted P-value'], errors='coerce')
        results_df = results_df.dropna(subset=['Adjusted P-value'])
        results_df['-log10_adj_p'] = -np.log10(results_df['Adjusted P-value'])

        # Filter to significant (FDR < fdr_threshold)
        sig_df = results_df[results_df['Adjusted P-value'] < self.fdr_threshold].copy()

        if sig_df.empty:
            print(f"No pathways with FDR < {self.fdr_threshold} for {modeling_name}")
            return None

        sig_df = sig_df.sort_values('Adjusted P-value')
        top_n = sig_df.head(self.top_n_pathways).copy()

        # Save results
        full_csv = f"{self.config.output_dir}/{modeling_name}_full.csv"
        sig_csv = f"{self.config.output_dir}/{modeling_name}_significant.csv"
        results_df.to_csv(full_csv, index=False)
        sig_df.to_csv(sig_csv, index=False)

        # Pass 'Adjusted P-value'; gseapy handles the -log10 math for the graph.
        ax = barplot(top_n,
                     column='Adjusted P-value',
                     title=f'{modeling_name} - Pathway Enrichment (FDR < {self.fdr_threshold})',
                     top_term=self.top_n_pathways)

        png_path = f"{self.config.output_dir}/{modeling_name}.png"
        ax.figure.savefig(png_path, dpi=300, bbox_inches='tight')

        plt.close(ax.figure)

        return {
            "full_csv": full_csv,
            "significant_csv": sig_csv,
            "barplot_png": png_path,
            "num_gero_targets": len(gero_targets),
            "num_pathways_tested": len(results_df),
            "num_significant_pathways": len(sig_df),
        }

    # ================================================================================
    # Stage pipeline

    def run_gsea(self) -> dict[str, Any]:
        self.all_genes = self.load_background_genes()

        results = {}
        for modeling_name, data_marker in self.gsea_model_specs:
            one_result = self.gsea_one_marker(modeling_name, data_marker)
            if one_result is not None:
                results[modeling_name] = one_result

        return {
            "output_dir": self.config.output_dir,
            "gene_names_file": self.gene_names_file,
            "consensus_dir": self.consensus_dir,
            "gene_sets": self.gene_sets,
            "num_background_genes": len(self.all_genes),
            "results": results,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_gsea()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_targets/gsea. "
            "Add a branch for it in GeroTargetsGseaCommand.execute()."
        )


# ================================================================================
# merge_all_LOPO_LFC equivalent for the new pipeline: merge the per-fold LFC
# files that the consensus stage writes under {consensus_run}/LFC/
# (Reverse{R}_Clamp{C}_{marker}_simulated_*_model_XXX.csv, columns
# Gene/LFC/Fold) into ONE long table per (Reverse, Clamp, marker, model_name):
# Reverse{R}_Clamp{C}_{marker}_{model_name}.csv in the output directory.
# That output directory is exactly what the figures app's
# forward_reverse_lfc_correlation stage consumes as --figures__lfc_base_dir
# (its _lfc_path builds Reverse{R}_Clamp{C}_{vae|pca|als}_{tissue}.csv and
# requires the Gene/LFC/Fold columns these merged tables carry).

class GeroTargetsMergeLfcCommand(ResearchGeroengineGeroTargetsCommand):

    FILE_PATTERN = re.compile(
        r"^Reverse(True|False)_Clamp(True|False)_(vae|pca|als)_simulated_.*_model_(\d+)\.csv$"
    )

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Discovery: group the per-fold LFC files of one model's source dirs

    def collect_groups(self, source_dirs):
        groups = {}
        for source_dir in source_dirs:
            csv_list = natsort.natsorted(glob.glob(f"{source_dir}/*.csv"))
            if not csv_list:
                print(f"Warning: no CSVs found in {source_dir}")
            for one_csv in csv_list:
                match = self.FILE_PATTERN.match(Path(one_csv).name)
                if not match:
                    continue
                reverse_string, clamp_string, marker, fold_number = match.groups()
                groups.setdefault((reverse_string, clamp_string, marker), []).append(one_csv)
        return groups

    # ================================================================================
    # Merge one (Reverse, Clamp, marker) group into the long Gene/LFC/Fold table

    def merge_one_group(self, group_key, csv_paths, model_name):
        reverse_string, clamp_string, marker = group_key
        frames = []
        for one_csv in natsort.natsorted(csv_paths):
            df = pd.read_csv(one_csv)
            frames.append(df[["Gene", "LFC", "Fold"]])
        merged = pd.concat(frames, ignore_index=True)

        out_name = f"Reverse{reverse_string}_Clamp{clamp_string}_{marker}_{model_name}.csv"
        out_path = f"{self.config.output_dir}/{out_name}"
        merged.to_csv(out_path, sep=',', encoding='utf-8', index=False)
        print(f"Merged {len(csv_paths)} fold files ({merged['Fold'].nunique()} folds, "
              f"{len(merged)} rows) -> {out_path}")
        return out_path, len(csv_paths)

    # ================================================================================
    # Stage pipeline

    def run_merge_lfc(self) -> dict[str, Any]:
        if not self.lfc_source_dirs:
            raise ValueError(
                "lfc_source_dirs is empty. Pass a dict literal like "
                "{'<model_name>': ['<consensus_run>/LFC', ...], ...}."
            )

        results = {}
        for model_name, source_dirs in self.lfc_source_dirs.items():
            groups = self.collect_groups(source_dirs)
            if not groups:
                raise ValueError(
                    f"No per-fold LFC files matching the "
                    f"Reverse*_Clamp*_*_simulated_*_model_XXX.csv pattern found "
                    f"for model_name={model_name!r} in {source_dirs!r}."
                )
            merged_files = {}
            for group_key, csv_paths in sorted(groups.items()):
                out_path, num_folds = self.merge_one_group(group_key, csv_paths, model_name)
                merged_files["_".join(group_key)] = {"path": out_path, "num_fold_files": num_folds}
            results[model_name] = merged_files

        return {
            "output_dir": self.config.output_dir,
            "lfc_source_dirs": self.lfc_source_dirs,
            "num_models": len(results),
            "num_merged_tables": sum(len(v) for v in results.values()),
            "results": results,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_merge_lfc()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_targets/merge_lfc. "
            "Add a branch for it in GeroTargetsMergeLfcCommand.execute()."
        )
