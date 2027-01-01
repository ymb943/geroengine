from __future__ import annotations

import dataclasses
import datetime
import gzip
import hashlib
import importlib.metadata
import io
import json
import multiprocessing
import os
import platform
import shutil
import time
import tempfile
import warnings
from pathlib import Path
from typing import Any

import re

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp

from research_geroengine_base import ResearchGeroengineConfig
from gero_regulators.research_geroengine_gero_regulators_base import (
    ResearchGeroengineGeroRegulatorsCommand,
)

# ================================================================================
# Ported from the active part of gene_network_construction.py:
# download the DoRothEA mouse Gene Regulatory Network directly from the
# OmniPath server, keep the high-confidence levels, rename to the
# Regulator/Target schema the Random Walk script expects, assign a uniform
# topological weight, and save the edge table used later for finding gero
# regulators. (The commented-out decoupler variant of the original is not
# ported.)

class GeroRegulatorsGeneNetworkConstructionCommand(ResearchGeroengineGeroRegulatorsCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Network construction

    def download_dorothea_network(self):
        print("Downloading DoRothEA Mouse GRN directly from OmniPath server...")

        # genesymbols=yes forces the API to return the gene names
        response = requests.get(self.omnipath_url, timeout=self.request_timeout)
        response.raise_for_status()
        df_all = pd.read_csv(io.StringIO(response.text), sep='\t')
        return df_all

    def build_edge_table(self, df_all):
        # Filter for the highest confidence levels (A, B, C)
        df_filtered = df_all[df_all['dorothea_level'].isin(self.confidence_levels)].copy()

        # Rename the columns to match what the Random Walk script expects
        df_filtered = df_filtered.rename(columns={
            'source_genesymbol': 'Regulator',
            'target_genesymbol': 'Target'
        })

        # For topological PageRank, we assign a uniform weight to all valid edges
        df_filtered['Weight'] = self.edge_weight

        # Isolate the final columns, drop empty values, and remove duplicates
        df_edges = df_filtered[['Regulator', 'Target', 'Weight', 'dorothea_level']].dropna().drop_duplicates()
        return df_edges

    def save_edge_table(self, df_edges):
        output_path = f"{self.config.output_dir}/geroregulator_network_edges.csv"
        df_edges.to_csv(output_path, index=False)
        return output_path

    def run_gene_network_construction(self) -> dict[str, Any]:
        df_all = self.download_dorothea_network()
        df_edges = self.build_edge_table(df_all)
        output_path = self.save_edge_table(df_edges)

        print(f"Successfully generated network with {len(df_edges)} regulatory edges.")
        print("\nFirst 5 edges:")
        print(df_edges.head())

        return {
            "output_dir": self.config.output_dir,
            "network_edges_csv": output_path,
            "num_edges": len(df_edges),
            "num_regulators": df_edges['Regulator'].nunique(),
            "num_targets": df_edges['Target'].nunique(),
            "confidence_levels": self.confidence_levels,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_gene_network_construction()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_regulators/gene_network_construction. "
            "Add a branch for it in GeroRegulatorsGeneNetworkConstructionCommand.execute()."
        )


# ================================================================================
# Ported from master_regulator.py: topological upstream analysis.
# Build a directed graph from the DoRothEA edge table, seed a personalized
# PageRank with the gero_targets consensus genes (up and down separately),
# walk the REVERSED graph so the random walk flows upstream from the targets
# to the regulators, drop the seed genes themselves, and save the ranked
# upstream master regulators per seed type.

class GeroRegulatorsFindGeroregulatorsCommand(ResearchGeroengineGeroRegulatorsCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Network + seeds

    def load_network(self):
        # 1. Load your Topological GeroRegulator Network
        # The network should have 'Regulator' (source) and 'Target' (gene) columns.
        df_network = pd.read_csv(self.gene_network)
        print(f"Loaded network with {len(df_network)} edges.")

        # Create a Directed Graph
        G = nx.from_pandas_edgelist(
            df_network,
            source='Regulator',
            target='Target',
            edge_attr='Weight',
            create_using=nx.DiGraph()  # Directed graph is crucial for upstream analysis
        )
        return G

    def load_seed_genes_dict(self):
        # 2. Define Your "Seed" Genes (The VAE Signature): the highly confident,
        # cross-validated consensus genes from the gero_targets app.
        consensus_genes = pd.read_csv(self.input_data_path, encoding='utf-8')
        seed_genes_dict = {
            "Up-regulated aging genes": consensus_genes[consensus_genes['direction'] == 'up']['consensus_genes'].tolist(),
            "Down-regulated aging genes": consensus_genes[consensus_genes['direction'] == 'down']['consensus_genes'].tolist(),
        }
        return seed_genes_dict

    # ================================================================================
    # Personalized PageRank per seed type

    def rank_upstream_regulators(self, G, seed_genes_type, seed_genes):
        # Ensure the seed genes actually exist in your network
        valid_seeds = [gene for gene in seed_genes if gene in G.nodes]
        print("===============================================================")
        print(f"Found {len(valid_seeds)} out of {len(seed_genes)} seed genes in the network.")
        print("seed_genes", seed_genes)
        print("valid_seeds", valid_seeds)

        if not valid_seeds:
            # All-zero personalization makes nx.pagerank fail; skip this seed type.
            print(f"WARNING: no valid seed genes in the network for {seed_genes_type!r}. Skipping.")
            return None

        # 3. Topological Upstream Analysis (Personalized PageRank)
        # Seed genes get 1.0 (the starting point of the walk), all others 0.0.
        personalization_dict = {node: (1.0 if node in valid_seeds else 0.0) for node in G.nodes}

        # alpha (default 0.85) is the chance of walking to a neighbor; 1-alpha
        # teleports back to the seed genes. Because the graph is directed
        # (Regulator -> Target), we reverse it so the random walk flows
        # UPSTREAM from the targets to the regulators.
        upstream_pagerank = nx.pagerank(
            G.reverse(copy=True),
            alpha=self.pagerank_alpha,
            personalization=personalization_dict,
            weight='Weight'
        )

        # 4. Extract and Sort the Master Regulators
        df_regulators = pd.DataFrame({
            'Gene': list(upstream_pagerank.keys()),
            'Topological_Score': list(upstream_pagerank.values())
        })

        # Filter out the seed genes themselves (we only want UPSTREAM regulators, not the targets)
        df_regulators = df_regulators[~df_regulators['Gene'].isin(valid_seeds)]

        # Sort by Topological Score (who has the most "paths" leading to the seed signature)
        df_top_regulators = df_regulators.sort_values(by='Topological_Score', ascending=False).reset_index(drop=True)

        print(f"\nTop upstream genes for {seed_genes_type}")
        print(df_top_regulators.head(self.top_print_n).to_string(index=False))

        return df_top_regulators

    def save_upstream_regulators(self, df_top_regulators, seed_genes_type):
        fn = f"{self.config.output_dir}/upstream_genes_{seed_genes_type.replace(' ', '_').replace('-', '_')}.csv"
        df_top_regulators.to_csv(fn, index=False)
        return fn

    # ================================================================================
    # Stage pipeline

    def run_find_geroregulators(self) -> dict[str, Any]:
        G = self.load_network()
        seed_genes_dict = self.load_seed_genes_dict()

        output_csvs = {}
        num_seeds_in_network = {}
        for seed_genes_type, seed_genes in seed_genes_dict.items():
            df_top_regulators = self.rank_upstream_regulators(G, seed_genes_type, seed_genes)
            if df_top_regulators is None:
                continue
            fn = self.save_upstream_regulators(df_top_regulators, seed_genes_type)
            output_csvs[seed_genes_type] = fn
            num_seeds_in_network[seed_genes_type] = len([g for g in seed_genes if g in G.nodes])

        return {
            "output_dir": self.config.output_dir,
            "network_edges_csv": self.gene_network,
            "consensus_csv": self.input_data_path,
            "num_network_nodes": G.number_of_nodes(),
            "num_network_edges": G.number_of_edges(),
            "num_seeds_in_network": num_seeds_in_network,
            "upstream_genes_csvs": output_csvs,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_find_geroregulators()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_regulators/find_geroregulators. "
            "Add a branch for it in GeroRegulatorsFindGeroregulatorsCommand.execute()."
        )


# ================================================================================
# Ported from master_regulator_filtering.py: clean the upstream
# master-regulator rankings (drop unmapped/computational A0A*/Gm* genes),
# detect the elbow of the Topological_Score curve with the Kneedle algorithm
# (maximum distance to the line joining the first and last rank points), keep
# the regulators above the elbow threshold, and save the filtered CSV plus an
# elbow-cutoff visualization per seed type.

class GeroRegulatorsFiltering1ForGeroregulatorsCommand(ResearchGeroengineGeroRegulatorsCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # 1. Load and Clean

    def load_and_clean(self, one_upstream_genes_path):
        df = pd.read_csv(one_upstream_genes_path, encoding='utf-8')

        # Filter out unmapped/computational proteins (A0A... and Gm...)
        df_clean = df
        for prefix in self.excluded_gene_prefixes:
            df_clean = df_clean[~df_clean['Gene'].str.startswith(prefix)]

        # Sort by score descending and reset the index
        df_clean = df_clean.sort_values(by='Topological_Score', ascending=False).reset_index(drop=True)
        return df_clean

    # ================================================================================
    # 2. Mathematical Elbow Detection (Kneedle Algorithm)

    def detect_elbow_index(self, df_clean):
        # Extract the scores as a numpy array
        scores = df_clean['Topological_Score'].values
        n_points = len(scores)

        # Create an array of coordinates (x, y) for every gene
        all_coords = np.vstack((range(n_points), scores)).T

        # Define the line connecting the first point and the last point
        first_point = all_coords[0]
        last_point = all_coords[-1]
        line_vec = last_point - first_point
        line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2))

        # Calculate the vector from the first point to every other point
        vec_from_first = all_coords - first_point

        # Calculate the scalar projection of vectors onto the line
        scalar_proj = np.sum(vec_from_first * line_vec_norm, axis=1)

        # Calculate the vector projection onto the line
        vec_proj = np.outer(scalar_proj, line_vec_norm)

        # Calculate the distance from each point to the line (using the Pythagorean theorem)
        vec_to_line = vec_from_first - vec_proj
        dist_to_line = np.sqrt(np.sum(vec_to_line**2, axis=1))

        # The "Elbow" is the index with the maximum distance to the line
        elbow_index = np.argmax(dist_to_line)
        return elbow_index

    # ================================================================================
    # 3. Apply the Filter and Plot the Results

    def plot_elbow_cutoff(self, df_clean, df_top_regulators, elbow_index, file_name):
        # Generate a visual plot (Highly recommended for supplementary figures)
        plt.figure(figsize=(10, 6))
        plt.plot(df_clean.index, df_clean['Topological_Score'], marker='o', linestyle='-', color='b', label='Topological Score')
        plt.axvline(x=elbow_index, color='r', linestyle='--', label=f'Elbow Cutoff ({df_clean.iloc[elbow_index]["Gene"]})')

        # Annotate the top genes
        for i, row in df_top_regulators.iterrows():
            plt.annotate(row['Gene'], (i, row['Topological_Score']), textcoords="offset points", xytext=(5, 5), ha='left')

        plt.title('Topological Score Distribution & Elbow Cutoff')
        plt.xlabel('Gene Rank')
        plt.ylabel('Topological Score')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()

        # Save the plot
        fn_plot = f"{self.config.output_dir}/{file_name}.png"
        plt.savefig(fn_plot, dpi=300)
        plt.close()
        print(f"\nSaved visualization to {fn_plot!r}")
        return fn_plot

    def filter_one_ranking(self, file_name, one_upstream_genes_path):
        print(one_upstream_genes_path)

        df_clean = self.load_and_clean(one_upstream_genes_path)

        if len(df_clean) < 2:
            # The elbow line needs at least two rank points; skip this seed type.
            print(f"WARNING: only {len(df_clean)} rows after cleaning for {file_name!r}. Skipping elbow filtering.")
            return None

        elbow_index = self.detect_elbow_index(df_clean)

        # Extract the threshold score
        threshold_score = df_clean.iloc[elbow_index]['Topological_Score']

        print("=" * 50)
        print(f"ELBOW DETECTED AT INDEX: {elbow_index}")
        print(f"ELBOW GENE: {df_clean.iloc[elbow_index]['Gene']}")
        print(f"THRESHOLD SCORE: {threshold_score:.4f}")
        print("=" * 50)

        df_clean_filtered = df_clean[df_clean['Topological_Score'] > threshold_score]
        fn_csv = f"{self.config.output_dir}/{file_name}.csv"
        df_clean_filtered.to_csv(fn_csv, sep=',', encoding='utf-8', index=False)

        # Keep only the genes above or equal to the elbow threshold
        df_top_regulators = df_clean.iloc[:elbow_index + 1]

        print("\nFINAL FILTERED MASTER REGULATORS:")
        print(df_top_regulators)

        fn_plot = ""
        if self.save_elbow_plot == "True":
            fn_plot = self.plot_elbow_cutoff(df_clean, df_top_regulators, elbow_index, file_name)

        return {
            "filtered_csv": fn_csv,
            "elbow_plot_png": fn_plot,
            "elbow_index": int(elbow_index),
            "elbow_gene": df_clean.iloc[elbow_index]['Gene'],
            "threshold_score": float(threshold_score),
            "num_filtered_regulators": len(df_clean_filtered),
        }

    # ================================================================================
    # Stage pipeline

    def run_filtering1(self) -> dict[str, Any]:
        upstream_genes_dict = {
            "upstream_genes_Up_regulated_aging_genes": f"{self.input_up_data_path}",
            "upstream_genes_Down_regulated_aging_genes": f"{self.input_down_data_path}"}

        results = {}
        for file_name, one_upstream_genes_path in upstream_genes_dict.items():
            one_result = self.filter_one_ranking(file_name, one_upstream_genes_path)
            if one_result is not None:
                results[file_name] = one_result

        return {
            "output_dir": self.config.output_dir,
            "input_up_data_path": self.input_up_data_path,
            "input_down_data_path": self.input_down_data_path,
            "results": results,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_filtering1()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_regulators/filtering1_for_geroregulators. "
            "Add a branch for it in GeroRegulatorsFiltering1ForGeroregulatorsCommand.execute()."
        )


# ================================================================================
# Ported from master_regulator_filtering2.py: the second, "ruthless"
# geroregulator filter. Rebuild the directed network (topology only, no edge
# weights — exactly as the original), reject UniProt-style IDs from the
# elbow-filtered rankings, count for each surviving regulator how many
# consensus seed genes it reaches within max_path_length network steps
# (Targets_Controlled), then keep regulators with
# Targets_Controlled >= min_targets AND Topological_Score > min_topo_score,
# sorted by score then coverage.

class GeroRegulatorsFiltering2ForGeroregulatorsCommand(ResearchGeroengineGeroRegulatorsCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Network + inputs

    def load_network_topology(self):
        df_network = pd.read_csv(self.gene_network)
        G = nx.from_pandas_edgelist(df_network, source='Regulator', target='Target', create_using=nx.DiGraph())
        return G

    # 2. Advanced Clean-up (Remove UniProt IDs like H3BJ24)
    # True mouse gene symbols usually start with a capital letter followed by lowercase (e.g., Tp53, Egr1)
    # UniProt IDs are usually all caps and numbers (e.g., H3BJ24, Q6P1H7)
    def is_valid_mouse_gene(self, gene_name):
        # Match standard mouse gene formats and reject pure uppercase/number strings
        if re.fullmatch(self.invalid_gene_regex, gene_name):
            return False
        return True

    # ================================================================================
    # 3. Target Coverage Test

    def count_targets_controlled(self, G, df_clean_102, seed_genes):
        coverage_counts = []

        for regulator in df_clean_102['Gene']:
            targets_reached = 0
            for seed in seed_genes:
                try:
                    # Check if there is ANY path within max_path_length steps
                    if nx.has_path(G, source=regulator, target=seed):
                        length = nx.shortest_path_length(G, source=regulator, target=seed)
                        if length <= self.max_path_length:
                            targets_reached += 1
                except nx.NodeNotFound:
                    pass

            coverage_counts.append(targets_reached)

        return coverage_counts

    # ================================================================================
    # 4. Apply the Ruthless Cutoff per seed type

    def filter_one_ranking2(self, G, df_consensus_aging_genes, file_name, data_path):
        if file_name == "upstream_genes_Up_regulated_aging_genes":
            seed_genes = df_consensus_aging_genes[df_consensus_aging_genes['direction'] == 'up']['consensus_genes'].tolist()
        elif file_name == "upstream_genes_Down_regulated_aging_genes":
            seed_genes = df_consensus_aging_genes[df_consensus_aging_genes['direction'] == 'down']['consensus_genes'].tolist()

        df_top = pd.read_csv(data_path)

        df_clean_102 = df_top[df_top['Gene'].apply(self.is_valid_mouse_gene)].copy()

        df_clean_102['Targets_Controlled'] = self.count_targets_controlled(G, df_clean_102, seed_genes)

        # Require the regulator to control AT LEAST min_targets of the specific
        # target genes AND exceed the topological-score floor
        df_final_regulators = df_clean_102[(df_clean_102['Targets_Controlled'] >= self.min_targets) & (df_clean_102['Topological_Score'] > self.min_topo_score)]

        # Sort by their topological score, then by the number of targets they control
        df_final_regulators = df_final_regulators.sort_values(
            by=['Topological_Score', 'Targets_Controlled'], ascending=[False, False]
        )

        print(df_final_regulators)
        print(df_final_regulators.shape)

        print("\n" + "=" * 50)
        print(f"SURVIVING MASTER REGULATORS (Controls >={self.min_targets} Targets)")
        print("=" * 50)
        print(df_final_regulators.head(15))  # Look at the top 15

        fn_csv = f"{self.config.output_dir}/{file_name}.csv"
        df_final_regulators.to_csv(fn_csv, sep=',', encoding='utf-8', index=False)

        return {
            "filtered_csv": fn_csv,
            "num_seed_genes": len(seed_genes),
            "num_after_id_cleanup": len(df_clean_102),
            "num_surviving_regulators": len(df_final_regulators),
        }

    # ================================================================================
    # Stage pipeline

    def run_filtering2(self) -> dict[str, Any]:
        G = self.load_network_topology()

        df_consensus_aging_genes = pd.read_csv(self.consensus_aging_genes_path, encoding='utf-8')

        upstream_genes_dict = {
            "upstream_genes_Up_regulated_aging_genes": f"{self.upstream_gene_against_up_aging_genes}",
            "upstream_genes_Down_regulated_aging_genes": f"{self.upstream_gene_against_down_aging_genes}"}

        results = {}
        for file_name, data_path in upstream_genes_dict.items():
            results[file_name] = self.filter_one_ranking2(G, df_consensus_aging_genes, file_name, data_path)

        return {
            "output_dir": self.config.output_dir,
            "gene_network": self.gene_network,
            "consensus_aging_genes_path": self.consensus_aging_genes_path,
            "min_targets": self.min_targets,
            "min_topo_score": self.min_topo_score,
            "max_path_length": self.max_path_length,
            "results": results,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_filtering2()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_regulators/filtering2_for_geroregulators. "
            "Add a branch for it in GeroRegulatorsFiltering2ForGeroregulatorsCommand.execute()."
        )


# ================================================================================
# random_seed_control (new stage; stages 1-4 above are not modified).
#
# The regulator ranking gives a high score to any regulator that sits above
# many genes, whatever the seed genes are. This stage measures that on the
# project's own files and shows what each proposed correction would change:
#   1. audit of the saved network file (confidence levels, accession-like
#      node names, self-links, seed genes found in the network);
#   2. the current regulator lists reproduced by calling the UNCHANGED stage
#      2-4 methods, and compared with the files of the earlier runs (ranking,
#      list above the elbow, final list, direct links);
#   3. the same pipeline on random gene sets of the same size, drawn from the
#      model's own gene list: per regulator, the share of random sets that
#      score at least as high, and how often it passes the final filter.
#      Two drawing rules: any gene of the pool ("uniform"), and genes with a
#      similar number of regulators as the real seed genes ("matched";
#      degree-binned sampling as in Rosenthal et al. 2021);
#   4. the real seed genes on rewired networks: links are switched so that
#      every regulator keeps its number of targets and every gene its number
#      of regulators (Biran, Kupiec & Sharan 2019);
#   5. a mark (*) for every tested regulator whose adjusted share under the
#      primary drawing rule is at or below control_q_threshold, and tables
#      laid out for the manuscript;
#   6. the final lists and the drawn links under each correction.
# A fast matrix copy of the pipeline is used for the random sets. It must
# reproduce the stage code on the real seed genes, otherwise the run stops.

def control_require(condition, message):
    if not condition:
        raise ValueError(message)


def control_sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def control_sha_names(values):
    return hashlib.sha256(json.dumps([str(value) for value in values], ensure_ascii=False).encode()).hexdigest()


def control_clean(value):
    # numpy / pandas values -> plain JSON values; NaN and infinity -> null
    if isinstance(value, dict):
        return {str(key): control_clean(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [control_clean(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [control_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return [control_clean(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    return value


def control_write_json(path, data):
    temp = f"{path}.tmp"
    with open(temp, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(control_clean(data), indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def control_benjamini_hochberg(p_values):
    # Adjusted shares (q) for a family of tests; same order as the input.
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return p.copy()
    order = np.argsort(p, kind='mergesort')
    adjusted = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q = np.empty(n, dtype=float)
    q[order] = np.minimum(adjusted, 1.0)
    return q


def control_elbow_index(scores):
    # Same arithmetic as GeroRegulatorsFiltering1ForGeroregulatorsCommand.detect_elbow_index,
    # on a 1-D array of scores sorted from high to low.
    n_points = len(scores)
    all_coords = np.vstack((np.arange(n_points), scores)).T
    first_point = all_coords[0]
    last_point = all_coords[-1]
    line_vec = last_point - first_point
    line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2))
    vec_from_first = all_coords - first_point
    scalar_proj = np.sum(vec_from_first * line_vec_norm, axis=1)
    vec_proj = np.outer(scalar_proj, line_vec_norm)
    vec_to_line = vec_from_first - vec_proj
    dist_to_line = np.sqrt(np.sum(vec_to_line**2, axis=1))
    return int(np.argmax(dist_to_line))


def control_pagerank_batch(transition, dangling, personalization, alpha, tol=1.0e-6, max_iter=100):
    # Personalized PageRank on the reversed network for many seed sets at once.
    # Inputs : transition [regulator, target] = link weight / total weight of the
    #          target's regulators (sparse); dangling = nodes without regulators;
    #          personalization = (n_nodes x n_sets), each column sums to 1.
    # Output : scores (n_nodes x n_sets).
    # Same update, start vector and stopping rule as networkx.pagerank with its
    # defaults (uniform start, stop when the summed change is below n_nodes * tol),
    # so each column equals what stage 2 computes for that seed set.
    n_nodes, n_sets = personalization.shape
    current = np.full((n_nodes, n_sets), 1.0 / n_nodes)
    result = np.zeros((n_nodes, n_sets))
    done = np.zeros(n_sets, dtype=bool)
    for _ in range(max_iter):
        dangling_sum = current[dangling, :].sum(axis=0)
        updated = alpha * (transition @ current + personalization * dangling_sum) + (1.0 - alpha) * personalization
        change = np.abs(updated - current).sum(axis=0)
        newly_done = (~done) & (change < n_nodes * tol)
        result[:, newly_done] = updated[:, newly_done]
        done |= newly_done
        current = updated
        if done.all():
            return result
    raise ValueError(f"PageRank did not converge within {max_iter} iterations for {int((~done).sum())} seed sets.")


def control_levels_of(value):
    # "A" -> ['A'];  "A;D" -> ['A', 'D'];  missing -> []
    if value is None:
        return []
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return []
    return [part.strip() for part in text.split(";") if part.strip() != ""]


def control_edge_table(df_all, levels, edge_weight):
    # Corrected counterpart of stage 1's build_edge_table: a link is kept when
    # ANY of its levels is wanted ("A;D" is a level-A link), and each
    # regulator-target pair is kept once, with the best of its wanted levels.
    wanted = set(levels)
    level_lists = df_all['dorothea_level'].apply(control_levels_of)
    keep = level_lists.apply(lambda parts: len(wanted.intersection(parts)) > 0)
    df_edges = df_all.loc[keep, ['source_genesymbol', 'target_genesymbol']].copy()
    df_edges.columns = ['Regulator', 'Target']
    df_edges['Weight'] = edge_weight
    df_edges['dorothea_level'] = level_lists[keep].apply(lambda parts: sorted(wanted.intersection(parts))[0])
    df_edges = df_edges.dropna().sort_values(by=['Regulator', 'Target', 'dorothea_level'])
    df_edges = df_edges.drop_duplicates(subset=['Regulator', 'Target'], keep='first').reset_index(drop=True)
    return df_edges


def control_level_counts(series):
    # Counts of the raw level strings, e.g. {'A': 5000, 'B': 700, 'A;D': 40}
    counts = series.astype(str).value_counts(dropna=False)
    return {str(level): int(count) for level, count in sorted(counts.items(), key=lambda item: str(item[0]))}


def control_short_list(values, limit=50):
    # A list that may be long -> its length and its first entries (keeps the JSON files small).
    values = list(values)
    return {"count": len(values), "names": values[:limit]}


def control_switch_links(sources, targets, n_nodes, n_attempts, rng):
    # Degree-preserving randomization of a directed network by link switching:
    # two links R1->T1 and R2->T2 become R1->T2 and R2->T1, unless that would
    # repeat a link or make a gene its own target. Every regulator keeps its
    # number of targets and every gene its number of regulators. A link from a
    # gene to itself stays where it is.
    # Inputs : sources, targets (integer arrays, one entry per link), the number
    #          of attempted switches, a numpy random generator.
    # Output : the new targets (same order of links) and the number of switches made.
    sources = [int(value) for value in sources]
    targets = [int(value) for value in targets]
    present = set(source * n_nodes + target for source, target in zip(sources, targets))
    movable = [index for index, (source, target) in enumerate(zip(sources, targets)) if source != target]
    done = 0
    if len(movable) >= 2 and n_attempts > 0:
        first = rng.integers(0, len(movable), size=n_attempts).tolist()
        second = rng.integers(0, len(movable), size=n_attempts).tolist()
        for one, other in zip(first, second):
            i, j = movable[one], movable[other]
            source_i, source_j, target_i, target_j = sources[i], sources[j], targets[i], targets[j]
            if source_i == source_j or target_i == target_j or source_i == target_j or source_j == target_i:
                continue
            new_i, new_j = source_i * n_nodes + target_j, source_j * n_nodes + target_i
            if new_i in present or new_j in present:
                continue
            present.discard(source_i * n_nodes + target_i)
            present.discard(source_j * n_nodes + target_j)
            present.add(new_i)
            present.add(new_j)
            targets[i], targets[j] = target_j, target_i
            done += 1
    return np.array(targets, dtype=np.int64), done


# Form of a UniProt accession (6 or 10 characters; https://www.uniprot.org/help/accession_numbers).
CONTROL_ACCESSION_FORM = re.compile(r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})")


def control_is_accession(name):
    return CONTROL_ACCESSION_FORM.fullmatch(str(name)) is not None


def control_single_name(symbol):
    # True for one gene name without blanks or separators ("" and "H4c1; H4c2" are not).
    return isinstance(symbol, str) and re.fullmatch(r"[^\s;,|]+", symbol) is not None


def control_rename_network(df_edges, new_name_of):
    # Input : the edge table (Regulator, Target, Weight and, when present, dorothea_level);
    #         {name in the table: new name}.
    # Output: the edge table with the new names, every Regulator-Target pair once (when
    #         rows fall together the one with the best level is kept), sorted by Regulator
    #         and Target as stage 1 writes it; and what the renaming did (dict).
    df_new = df_edges.copy()
    for column in ['Regulator', 'Target']:
        df_new[column] = [new_name_of.get(name, name) for name in df_edges[column].astype(str)]
    order = ['Regulator', 'Target'] + (['dorothea_level'] if 'dorothea_level' in df_new.columns else [])
    df_new = df_new.sort_values(by=order, kind='mergesort')
    rows_before = len(df_new)
    df_new = df_new.drop_duplicates(subset=['Regulator', 'Target'], keep='first').reset_index(drop=True)
    old_nodes = set(df_edges['Regulator'].astype(str)) | set(df_edges['Target'].astype(str))
    renamed = {name: new for name, new in new_name_of.items() if name in old_nodes and new != name}
    times_given = {}
    for new in renamed.values():
        times_given[new] = times_given.get(new, 0) + 1
    info = {
        "names_changed": len(renamed),
        "rows_that_fell_together": int(rows_before - len(df_new)),
        "new_names_that_were_already_a_node": sorted(set(renamed.values()) & (old_nodes - set(renamed))),
        "new_names_given_to_several_old_names": sorted(new for new, times in times_given.items() if times > 1),
        "links_of_a_gene_to_itself": int((df_new['Regulator'] == df_new['Target']).sum()),
    }
    return df_new, info


# The command whose methods the worker processes call. It is set just before the
# workers are forked, so each worker holds a copy of the command as it is then.
CONTROL_ACTIVE_COMMAND = None


def control_call_method(task):
    method_name, arguments = task
    return getattr(CONTROL_ACTIVE_COMMAND, method_name)(*arguments)


class GeroRegulatorsRandomSeedControlCommand(ResearchGeroengineGeroRegulatorsCommand):

    # direction -> (seed type name used by stage 2, file name used by stages 2-4)
    DIRECTIONS = {
        "up": ("Up-regulated aging genes", "upstream_genes_Up_regulated_aging_genes"),
        "down": ("Down-regulated aging genes", "upstream_genes_Down_regulated_aging_genes"),
    }
    # how the random genes are drawn: any gene of the pool, or genes with a
    # similar number of regulators as the real seed genes
    DRAW_RULES = ["uniform", "matched"]
    # networks on which the random gene sets are run -> elbow rule used on them
    NETWORKS_FOR_RANDOM_SETS = {"current": "all_nodes", "corrected": "regulators_only"}
    # steps of the earlier runs that this run is compared with
    EARLIER_RUN_STEPS = ["ranking", "elbow_list", "final_list", "drawn_links"]
    SAME_SCORE_TOLERANCE = 1.0e-9          # scores closer than this count as the same
    LARGEST_COPIED_FILE = 2 * 1024 * 1024  # bytes; larger input files are listed, not copied
    REWIRED_CHUNK_SIZE = 100               # rewired networks per task
    REWIRED_STREAM = 1000003               # keeps the random numbers of the rewiring apart
    NAME_LOOKUP_BATCH = 10                 # accessions per request to the UniProt service
    NAME_LOOKUP_PAUSE = 0.2                # seconds between two requests
    NAME_LOOKUP_TIMEOUT = 30               # seconds for one request
    NAME_LOOKUP_GIVE_UP = 5                # requests failed in a row after which the lookup stops
    NAME_SOURCES = ["none", "table", "uniprot"]
    # accession -> gene symbol, kept with the code (used when control_name_table is "")
    NAME_TABLE_WITH_THE_CODE = "resources/accession_gene_symbols_uniprot_2026_11_28.json"

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Settings

    def read_settings(self):
        control_require(self.control_publish_figure6 in ["True", "False"],
                        "control_publish_figure6 must be True or False.")
        if self.control_publish_figure6 == "True":
            control_require(self.config.mode_main[1:] == ["gene_symbol_control"] and self.control_phase == "run"
                            and self.control_name_source in ("table", "uniprot"),
                            "Figure 6 requires a gene_symbol_control run with gene-name mapping.")
            control_require(self.control_primary_rule == "matched" and self.control_q_threshold == 0.05
                            and self.control_n_random_sets == 100000 and self.control_n_rewired_networks == 10000,
                            "The Figure 6 plan uses 100,000 matched sets, 10,000 rewired graphs and within-list BH at 0.05.")
            control_require(self.control_model_names == ["microglial_cell_Brain_Myeloid", "hematopoietic_stem_cell_Marrow"],
                            "Figure 6 requires the study's microglia and HSC in that order for the random streams.")
            control_require(len(self.control_background_gene_files) == 2 and
                            all(file and file != "none" for file in self.control_background_gene_files),
                            "Specify the measured-gene background for each tissue.")
        if self.control_original_network_sha256:
            control_require(control_sha_file(self.gene_network) == self.control_original_network_sha256,
                            "The source network differs from the expected saved-network SHA-256.")
        control_require(self.control_phase in ["run", "self_test"], "control_phase must be run or self_test.")
        control_require(self.control_refresh_network in ["True", "False"],
                        "control_refresh_network must be the string True or False.")
        control_require(self.control_copy_inputs in ["True", "False"],
                        "control_copy_inputs must be the string True or False.")
        control_require(self.control_primary_rule in self.DRAW_RULES,
                        f"control_primary_rule must be one of {self.DRAW_RULES}.")
        control_require(self.control_matched_min_group_size >= 1, "control_matched_min_group_size must be at least 1.")
        control_require(self.control_n_rewired_networks >= 0, "control_n_rewired_networks must be 0 (skip) or more.")
        control_require(self.control_rewire_switches_per_link >= 1, "control_rewire_switches_per_link must be at least 1.")
        control_require(self.control_n_workers >= 1, "control_n_workers must be at least 1.")
        control_require(self.control_name_source in self.NAME_SOURCES,
                        f"control_name_source must be one of {self.NAME_SOURCES}.")
        control_require(self.control_name_source != "none" or len(self.control_name_aliases) == 0,
                        "control_name_aliases needs control_name_source 'table' or 'uniprot'.")
        control_require(self.control_name_source == "none" or self.control_refresh_network == "False",
                        "The new download is compared with the file as saved: set control_refresh_network to "
                        "'False' when control_name_source is 'table' or 'uniprot'.")
        settings = {
            "phase": self.control_phase,
            "n_random_sets": self.control_n_random_sets,
            "random_seed": self.control_random_seed,
            "batch_size": self.control_batch_size,
            "q_threshold": self.control_q_threshold,
            "primary_rule": self.control_primary_rule,
            "matched_min_group_size": self.control_matched_min_group_size,
            "n_rewired_networks": self.control_n_rewired_networks,
            "rewire_switches_per_link": self.control_rewire_switches_per_link,
            "n_workers": self.control_n_workers,
            "display_symbols": self.control_display_symbols,
            "name_source": self.control_name_source,
            "name_aliases": self.control_name_aliases,
            "models": [],
        }
        if self.control_phase == "self_test":
            return settings

        names = self.control_model_names
        n_models = len(names)
        control_require(n_models > 0 and len(set(names)) == n_models,
                        "control_model_names must list at least one model, without repeats.")
        for name in names:
            control_require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) is not None,
                            f"Model name {name!r} may only hold letters, digits, '_', '.' and '-'.")
        # per-model values; the optional ones default to "none" for every model
        per_model = {
            "control_consensus_paths": self.control_consensus_paths,
            "control_min_targets": self.control_min_targets,
            "control_min_topo_scores": self.control_min_topo_scores,
            "control_final_regulator_dirs": self.control_final_regulator_dirs or ["none"] * n_models,
            "control_find_dirs": self.control_find_dirs or ["none"] * n_models,
            "control_filtering1_dirs": self.control_filtering1_dirs or ["none"] * n_models,
            "control_path_dirs": self.control_path_dirs or ["none"] * n_models,
            "control_background_gene_files": self.control_background_gene_files or ["none"] * n_models,
        }
        for key, values in per_model.items():
            control_require(len(values) == n_models,
                            f"{key} needs {n_models} comma-separated values (one per model), got {len(values)}.")
        control_require(self.control_n_random_sets >= 100, "control_n_random_sets must be at least 100.")
        control_require(self.control_batch_size >= 1, "control_batch_size must be at least 1.")
        control_require(0.0 < self.control_q_threshold < 1.0, "control_q_threshold must lie between 0 and 1.")
        control_require(os.path.isfile(self.gene_network), f"gene_network not found: {self.gene_network!r}")

        for position, name in enumerate(names):
            model = {
                "name": name,
                "position": position,
                "consensus_path": per_model["control_consensus_paths"][position],
                "final_regulator_dir": per_model["control_final_regulator_dirs"][position],
                "find_dir": per_model["control_find_dirs"][position],
                "filtering1_dir": per_model["control_filtering1_dirs"][position],
                "path_dir": per_model["control_path_dirs"][position],
                "background_gene_file": per_model["control_background_gene_files"][position],
                "min_targets": per_model["control_min_targets"][position],
                "min_topo_score": per_model["control_min_topo_scores"][position],
            }
            control_require(os.path.isfile(model["consensus_path"]),
                            f"Consensus CSV of {name!r} not found: {model['consensus_path']!r}")
            for key, text in [("final_regulator_dir", "Final regulator directory"), ("find_dir", "Ranking directory"),
                              ("filtering1_dir", "Elbow list directory"), ("path_dir", "Network export directory")]:
                if model[key] != "none":
                    control_require(os.path.isdir(model[key]), f"{text} of {name!r} not found: {model[key]!r}")
            if model["background_gene_file"] != "none":
                control_require(os.path.isfile(model["background_gene_file"]),
                                f"Gene list of {name!r} not found: {model['background_gene_file']!r}")
            settings["models"].append(model)
        return settings

    def make_stage_command(self, command_class, sub_dir):
        # An unchanged stage command that writes into its own sub-directory of this run.
        stage_config = dataclasses.replace(self.config, output_dir=f"{self.config.output_dir}/{sub_dir}")
        return command_class(stage_config)

    # ================================================================================
    # Network: graph, index arrays, audit

    def load_saved_network(self):
        df_network = pd.read_csv(self.gene_network)
        control_require({'Regulator', 'Target', 'Weight'}.issubset(df_network.columns),
                        "gene_network must have the columns Regulator, Target and Weight (the stage 1 edge table).")
        # Stage 2's own graph construction, called as it is, on the network file of this run.
        find = GeroRegulatorsFindGeroregulatorsCommand(self.config)
        find.gene_network = self.gene_network
        G = find.load_network()
        return df_network, G

    # ================================================================================
    # Gene symbols for network names that are UniProt accessions

    def name_table_path(self):
        if self.control_name_table != "":
            return self.control_name_table
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), self.NAME_TABLE_WITH_THE_CODE)

    def read_name_table(self):
        # Output: {accession: gene symbol} from the table file, and what is known about the file.
        path = self.name_table_path()
        info = {"path": path, "status": "NOT_FOUND", "gene_symbols": 0}
        if not os.path.isfile(path):
            return {}, info
        if path.lower().endswith(".json"):
            with open(path, 'r', encoding='utf-8') as handle:
                content = json.load(handle)
            control_require(isinstance(content, dict) and isinstance(content.get("gene_symbols"), dict),
                            "control_name_table (JSON) must hold the key gene_symbols with {accession: gene symbol}.")
            symbols = {str(key): str(value) for key, value in content["gene_symbols"].items()}
            info.update({key: content[key] for key in ["source", "looked_up_on"] if key in content})
        else:
            df_table = pd.read_csv(path, dtype=str, keep_default_na=False)
            control_require({'node_name', 'gene_symbol'}.issubset(df_table.columns),
                            "control_name_table (CSV) must have the columns node_name and gene_symbol.")
            symbols = dict(zip(df_table['node_name'], df_table['gene_symbol']))
        symbols = {key.strip(): value.strip() for key, value in symbols.items() if control_single_name(value.strip())}
        info.update(status="READ", gene_symbols=len(symbols), sha256=control_sha_file(path))
        return symbols, info

    def lookup_gene_symbols(self, accessions):
        # Asks the UniProt service for the primary gene name of each accession,
        # NAME_LOOKUP_BATCH accessions per request.
        # Output: {accession: gene name as returned ("" when the entry has none)} for the
        #         accessions the service returned, and how the lookup went (dict).
        # A request that fails is tried once more; after NAME_LOOKUP_GIVE_UP requests
        # failed in a row the lookup stops, and the caller goes on with the table.
        found = {}
        n_batches = (len(accessions) + self.NAME_LOOKUP_BATCH - 1) // self.NAME_LOOKUP_BATCH
        info = {"url": self.control_name_lookup_url, "accessions_asked": len(accessions), "batches": n_batches,
                "batches_answered": 0, "requests": 0, "requests_failed": 0, "first_error": "", "status": "NOTHING_TO_ASK"}
        if n_batches == 0:
            return found, info
        failed_in_a_row = 0
        for start in range(0, len(accessions), self.NAME_LOOKUP_BATCH):
            batch = accessions[start:start + self.NAME_LOOKUP_BATCH]
            address = (f"{self.control_name_lookup_url}?accessions={','.join(batch)}"
                       "&fields=accession,gene_primary&format=tsv")
            text = None
            for _ in range(2):
                info["requests"] += 1
                try:
                    response = requests.get(address, timeout=self.NAME_LOOKUP_TIMEOUT)
                    response.raise_for_status()
                    text = response.text
                    break
                except requests.RequestException as error:
                    info["requests_failed"] += 1
                    if info["first_error"] == "":
                        info["first_error"] = f"{type(error).__name__}: {str(error)[:300]}"
                    time.sleep(self.NAME_LOOKUP_PAUSE)
            if text is None:
                failed_in_a_row += 1
                if failed_in_a_row >= self.NAME_LOOKUP_GIVE_UP:
                    info["stopped_at_batch"] = start // self.NAME_LOOKUP_BATCH + 1
                    break
                continue
            failed_in_a_row = 0
            info["batches_answered"] += 1
            try:
                df_answer = pd.read_csv(io.StringIO(text), sep='\t', dtype=str, keep_default_na=False)
            except (pd.errors.EmptyDataError, pd.errors.ParserError):
                df_answer = pd.DataFrame()
            if df_answer.shape[1] >= 2:
                wanted = set(batch)
                for accession, symbol in zip(df_answer.iloc[:, 0], df_answer.iloc[:, 1]):
                    if accession in wanted:
                        found[accession] = str(symbol).strip()
            time.sleep(self.NAME_LOOKUP_PAUSE)
        info["entries_returned"] = len(found)
        info["status"] = ("COMPLETE" if info["batches_answered"] == n_batches
                          else "FAILED" if info["batches_answered"] == 0 else "PARTIAL")
        return found, info

    def prepare_named_network(self):
        # Input : the saved network file; control_name_source, control_name_table,
        #         control_name_lookup_url, control_name_aliases.
        # Output: <output_dir>/network_with_gene_symbols/geroregulator_network_edges.csv (the
        #         saved network with gene symbols in place of the names that are UniProt
        #         accessions, then the aliases), name_table.csv (one row per accession name)
        #         and a report (dict). From here on self.gene_network is the new file; the
        #         file as saved stays in self.gene_network_as_saved.
        self.gene_network_as_saved = self.gene_network
        info = {"source": self.control_name_source, "status": "NOT_REQUESTED", "aliases": self.control_name_aliases,
                "network_file_as_saved": self.gene_network}
        if self.control_name_source == "none":
            return info

        df_saved = pd.read_csv(self.gene_network)
        control_require({'Regulator', 'Target', 'Weight'}.issubset(df_saved.columns),
                        "gene_network must have the columns Regulator, Target and Weight (the stage 1 edge table).")
        links_as_regulator = df_saved['Regulator'].astype(str).value_counts().to_dict()
        links_as_target = df_saved['Target'].astype(str).value_counts().to_dict()
        nodes = set(links_as_regulator) | set(links_as_target)

        def caught_by_the_name_rule(node):
            return (any(node.startswith(prefix) for prefix in self.excluded_gene_prefixes)
                    or re.fullmatch(self.invalid_gene_regex, node) is not None)

        caught = sorted(node for node in nodes if caught_by_the_name_rule(node))
        accessions = [node for node in caught if control_is_accession(node)]

        # 1. gene symbols: from the table and, on request, from the UniProt service
        table_symbols, table_info = self.read_name_table()
        control_require(self.control_name_source != "table" or table_info["status"] == "READ",
                        f"control_name_table not found: {table_info['path']!r}")
        live_symbols, live_info = {}, {"status": "NOT_REQUESTED"}
        if self.control_name_source == "uniprot":
            print(f"Network names: asking {self.control_name_lookup_url} for {len(accessions)} accessions")
            live_symbols, live_info = self.lookup_gene_symbols(accessions)
            print(f"Network names: lookup {live_info['status']}, {live_info.get('entries_returned', 0)} entries returned")
            control_require(live_info["status"] in ["COMPLETE", "NOTHING_TO_ASK"] or table_info["status"] == "READ",
                            f"No gene symbols: the UniProt service did not answer completely ({live_info['status']}, "
                            f"{live_info['first_error']}) and the table was not found at {table_info['path']!r}.")

        rows, symbol_of = [], {}
        agreement = {"same": 0, "different": [], "service_only": 0, "table_only": 0, "none": []}
        for accession in accessions:
            live = live_symbols.get(accession)          # None: not returned by the service
            table = table_symbols.get(accession, "")
            live_ok, table_ok = control_single_name(live), control_single_name(table)
            if live_ok:
                symbol, source = live, "uniprot"
            elif table_ok:
                symbol, source = table, "table"
            else:
                symbol, source = "", ""
            if live_ok and table_ok and live == table:
                agreement["same"] += 1
            elif live_ok and table_ok:
                agreement["different"].append({"accession": accession, "uniprot_now": live, "table": table})
            elif live_ok:
                agreement["service_only"] += 1
            elif table_ok:
                agreement["table_only"] += 1
            else:
                agreement["none"].append(accession)
            if symbol != "":
                symbol_of[accession] = symbol
            rows.append({
                "node_name": accession, "gene_symbol": symbol, "source": source,
                "uniprot_now": "not returned" if live is None else live, "table": table,
                "links_as_regulator": int(links_as_regulator.get(accession, 0)),
                "links_as_target": int(links_as_target.get(accession, 0)),
            })

        # 2. aliases (name in the network -> name of the same gene in the expression data)
        names_after_symbols = {symbol_of.get(node, node) for node in nodes}
        unknown_aliases = sorted(name for name in self.control_name_aliases if name not in names_after_symbols)
        control_require(len(unknown_aliases) == 0,
                        f"control_name_aliases names that are not in the network: {unknown_aliases}")
        new_name_of = {}
        for node in nodes:
            new = symbol_of.get(node, node)
            new = self.control_name_aliases.get(new, new)
            if new != node:
                new_name_of[node] = new

        # 3. the renamed edge table
        df_named, rename_info = control_rename_network(df_saved, new_name_of)
        named_nodes = set(df_named['Regulator']) | set(df_named['Target'])
        named_regulators = set(df_named['Regulator'])
        still_caught = sorted(node for node in named_nodes if caught_by_the_name_rule(node))
        already_a_node = set(rename_info["new_names_that_were_already_a_node"])
        for row in rows:
            row["new_name"] = new_name_of.get(row["node_name"], row["node_name"])
            row["new_name_was_already_a_node"] = "True" if row["new_name"] in already_a_node else "False"

        out_dir = f"{self.config.output_dir}/network_with_gene_symbols"
        os.makedirs(out_dir, exist_ok=True)
        named_path = f"{out_dir}/geroregulator_network_edges.csv"
        df_named.to_csv(named_path, index=False, encoding='utf-8')
        pd.DataFrame(rows, columns=["node_name", "gene_symbol", "source", "uniprot_now", "table", "links_as_regulator",
                                    "links_as_target", "new_name", "new_name_was_already_a_node"]).to_csv(
            f"{out_dir}/name_table.csv", index=False, encoding='utf-8')

        regulator_accessions = [row for row in rows if row["links_as_regulator"] > 0]
        info.update({
            "status": "DONE",
            "network_file_with_gene_symbols": named_path,
            "names_caught_by_the_name_rule": len(caught),
            "of_these_with_the_form_of_an_accession": len(accessions),
            "caught_but_not_an_accession": control_short_list([node for node in caught if not control_is_accession(node)]),
            "accessions_with_gene_symbol": len(symbol_of),
            "accessions_without_gene_symbol": control_short_list(agreement["none"]),
            "gene_symbol_from": {"uniprot": sum(1 for row in rows if row["source"] == "uniprot"),
                                 "table": sum(1 for row in rows if row["source"] == "table")},
            "service_and_table": {"same": agreement["same"], "different": control_short_list(agreement["different"]),
                                  "service_only": agreement["service_only"], "table_only": agreement["table_only"]},
            "table": table_info, "lookup": live_info,
            "regulators_named_by_accession": len(regulator_accessions),
            "regulators_named_by_accession_with_gene_symbol": sum(1 for row in regulator_accessions if row["gene_symbol"] != ""),
            "links_of_regulators_named_by_accession": int(sum(row["links_as_regulator"] for row in regulator_accessions)),
            "aliases_applied": {name: new for name, new in self.control_name_aliases.items()},
            "renaming": rename_info,
            "as_saved": {"links": int(len(df_saved)), "regulators": len(links_as_regulator),
                         "targets": len(links_as_target), "nodes": len(nodes)},
            "with_gene_symbols": {"links": int(len(df_named)), "regulators": len(named_regulators),
                                  "targets": int(df_named['Target'].nunique()), "nodes": len(named_nodes),
                                  "sha256": control_sha_file(named_path)},
            "names_still_caught_by_the_name_rule": control_short_list(still_caught),
            "regulators_still_caught_by_the_name_rule": sorted(node for node in still_caught if node in named_regulators),
        })
        control_write_json(f"{out_dir}/names.json", info)
        self.gene_network = named_path
        print(f"Network names: {len(symbol_of)} of {len(accessions)} accession names replaced by gene symbols; "
              f"{len(df_saved)} -> {len(df_named)} links; network of this run: {named_path}")
        return info

    def graph_from_edges(self, df_edges):
        # The same call as stage 2's load_network, for an edge table held in memory.
        return nx.from_pandas_edgelist(
            df_edges, source='Regulator', target='Target', edge_attr='Weight', create_using=nx.DiGraph())

    def build_graph_index(self, G):
        # Input : directed graph Regulator -> Target.
        # Output: arrays over the graph's nodes that the fast copy of the pipeline needs.
        nodes = list(G.nodes)
        position = {node: index for index, node in enumerate(nodes)}
        n_nodes = len(nodes)
        rows, cols, weights = [], [], []
        for regulator, target, weight in G.edges(data='Weight'):
            rows.append(position[regulator])
            cols.append(position[target])
            weights.append(float(weight))
        adjacency = sp.csr_matrix((weights, (rows, cols)), shape=(n_nodes, n_nodes))  # [regulator, target]
        in_strength = np.asarray(adjacency.sum(axis=0)).ravel()
        scale = np.zeros(n_nodes)
        scale[in_strength != 0] = 1.0 / in_strength[in_strength != 0]
        transition = (adjacency @ sp.diags(scale)).tocsr()

        pattern = (adjacency != 0).astype(np.int32).tocsr()
        out_degree = np.asarray(pattern.sum(axis=1)).ravel()
        in_degree = np.asarray(pattern.sum(axis=0)).ravel()
        reg_idx = np.where(out_degree > 0)[0]

        prefix_excluded = np.array(
            [any(str(node).startswith(prefix) for prefix in self.excluded_gene_prefixes) for node in nodes], dtype=bool)
        accession_like = np.array(
            [re.fullmatch(self.invalid_gene_regex, str(node)) is not None for node in nodes], dtype=bool)

        # reach[row, node] = True when the node lies 1..max_path_length links below regulator reg_idx[row]
        reach = np.zeros((len(reg_idx), n_nodes), dtype=bool)
        for row, node_position in enumerate(reg_idx):
            lengths = nx.single_source_shortest_path_length(G, nodes[node_position], cutoff=self.max_path_length)
            below = [position[node] for node, length in lengths.items() if length >= 1]
            reach[row, below] = True

        return {
            "G": G, "names": np.array(nodes, dtype=object), "position": position, "n_nodes": n_nodes,
            "n_links": int(pattern.sum()), "adjacency": pattern, "transition": transition,
            "dangling": in_strength == 0, "out_degree": out_degree, "in_degree": in_degree,
            "reg_idx": reg_idx, "prefix_excluded": prefix_excluded, "accession_like": accession_like,
            "reach": reach,
        }

    def audit_network(self, df_edges, graph_index, label):
        names = graph_index["names"]
        reg_idx = graph_index["reg_idx"]
        pattern = graph_index["adjacency"]
        excluded = graph_index["prefix_excluded"] | graph_index["accession_like"]
        excluded_rows = np.where(excluded[reg_idx])[0]
        named_rows = np.where(~excluded[reg_idx])[0]
        regulon_size = graph_index["out_degree"][reg_idx]

        level_counts = {}
        rows_with_several_levels = 0
        if 'dorothea_level' in df_edges.columns:
            level_counts = control_level_counts(df_edges['dorothea_level'])
            rows_with_several_levels = int(df_edges['dorothea_level'].astype(str).str.contains(";").sum())
        single_levels = sorted({part for level in level_counts for part in control_levels_of(level)})

        gene_like_prefix_hits = sorted(
            str(names[i]) for i in reg_idx
            if graph_index["prefix_excluded"][i] and re.fullmatch(r"(A0A[A-Z0-9]+|Gm[0-9]+)", str(names[i])) is None)
        self_links = sorted(str(node) for node in graph_index["G"].nodes if graph_index["G"].has_edge(node, node))

        # Regulators whose name is excluded later: is there a named regulator with (nearly) the same targets?
        twins = []
        if len(excluded_rows) > 0 and len(named_rows) > 0:
            reg_pattern = pattern[reg_idx, :]
            shared = np.asarray((reg_pattern[excluded_rows, :] @ reg_pattern[named_rows, :].T).todense())
            union = regulon_size[excluded_rows][:, None] + regulon_size[named_rows][None, :] - shared
            jaccard = shared / np.maximum(union, 1)
            best = jaccard.argmax(axis=1)
            for row, column in enumerate(best):
                twins.append({
                    "regulator": str(names[reg_idx[excluded_rows[row]]]),
                    "targets": int(regulon_size[excluded_rows[row]]),
                    "most_similar_named_regulator": str(names[reg_idx[named_rows[column]]]),
                    "share_of_common_targets": float(jaccard[row, column]),
                })
        twins.sort(key=lambda item: (-item["targets"], item["regulator"]))
        n_with_twin = sum(1 for item in twins if item["share_of_common_targets"] >= 0.9)

        return {
            "label": label,
            "rows": int(len(df_edges)),
            "distinct_links": graph_index["n_links"],
            "nodes": graph_index["n_nodes"],
            "regulators": int(len(reg_idx)),
            "targets": int((graph_index["in_degree"] > 0).sum()),
            "confidence_level_strings": level_counts,
            "confidence_levels_present": single_levels,
            "rows_with_several_levels": rows_with_several_levels,
            "pairs_listed_more_than_once": int(df_edges[['Regulator', 'Target']].duplicated().sum()),
            "self_links": self_links,
            "regulators_with_excluded_name": int(len(excluded_rows)),
            "links_from_regulators_with_excluded_name": int(regulon_size[excluded_rows].sum()),
            "share_of_links_from_regulators_with_excluded_name":
                float(regulon_size[excluded_rows].sum() / max(graph_index["n_links"], 1)),
            "targets_with_excluded_name": int((excluded & (graph_index["in_degree"] > 0)).sum()),
            "excluded_by_prefix_but_named_like_a_gene": gene_like_prefix_hits,
            "excluded_name_regulators_with_a_named_twin": int(n_with_twin),
            "excluded_name_regulators_without_a_named_twin": int(len(twins) - n_with_twin),
            "largest_excluded_name_regulators": twins[:20],
            "regulators_with_excluded_name_list": control_short_list(
                sorted(str(names[reg_idx[row]]) for row in excluded_rows), 300),
            "p53_node_names": [name for name in ["Tp53", "Trp53"] if name in graph_index["position"]],
            "links_sha256": control_sha_names(sorted(
                f"{names[r]}>{names[t]}" for r, t in zip(*pattern.nonzero()))),
        }

    # ================================================================================
    # Optional new download of the table

    def download_table(self, source):
        # http(s): the same GET and parsing as stage 1. Anything else: a local tab-separated file.
        if str(source).lower().startswith("http"):
            response = requests.get(source, timeout=self.request_timeout)
            response.raise_for_status()
            text = response.text
        else:
            with open(source, 'r', encoding='utf-8') as handle:
                text = handle.read()
        return pd.read_csv(io.StringIO(text), sep='\t'), text

    def refresh_levels_source(self):
        if self.control_refresh_levels_url != "":
            return self.control_refresh_levels_url
        if "dorothea_levels=" in self.omnipath_url:
            return self.omnipath_url
        joiner = "&" if "?" in self.omnipath_url else "?"
        return f"{self.omnipath_url}{joiner}dorothea_levels={','.join(self.control_refresh_levels)}"

    def refresh_network(self, df_saved):
        info = {"requested": self.control_refresh_network, "status": "SKIPPED"}
        tables = {}
        if self.control_refresh_network != "True":
            return info, tables
        refresh_dir = f"{self.config.output_dir}/refresh"
        os.makedirs(refresh_dir, exist_ok=True)
        levels_name = "refreshed_levels_" + "_".join(self.control_refresh_levels)
        sources = {"default_url": self.omnipath_url, "levels_url": self.refresh_levels_source()}
        try:
            raw = {}
            for key, source in sources.items():
                print(f"Downloading ({key}): {source}")
                df_all, text = self.download_table(source)
                control_require({'source_genesymbol', 'target_genesymbol', 'dorothea_level'}.issubset(df_all.columns),
                                f"The table from {source!r} lacks the expected columns.")
                with gzip.open(f"{refresh_dir}/{key}.tsv.gz", 'wt', encoding='utf-8') as handle:
                    handle.write(text)
                raw[key] = df_all
                info[key] = {
                    "source": source,
                    "rows": int(len(df_all)),
                    "text_sha256": hashlib.sha256(text.encode('utf-8')).hexdigest(),
                    "confidence_level_strings": control_level_counts(df_all['dorothea_level']),
                    "rows_with_several_levels": int(df_all['dorothea_level'].astype(str).str.contains(";").sum()),
                }
            # (a) today's table through the UNCHANGED stage 1 filter
            stage1 = GeroRegulatorsGeneNetworkConstructionCommand(self.config)
            tables["refreshed_as_coded"] = stage1.build_edge_table(raw["default_url"]).reset_index(drop=True)
            # (b) the same download with links of several levels kept
            tables["refreshed_default_url_all_rows_kept"] = control_edge_table(
                raw["default_url"], self.confidence_levels, self.edge_weight)
            # (c) the download that names the levels in the URL
            tables[levels_name] = control_edge_table(raw["levels_url"], self.control_refresh_levels, self.edge_weight)

            saved_pairs = set(zip(df_saved['Regulator'], df_saved['Target']))
            coded_pairs = set(zip(tables["refreshed_as_coded"]['Regulator'], tables["refreshed_as_coded"]['Target']))
            info["saved_file_versus_todays_table_through_stage_1"] = {
                "links_in_both": len(saved_pairs & coded_pairs),
                "links_only_in_saved_file": len(saved_pairs - coded_pairs),
                "links_only_in_todays_table": len(coded_pairs - saved_pairs),
                "identical": saved_pairs == coded_pairs,
            }
            info["links_lost_by_the_stage_1_level_filter"] = int(
                len(tables["refreshed_default_url_all_rows_kept"]) - len(coded_pairs))
            info["levels_table_name"] = levels_name
            for name, table in tables.items():
                table.to_csv(f"{refresh_dir}/{name}_edges.csv", index=False)
            info["status"] = "DONE"
        except Exception as error:  # a failed download must not stop the control
            info["status"] = f"FAILED: {type(error).__name__}: {error}"
            tables = {}
            print(f"WARNING: new download not available ({info['status']}). Continuing with the saved file only.")
        return info, tables

    def drop_excluded_regulators(self, df_edges):
        # Regulators that stages 3 and 4 remove from the ranking by their name are taken
        # out BEFORE the walk, so they cannot draw score away from named regulators.
        regulators = df_edges['Regulator'].astype(str)
        excluded = regulators.apply(
            lambda name: any(name.startswith(prefix) for prefix in self.excluded_gene_prefixes)
            or re.fullmatch(self.invalid_gene_regex, name) is not None)
        return df_edges[~excluded].reset_index(drop=True)

    def build_network_variants(self, df_saved, refreshed_tables, refresh_info):
        # Output: {variant name: (edge table, elbow rule)}. "current" = saved file, pipeline as coded.
        without_self = df_saved[df_saved['Regulator'] != df_saved['Target']].reset_index(drop=True)
        variants = {
            "current": (df_saved, "all_nodes"),
            "elbow_on_regulators": (df_saved, "regulators_only"),
            "names_cleaned_before_walk": (self.drop_excluded_regulators(df_saved), "all_nodes"),
        }
        if len(without_self) < len(df_saved):
            variants["self_links_removed"] = (without_self, "all_nodes")
        variants["corrected"] = (self.drop_excluded_regulators(without_self), "regulators_only")
        for name, table in refreshed_tables.items():
            variants[name] = (table, "all_nodes")
        levels_name = refresh_info.get("levels_table_name", "")
        if levels_name in refreshed_tables:
            table = refreshed_tables[levels_name]
            table = table[table['Regulator'] != table['Target']]
            variants[f"{levels_name}_corrected"] = (self.drop_excluded_regulators(table), "regulators_only")
        return variants

    # ================================================================================
    # Seed genes and the pool for random genes

    def load_seeds(self, model, graph_index):
        consensus = pd.read_csv(model["consensus_path"], encoding='utf-8')
        control_require({'direction', 'consensus_genes'}.issubset(consensus.columns),
                        "The consensus CSV must have the columns direction and consensus_genes.")
        position = graph_index["position"]
        seeds = {}
        for direction in self.DIRECTIONS:
            genes = consensus[consensus['direction'] == direction]['consensus_genes'].tolist()
            genes = list(dict.fromkeys(genes))
            seeds[direction] = {
                "all": genes,
                "valid": [gene for gene in genes if gene in position],
                "not_in_network": [gene for gene in genes if gene not in position],
            }
        if model["background_gene_file"] != "none":
            background = pd.read_csv(model["background_gene_file"], dtype=str)
            control_require('gene_names' in background.columns, "The gene list must have the column gene_names.")
            pool_genes = background['gene_names'].dropna().tolist()
            pool_source = "model gene list"
        else:
            pool_genes = [str(name) for name in graph_index["names"][graph_index["in_degree"] > 0]]
            pool_source = "all target genes of the network (no model gene list given)"
        pool = set(gene for gene in pool_genes if gene in position)
        seeds_outside_pool = sorted(
            gene for direction in self.DIRECTIONS for gene in seeds[direction]["valid"] if gene not in pool)
        pool |= set(seeds_outside_pool)
        seeds["pool"] = {
            "source": pool_source,
            "genes_listed": int(len(pool_genes)),
            "genes_in_network": int(len(pool)),
            "seeds_added_to_pool": seeds_outside_pool,
            "idx": np.array(sorted(position[gene] for gene in pool), dtype=int),
        }
        return seeds

    # ================================================================================
    # The unchanged stage 2-4 code on one network file (reproduction)

    def run_stage_code(self, model, tag, network_csv):
        base = f"stage_code/{model['name']}/{tag}"
        find = self.make_stage_command(GeroRegulatorsFindGeroregulatorsCommand, f"{base}/find")
        find.gene_network = network_csv
        find.input_data_path = model["consensus_path"]
        filtering1 = self.make_stage_command(GeroRegulatorsFiltering1ForGeroregulatorsCommand, f"{base}/filtering1")
        filtering1.save_elbow_plot = self.control_publish_figure6 if tag == "current" else "False"
        filtering2 = self.make_stage_command(GeroRegulatorsFiltering2ForGeroregulatorsCommand, f"{base}/filtering2")
        filtering2.gene_network = network_csv
        filtering2.consensus_aging_genes_path = model["consensus_path"]
        filtering2.min_targets = model["min_targets"]
        filtering2.min_topo_score = model["min_topo_score"]

        G_find = find.load_network()
        seed_genes_dict = find.load_seed_genes_dict()
        G_topology = filtering2.load_network_topology()
        df_consensus = pd.read_csv(model["consensus_path"], encoding='utf-8')

        result = {}
        for direction, (seed_type, file_name) in self.DIRECTIONS.items():
            one = {"status": "NO_SEED_IN_NETWORK", "ranking": None, "elbow": None, "final": None}
            df_rank = find.rank_upstream_regulators(G_find, seed_type, seed_genes_dict[seed_type])
            if df_rank is not None:
                path_rank = find.save_upstream_regulators(df_rank, seed_type)
                elbow = filtering1.filter_one_ranking(file_name, path_rank)
                one.update(status="TOO_FEW_ROWS_FOR_ELBOW", ranking=df_rank)
                if elbow is not None:
                    final_info = filtering2.filter_one_ranking2(G_topology, df_consensus, file_name, elbow["filtered_csv"])
                    one.update(status="OK", elbow=elbow, final=pd.read_csv(final_info["filtered_csv"]),
                               final_csv=final_info["filtered_csv"])
            result[direction] = one
        return result

    # ================================================================================
    # Fast copy of the pipeline (stages 2-4 for one seed set, on index arrays)

    def score_seed_sets(self, graph_index, seed_sets):
        # Input : list of integer arrays (node positions of each seed set).
        # Output: scores (n_nodes x n_sets), equal seed weights as in stage 2.
        personalization = np.zeros((graph_index["n_nodes"], len(seed_sets)))
        for column, seed_idx in enumerate(seed_sets):
            personalization[seed_idx, column] = 1.0 / len(seed_idx)
        return control_pagerank_batch(
            graph_index["transition"], graph_index["dangling"], personalization, self.pagerank_alpha)

    def filter_scores(self, graph_index, scores, seed_idx, min_targets, min_topo_score, elbow_rule):
        # Input : scores of all nodes for one seed set.
        # Output: per regulator (rows of reg_idx) whether it is above the elbow and in the final list.
        reg_idx = graph_index["reg_idx"]
        candidate = ~graph_index["prefix_excluded"]          # stage 3: excluded prefixes leave the ranking
        candidate[seed_idx] = False                           # stage 2: seed genes leave the ranking
        if elbow_rule == "regulators_only":
            curve_mask = candidate & (graph_index["out_degree"] > 0) & (scores > 0)
        else:
            curve_mask = candidate
        curve = np.sort(scores[curve_mask])[::-1]
        coverage = graph_index["reach"][:, seed_idx].sum(axis=1)
        regulator_scores = scores[reg_idx]
        if len(curve) < 2:                                    # stage 3 skips such a ranking
            empty = np.zeros(len(reg_idx), dtype=bool)
            return {"threshold": float("nan"), "elbow_index": -1, "curve_length": int(len(curve)),
                    "above_elbow": empty, "coverage": coverage, "final": empty.copy(),
                    "final_without_elbow": empty.copy()}
        elbow_index = control_elbow_index(curve)
        threshold = curve[elbow_index]
        above_elbow = candidate[reg_idx] & (regulator_scores > threshold)          # stage 3 keeps '>'
        valid_name = ~graph_index["accession_like"][reg_idx]                       # stage 4 name rule
        final = above_elbow & valid_name & (coverage >= min_targets) & (regulator_scores > min_topo_score)
        # the same list if the elbow step were left out (shows whether the elbow decides anything)
        final_without_elbow = (candidate[reg_idx] & valid_name & (coverage >= min_targets)
                               & (regulator_scores > min_topo_score))
        return {"threshold": float(threshold), "elbow_index": int(elbow_index), "curve_length": int(len(curve)),
                "above_elbow": above_elbow, "coverage": coverage, "final": final,
                "final_without_elbow": final_without_elbow}

    def analyse_seed_genes(self, graph_index, seed_genes, min_targets, min_topo_score, elbow_rule):
        position = graph_index["position"]
        valid = [gene for gene in dict.fromkeys(seed_genes) if gene in position]
        if len(valid) == 0:
            return None
        seed_idx = np.array([position[gene] for gene in valid], dtype=int)
        scores = self.score_seed_sets(graph_index, [seed_idx])[:, 0]
        analysis = self.filter_scores(graph_index, scores, seed_idx, min_targets, min_topo_score, elbow_rule)
        analysis.update(valid_seeds=valid, seed_idx=seed_idx, scores=scores)
        return analysis

    def final_table(self, graph_index, analysis):
        # Final regulators of one analysis in the layout of the stage 4 CSV, plus direct links to the seeds.
        reg_idx = graph_index["reg_idx"]
        rows = np.where(analysis["final"])[0]
        direct = np.asarray(graph_index["adjacency"][reg_idx[rows], :][:, analysis["seed_idx"]].sum(axis=1)).ravel()
        table = pd.DataFrame({
            "Gene": [str(name) for name in graph_index["names"][reg_idx[rows]]],
            "Topological_Score": analysis["scores"][reg_idx[rows]],
            "Targets_Controlled": analysis["coverage"][rows],
            "Direct_Links_To_Seeds": direct,
        })
        return table.sort_values(by=['Topological_Score', 'Targets_Controlled'], ascending=[False, False]).reset_index(drop=True)

    def compare_fast_with_stage(self, graph_index, analysis, stage_one):
        # The fast copy must give the same scores and the same final list as the stage code.
        if analysis is None or stage_one["ranking"] is None:
            same = analysis is None and stage_one["ranking"] is None
            return {"status": "NO_SEED_IN_NETWORK" if same else "DISAGREE_ON_SEEDS", "agree": same}
        fast_scores = pd.Series(analysis["scores"], index=[str(name) for name in graph_index["names"]])
        stage_scores = stage_one["ranking"].set_index('Gene')['Topological_Score']
        stage_scores.index = stage_scores.index.astype(str)
        difference = float((stage_scores - fast_scores.reindex(stage_scores.index)).abs().max())
        fast_final = set(self.final_table(graph_index, analysis)['Gene'])
        stage_final = set(stage_one["final"]['Gene'].astype(str)) if stage_one["final"] is not None else set()
        threshold_difference = None
        if stage_one["elbow"] is not None:
            threshold_difference = abs(stage_one["elbow"]["threshold_score"] - analysis["threshold"])
        agree = bool(difference < 1e-9 and fast_final == stage_final)
        return {
            "status": "OK" if agree else "DIFFERENT",
            "agree": agree,
            "largest_score_difference": difference,
            "elbow_threshold_difference": threshold_difference,
            "only_stage_code": sorted(stage_final - fast_final),
            "only_fast_copy": sorted(fast_final - stage_final),
        }

    # ================================================================================
    # Earlier runs: does this run give the same files?

    def gene_table_status(self, same_content, largest_score_difference):
        if not same_content:
            return "DIFFERENT"
        if largest_score_difference is not None and largest_score_difference > self.SAME_SCORE_TOLERANCE:
            return "SAME_GENES_OTHER_SCORES"
        return "IDENTICAL"

    def compare_gene_tables(self, path, reproduced, extra_columns=()):
        # Input : a CSV of an earlier run (column Gene, usually Topological_Score) and the
        #         table this run computed for the same step (None when the step gave nothing).
        # Output: a status and the differences.
        if not os.path.isfile(path):
            return {"status": "BOTH_ABSENT" if reproduced is None else "FILE_NOT_FOUND", "path": path}
        saved = pd.read_csv(path)
        control_require('Gene' in saved.columns, f"{path!r} has no Gene column.")
        saved = saved.assign(Gene=saved['Gene'].astype(str))
        if reproduced is None:
            now = pd.DataFrame({'Gene': pd.Series([], dtype=str)})
        else:
            now = reproduced.assign(Gene=reproduced['Gene'].astype(str))
        saved_genes, now_genes = list(saved['Gene']), list(now['Gene'])
        first_order_difference = next(
            (row for row, (one, other) in enumerate(zip(saved_genes, now_genes)) if one != other), None)
        result = {
            "path": path, "saved_file_sha256": control_sha_file(path),
            "saved": len(saved_genes), "reproduced": len(now_genes),
            "only_in_saved_list": control_short_list(sorted(set(saved_genes) - set(now_genes))),
            "only_in_reproduced_list": control_short_list(sorted(set(now_genes) - set(saved_genes))),
            "same_order": saved_genes == now_genes,
            "first_row_with_another_order": first_order_difference,
            "largest_score_difference": None,
        }
        same_content = set(saved_genes) == set(now_genes) and len(saved_genes) == len(now_genes)
        merged = saved.merge(now, on='Gene', suffixes=('_saved', '_now'))
        if len(merged) > 0 and {'Topological_Score_saved', 'Topological_Score_now'}.issubset(merged.columns):
            result["largest_score_difference"] = float(
                (merged['Topological_Score_saved'] - merged['Topological_Score_now']).abs().max())
        for column in extra_columns:
            if {f"{column}_saved", f"{column}_now"}.issubset(merged.columns):
                same_values = bool((merged[f"{column}_saved"] == merged[f"{column}_now"]).all())
                result[f"same_{column}"] = same_values
                same_content = same_content and same_values
        result["status"] = self.gene_table_status(same_content, result["largest_score_difference"])
        return result

    def direct_link_pairs(self, model_name):
        # Output: {direction: [(regulator, seed gene), ...]} for the final regulators that the
        # stage code gave in this run, on the saved network: the links of the network figure.
        graph_index = self.graph_indexes["current"]
        position, adjacency = graph_index["position"], graph_index["adjacency"]
        pairs = {}
        for direction in self.DIRECTIONS:
            pairs[direction] = []
            final = self.stage_results[model_name][direction]["final"]
            if final is None:
                continue
            seed_names = self.seeds[model_name]["current"][direction]["valid"]
            for gene in final['Gene'].astype(str):
                below = set(adjacency[position[gene], :].indices.tolist())
                pairs[direction] += [(gene, seed) for seed in seed_names if position[seed] in below]
        return pairs

    def compare_links(self, path, pairs_now):
        if not os.path.isfile(path):
            return {"status": "BOTH_ABSENT" if len(pairs_now) == 0 else "FILE_NOT_FOUND", "path": path}
        saved = pd.read_csv(path)
        control_require({'Regulator', 'Target'}.issubset(saved.columns),
                        f"{path!r} lacks the columns Regulator and Target.")
        saved_pairs = set(zip(saved['Regulator'].astype(str), saved['Target'].astype(str)))
        now_pairs = set(pairs_now)
        return {
            "status": "IDENTICAL" if saved_pairs == now_pairs else "DIFFERENT",
            "path": path, "saved_file_sha256": control_sha_file(path),
            "saved": len(saved_pairs), "reproduced": len(now_pairs),
            "only_in_saved_file": control_short_list(sorted(f"{r}>{t}" for r, t in saved_pairs - now_pairs)),
            "only_in_reproduced": control_short_list(sorted(f"{r}>{t}" for r, t in now_pairs - saved_pairs)),
        }

    def compare_with_earlier_runs(self, model, stage, link_pairs):
        # Input : this run's stage code results (ranking, elbow list, final list per direction),
        #         the direct links of its final regulators, and the directories of the earlier
        #         runs named in the settings ("none" = not compared).
        # Output: per direction and step one status (IDENTICAL, SAME_GENES_OTHER_SCORES,
        #         DIFFERENT, FILE_NOT_FOUND, BOTH_ABSENT, NOT_COMPARED) and one verdict.
        stage3 = GeroRegulatorsFiltering1ForGeroregulatorsCommand(self.config)
        result = {"directions": {}}
        statuses = []
        for direction, (_, file_name) in self.DIRECTIONS.items():
            now = stage[direction]
            one = {step: {"status": "NOT_COMPARED"} for step in self.EARLIER_RUN_STEPS}

            # step 2 (find): the ranking of all genes, and the elbow that the stage 3
            # method gives on the SAVED ranking (gene, position, score, rows kept)
            if model["find_dir"] != "none":
                path = f"{model['find_dir']}/{file_name}.csv"
                one["ranking"] = self.compare_gene_tables(path, now["ranking"])
                if os.path.isfile(path):
                    df_clean = stage3.load_and_clean(path)
                    if len(df_clean) >= 2:
                        elbow_index = int(stage3.detect_elbow_index(df_clean))
                        threshold = float(df_clean.iloc[elbow_index]['Topological_Score'])
                        one["ranking"]["elbow_of_saved_ranking"] = {
                            "elbow_gene": str(df_clean.iloc[elbow_index]['Gene']), "elbow_index": elbow_index,
                            "threshold_score": threshold, "candidates": int(len(df_clean)),
                            "kept": int((df_clean['Topological_Score'] > threshold).sum()),
                        }

            # step 3 (filtering1): the list above the elbow
            if model["filtering1_dir"] != "none":
                reproduced = pd.read_csv(now["elbow"]["filtered_csv"]) if now["elbow"] is not None else None
                one["elbow_list"] = self.compare_gene_tables(f"{model['filtering1_dir']}/{file_name}.csv", reproduced)

            # step 4 (filtering2): the final list
            if model["final_regulator_dir"] != "none":
                one["final_list"] = self.compare_gene_tables(
                    f"{model['final_regulator_dir']}/{file_name}.csv", now["final"],
                    extra_columns=['Targets_Controlled'])

            # network export: the direct links from the final regulators to the seed genes
            if model["path_dir"] != "none":
                one["drawn_links"] = self.compare_links(f"{model['path_dir']}/{file_name}.csv", link_pairs[direction])

            result["directions"][direction] = one
            statuses += [one[step]["status"] for step in self.EARLIER_RUN_STEPS]

        compared = [status for status in statuses if status != "NOT_COMPARED"]
        if len(compared) == 0:
            result["verdict"] = "NOT_COMPARED"
        elif any(status in ["DIFFERENT", "SAME_GENES_OTHER_SCORES"] for status in compared):
            result["verdict"] = "DIFFERENCES_FOUND"
        elif any(status == "FILE_NOT_FOUND" for status in compared):
            result["verdict"] = "FILES_MISSING"
        else:
            result["verdict"] = "ALL_IDENTICAL"
        result["steps_compared"] = len(compared)
        result["steps_not_compared"] = len(statuses) - len(compared)
        return result

    # ================================================================================
    # Random gene sets

    def build_strata(self, graph_index, seed_idx, pool_idx):
        # Groups of pool genes with a similar number of regulators, and how many genes to
        # draw from each so that a random set resembles the real seed genes in this respect.
        # The pool genes are ordered by their number of regulators; neighbouring counts are
        # merged until a group holds at least control_matched_min_group_size genes, and an
        # incomplete last group joins the group before it (degree-binned sampling as in
        # Rosenthal et al. 2021, who used at least 10 genes per bin).
        degree = graph_index["in_degree"][pool_idx]
        groups, members, low = [], [], None
        for value in np.unique(degree):
            low = int(value) if low is None else low
            members.append(pool_idx[degree == value])
            if sum(len(part) for part in members) >= self.control_matched_min_group_size:
                groups.append({"regulators_from": low, "regulators_to": int(value), "members": np.concatenate(members)})
                members, low = [], None
        if len(members) > 0:
            rest = np.concatenate(members)
            if len(groups) > 0:
                groups[-1]["members"] = np.concatenate([groups[-1]["members"], rest])
                groups[-1]["regulators_to"] = int(degree.max())
            else:
                groups.append({"regulators_from": low, "regulators_to": int(degree.max()), "members": rest})
        strata = []
        for group in groups:
            need = int(np.isin(seed_idx, group["members"]).sum())
            if need > 0:
                strata.append(dict(group, need=need))
        control_require(sum(one["need"] for one in strata) == len(seed_idx),
                        "Every seed gene must be part of the pool that the random genes are drawn from.")
        return strata

    def draw_seed_set(self, rng, rule, pool_idx, n_seeds, strata):
        if rule == "uniform":
            return rng.choice(pool_idx, size=n_seeds, replace=False)
        return np.concatenate([rng.choice(one["members"], size=one["need"], replace=False) for one in strata])

    def random_rule_core(self, graph_index, analysis, pool_idx, strata, min_targets, min_topo_score,
                         elbow_rule, rule, rng_key):
        # Input : the analysis of the real seed genes on this network, the pool of genes to draw
        #         from, ONE drawing rule, and the numbers that start the random generator.
        # Output: per regulator (rows of reg_idx), how the real score compares with the random
        #         gene sets of this rule. Small arrays only, so it can come back from a worker.
        reg_idx = graph_index["reg_idx"]
        seed_idx = analysis["seed_idx"]
        n_sets = self.control_n_random_sets
        observed = analysis["scores"][reg_idx]
        rng = np.random.default_rng([int(value) for value in rng_key])
        null_scores = np.empty((n_sets, len(reg_idx)))
        is_seed = np.zeros((n_sets, len(reg_idx)), dtype=bool)
        passed = np.zeros(len(reg_idx))
        returned = np.zeros(n_sets, dtype=int)
        list_size = np.zeros(n_sets, dtype=int)
        overlap = np.zeros(n_sets, dtype=int)
        first_sets = []
        for start in range(0, n_sets, self.control_batch_size):
            stop = min(start + self.control_batch_size, n_sets)
            seed_sets = [self.draw_seed_set(rng, rule, pool_idx, len(seed_idx), strata) for _ in range(start, stop)]
            if start == 0:
                first_sets = [sorted(str(name) for name in graph_index["names"][one]) for one in seed_sets[:3]]
            scores = self.score_seed_sets(graph_index, seed_sets)
            for column, random_idx in enumerate(seed_sets):
                filtered = self.filter_scores(
                    graph_index, scores[:, column], random_idx, min_targets, min_topo_score, elbow_rule)
                row = start + column
                null_scores[row] = scores[reg_idx, column]
                is_seed[row] = np.isin(reg_idx, random_idx)
                passed += filtered["final"]
                returned[row] = int((filtered["final"] & analysis["final"]).sum())
                list_size[row] = int(filtered["final"].sum())
                overlap[row] = int(np.isin(random_idx, seed_idx).sum())
        usable_mask = ~is_seed                                   # a regulator drawn as a seed cannot be ranked
        usable = usable_mask.sum(axis=0)
        at_least = ((null_scores >= observed[None, :]) & usable_mask).sum(axis=0)
        masked = np.where(usable_mask, null_scores, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median = np.nanmedian(masked, axis=0)
            percentile_95 = np.nanpercentile(masked, 95, axis=0)
        return {
            "rule": rule,
            "share_at_least_as_high": (1.0 + at_least) / (1.0 + usable),
            "usable_sets": usable,
            "sets_at_least_as_high": at_least,
            "random_median": median,
            "random_95th_percentile": percentile_95,
            "pass_share": passed / np.maximum(usable, 1),
            "current_final_regulators_returned_mean": float(returned.mean()),
            "current_final_regulators_returned_5th_percentile": float(np.percentile(returned, 5)),
            "current_final_regulators_returned_95th_percentile": float(np.percentile(returned, 95)),
            "final_list_size_mean": float(list_size.mean()),
            "real_seed_genes_in_a_random_set_mean": float(overlap.mean()),
            "first_three_sets_sha256": control_sha_names(first_sets),
        }

    def assemble_control(self, graph_index, analysis, pool_idx, strata, rule_results):
        # Input : the per-rule results of random_rule_core for one network and direction.
        # Output: one dict with the adjustment for the number of regulators tested. The
        #         regulators tested ("family") are those that can enter the final list: not a
        #         seed gene of this list and not excluded by their name.
        reg_idx = graph_index["reg_idx"]
        seed_idx = analysis["seed_idx"]
        name_excluded = graph_index["prefix_excluded"][reg_idx] | graph_index["accession_like"][reg_idx]
        family = (~name_excluded) & (~np.isin(reg_idx, seed_idx))
        result = {
            "n_random_sets": self.control_n_random_sets,
            "seeds_in_network": int(len(seed_idx)),
            "pool_size": int(len(pool_idx)),
            "family_size": int(family.sum()),
            "family": family,
            "matched_groups": [
                {"regulators_from": one["regulators_from"], "regulators_to": one["regulators_to"],
                 "genes_in_pool": int(len(one["members"])), "genes_drawn": int(one["need"])} for one in strata],
            "rules": {},
        }
        for one in rule_results:
            adjusted = np.full(len(reg_idx), np.nan)
            adjusted[family] = control_benjamini_hochberg(one["share_at_least_as_high"][family])
            result["rules"][one["rule"]] = dict(one, adjusted_share=adjusted)
        return result

    def run_random_control(self, graph_index, analysis, pool_idx, min_targets, min_topo_score, elbow_rule, seed_key):
        # All drawing rules for one network and direction, in this process (used by the self-test).
        strata = self.build_strata(graph_index, analysis["seed_idx"], pool_idx)
        rule_results = [
            self.random_rule_core(
                graph_index, analysis, pool_idx, strata, min_targets, min_topo_score, elbow_rule, rule,
                [self.control_random_seed] + [int(value) for value in seed_key] + [rule_number])
            for rule_number, rule in enumerate(self.DRAW_RULES)]
        return self.assemble_control(graph_index, analysis, pool_idx, strata, rule_results)

    def random_rule_task(self, model_name, network, direction, rule):
        # One unit of work for run_tasks: one model, network, direction and drawing rule.
        model = self.model_by_name[model_name]
        network_number = list(self.NETWORKS_FOR_RANDOM_SETS).index(network)
        direction_number = list(self.DIRECTIONS).index(direction)
        rule_number = self.DRAW_RULES.index(rule)
        return self.random_rule_core(
            self.graph_indexes[network], self.observed[model_name][network][direction],
            self.seeds[model_name][network]["pool"]["idx"], self.strata[model_name][network][direction],
            model["min_targets"], model["min_topo_score"], self.NETWORKS_FOR_RANDOM_SETS[network], rule,
            [self.control_random_seed, model["position"], network_number, direction_number, rule_number])

    def run_tasks(self, method_name, argument_list):
        # Runs self.<method_name>(*arguments) for every entry of argument_list, in this process
        # (control_n_workers "1") or in worker processes forked from this one. Every task starts
        # its own random generator from numbers in its arguments, so the results are the same
        # for any number of workers.
        global CONTROL_ACTIVE_COMMAND
        n_workers = min(self.control_n_workers, len(argument_list))
        if n_workers > 1 and "fork" not in multiprocessing.get_all_start_methods():
            print("NOTE: worker processes need the 'fork' start method; running in one process.")
            n_workers = 1
        if n_workers <= 1:
            return [getattr(self, method_name)(*arguments) for arguments in argument_list]
        CONTROL_ACTIVE_COMMAND = self
        try:
            pool = multiprocessing.get_context("fork").Pool(processes=n_workers)
        except (OSError, ImportError) as error:
            # e.g. a container without shared memory for process locks: same results, one process
            print(f"NOTE: worker processes cannot be started here ({type(error).__name__}: {error}); "
                  "running in one process.")
            CONTROL_ACTIVE_COMMAND = None
            self.worker_processes_used = "False"
            return [getattr(self, method_name)(*arguments) for arguments in argument_list]
        try:
            with pool:
                self.worker_processes_used = "True"
                return pool.map(control_call_method, [(method_name, arguments) for arguments in argument_list], chunksize=1)
        finally:
            CONTROL_ACTIVE_COMMAND = None

    def control_table(self, graph_index, analysis, control):
        # One row per regulator of the network: the real analysis next to the random sets.
        reg_idx = graph_index["reg_idx"]
        direct = np.asarray(graph_index["adjacency"][reg_idx, :][:, analysis["seed_idx"]].sum(axis=1)).ravel()
        table = pd.DataFrame({
            "Gene": [str(name) for name in graph_index["names"][reg_idx]],
            "targets_in_network": graph_index["out_degree"][reg_idx],
            "regulators_above_it": graph_index["in_degree"][reg_idx],
            "Topological_Score": analysis["scores"][reg_idx],
            "Targets_Controlled": analysis["coverage"],
            "Direct_Links_To_Seeds": direct,
            "is_seed_gene": np.isin(reg_idx, analysis["seed_idx"]),
            "name_excluded": graph_index["prefix_excluded"][reg_idx] | graph_index["accession_like"][reg_idx],
            "tested": control["family"],
            "above_elbow": analysis["above_elbow"],
            "final": analysis["final"],
            "final_without_elbow_step": analysis["final_without_elbow"],
        })
        for rule in self.DRAW_RULES:
            one = control["rules"][rule]
            table[f"random_median_{rule}"] = one["random_median"]
            table[f"random_95th_percentile_{rule}"] = one["random_95th_percentile"]
            table[f"sets_at_least_as_high_{rule}"] = one["sets_at_least_as_high"]
            table[f"usable_sets_{rule}"] = one["usable_sets"]
            table[f"share_at_least_as_high_{rule}"] = one["share_at_least_as_high"]
            table[f"adjusted_share_{rule}"] = one["adjusted_share"]
            table[f"passes_final_filter_share_{rule}"] = one["pass_share"]
            # before / after the adjustment for the number of regulators tested
            table[f"share_at_most_threshold_{rule}"] = one["share_at_least_as_high"] <= self.control_q_threshold
            table[f"above_random_{rule}"] = one["adjusted_share"] <= self.control_q_threshold
        return table.sort_values(by=['Topological_Score', 'Gene'], ascending=[False, True]).reset_index(drop=True)

    # ================================================================================
    # Rewired networks: the REAL seed genes on networks whose links were switched

    def prepare_rewired_networks(self):
        # Output: the links of the saved network as index arrays, and one start vector per
        # model and direction (equal weight on its seed genes, as in stage 2).
        graph_index = self.graph_indexes["current"]
        position = graph_index["position"]
        sources, targets, weights = [], [], []
        for regulator, target, weight in graph_index["G"].edges(data='Weight'):
            sources.append(position[regulator])
            targets.append(position[target])
            weights.append(float(weight))
        columns, vectors = [], []
        for model in self.settings["models"]:
            for direction in self.DIRECTIONS:
                analysis = self.observed[model["name"]]["current"][direction]
                if analysis is None:
                    continue
                vector = np.zeros(graph_index["n_nodes"])
                vector[analysis["seed_idx"]] = 1.0 / len(analysis["seed_idx"])
                columns.append((model["name"], direction))
                vectors.append(vector)
        personalization = np.array(vectors).T if len(vectors) > 0 else np.zeros((graph_index["n_nodes"], 0))
        return {
            "sources": np.array(sources, dtype=np.int64), "targets": np.array(targets, dtype=np.int64),
            "weights": np.array(weights, dtype=float), "columns": columns, "personalization": personalization,
            "n_attempts": int(self.control_rewire_switches_per_link * len(sources)),
            "link_keys": np.array(sources, dtype=np.int64) * graph_index["n_nodes"] + np.array(targets, dtype=np.int64),
        }

    def rewired_scores(self, targets):
        # Input : the target of every link (the regulators stay as they are).
        # Output: scores (regulators x columns of the setup) on that network, by the same walk.
        setup = self.rewired_setup
        graph_index = self.graph_indexes["current"]
        n_nodes = graph_index["n_nodes"]
        adjacency = sp.csr_matrix((setup["weights"], (setup["sources"], targets)), shape=(n_nodes, n_nodes))
        in_strength = np.asarray(adjacency.sum(axis=0)).ravel()
        scale = np.zeros(n_nodes)
        scale[in_strength != 0] = 1.0 / in_strength[in_strength != 0]
        transition = (adjacency @ sp.diags(scale)).tocsr()
        scores = control_pagerank_batch(transition, in_strength == 0, setup["personalization"], self.pagerank_alpha)
        return scores[graph_index["reg_idx"], :]

    def rewired_chunk_task(self, chunk_index, n_networks):
        # One unit of work for run_tasks: n_networks rewired networks, each started from the
        # saved network. Output: the regulator scores on each of them.
        setup = self.rewired_setup
        graph_index = self.graph_indexes["current"]
        n_nodes = graph_index["n_nodes"]
        rng = np.random.default_rng([self.control_random_seed, self.REWIRED_STREAM, int(chunk_index)])
        scores = np.empty((n_networks, len(graph_index["reg_idx"]), len(setup["columns"])))
        kept = np.empty(n_networks)
        switched = np.empty(n_networks, dtype=int)
        first_sha = ""
        for number in range(n_networks):
            new_targets, done = control_switch_links(
                setup["sources"], setup["targets"], n_nodes, setup["n_attempts"], rng)
            scores[number] = self.rewired_scores(new_targets)
            kept[number] = float(np.isin(setup["sources"] * n_nodes + new_targets, setup["link_keys"]).mean())
            switched[number] = done
            if number == 0:
                first_sha = control_sha_names(sorted((setup["sources"] * n_nodes + new_targets).tolist()))
        return {"scores": scores, "links_also_in_saved_network_share": kept, "switches_done": switched,
                "first_network_sha256": first_sha}

    def run_rewired_networks(self):
        # Input : the analyses of the real seed genes on the saved network (all models).
        # Output: info (dict) and, per model and direction, how each regulator's real score
        #         compares with its scores on the rewired networks.
        n_networks = self.control_n_rewired_networks
        info = {"requested": n_networks, "status": "SKIPPED"}
        results = {}
        if n_networks == 0:
            return info, results
        self.rewired_setup = self.prepare_rewired_networks()
        setup = self.rewired_setup
        if len(setup["columns"]) == 0:
            return info, results
        graph_index = self.graph_indexes["current"]
        reg_idx = graph_index["reg_idx"]

        # the unswitched network through the same function must give the scores of the main analysis
        reference = self.rewired_scores(setup["targets"])
        for column, (model_name, direction) in enumerate(setup["columns"]):
            observed = self.observed[model_name]["current"][direction]["scores"][reg_idx]
            control_require(float(np.abs(reference[:, column] - observed).max()) < 1e-12,
                            "The rewired-network function does not reproduce the scores on the saved network.")

        size = self.REWIRED_CHUNK_SIZE
        tasks = [(index, min(size, n_networks - start)) for index, start in enumerate(range(0, n_networks, size))]
        parts = self.run_tasks("rewired_chunk_task", tasks)
        scores = np.concatenate([part["scores"] for part in parts], axis=0)
        kept = np.concatenate([part["links_also_in_saved_network_share"] for part in parts])
        switched = np.concatenate([part["switches_done"] for part in parts])

        for column, (model_name, direction) in enumerate(setup["columns"]):
            observed = self.observed[model_name]["current"][direction]["scores"][reg_idx]
            null = scores[:, :, column]
            at_least = (null >= observed[None, :]).sum(axis=0)
            share = (1.0 + at_least) / (1.0 + n_networks)
            family = self.control_results[model_name]["current"][direction]["family"]
            adjusted = np.full(len(reg_idx), np.nan)
            adjusted[family] = control_benjamini_hochberg(share[family])
            results.setdefault(model_name, {})[direction] = {
                "share_at_least_as_high": share, "adjusted_share": adjusted, "sets_at_least_as_high": at_least,
                "random_median": np.median(null, axis=0), "random_95th_percentile": np.percentile(null, 95, axis=0),
            }
        info.update(
            status="DONE", n_networks=int(n_networks), links=int(len(setup["sources"])),
            switch_attempts_per_network=setup["n_attempts"], switches_done_mean=float(switched.mean()),
            links_also_in_saved_network_share_mean=float(kept.mean()),
            links_also_in_saved_network_share_max=float(kept.max()),
            first_network_sha256=parts[0]["first_network_sha256"])
        return info, results

    def add_rewired_columns(self):
        # The rewired-network results as further columns of the tables of the saved network.
        names = [str(name) for name in self.graph_indexes["current"]["names"][self.graph_indexes["current"]["reg_idx"]]]
        for model_name, by_direction in self.rewired_results.items():
            for direction, one in by_direction.items():
                table = self.control_tables[model_name]["current"][direction]
                for column, key in [("random_median_rewired", "random_median"),
                                    ("random_95th_percentile_rewired", "random_95th_percentile"),
                                    ("sets_at_least_as_high_rewired", "sets_at_least_as_high"),
                                    ("share_at_least_as_high_rewired", "share_at_least_as_high"),
                                    ("adjusted_share_rewired", "adjusted_share")]:
                    table[column] = table['Gene'].map(dict(zip(names, one[key])))
                table["share_at_most_threshold_rewired"] = table["share_at_least_as_high_rewired"] <= self.control_q_threshold
                table["above_random_rewired"] = table["adjusted_share_rewired"] <= self.control_q_threshold

    # ================================================================================
    # The mark (*) and the tables laid out for the manuscript

    def add_marks(self):
        # mark = "*" for a tested regulator whose adjusted share under the primary drawing
        # rule is at or below control_q_threshold. also_above_random_in lists every check
        # (matched / uniform / rewired) in which the regulator is above random after adjustment.
        for by_network in self.control_tables.values():
            for by_direction in by_network.values():
                for table in by_direction.values():
                    marked = table['tested'] & table[f"above_random_{self.control_primary_rule}"]
                    table['mark'] = np.where(marked, "*", "")
                    checks = [rule for rule in self.DRAW_RULES + ["rewired"] if f"above_random_{rule}" in table.columns]
                    table['above_random_in'] = [
                        ";".join(rule for rule in checks if bool(row[f"above_random_{rule}"]) and bool(row['tested']))
                        for _, row in table.iterrows()]
        # A stricter view, reported next to the mark: the probabilities of the primary rule
        # adjusted over ALL lists of the saved network together (every model and direction).
        primary = self.control_primary_rule
        pieces = [(table, table['tested'].to_numpy())
                  for by_network in self.control_tables.values() for table in by_network.get("current", {}).values()]
        if len(pieces) > 0:
            pooled = control_benjamini_hochberg(np.concatenate(
                [table[f"share_at_least_as_high_{primary}"].to_numpy()[tested] for table, tested in pieces]))
            start = 0
            for table, tested in pieces:
                values = np.full(len(table), np.nan)
                values[tested] = pooled[start:start + int(tested.sum())]
                start += int(tested.sum())
                table[f"adjusted_share_{primary}_all_lists"] = values
                table['mark_holds_over_all_lists'] = (table['mark'] == "*") & (values <= self.control_q_threshold)

    def display_symbol(self, gene):
        return self.control_display_symbols.get(str(gene), str(gene))

    def direct_links_table(self):
        # One row per direct link from a final regulator to a seed gene of the same list
        # (saved network): the links of the network figure, with the mark of the regulator.
        level = {}
        if 'dorothea_level' in self.df_network.columns:
            level = {(str(regulator), str(target)): str(value) for regulator, target, value in zip(
                self.df_network['Regulator'], self.df_network['Target'], self.df_network['dorothea_level'])}
        rows = []
        for model in self.settings["models"]:
            name = model["name"]
            for direction, pairs in self.link_pairs[name].items():
                table = self.control_tables[name]["current"].get(direction)
                marks = dict(zip(table['Gene'], table['mark'])) if table is not None else {}
                for regulator, target in pairs:
                    rows.append({
                        "Cell_type": name, "Target_direction": direction, "Regulator": regulator,
                        "Regulator_display_symbol": self.display_symbol(regulator), "Target": target,
                        "Target_display_symbol": self.display_symbol(target),
                        "dorothea_level": level.get((regulator, target), ""), "Regulator_mark": marks.get(regulator, ""),
                    })
        return pd.DataFrame(rows, columns=[
            "Cell_type", "Target_direction", "Regulator", "Regulator_display_symbol", "Target",
            "Target_display_symbol", "dorothea_level", "Regulator_mark"])

    def publication_table(self):
        # All regulators of the saved network, for every model and direction, in the layout of
        # a supplementary table. Regulators that were not tested carry no probabilities.
        primary = self.control_primary_rule
        other = [rule for rule in self.DRAW_RULES if rule != primary][0]
        frames = []
        for model in self.settings["models"]:
            for direction, table in self.control_tables[model["name"]]["current"].items():
                tested = table['tested'].to_numpy()
                reason = np.where(tested, "yes", np.where(table['is_seed_gene'], "no: target gene of this list",
                                                          "no: name excluded"))

                def tested_only(column):
                    if column not in table.columns:
                        return np.full(len(table), np.nan)
                    return np.where(tested, table[column].to_numpy(dtype=float), np.nan)

                frame = pd.DataFrame({
                    "Cell_type": model["name"],
                    "Target_direction": direction,
                    "Regulator": table['Gene'],
                    "Display_symbol": [self.display_symbol(gene) for gene in table['Gene']],
                    "Targets_in_network": table['targets_in_network'],
                    "Observed_score": table['Topological_Score'],
                    "Target_genes_within_reach": table['Targets_Controlled'],
                    "Direct_links_to_target_genes": table['Direct_Links_To_Seeds'],
                    "In_final_list": np.where(table['final'], "yes", "no"),
                    "Drawn_in_network": np.where(table['final'] & (table['Direct_Links_To_Seeds'] > 0), "yes", "no"),
                    "Tested": reason,
                    f"Random_median_{primary}": tested_only(f"random_median_{primary}"),
                    f"Random_95th_percentile_{primary}": tested_only(f"random_95th_percentile_{primary}"),
                    f"Sets_at_least_as_high_{primary}": tested_only(f"sets_at_least_as_high_{primary}"),
                    f"Usable_sets_{primary}": tested_only(f"usable_sets_{primary}"),
                    f"Empirical_P_{primary}": tested_only(f"share_at_least_as_high_{primary}"),
                    f"Adjusted_P_{primary}": tested_only(f"adjusted_share_{primary}"),
                    "Mark": table['mark'],
                    f"Adjusted_P_{primary}_all_lists": tested_only(f"adjusted_share_{primary}_all_lists"),
                    f"Empirical_P_{other}": tested_only(f"share_at_least_as_high_{other}"),
                    f"Adjusted_P_{other}": tested_only(f"adjusted_share_{other}"),
                    "Empirical_P_rewired": tested_only("share_at_least_as_high_rewired"),
                    "Adjusted_P_rewired": tested_only("adjusted_share_rewired"),
                    f"Filter_pass_share_{primary}": tested_only(f"passes_final_filter_share_{primary}"),
                    f"Filter_pass_share_{other}": tested_only(f"passes_final_filter_share_{other}"),
                    "Above_random_in": table['above_random_in'],
                })
                frame = frame.sort_values(
                    by=[f"Adjusted_P_{primary}", "Observed_score", "Regulator"], ascending=[True, False, True],
                    na_position='last')
                frames.append(frame)
        if len(frames) == 0:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def figure_marks_table(self, publication, links):
        # The final regulators only (the ones a network figure can show), with their mark and
        # the seed genes they are linked to directly.
        if len(publication) == 0:
            return publication
        final = publication[publication['In_final_list'] == "yes"].copy()
        targets = {}
        for _, row in links.iterrows():
            targets.setdefault((row['Cell_type'], row['Target_direction'], row['Regulator']), []).append(
                row['Target_display_symbol'])
        final['Direct_link_targets'] = [
            ";".join(targets.get((cell, direction, regulator), []))
            for cell, direction, regulator in zip(final['Cell_type'], final['Target_direction'], final['Regulator'])]
        return final.reset_index(drop=True)

    # ================================================================================
    # Final lists and drawn links under each correction

    def run_variants(self, model, seed_genes):
        rows = []
        current_final = {}
        for name, (_, elbow_rule) in self.network_variants.items():
            graph_index = self.graph_indexes[name]
            for direction in self.DIRECTIONS:
                analysis = self.analyse_seed_genes(
                    graph_index, seed_genes[direction], model["min_targets"], model["min_topo_score"], elbow_rule)
                if analysis is None:
                    genes, drawn_regulators, drawn_links, n_valid, threshold, above_elbow = [], 0, 0, 0, float("nan"), 0
                else:
                    final = self.final_table(graph_index, analysis)
                    genes = list(final['Gene'])
                    drawn = final[final['Direct_Links_To_Seeds'] > 0]
                    drawn_regulators, drawn_links = int(len(drawn)), int(drawn['Direct_Links_To_Seeds'].sum())
                    n_valid, threshold = len(analysis["valid_seeds"]), analysis["threshold"]
                    above_elbow = int(analysis["above_elbow"].sum())
                if name == "current":
                    current_final[direction] = set(genes)
                rows.append({
                    "model": model["name"], "variant": name, "direction": direction, "elbow_rule": elbow_rule,
                    "network_links": graph_index["n_links"], "network_regulators": int(len(graph_index["reg_idx"])),
                    "seeds_in_network": n_valid, "elbow_threshold": threshold, "above_elbow": above_elbow,
                    "final_regulators": len(genes),
                    "added_vs_current": ";".join(sorted(set(genes) - current_final[direction])),
                    "removed_vs_current": ";".join(sorted(current_final[direction] - set(genes))),
                    "drawn_regulators": drawn_regulators, "drawn_links": drawn_links,
                    "final_list": ";".join(genes),
                })
        return pd.DataFrame(rows)

    def above_random_rows(self, model, control_tables):
        # The current final lists reduced to the regulators that exceed random gene sets,
        # before and after the adjustment, as further variant rows per direction.
        rows = []
        for direction, table in control_tables.items():
            final = table[table['final']]
            for rule in self.DRAW_RULES:
                for label, column in [("unadjusted", f"share_at_most_threshold_{rule}"), ("adjusted", f"above_random_{rule}")]:
                    kept = final[final[column]]
                    drawn = kept[kept['Direct_Links_To_Seeds'] > 0]
                    rows.append({
                        "model": model["name"], "variant": f"current_above_random_{rule}_{label}", "direction": direction,
                        "elbow_rule": "all_nodes", "network_links": self.graph_indexes["current"]["n_links"],
                        "network_regulators": int(len(self.graph_indexes["current"]["reg_idx"])),
                        "seeds_in_network": None, "elbow_threshold": None, "above_elbow": None,
                        "final_regulators": int(len(kept)), "added_vs_current": "",
                        "removed_vs_current": ";".join(sorted(set(final['Gene']) - set(kept['Gene']))),
                        "drawn_regulators": int(len(drawn)), "drawn_links": int(drawn['Direct_Links_To_Seeds'].sum()),
                        "final_list": ";".join(kept['Gene']),
                    })
        return pd.DataFrame(rows)

    # ================================================================================
    # Data-free checks of the new functions (run at the start of every run)

    def self_test_task(self, number):
        return float(np.random.default_rng([self.control_random_seed, int(number)]).random())

    def self_test(self):
        checks = []

        def check(name, condition):
            control_require(bool(condition), f"Self-test failed: {name}")
            checks.append(name)

        # Toy network: H is above all 30 genes, S above 5 of them, M above 7 and itself,
        # U above S, and one accession-named copy of S.
        rows = [("H", f"T{i}") for i in range(1, 31)] + [("S", f"T{i}") for i in range(1, 6)]
        rows += [("M", f"T{i}") for i in range(6, 13)] + [("M", "M"), ("U", "S"), ("H", "M")]
        rows += [("A0A000TEST1", f"T{i}") for i in range(1, 6)]
        df_toy = pd.DataFrame(rows, columns=['Regulator', 'Target'])
        df_toy['Weight'] = 1.0
        df_toy['dorothea_level'] = 'A'
        G = self.graph_from_edges(df_toy)
        index = self.build_graph_index(G)
        position = index["position"]

        # 1. the batch PageRank equals the networkx call of stage 2
        seed_lists = [["T1", "T2", "T3", "T4", "T5"], ["T7", "T20", "T30"], ["T6", "S"]]
        seed_sets = [np.array([position[gene] for gene in genes]) for genes in seed_lists]
        fast = self.score_seed_sets(index, seed_sets)
        largest = 0.0
        for column, genes in enumerate(seed_lists):
            personalization = {node: (1.0 if node in genes else 0.0) for node in G.nodes}
            reference = nx.pagerank(
                G.reverse(copy=True), alpha=self.pagerank_alpha, personalization=personalization, weight='Weight')
            largest = max(largest, max(abs(reference[node] - fast[position[node], column]) for node in G.nodes))
        check("batch_pagerank_equals_networkx", largest < 1e-12)

        # 2. the elbow copy equals the stage 3 method
        stage3 = GeroRegulatorsFiltering1ForGeroregulatorsCommand(self.config)
        rng = np.random.default_rng(7)
        same = True
        for _ in range(25):
            positive = rng.random(int(rng.integers(2, 40))) ** 3
            scores = np.sort(np.concatenate([positive, np.zeros(int(rng.integers(0, 200)))]))[::-1]
            frame = pd.DataFrame({'Gene': [f"g{i}" for i in range(len(scores))], 'Topological_Score': scores})
            same = same and int(stage3.detect_elbow_index(frame)) == control_elbow_index(scores)
        check("elbow_copy_equals_stage_3", same)

        # 3. the coverage count equals the stage 4 method
        stage4 = GeroRegulatorsFiltering2ForGeroregulatorsCommand(self.config)
        seeds = ["T1", "T2", "T6", "T7", "T30", "not_in_network"]
        regulators = [str(name) for name in index["names"][index["reg_idx"]]]
        G_topology = nx.from_pandas_edgelist(df_toy, source='Regulator', target='Target', create_using=nx.DiGraph())
        by_stage = stage4.count_targets_controlled(G_topology, pd.DataFrame({'Gene': regulators}), seeds)
        seed_idx = np.array([position[gene] for gene in seeds if gene in position])
        by_copy = index["reach"][:, seed_idx].sum(axis=1)
        check("coverage_copy_equals_stage_4", [int(value) for value in by_stage] == [int(value) for value in by_copy])

        # 4. adjusted shares
        check("adjusted_shares",
              np.allclose(control_benjamini_hochberg([0.01, 0.02, 0.03, 0.04]), 0.04)
              and np.allclose(control_benjamini_hochberg([0.5, 0.001]), [0.5, 0.002]))

        # 5. stage 1 drops a link that carries several levels; the corrected table keeps it once
        raw = pd.DataFrame({
            'source_genesymbol': ["H", "H", "S", "S", "U", None],
            'target_genesymbol': ["T1", "T2", "T1", "T1", "S", "T3"],
            'dorothea_level': ["A", "A;D", "B;D", "A", "D", "A"],
        })
        stage1 = GeroRegulatorsGeneNetworkConstructionCommand(self.config)
        stage1.confidence_levels = ["A", "B", "C"]
        as_coded = stage1.build_edge_table(raw)
        corrected = control_edge_table(raw, ["A", "B", "C"], self.edge_weight)
        level_of_s = corrected[(corrected['Regulator'] == "S") & (corrected['Target'] == "T1")]['dorothea_level'].tolist()
        check("stage_1_filter_drops_links_with_several_levels",
              len(as_coded) == 2 and len(corrected) == 3 and level_of_s == ["A"])

        # 6. a regulator above everything is not above random; a regulator above the seed genes is
        pool_idx = np.array(sorted(position[f"T{i}"] for i in range(1, 31)))
        analysis = self.analyse_seed_genes(index, ["T1", "T2", "T3", "T4", "T5"], 3, 0.0, "all_nodes")
        saved_values = (self.control_n_random_sets, self.control_batch_size, self.control_matched_min_group_size)
        try:
            self.control_n_random_sets, self.control_batch_size, self.control_matched_min_group_size = 300, 100, 10
            control = self.run_random_control(index, analysis, pool_idx, 3, 0.0, "all_nodes", [0, 0, 0])
            strata = self.build_strata(index, analysis["seed_idx"], pool_idx)
        finally:
            self.control_n_random_sets, self.control_batch_size, self.control_matched_min_group_size = saved_values
        table = self.control_table(index, analysis, control).set_index('Gene')
        check("regulator_of_the_seed_genes_is_above_random", table.loc["S", "share_at_least_as_high_uniform"] < 0.05)
        check("regulator_of_everything_is_not_above_random", table.loc["H", "share_at_least_as_high_uniform"] > 0.5)

        # 7. the matched drawing: the five seed genes have 3 regulators each; their group is
        #    the 12 genes with 2 or 3 regulators; five distinct genes of that group are drawn
        drawn = self.draw_seed_set(np.random.default_rng(1), "matched", pool_idx, 5, strata)
        group_members = set(strata[0]["members"].tolist()) if len(strata) == 1 else set()
        check("matched_groups", len(strata) == 1 and strata[0]["need"] == 5 and len(group_members) == 12
              and strata[0]["regulators_from"] == 2 and strata[0]["regulators_to"] == 3)
        check("matched_draw", len(drawn) == 5 and len(set(drawn.tolist())) == 5 and set(drawn.tolist()) <= group_members)

        # 8. switching links keeps every regulator's number of targets and every gene's number
        #    of regulators, repeats no link, makes no gene its own target, and changes links
        sources = np.array([position[regulator] for regulator, _ in G.edges()], dtype=np.int64)
        targets = np.array([position[target] for _, target in G.edges()], dtype=np.int64)
        switched, n_done = control_switch_links(
            sources, targets, index["n_nodes"], 20 * len(sources), np.random.default_rng(3))
        pairs = set(zip(sources.tolist(), switched.tolist()))
        check("switched_links_keep_the_counts",
              sorted(switched.tolist()) == sorted(targets.tolist()) and len(pairs) == len(sources)
              and sum(1 for source, target in pairs if source == target) == 1
              and n_done > 0 and bool((switched != targets).any()))

        # 9. the rewired-network function on the unswitched network equals the main scores
        kept_attributes = {key: getattr(self, key) for key in ["graph_indexes", "rewired_setup"] if hasattr(self, key)}
        try:
            vector = np.zeros(index["n_nodes"])
            vector[analysis["seed_idx"]] = 1.0 / len(analysis["seed_idx"])
            self.graph_indexes = {"current": index}
            self.rewired_setup = {
                "sources": sources, "targets": targets, "weights": np.ones(len(sources)), "columns": [("toy", "up")],
                "personalization": vector[:, None], "n_attempts": 0}
            difference = float(np.abs(self.rewired_scores(targets)[:, 0] - analysis["scores"][index["reg_idx"]]).max())
        finally:
            for key in ["graph_indexes", "rewired_setup"]:
                if key in kept_attributes:
                    setattr(self, key, kept_attributes[key])
                elif hasattr(self, key):
                    delattr(self, key)
        check("rewired_function_equals_main_scores", difference < 1e-12)

        # 11. renaming: an accession-named copy of S becomes S (its five links fall together
        #     with those of S), an alias renames T30, every other link stays as it is
        df_renamed, renaming = control_rename_network(df_toy, {"A0A000TEST1": "S", "T30": "Tx", "ABSENT": "Zz"})
        pairs_before = set(zip(df_toy['Regulator'], df_toy['Target']))
        pairs_after = set(zip(df_renamed['Regulator'], df_renamed['Target']))
        expected = {("S" if source == "A0A000TEST1" else source, "Tx" if target == "T30" else target)
                    for source, target in pairs_before}
        check("renaming_keeps_every_link_once",
              pairs_after == expected and len(df_renamed) == len(expected)
              and renaming["names_changed"] == 2 and renaming["rows_that_fell_together"] == 5
              and renaming["new_names_that_were_already_a_node"] == ["S"]
              and renaming["links_of_a_gene_to_itself"] == 1
              and list(df_renamed.columns) == list(df_toy.columns))
        check("accession_form",
              all(control_is_accession(one) for one in ["A0A087WSP5", "Q60I23", "O78196", "B1ASP2", "A0A1Y7VML1"])
              and not any(control_is_accession(one) for one in ["Stat1", "Gm2a", "TMEM229B", "Trp53", "2400001E08Rik", "H2-Eb1"])
              and control_single_name("Stat1") and not control_single_name("") and not control_single_name("H4c1; H4c2")
              and not control_single_name(None))

        # 10. worker processes give what this process gives (only checked when workers are used)
        workers_checked = "False"
        if self.control_n_workers > 1:
            arguments = [(number,) for number in range(1, 7)]
            in_workers = self.run_tasks("self_test_task", arguments)
            in_process = [self.self_test_task(*one) for one in arguments]
            check("worker_processes_give_the_same_result", in_workers == in_process)
            workers_checked = "True"

        return {"status": "PASS", "n_checks": len(checks), "checks": checks,
                "largest_pagerank_difference_to_networkx": largest, "worker_processes_checked": workers_checked,
                "project_data_used": "False"}

    # ================================================================================
    # Results: tables, summary, identifying data

    def summarise_direction(self, table, control):
        final = table[table['final']]
        has_rewired = 'above_random_rewired' in table.columns
        rows = []
        for _, row in final.iterrows():
            one = {
                "Gene": row['Gene'], "Topological_Score": row['Topological_Score'],
                "Targets_Controlled": int(row['Targets_Controlled']),
                "Direct_Links_To_Seeds": int(row['Direct_Links_To_Seeds']),
                "targets_in_network": int(row['targets_in_network']),
                "mark": row['mark'], "above_random_in": row['above_random_in'],
            }
            for rule in self.DRAW_RULES:
                one[f"random_median_{rule}"] = row[f"random_median_{rule}"]
                one[f"share_at_least_as_high_{rule}"] = row[f"share_at_least_as_high_{rule}"]
                one[f"adjusted_share_{rule}"] = row[f"adjusted_share_{rule}"]
                one[f"passes_final_filter_share_{rule}"] = row[f"passes_final_filter_share_{rule}"]
                one[f"share_at_most_threshold_{rule}"] = bool(row[f"share_at_most_threshold_{rule}"])
                one[f"above_random_{rule}"] = bool(row[f"above_random_{rule}"])
            if has_rewired:
                one["share_at_least_as_high_rewired"] = row['share_at_least_as_high_rewired']
                one["adjusted_share_rewired"] = row['adjusted_share_rewired']
                one["above_random_rewired"] = bool(row['above_random_rewired'])
            rows.append(one)
        random_summary = {}
        for rule in self.DRAW_RULES:
            one = control["rules"][rule]
            random_summary[rule] = {key: one[key] for key in [
                "current_final_regulators_returned_mean", "current_final_regulators_returned_5th_percentile",
                "current_final_regulators_returned_95th_percentile", "final_list_size_mean",
                "real_seed_genes_in_a_random_set_mean", "first_three_sets_sha256"]}
        excluded = table[table['name_excluded']]
        tested = table[table['tested']]
        marked = tested[tested['mark'] == "*"]
        checks = [rule for rule in self.DRAW_RULES + ["rewired"] if f"above_random_{rule}" in table.columns]
        return {
            "seeds_in_network": control["seeds_in_network"], "pool_size": control["pool_size"],
            "family_size": control["family_size"], "matched_groups": control["matched_groups"],
            "final_regulators": rows, "n_final": int(len(final)),
            "n_share_at_most_threshold_uniform": int(final['share_at_most_threshold_uniform'].sum()),
            "n_share_at_most_threshold_matched": int(final['share_at_most_threshold_matched'].sum()),
            "n_above_random_uniform": int(final['above_random_uniform'].sum()),
            "n_above_random_matched": int(final['above_random_matched'].sum()),
            "n_above_random_rewired": int(final['above_random_rewired'].sum()) if has_rewired else None,
            "marked_regulators": list(marked['Gene']),
            "marked_final_regulators": list(marked[marked['final']]['Gene']),
            "marked_final_regulators_with_a_direct_link": list(
                marked[marked['final'] & (marked['Direct_Links_To_Seeds'] > 0)]['Gene']),
            "marked_regulators_outside_the_final_list": list(marked[~marked['final']]['Gene']),
            "marked_regulators_that_hold_when_adjusted_over_all_lists": (
                list(marked[marked['mark_holds_over_all_lists']]['Gene'])
                if 'mark_holds_over_all_lists' in table.columns else None),
            "above_random_after_adjustment": {
                rule: list(tested[tested[f"above_random_{rule}"]]['Gene']) for rule in checks},
            # with n random sets the smallest share is 1 / (n + 1); adjusted for the regulators
            # tested, one regulator alone cannot go below family_size / (n + 1)
            "smallest_adjusted_share_one_regulator_can_reach": {
                rule: control["family_size"] / (1.0 + (self.control_n_rewired_networks if rule == "rewired"
                                                       else self.control_n_random_sets)) for rule in checks},
            "final_list_is_the_same_without_the_elbow_step": bool(
                (table['final'] == table['final_without_elbow_step']).all()),
            "final_regulators_added_without_the_elbow_step": list(
                table[table['final_without_elbow_step'] & ~table['final']]['Gene']),
            "random_sets": random_summary,
            "score_share_on_regulators_with_excluded_name":
                float(excluded['Topological_Score'].sum() / max(table['Topological_Score'].sum(), 1e-300)),
            "top_regulators_with_excluded_name": [
                {"Gene": gene, "Topological_Score": score}
                for gene, score in zip(excluded['Gene'].head(5), excluded['Topological_Score'].head(5)) if score > 0],
        }

    def build_summary(self):
        saved = self.network_audit["saved_network"]
        summary = {
            "time_label": self.config.time_label,
            "mode_main": self.config.mode_main,
            "settings": {key: value for key, value in self.settings.items() if key != "models"},
            "saved_network": saved,
            "refresh": self.refresh_info,
            "names": self.name_info,
            "rewired_networks": self.rewired_info,
            "inputs_copy": {"status": self.inputs_copy_info["status"],
                            "files": len(self.inputs_copy_info["files"])},
            "networks_compared": {
                name: {key: audit[key] for key in [
                    "distinct_links", "nodes", "regulators", "confidence_levels_present",
                    "regulators_with_excluded_name", "self_links"]}
                for name, audit in self.network_audit.items()},
            "models": {},
        }
        for model in self.settings["models"]:
            name = model["name"]
            seeds = self.seeds[name]["current"]
            stage = self.stage_results[name]
            summary["models"][name] = {
                "min_targets": model["min_targets"], "min_topo_score": model["min_topo_score"],
                "seeds": {direction: {
                    "listed": len(seeds[direction]["all"]), "in_network": len(seeds[direction]["valid"]),
                    "not_in_network": seeds[direction]["not_in_network"]} for direction in self.DIRECTIONS},
                "pool": {key: value for key, value in seeds["pool"].items() if key != "idx"},
                "stage_code_elbow": {direction: stage[direction]["elbow"] for direction in self.DIRECTIONS},
                "stage_code_equals_fast_copy": self.agreement[name],
                "earlier_runs": self.reproduction[name],
                "control": {
                    network: {direction: self.summarise_direction(table, self.control_results[name][network][direction])
                              for direction, table in by_direction.items()}
                    for network, by_direction in self.control_tables[name].items()},
            }
        return summary

    def summary_markdown(self, summary):
        def number(value, digits=4):
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                return "-"
            if 0 < abs(value) < 10 ** (-digits):
                return f"{value:.1e}"
            return f"{value:.{digits}f}"

        def names(values):
            return ", ".join(str(value) for value in values) if len(values) > 0 else "none"

        def short(entry):
            return f"{entry['count']} {entry['names']}" if entry["count"] > 0 else "none"

        primary = self.control_primary_rule
        other = [rule for rule in self.DRAW_RULES if rule != primary][0]
        rule_text = {"uniform": "any gene of the pool",
                     "matched": "genes with a similar number of regulators as the real seed genes"}
        saved = summary["saved_network"]
        rewired = summary["rewired_networks"]
        lines = ["# Random-gene control of the regulator step", ""]
        lines += [f"Time label: {summary['time_label']}", ""]

        lines += ["## 0. Result in short", ""]
        for name, model in summary["models"].items():
            lines += [f"- Earlier runs of {name} against this run: **{model['earlier_runs']['verdict']}** "
                      f"({model['earlier_runs']['steps_compared']} steps compared, "
                      f"{model['earlier_runs']['steps_not_compared']} not compared). "
                      "The marks below describe the published lists only when this says ALL_IDENTICAL."]
        named = summary["names"]
        if named["status"] == "DONE":
            lines += [f"- **This run uses gene symbols in place of accession names**: {named['accessions_with_gene_symbol']} "
                      f"of {named['of_these_with_the_form_of_an_accession']} network names that are UniProt accessions were "
                      f"replaced (source '{named['source']}'), among them {named['regulators_named_by_accession_with_gene_symbol']} "
                      f"of {named['regulators_named_by_accession']} regulators; aliases: {named['aliases_applied']}. "
                      "Its lists therefore differ from the earlier runs by design; the tables 'earlier runs against "
                      "this run' in section 3 show what is added and removed."]
        lines += [f"- A regulator is marked (*) when, among {self.control_n_random_sets} random gene sets drawn as "
                  f"'{primary}' ({rule_text[primary]}), the share that scores at least as high as the real seed genes, "
                  f"adjusted for all regulators tested in that list (Benjamini-Hochberg), is at or below "
                  f"{self.control_q_threshold}.",
                  f"- Second and third check, reported next to it: drawing rule '{other}' ({rule_text[other]}); "
                  f"and the real seed genes on rewired networks ({rewired['status']}"
                  + (f", {rewired['n_networks']} networks" if rewired["status"] == "DONE" else "") + ").", ""]
        lines += ["| Model | Direction | Seed genes in network | Regulators tested | Final regulators | "
                  "Final regulators marked (*) | Marked but not in the final list | Final regulators above random: "
                  f"{other} | Final regulators above random: rewired |", "|---|---|---|---|---|---|---|---|---|"]
        for name, model in summary["models"].items():
            for direction, one in model["control"].get("current", {}).items():
                final_names = {row["Gene"] for row in one["final_regulators"]}
                above_other = [gene for gene in one["above_random_after_adjustment"].get(other, []) if gene in final_names]
                above_rewired = [gene for gene in one["above_random_after_adjustment"].get("rewired", [])
                                 if gene in final_names]
                lines += [f"| {name} | {direction} | {one['seeds_in_network']} | {one['family_size']} | {one['n_final']} | "
                          f"{names(one['marked_final_regulators'])} | {names(one['marked_regulators_outside_the_final_list'])} | "
                          f"{names(above_other)} | "
                          f"{names(above_rewired) if 'rewired' in one['above_random_after_adjustment'] else 'not run'} |"]
        lines += [""]
        holding = [f"{name} {direction}: {names(one['marked_regulators_that_hold_when_adjusted_over_all_lists'])}"
                   for name, model in summary["models"].items()
                   for direction, one in model["control"].get("current", {}).items()
                   if one["marked_regulators_that_hold_when_adjusted_over_all_lists"]]
        lines += ["Each list is adjusted on its own. Marked regulators that stay at or below "
                  f"{self.control_q_threshold} when the adjustment is made over all lists together (stricter, reported only): "
                  + ("; ".join(holding) if len(holding) > 0 else "none") + ".", ""]

        lines += ["## 1. Saved network file", ""]
        lines += [f"- File: `{self.gene_network}`"]
        if named["status"] == "DONE":
            lookup, table, both = named["lookup"], named["table"], named["service_and_table"]
            lines += [f"- This file is the network as saved (`{named['network_file_as_saved']}`: "
                      f"{named['as_saved']['links']} links, {named['as_saved']['regulators']} regulators, "
                      f"{named['as_saved']['nodes']} nodes) with gene symbols in place of accession names: "
                      f"{named['with_gene_symbols']['links']} links, {named['with_gene_symbols']['regulators']} regulators, "
                      f"{named['with_gene_symbols']['nodes']} nodes"]
            lines += [f"- Names caught by the name rule in the file as saved: {named['names_caught_by_the_name_rule']}; "
                      f"with the form of a UniProt accession: {named['of_these_with_the_form_of_an_accession']}; "
                      f"replaced by a gene symbol: {named['accessions_with_gene_symbol']} "
                      f"(from the UniProt service {named['gene_symbol_from']['uniprot']}, from the table "
                      f"{named['gene_symbol_from']['table']}); without gene symbol: {short(named['accessions_without_gene_symbol'])}; "
                      f"caught but not an accession: {short(named['caught_but_not_an_accession'])}"]
            lines += [f"- UniProt service: {lookup['status']}"
                      + (f" ({lookup['batches_answered']} of {lookup['batches']} requests answered, "
                         f"{lookup['entries_returned']} entries; first error: {lookup['first_error'] or 'none'})"
                         if lookup['status'] not in ['NOT_REQUESTED', 'NOTHING_TO_ASK'] else "")
                      + f"; table: {table['status']} ({table['gene_symbols']} gene symbols, `{table['path']}`)"]
            lines += [f"- Service and table: same symbol {both['same']}, different {short(both['different'])}, "
                      f"service only {both['service_only']}, table only {both['table_only']}"]
            lines += [f"- Regulators named by accession in the file as saved: {named['regulators_named_by_accession']} "
                      f"({named['links_of_regulators_named_by_accession']} links); with a gene symbol now: "
                      f"{named['regulators_named_by_accession_with_gene_symbol']}"]
            lines += [f"- Renaming: {named['renaming']['names_changed']} names changed; "
                      f"{named['renaming']['rows_that_fell_together']} rows fell together; new names that were already a node: "
                      f"{named['renaming']['new_names_that_were_already_a_node']}; links of a gene to itself: "
                      f"{named['renaming']['links_of_a_gene_to_itself']}; names still caught by the name rule: "
                      f"{short(named['names_still_caught_by_the_name_rule'])} (regulators among them: "
                      f"{named['regulators_still_caught_by_the_name_rule']})"]
        lines += [f"- Rows {saved['rows']}, distinct links {saved['distinct_links']}, regulators {saved['regulators']}, "
                  f"targets {saved['targets']}, nodes {saved['nodes']}"]
        lines += [f"- Confidence levels in the file: {saved['confidence_level_strings']}"]
        lines += [f"- Regulators whose name is excluded later (accession-like or excluded prefix): "
                  f"{saved['regulators_with_excluded_name']} of {saved['regulators']}; they hold "
                  f"{100 * saved['share_of_links_from_regulators_with_excluded_name']:.1f}% of the links; "
                  f"{saved['excluded_name_regulators_with_a_named_twin']} have a named regulator with at least 90% common targets, "
                  f"{saved['excluded_name_regulators_without_a_named_twin']} do not"]
        lines += [f"- Excluded by prefix although named like a gene: {saved['excluded_by_prefix_but_named_like_a_gene']}"]
        lines += [f"- Self-links: {len(saved['self_links'])} {saved['self_links'][:30]}"]
        lines += [f"- Name of the p53 node: {saved['p53_node_names']}; symbols printed in the tables for the "
                  f"manuscript: {self.control_display_symbols}", ""]

        refresh = summary["refresh"]
        lines += ["## 2. New download", "", f"- Status: {refresh['status']}"]
        if refresh["status"] == "DONE":
            for key in ["default_url", "levels_url"]:
                lines += [f"- {key}: rows {refresh[key]['rows']}, levels {refresh[key]['confidence_level_strings']}"]
                lines += [f"  - source: `{refresh[key]['source']}`"]
            lines += [f"- Saved file against today's table through the unchanged stage 1 filter: "
                      f"{refresh['saved_file_versus_todays_table_through_stage_1']}"]
            lines += [f"- Links lost because the stage 1 filter drops entries with several levels: "
                      f"{refresh['links_lost_by_the_stage_1_level_filter']}"]
        lines += ["", "Networks compared:", "", "| Network | Links | Regulators | Levels | Regulators with excluded name | Self-links |",
                  "|---|---|---|---|---|---|"]
        for name, one in summary["networks_compared"].items():
            lines += [f"| {name} | {one['distinct_links']} | {one['regulators']} | {''.join(one['confidence_levels_present'])} | "
                      f"{one['regulators_with_excluded_name']} | {len(one['self_links'])} |"]
        lines += [""]
        if rewired["status"] == "DONE":
            lines += [f"Rewired networks: {rewired['n_networks']} networks, each made from the saved network by "
                      f"{rewired['switch_attempts_per_network']} attempted link switches "
                      f"({self.control_rewire_switches_per_link} per link; {rewired['switches_done_mean']:.0f} carried out on average). "
                      f"On average {100 * rewired['links_also_in_saved_network_share_mean']:.1f}% of the links of a rewired "
                      f"network are also links of the saved network (largest {100 * rewired['links_also_in_saved_network_share_max']:.1f}%).", ""]

        for name, model in summary["models"].items():
            lines += [f"## 3. {name}", ""]
            lines += [f"- Thresholds: at least {model['min_targets']} seed genes within {self.max_path_length} links, "
                      f"score above {model['min_topo_score']}"]
            for direction in self.DIRECTIONS:
                one = model["seeds"][direction]
                lines += [f"- Seed genes {direction}: {one['in_network']} of {one['listed']} are in the network; "
                          f"not in the network: {one['not_in_network']}"]
            lines += [f"- Pool for random genes: {model['pool']['genes_in_network']} genes ({model['pool']['source']}); "
                      f"seed genes added to the pool: {model['pool']['seeds_added_to_pool']}"]
            for direction in self.DIRECTIONS:
                elbow = model["stage_code_elbow"][direction]
                if elbow is not None:
                    lines += [f"- Elbow of the stage code, {direction}: gene {elbow['elbow_gene']} at index {elbow['elbow_index']}, "
                              f"score {elbow['threshold_score']:.6g}; {elbow['num_filtered_regulators']} candidates kept"]
            agreement_status = {direction: model['stage_code_equals_fast_copy'][direction]['status']
                                for direction in self.DIRECTIONS}
            lines += [f"- Stage code and fast copy agree: {agreement_status}", ""]

            earlier = model["earlier_runs"]
            lines += [f"### {name}: earlier runs against this run ({earlier['verdict']})", "",
                      "| Direction | Step | Status | Saved | This run | Only in the saved file | Only in this run | "
                      "Largest score difference | Same order |", "|---|---|---|---|---|---|---|---|---|"]
            step_text = {"ranking": "ranking of all genes (step 2)", "elbow_list": "list above the elbow (step 3)",
                         "final_list": "final list (step 4)", "drawn_links": "direct links (network export)"}
            for direction, by_step in earlier["directions"].items():
                for step in self.EARLIER_RUN_STEPS:
                    one = by_step[step]
                    if "saved" not in one:
                        lines += [f"| {direction} | {step_text[step]} | {one['status']} | - | - | - | - | - | - |"]
                        continue
                    only_saved = one.get("only_in_saved_list", one.get("only_in_saved_file"))
                    only_now = one.get("only_in_reproduced_list", one.get("only_in_reproduced"))
                    lines += [f"| {direction} | {step_text[step]} | {one['status']} | {one['saved']} | {one['reproduced']} | "
                              f"{short(only_saved)} | {short(only_now)} | {number(one.get('largest_score_difference'), 12)} | "
                              f"{one.get('same_order', '-')} |"]
            lines += [""]
            for direction, by_step in earlier["directions"].items():
                elbow = by_step["ranking"].get("elbow_of_saved_ranking")
                if elbow is not None:
                    lines += [f"- Elbow that the stage 3 method gives on the saved ranking, {direction}: gene "
                              f"{elbow['elbow_gene']} at index {elbow['elbow_index']}, score {elbow['threshold_score']:.6g}; "
                              f"{elbow['kept']} of {elbow['candidates']} candidates kept"]
            lines += [""]

            for network, by_direction in model["control"].items():
                for direction, one in by_direction.items():
                    lines += [f"### {name}, {direction}, network '{network}'", ""]
                    removed_by_name = [f"{row['Gene']} {row['Topological_Score']:.4f}" for row in one["top_regulators_with_excluded_name"]]
                    groups = "; ".join(
                        f"{group['regulators_from']}-{group['regulators_to']} regulators: {group['genes_drawn']} of "
                        f"{group['genes_in_pool']}" for group in one["matched_groups"])
                    lines += [f"Final regulators {one['n_final']}; marked (*) {len(one['marked_final_regulators'])}: "
                              f"{names(one['marked_final_regulators'])}. Marked but not in the final list: "
                              f"{names(one['marked_regulators_outside_the_final_list'])}. "
                              f"Above random before the adjustment: {one['n_share_at_most_threshold_uniform']} (uniform), "
                              f"{one['n_share_at_most_threshold_matched']} (matched); after the adjustment for the "
                              f"{one['family_size']} regulators tested: {one['n_above_random_uniform']} (uniform), "
                              f"{one['n_above_random_matched']} (matched)"
                              + (f", {one['n_above_random_rewired']} (rewired)" if one["n_above_random_rewired"] is not None else "")
                              + f". Random gene sets return on average "
                              f"{one['random_sets'][primary]['current_final_regulators_returned_mean']:.1f} of these {one['n_final']} "
                              f"(5th to 95th percentile "
                              f"{one['random_sets'][primary]['current_final_regulators_returned_5th_percentile']:.0f} to "
                              f"{one['random_sets'][primary]['current_final_regulators_returned_95th_percentile']:.0f}; rule '{primary}'). "
                              f"Groups of the matched drawing (genes drawn of genes in the pool): {groups}; a matched "
                              f"random set holds on average {one['random_sets']['matched']['real_seed_genes_in_a_random_set_mean']:.2f} "
                              f"of the {one['seeds_in_network']} real seed genes. "
                              f"Smallest adjusted share one regulator alone can reach: "
                              + ", ".join(f"{value:.4f} ({rule})" for rule, value in
                                          one["smallest_adjusted_share_one_regulator_can_reach"].items())
                              + f". The final list is the same without the elbow step: "
                              f"{one['final_list_is_the_same_without_the_elbow_step']} "
                              f"(added without it: {names(one['final_regulators_added_without_the_elbow_step'])}). "
                              f"Share of the regulator scores on regulators with an excluded name: "
                              f"{100 * one['score_share_on_regulators_with_excluded_name']:.1f}%; "
                              f"the highest of them: {removed_by_name}.", ""]
                    with_rewired = one["n_above_random_rewired"] is not None
                    lines += ["| Regulator | Mark | Score | Seeds within reach | Direct links | Targets in network | "
                              f"Random median ({primary}) | Share at least as high ({primary}) | Adjusted ({primary}) | "
                              f"Share ({other}) | Adjusted ({other}) | "
                              + ("Share (rewired) | Adjusted (rewired) | " if with_rewired else "")
                              + f"Passes the filter for random sets ({primary}) |",
                              "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if with_rewired else "") + "---|"]
                    for row in one["final_regulators"]:
                        lines += [f"| {row['Gene']} | {row['mark']} | {number(row['Topological_Score'])} | {row['Targets_Controlled']} | "
                                  f"{row['Direct_Links_To_Seeds']} | {row['targets_in_network']} | "
                                  f"{number(row[f'random_median_{primary}'])} | "
                                  f"{number(row[f'share_at_least_as_high_{primary}'], 5)} | {number(row[f'adjusted_share_{primary}'])} | "
                                  f"{number(row[f'share_at_least_as_high_{other}'], 5)} | {number(row[f'adjusted_share_{other}'])} | "
                                  + (f"{number(row['share_at_least_as_high_rewired'], 5)} | {number(row['adjusted_share_rewired'])} | "
                                     if with_rewired else "")
                                  + f"{100 * row[f'passes_final_filter_share_{primary}']:.0f}% |"]
                    lines += [""]
            variants = self.variant_tables[name]
            lines += [f"### {name}: final lists and drawn links under each correction", "",
                      "| Variant | Direction | Final regulators | Added | Removed | Regulators with a direct link | Direct links |",
                      "|---|---|---|---|---|---|---|"]
            for _, row in variants.iterrows():
                lines += [f"| {row['variant']} | {row['direction']} | {row['final_regulators']} | {row['added_vs_current'] or '-'} | "
                          f"{row['removed_vs_current'] or '-'} | {row['drawn_regulators']} | {row['drawn_links']} |"]
            lines += [""]
        lines += ["## Files for the manuscript", "",
                  "- `supplementary_table_regulator_control.csv`: every regulator of the saved network, for every model and "
                  "direction: score, random median and 95th percentile, empirical and adjusted probability for both drawing "
                  "rules and for the rewired networks, the mark, and how often it passes the filter for random gene sets. "
                  "Regulators that are not tested (a target gene of that list, or a name that the pipeline excludes) carry no probabilities.",
                  "- `figure_regulator_marks.csv`: the final regulators only, with their mark and the genes they are linked to directly.",
                  "- `direct_links.csv`: the direct links from the final regulators to the seed genes (the links of the network figure).", ""]
        lines += ["## Names of the variants", "",
                  "- `current`: the saved network file, pipeline as coded.",
                  "- `elbow_on_regulators`: saved file; the elbow is taken from the regulators with a positive score only.",
                  "- `names_cleaned_before_walk`: regulators whose name is excluded later are removed from the network before the walk.",
                  "- `self_links_removed`: links from a regulator to itself removed (listed only when the file has such links).",
                  "- `corrected`: the three corrections above together. The random gene sets are run on `current` and on `corrected`.",
                  "- `refreshed_as_coded`: the table downloaded now with the stage 1 URL, through the unchanged stage 1 filter.",
                  "- `refreshed_default_url_all_rows_kept`: the same download, links that carry several levels kept.",
                  "- `refreshed_levels_...`: the table downloaded with the levels named in the URL; `..._corrected`: plus the three corrections.",
                  "- `current_above_random_<rule>_<unadjusted|adjusted>`: the current final lists reduced to the regulators above random.", ""]
        lines += ["## Columns of the regulator_control tables", "",
                  "- `Topological_Score`, `Targets_Controlled`: as in the stage 4 output; `Direct_Links_To_Seeds`: links drawn in the network figure.",
                  "- `tested`: the regulator can enter the final list (not a seed gene of this list, name not excluded).",
                  "- `share_at_least_as_high_*`: share of random gene sets in which the regulator scores at least as high as with the real seed genes "
                  "(`uniform`: any gene of the pool; `matched`: genes with a similar number of regulators as the real seed genes; "
                  "`rewired`: the real seed genes on rewired networks). It is (1 + `sets_at_least_as_high_*`) / (1 + `usable_sets_*`); "
                  "a random set that holds the regulator itself is not usable for it.",
                  "- `adjusted_share_*`: the same share adjusted for the number of regulators tested (Benjamini-Hochberg).",
                  "- `passes_final_filter_share_*`: share of random gene sets for which the regulator passes the final filter.",
                  f"- `share_at_most_threshold_*`: share at or below {self.control_q_threshold} before the adjustment. The final list is itself "
                  "chosen by score, so this unadjusted column is optimistic for regulators with few targets.",
                  f"- `above_random_*`: adjusted share at or below {self.control_q_threshold}.",
                  f"- `mark`: `*` when `tested` and `above_random_{primary}`; `above_random_in`: every check in which the regulator is above random.",
                  f"- `adjusted_share_{primary}_all_lists`: the shares of the primary rule adjusted over all lists of the saved network together "
                  "(stricter than the mark; reported only); `mark_holds_over_all_lists`: the mark would stand under it.",
                  "- `final_without_elbow_step`: the final list if the elbow step were left out (thresholds and name rules only).", ""]
        return "\n".join(lines)

    def copy_inputs(self):
        # Copies the input files of this run (each up to LARGEST_COPIED_FILE bytes) into
        # <output_dir>/inputs_copy and lists all of them with size, date and hash.
        info = {"requested": self.control_copy_inputs, "status": "SKIPPED", "files": []}
        if self.control_copy_inputs != "True":
            return info
        base = f"{self.config.output_dir}/inputs_copy"

        def add(group, role, path):
            if not os.path.isfile(path):
                info["files"].append({"group": group, "role": role, "path": path, "status": "NOT_FOUND"})
                return
            size = os.path.getsize(path)
            entry = {
                "group": group, "role": role, "path": path, "bytes": int(size), "sha256": control_sha_file(path),
                "modified_utc": datetime.datetime.fromtimestamp(
                    os.path.getmtime(path), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            }
            if size <= self.LARGEST_COPIED_FILE:
                target_dir = f"{base}/{group}/{role}"
                os.makedirs(target_dir, exist_ok=True)
                shutil.copyfile(path, f"{target_dir}/{os.path.basename(path)}")
                entry.update(status="COPIED", copy=f"inputs_copy/{group}/{role}/{os.path.basename(path)}")
            else:
                entry["status"] = "TOO_LARGE_NOT_COPIED"
            info["files"].append(entry)

        add("network", "gene_network", self.gene_network)
        if self.name_info["status"] == "DONE":
            add("network", "gene_network_as_saved", self.gene_network_as_saved)
            add("network", "name_table", self.name_info["table"]["path"])
        for model in self.settings["models"]:
            add(model["name"], "consensus", model["consensus_path"])
            if model["background_gene_file"] != "none":
                add(model["name"], "gene_list", model["background_gene_file"])
            for role, key in [("find", "find_dir"), ("filtering1", "filtering1_dir"),
                              ("filtering2", "final_regulator_dir"), ("paths", "path_dir")]:
                if model[key] == "none":
                    continue
                for _, file_name in self.DIRECTIONS.values():
                    add(model["name"], role, f"{model[key]}/{file_name}.csv")
        info["status"] = "DONE"
        os.makedirs(base, exist_ok=True)
        control_write_json(f"{base}/manifest.json", info)
        return info

    def export_results(self):
        out = self.config.output_dir
        written = []
        for model_name, by_network in self.control_tables.items():
            for network_name, by_direction in by_network.items():
                for direction, table in by_direction.items():
                    path = f"{out}/regulator_control__{model_name}__{network_name}__{direction}.csv"
                    table.to_csv(path, index=False)
                    written.append(path)
        variants = pd.concat(list(self.variant_tables.values()), ignore_index=True)
        variants.to_csv(f"{out}/variants.csv", index=False)
        self.links_table = self.direct_links_table()
        self.links_table.to_csv(f"{out}/direct_links.csv", index=False)
        self.publication = self.publication_table()
        self.publication.to_csv(f"{out}/supplementary_table_regulator_control.csv", index=False)
        self.figure_marks = self.figure_marks_table(self.publication, self.links_table)
        self.figure_marks.to_csv(f"{out}/figure_regulator_marks.csv", index=False)
        for model_name, one in self.reproduction.items():
            control_write_json(f"{out}/earlier_runs__{model_name}.json", one)
            written.append(f"{out}/earlier_runs__{model_name}.json")
        self.summary = self.build_summary()
        control_write_json(f"{out}/summary.json", self.summary)
        with open(f"{out}/summary.md", 'w', encoding='utf-8') as handle:
            handle.write(self.summary_markdown(self.summary))
        written += [f"{out}/variants.csv", f"{out}/direct_links.csv", f"{out}/supplementary_table_regulator_control.csv",
                    f"{out}/figure_regulator_marks.csv", f"{out}/summary.json", f"{out}/summary.md"]
        return written

    def save_manifest(self):
        versions = {}
        for name in ['numpy', 'pandas', 'scipy', 'networkx', 'requests', 'matplotlib']:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = 'NOT_INSTALLED'
        manifest = {
            "time_label": self.config.time_label, "mode_main": self.config.mode_main,
            "configuration": dataclasses.asdict(self.config.app),
            "python": platform.python_version(), "platform": platform.platform(), "packages": versions,
            "code_sha256": control_sha_file(__file__),
            "network_file": {
                "path": self.gene_network, "sha256": control_sha_file(self.gene_network),
                "bytes": int(os.path.getsize(self.gene_network)),
                "modified_utc": datetime.datetime.fromtimestamp(
                    os.path.getmtime(self.gene_network), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")},
            "network_file_as_saved": {
                "path": self.gene_network_as_saved, "sha256": control_sha_file(self.gene_network_as_saved),
                "bytes": int(os.path.getsize(self.gene_network_as_saved)),
                "modified_utc": datetime.datetime.fromtimestamp(
                    os.path.getmtime(self.gene_network_as_saved), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")},
            "names": self.name_info,
            "models": [dict(model, consensus_sha256=control_sha_file(model["consensus_path"]),
                            background_sha256=(control_sha_file(model["background_gene_file"])
                                               if model["background_gene_file"] != "none" else None))
                       for model in self.settings["models"]],
        }
        control_write_json(f"{self.config.output_dir}/run_manifest.json", manifest)
        return manifest

    def save_identifiable_data(self, status):
        # Small file that identifies this run: hashes, counts and a few key numbers.
        data = {
            "status": status, "time_label": self.config.time_label, "mode_main_joined": self.config.mode_main_joined,
            "elapsed_seconds": time.monotonic() - self.started, "code_sha256": control_sha_file(__file__),
            "n_random_sets": self.control_n_random_sets, "random_seed": self.control_random_seed,
            "primary_rule": self.control_primary_rule, "n_rewired_networks": self.control_n_rewired_networks,
            "n_workers": self.control_n_workers,
            "worker_processes_used": getattr(self, "worker_processes_used", "False"),
        }
        if hasattr(self, "self_test_result"):
            data["self_test"] = {key: self.self_test_result[key] for key in ["status", "n_checks"]}
        if hasattr(self, "production_provenance"):
            data["production"] = self.production_provenance
        if hasattr(self, "network_audit"):
            saved = self.network_audit["saved_network"]
            data["saved_network"] = {
                "file_sha256": control_sha_file(self.gene_network), "links_sha256": saved["links_sha256"],
                "rows": saved["rows"], "distinct_links": saved["distinct_links"], "regulators": saved["regulators"],
                "nodes": saved["nodes"], "confidence_level_strings": saved["confidence_level_strings"],
                "regulators_with_excluded_name": saved["regulators_with_excluded_name"],
                "self_links": len(saved["self_links"]), "p53_node_names": saved["p53_node_names"],
            }
        if hasattr(self, "name_info"):
            data["names"] = {"source": self.name_info["source"], "status": self.name_info["status"]}
            if self.name_info["status"] == "DONE":
                data["names"].update({
                    "accessions": self.name_info["of_these_with_the_form_of_an_accession"],
                    "with_gene_symbol": self.name_info["accessions_with_gene_symbol"],
                    "gene_symbol_from": self.name_info["gene_symbol_from"],
                    "service_and_table_different": self.name_info["service_and_table"]["different"]["count"],
                    "lookup_status": self.name_info["lookup"]["status"],
                    "aliases_applied": self.name_info["aliases_applied"],
                    "network_as_saved_sha256": control_sha_file(self.gene_network_as_saved),
                    "network_with_gene_symbols_sha256": self.name_info["with_gene_symbols"]["sha256"],
                    "links": [self.name_info["as_saved"]["links"], self.name_info["with_gene_symbols"]["links"]],
                })
        if hasattr(self, "refresh_info"):
            data["refresh"] = {"status": self.refresh_info["status"]}
            for key in ["default_url", "levels_url"]:
                if key in self.refresh_info:
                    data["refresh"][key] = {name: self.refresh_info[key][name] for name in [
                        "rows", "text_sha256", "confidence_level_strings"]}
        if hasattr(self, "rewired_info"):
            data["rewired_networks"] = {key: self.rewired_info[key] for key in [
                "status", "n_networks", "switch_attempts_per_network", "links_also_in_saved_network_share_mean",
                "first_network_sha256"] if key in self.rewired_info}
        data["models"] = {}
        for model_name, by_network in getattr(self, "control_tables", {}).items():
            data["models"][model_name] = {}
            for network_name, by_direction in by_network.items():
                for direction, table in by_direction.items():
                    final = table[table['final']]
                    control = self.control_results[model_name][network_name][direction]
                    one = {
                        "seeds_in_network": control["seeds_in_network"], "pool_size": control["pool_size"],
                        "family_size": control["family_size"],
                        "matched_groups": [[group["regulators_from"], group["regulators_to"], group["genes_in_pool"],
                                            group["genes_drawn"]] for group in control["matched_groups"]],
                        "top_5": [[gene, round(float(score), 6)] for gene, score in
                                  zip(table['Gene'].head(5), table['Topological_Score'].head(5))],
                        "n_final": int(len(final)), "final_sha256": control_sha_names(sorted(final['Gene'])),
                        "n_share_at_most_threshold_uniform": int(final['share_at_most_threshold_uniform'].sum()),
                        "n_above_random_uniform": int(final['above_random_uniform'].sum()),
                        "n_above_random_matched": int(final['above_random_matched'].sum()),
                        "returned_by_random_sets_mean": control["rules"]["uniform"]["current_final_regulators_returned_mean"],
                        "first_three_sets_sha256": {rule: control["rules"][rule]["first_three_sets_sha256"]
                                                    for rule in self.DRAW_RULES},
                    }
                    if 'mark' in table.columns:
                        one["marked_regulators"] = list(table[table['mark'] == "*"]['Gene'])
                        one["marked_final_regulators"] = list(final[final['mark'] == "*"]['Gene'])
                    if 'above_random_rewired' in table.columns:
                        one["n_above_random_rewired"] = int(final['above_random_rewired'].sum())
                    data["models"][model_name][f"{network_name}__{direction}"] = one
        if hasattr(self, "agreement"):
            data["stage_code_equals_fast_copy"] = {
                model_name: {direction: one["status"] for direction, one in by_direction.items()}
                for model_name, by_direction in self.agreement.items()}
        if hasattr(self, "reproduction"):
            data["earlier_runs"] = {
                model_name: {
                    "verdict": one["verdict"],
                    "steps": {direction: {step: by_step[step]["status"] for step in self.EARLIER_RUN_STEPS}
                              for direction, by_step in one["directions"].items()}}
                for model_name, one in self.reproduction.items()}
        if hasattr(self, "publication") and len(self.publication) > 0:
            data["supplementary_table"] = {
                "rows": int(len(self.publication)), "marks": int((self.publication['Mark'] == "*").sum()),
                "marked_sha256": control_sha_names(sorted(
                    f"{cell}|{direction}|{regulator}" for cell, direction, regulator, mark in zip(
                        self.publication['Cell_type'], self.publication['Target_direction'],
                        self.publication['Regulator'], self.publication['Mark']) if mark == "*")),
            }
        control_write_json(f"{self.config.output_dir}/identifiable_data/identifiable_data.json", data)
        return data

    def finish(self, status):
        result = {"status": status, "output_dir": self.config.output_dir,
                  "elapsed_seconds": time.monotonic() - self.started}
        control_write_json(f"{self.config.output_dir}/run_summary.json", result)
        self.identifiable_data = self.save_identifiable_data(status)
        return result

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if not ("run_all" in self.config.mode_run or self.config.mode_run == [""]):
            raise ValueError(
                f"Unknown mode_run={self.config.mode_run!r} for gero_regulators/random_seed_control. "
                "Add a branch for it in GeroRegulatorsRandomSeedControlCommand.execute()."
            )

        self.started = time.monotonic()
        self.stage = "settings"
        out = self.config.output_dir
        os.makedirs(f"{out}/identifiable_data", exist_ok=True)
        if self.control_publish_figure6 == "True":
            # The generator creates a fresh time label. Never mix a new figure with old outputs.
            with open(f"{out}/run_summary.json", "x", encoding="utf-8") as handle:
                json.dump({"status": "RUNNING", "stage": self.stage}, handle)
        else:
            control_write_json(f"{out}/run_summary.json", {"status": "RUNNING", "stage": self.stage})
        try:
            # 1. Inputs: the string arguments. Output: checked settings (dict).
            self.settings = self.read_settings()
            self.model_by_name = {model["name"]: model for model in self.settings["models"]}

            # 2. Data-free checks: the fast functions against networkx and the stage methods,
            #    the matched drawing, the link switching, the worker processes.
            #    Output: self_test.json. With control_phase "self_test" the run ends here.
            self.stage = "self_test"
            self.self_test_result = self.self_test()
            control_write_json(f"{out}/self_test.json", self.self_test_result)
            if self.settings["phase"] == "self_test":
                return self.finish("PASSED_SELF_TEST")

            # 2b. On request (control_name_source "table" or "uniprot"): gene symbols in place of
            #     the network names that are UniProt accessions, then the aliases.
            #     Output: network_with_gene_symbols/ (edge table, name_table.csv, names.json).
            #     From here on this run uses that edge table as its network.
            self.stage = "network names"
            self.name_info = self.prepare_named_network()

            # 3. Input: the saved network file. Output: the edge table as saved, the graph built
            #    by stage 2's own method, the index arrays of that graph, and its audit.
            self.stage = "load_and_audit_saved_network"
            self.df_network, self.G = self.load_saved_network()
            self.graph_indexes = {"current": self.build_graph_index(self.G)}
            self.network_audit = {
                "saved_network": self.audit_network(self.df_network, self.graph_indexes["current"], "saved_network")}
            control_write_json(f"{out}/network_audit.json", self.network_audit)
            self.manifest = self.save_manifest()

            # 4. Optional new download. Output: what the server returns for the stage 1 URL
            #    and for a URL that names the levels, and the edge tables made from them.
            self.stage = "refresh_network"
            self.refresh_info, self.refreshed_tables = self.refresh_network(self.df_network)

            # 5. Networks to compare: {name: (edge table, elbow rule)}, one index and one audit each.
            self.stage = "network_variants"
            self.network_variants = self.build_network_variants(self.df_network, self.refreshed_tables, self.refresh_info)
            index_of_table = {id(self.df_network): self.graph_indexes["current"]}
            for name, (table, _) in self.network_variants.items():
                if id(table) not in index_of_table:
                    index_of_table[id(table)] = self.build_graph_index(self.graph_from_edges(table))
                self.graph_indexes[name] = index_of_table[id(table)]
                if name != "current":
                    self.network_audit[name] = self.audit_network(table, self.graph_indexes[name], name)
            control_write_json(f"{out}/network_audit.json", dict(self.network_audit, refresh=self.refresh_info))

            # 6. Per model: seeds, reproduction, earlier runs, random gene sets, corrections.
            self.stage = "load consensus targets and measured-gene backgrounds"
            self.seeds = {
                model["name"]: {network: self.load_seeds(model, self.graph_indexes[network])
                                for network in self.NETWORKS_FOR_RANDOM_SETS}
                for model in self.settings["models"]
            }
            if self.control_publish_figure6 == "True":
                from gero_regulators.mouse_mapping_verification import verify_mouse_mappings
                self.stage = "verify mouse identifiers"
                self.study_seeds = {(name, direction): item["current"][direction]["valid"]
                                    for name, item in self.seeds.items() for direction in self.DIRECTIONS}
                self.mapping_audit = verify_mouse_mappings(
                    self.gene_network_as_saved, Path(out)/"network_with_gene_symbols"/"name_table.csv",
                    self.gene_network,
                    {(name, direction): item["current"][direction]["all"]
                     for name, item in self.seeds.items() for direction in self.DIRECTIONS},
                    self.control_name_aliases, Path(out)/"mouse_identifier_verification",
                    evidence_path=self.control_mouse_evidence_path or None,
                    allow_live=self.control_name_source == "uniprot")
                self.production_provenance = {
                    "source_network_sha256": control_sha_file(self.gene_network_as_saved),
                    "named_network_sha256": control_sha_file(self.gene_network),
                    "crosswalk_sha256": control_sha_file(f"{out}/network_with_gene_symbols/name_table.csv"),
                    "mapping_status": self.mapping_audit["status"],
                    "input_sha256": {m["name"]: {k: control_sha_file(m[k]) for k in
                                                 ("consensus_path", "background_gene_file")}
                                     for m in self.settings["models"]},
                    "implementation_sha256": {path.name: control_sha_file(str(path)) for path in
                        [Path(__file__), Path(__file__).with_name("mouse_mapping_verification.py"),
                         Path(__file__).with_name("production_control_audit.py"),
                         Path(__file__).with_name("figure6_production.py")]},
                }
                control_write_json(f"{out}/identifiable_data/production_inputs.json", self.production_provenance)
            self.stage_results, self.observed, self.agreement = {}, {}, {}
            self.link_pairs, self.reproduction, self.strata = {}, {}, {}
            self.control_results, self.control_tables, self.variant_tables = {}, {}, {}
            for model in self.settings["models"]:
                name = model["name"]
                print(f"\n================ random_seed_control: {name} ================")

                # 6.2 The unchanged stage 2-4 methods on the saved network.
                #     Output: ranking, elbow, final list per direction (files under stage_code/).
                self.stage = f"{name}: stage code"
                self.stage_results[name] = self.run_stage_code(model, "current", self.gene_network)

                # 6.3 The fast copy on the same seeds. It must give the same scores and final lists.
                self.stage = f"{name}: fast copy against stage code"
                self.observed[name] = {network: {} for network in self.NETWORKS_FOR_RANDOM_SETS}
                self.agreement[name] = {}
                for direction in self.DIRECTIONS:
                    for network, elbow_rule in self.NETWORKS_FOR_RANDOM_SETS.items():
                        self.observed[name][network][direction] = self.analyse_seed_genes(
                            self.graph_indexes[network], self.seeds[name][network][direction]["all"],
                            model["min_targets"], model["min_topo_score"], elbow_rule)
                    self.agreement[name][direction] = self.compare_fast_with_stage(
                        self.graph_indexes["current"], self.observed[name]["current"][direction],
                        self.stage_results[name][direction])
                control_write_json(f"{out}/agreement__{name}.json", self.agreement[name])
                control_require(all(one["agree"] for one in self.agreement[name].values()),
                                f"The fast copy does not reproduce the stage code for {name!r}: {self.agreement[name]}")

                # 6.4 The files of the earlier runs against this run: ranking, list above the
                #     elbow, final list, direct links (for each directory that was given).
                self.stage = f"{name}: earlier runs"
                self.link_pairs[name] = self.direct_link_pairs(name)
                self.reproduction[name] = self.compare_with_earlier_runs(
                    model, self.stage_results[name], self.link_pairs[name])
                control_write_json(f"{out}/earlier_runs__{name}.json", self.reproduction[name])
                print(f"Earlier runs against this run ({name}): {self.reproduction[name]['verdict']}")

                # 6.5 Random gene sets through the pipeline, on the saved and on the corrected
                #     network, for both drawing rules. One task per network, direction and rule;
                #     the tasks run in worker processes when control_n_workers is above 1.
                #     Output: one table per network and direction (one row per regulator).
                self.stage = f"{name}: random gene sets"
                if self.control_publish_figure6 == "True":
                    control_write_json(f"{out}/run_summary.json", {"status": "RUNNING", "stage": self.stage})
                self.strata[name] = {network: {} for network in self.NETWORKS_FOR_RANDOM_SETS}
                tasks = []
                for network in self.NETWORKS_FOR_RANDOM_SETS:
                    for direction in self.DIRECTIONS:
                        analysis = self.observed[name][network][direction]
                        if analysis is None:
                            continue
                        self.strata[name][network][direction] = self.build_strata(
                            self.graph_indexes[network], analysis["seed_idx"], self.seeds[name][network]["pool"]["idx"])
                        tasks += [(name, network, direction, rule) for rule in self.DRAW_RULES]
                print(f"Random gene sets: {name}, {len(tasks)} tasks of {self.control_n_random_sets} sets, "
                      f"{min(self.control_n_workers, max(len(tasks), 1))} process(es)")
                rule_results = dict(zip(tasks, self.run_tasks("random_rule_task", tasks)))
                self.control_results[name] = {network: {} for network in self.NETWORKS_FOR_RANDOM_SETS}
                self.control_tables[name] = {network: {} for network in self.NETWORKS_FOR_RANDOM_SETS}
                for network in self.NETWORKS_FOR_RANDOM_SETS:
                    for direction in self.strata[name][network]:
                        analysis = self.observed[name][network][direction]
                        control = self.assemble_control(
                            self.graph_indexes[network], analysis, self.seeds[name][network]["pool"]["idx"],
                            self.strata[name][network][direction],
                            [rule_results[(name, network, direction, rule)] for rule in self.DRAW_RULES])
                        self.control_results[name][network][direction] = control
                        self.control_tables[name][network][direction] = self.control_table(
                            self.graph_indexes[network], analysis, control)

                # 6.6 Final lists and drawn links under each correction, and the current lists
                #     reduced to the regulators above random.
                self.stage = f"{name}: corrections"
                seed_genes = {direction: self.seeds[name]["current"][direction]["all"] for direction in self.DIRECTIONS}
                self.variant_tables[name] = pd.concat(
                    [self.run_variants(model, seed_genes),
                     self.above_random_rows(model, self.control_tables[name]["current"])], ignore_index=True)

            # 7. Rewired networks (all models at once): the real seed genes on networks whose
            #    links were switched. Output: further columns in the tables of the saved network.
            self.stage = "rewired networks"
            if self.control_publish_figure6 == "True":
                control_write_json(f"{out}/run_summary.json", {"status": "RUNNING", "stage": self.stage})
            print(f"\nRewired networks: {self.control_n_rewired_networks}")
            self.rewired_info, self.rewired_results = self.run_rewired_networks()
            self.add_rewired_columns()

            # 8. The mark (*) by the primary drawing rule, in every table.
            self.stage = "marks"
            self.add_marks()

            # 9. Copies of the input files (inputs_copy/), so the run folder can be checked alone.
            self.stage = "copy inputs"
            self.inputs_copy_info = self.copy_inputs()

            # 10. Output files: regulator_control__*.csv, variants.csv, direct_links.csv,
            #     supplementary_table_regulator_control.csv, figure_regulator_marks.csv,
            #     earlier_runs__*.json, summary.json, summary.md.
            self.stage = "export"
            self.written_files = self.export_results()

            if self.control_publish_figure6 == "True":
                from gero_regulators.production_control_audit import audit_production_tables
                from gero_regulators.figure6_production import render_figure6
                self.stage = "audit production probabilities and directed edges"
                control_require(self.rewired_info["status"] == "DONE" and
                                self.rewired_info["n_networks"] == self.control_n_rewired_networks,
                                "Incomplete degree-preserving graph randomization.")
                final_by_family = {(name, direction): set(item["final"]["Gene"]) if item["final"] is not None else set()
                                   for name, by_dir in self.stage_results.items() for direction, item in by_dir.items()}
                self.production_statistics = audit_production_tables(
                    self.publication, self.links_table, self.df_network, self.study_seeds, final_by_family,
                    self.control_n_random_sets, self.control_n_rewired_networks, self.control_q_threshold)
                control_write_json(f"{out}/identifiable_data/production_statistics.json", self.production_statistics)
                self.stage = "render and verify Figure 6"
                figure_dest = Path(out)/"figure6"
                with tempfile.TemporaryDirectory(prefix=".figure6-", dir=out) as scratch:
                    staged = Path(scratch)/"figure6"
                    staged.mkdir()
                    self.figure6_audit = render_figure6(Path(out), staged)
                    control_require(self.figure6_audit["edge_count"] == self.production_statistics["direct_edges"],
                                    "Rendered and audited direct-edge totals differ.")
                    staged.rename(figure_dest)
                self.production_provenance["statistics"] = self.production_statistics
                self.production_provenance["figure_sha256"] = {
                    p.name: control_sha_file(str(p)) for p in sorted(figure_dest.iterdir()) if p.is_file()}

            # 11. run_summary.json and identifiable_data/identifiable_data.json.
            return self.finish("COMPLETED")
        except Exception as error:
            control_write_json(f"{out}/run_summary.json", {
                "status": "FAILED", "stage": self.stage, "error_type": type(error).__name__, "error": str(error),
                "elapsed_seconds": time.monotonic() - self.started})
            try:
                self.save_identifiable_data("FAILED")
            except Exception:
                pass
            raise
