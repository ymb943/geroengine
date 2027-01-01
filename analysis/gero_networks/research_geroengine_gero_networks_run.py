from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from research_geroengine_base import ResearchGeroengineConfig
from gero_networks.research_geroengine_gero_networks_base import (
    ResearchGeroengineGeroNetworksCommand,
)

# ================================================================================
# Ported from the active part of master_regulator_to_aging_gene_paths.py.
# For each direction (up/down), take the FINAL geroregulators from
# the filtering2 stage as master regulators and the gero_targets consensus
# genes as seeds, enumerate all simple regulator->seed paths up to path_cutoff
# steps on the DoRothEA network (the original's active setting is cutoff=1,
# i.e. direct edges), collect the unique edges, merge back the original edge
# metadata (Weight, dorothea_level), and save a Cytoscape-ready edge table
# plus a node-attribute table (Upstream Regulator / Aging Gene / Intermediate)
# for coloring. (The earlier commented-out exploration blocks of the original
# are not ported.)

class GeroNetworksPathsOfAgingGenesCommand(ResearchGeroengineGeroNetworksCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Network + inputs

    def load_network(self):
        # Load the network
        df_network = pd.read_csv(self.gene_network)
        # Create the directed graph
        G = nx.from_pandas_edgelist(df_network, source='Regulator', target='Target', create_using=nx.DiGraph())
        return G, df_network

    # ================================================================================
    # Path extraction per direction

    def extract_pathway_edges(self, G, master_regulators, seed_genes):
        # 1. Create a set to store all unique edges found in the pathways
        cytoscape_edges = set()

        for master in master_regulators:
            print(f"\n--- Tracing from {master} ---")
            for seed in seed_genes:
                try:
                    # Find paths up to path_cutoff steps long
                    # (original active setting: cutoff=1 -> direct edges only)
                    paths = list(nx.all_simple_paths(G, source=master, target=seed, cutoff=self.path_cutoff))
                    if len(paths) > 0:
                        print(f"Target: {seed} is controlled via {len(paths)} pathways")
                        for path in paths:
                            # 2. Extract the individual edges from the path
                            # E.g., if path is ['Tp53', 'Myc', 'Jun'], extract ('Tp53', 'Myc') and ('Myc', 'Jun')
                            for i in range(len(path) - 1):
                                source_node = path[i]
                                target_node = path[i + 1]
                                cytoscape_edges.add((source_node, target_node))
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    # NodeNotFound also tolerated: a seed absent from the
                    # network must not abort the export (the original only
                    # caught NetworkXNoPath and would crash on missing nodes).
                    pass

        return cytoscape_edges

    def build_and_save_one_direction(self, G, df_network, df_consensus_aging_genes, file_name, data_path):
        if file_name == "upstream_genes_Up_regulated_aging_genes":
            seed_genes = df_consensus_aging_genes[df_consensus_aging_genes['direction'] == 'up']['consensus_genes'].tolist()
        elif file_name == "upstream_genes_Down_regulated_aging_genes":
            seed_genes = df_consensus_aging_genes[df_consensus_aging_genes['direction'] == 'down']['consensus_genes'].tolist()

        # The Top Regulators and Seed Genes
        master_regulators = list(pd.read_csv(data_path)['Gene'])

        print("\n" + "=" * 60)
        print(f"MECHANISTIC PATHWAYS: {self.model_name}")
        print("=" * 60)

        cytoscape_edges = self.extract_pathway_edges(G, master_regulators, seed_genes)

        # 3. Convert the collected edges into a DataFrame
        df_extracted_edges = pd.DataFrame(list(cytoscape_edges), columns=['Regulator', 'Target'])

        # 4. Merge with the original network to keep weights, signs, or other attributes
        # This ensures Cytoscape gets all the metadata available in your original file
        df_cytoscape = pd.merge(df_extracted_edges, df_network, on=['Regulator', 'Target'], how='left')

        # 5. Save to a new CSV file
        output_file = f"{self.config.output_dir}/{file_name}.csv"
        df_cytoscape.to_csv(output_file, index=False)

        # 6. Create the Node Attribute Table for Cytoscape Coloring
        all_nodes = set(df_cytoscape['Regulator']).union(set(df_cytoscape['Target']))

        node_data = []
        for node in all_nodes:
            if node in master_regulators:
                node_type = 'Upstream Regulator'
            elif node in seed_genes:
                node_type = 'Aging Gene'
            else:
                node_type = 'Intermediate'

            node_data.append({'Gene': node, 'NodeType': node_type})

        # Convert to DataFrame and save
        df_nodes = pd.DataFrame(node_data)
        node_output_file = f"{self.config.output_dir}/{file_name}_node_attributes.csv"
        df_nodes.to_csv(node_output_file, index=False)

        print(f"Saved Node Attributes to: {node_output_file}")

        print("\n" + "=" * 60)
        print(f"Successfully extracted {len(df_cytoscape)} unique edges.")
        print(f"Saved Cytoscape-ready network to: {output_file}")
        print("=" * 60)

        return {
            "edges_csv": output_file,
            "node_attributes_csv": node_output_file,
            "num_master_regulators": len(master_regulators),
            "num_seed_genes": len(seed_genes),
            "num_unique_edges": len(df_cytoscape),
            "num_nodes": len(df_nodes),
        }

    # ================================================================================
    # Stage pipeline

    def run_paths_of_aging_genes(self) -> dict[str, Any]:
        G, df_network = self.load_network()

        df_consensus_aging_genes = pd.read_csv(self.consensus_aging_genes_path, encoding='utf-8')

        upstream_genes_dict = {
            "upstream_genes_Up_regulated_aging_genes": f"{self.upstream_gene_against_up_aging_genes}",
            "upstream_genes_Down_regulated_aging_genes": f"{self.upstream_gene_against_down_aging_genes}"}

        results = {}
        for file_name, data_path in upstream_genes_dict.items():
            results[file_name] = self.build_and_save_one_direction(G, df_network, df_consensus_aging_genes, file_name, data_path)

        return {
            "output_dir": self.config.output_dir,
            "gene_network": self.gene_network,
            "consensus_aging_genes_path": self.consensus_aging_genes_path,
            "path_cutoff": self.path_cutoff,
            "results": results,
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_paths_of_aging_genes()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_networks/paths_of_aging_genes. "
            "Add a branch for it in GeroNetworksPathsOfAgingGenesCommand.execute()."
        )


# ================================================================================
# Ported from unify_data_for_integrated_network.py: merge the UP and
# DOWN pathway exports of the paths_of_aging_genes stage into ONE integrated
# Cytoscape network. Edges present in both directions are tagged 'SHARED';
# node attributes are rebuilt with a priority classification
# (Aging Gene - UP/DOWN > Master Regulator - SHARED/UP/DOWN > Intermediate)
# and enriched with the filtering2 Topological_Score (max of up/down) for
# node-size scaling in Cytoscape.

class GeroNetworksUnifyDataForIntegratedNetworkCommand(ResearchGeroengineGeroNetworksCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    # ================================================================================
    # Inputs

    def load_inputs(self):
        # 1. Load Master Regulators (to get scores and shared status)
        df_mr_down = pd.read_csv(f"{self.upstream_genes_dir}/upstream_genes_Down_regulated_aging_genes.csv")
        df_mr_up = pd.read_csv(f"{self.upstream_genes_dir}/upstream_genes_Up_regulated_aging_genes.csv")

        # 2. Load Network Edges
        df_edge_down = pd.read_csv(f"{self.path_dir}/upstream_genes_Down_regulated_aging_genes.csv")
        df_edge_down['Pathway'] = 'DOWN'

        df_edge_up = pd.read_csv(f"{self.path_dir}/upstream_genes_Up_regulated_aging_genes.csv")
        df_edge_up['Pathway'] = 'UP'

        # 3. Load Node Attributes
        df_node_down = pd.read_csv(f"{self.path_dir}/upstream_genes_Down_regulated_aging_genes_node_attributes.csv")
        df_node_up = pd.read_csv(f"{self.path_dir}/upstream_genes_Up_regulated_aging_genes_node_attributes.csv")

        return df_mr_down, df_mr_up, df_edge_down, df_edge_up, df_node_down, df_node_up

    # ================================================================================
    # STEP A: MERGE EDGES

    def merge_edges(self, df_edge_down, df_edge_up):
        # Combine the edges
        df_edges_merged = pd.concat([df_edge_down, df_edge_up], ignore_index=True)

        # Find edges that exist in BOTH pathways
        def combine_pathways(x):
            paths = set(x)
            if 'UP' in paths and 'DOWN' in paths:
                return 'SHARED'
            return list(paths)[0]

        # Group by Regulator and Target to merge duplicates and combine their 'Pathway' tags
        df_edges_final = df_edges_merged.groupby(['Regulator', 'Target', 'Weight', 'dorothea_level']).agg({
            'Pathway': combine_pathways
        }).reset_index()
        return df_edges_final

    # ================================================================================
    # STEP B: MERGE NODES & ENHANCE ATTRIBUTES

    def build_node_table(self, df_edges_final, df_mr_up, df_mr_down, df_node_up, df_node_down):
        # Get all unique nodes from the final edges
        all_nodes = set(df_edges_final['Regulator']).union(set(df_edges_final['Target']))
        node_data = []

        # Convert MR lists to dictionaries for fast lookup
        mr_up_scores = dict(zip(df_mr_up['Gene'], df_mr_up['Topological_Score']))
        mr_down_scores = dict(zip(df_mr_down['Gene'], df_mr_down['Topological_Score']))

        # Get aging gene lists by looking at the original node attributes
        aging_up = set(df_node_up[df_node_up['NodeType'] == 'Aging Gene']['Gene'])
        aging_down = set(df_node_down[df_node_down['NodeType'] == 'Aging Gene']['Gene'])

        for node in all_nodes:
            node_type = 'Intermediate'
            score_up = mr_up_scores.get(node, 0)
            score_down = mr_down_scores.get(node, 0)

            # 1. Check if it's an Aging Gene
            if node in aging_up:
                node_type = 'Aging Gene - UP'
            elif node in aging_down:
                node_type = 'Aging Gene - DOWN'

            # 2. Check if it's a Master Regulator
            elif node in mr_up_scores and node in mr_down_scores:
                node_type = 'Master Regulator - SHARED'
            elif node in mr_up_scores:
                node_type = 'Master Regulator - UP'
            elif node in mr_down_scores:
                node_type = 'Master Regulator - DOWN'

            # 3. Use the maximum score for node size scaling in Cytoscape
            max_score = max(score_up, score_down)
            if max_score == 0:
                max_score = np.nan  # Leave blank for intermediate/aging genes

            node_data.append({
                'Gene': node,
                'NodeType': node_type,
                'Topological_Score': max_score
            })

        df_nodes_final = pd.DataFrame(node_data)
        return df_nodes_final

    # ================================================================================
    # STEP C: SAVE FILES + stage pipeline

    def run_unify_data_for_integrated_network(self) -> dict[str, Any]:
        df_mr_down, df_mr_up, df_edge_down, df_edge_up, df_node_down, df_node_up = self.load_inputs()

        df_edges_final = self.merge_edges(df_edge_down, df_edge_up)
        df_nodes_final = self.build_node_table(df_edges_final, df_mr_up, df_mr_down, df_node_up, df_node_down)

        edge_output = f"{self.config.output_dir}/{self.model_name}_merged_edges.csv"
        node_output = f"{self.config.output_dir}/{self.model_name}_merged_nodes.csv"

        df_edges_final.to_csv(edge_output, index=False)
        df_nodes_final.to_csv(node_output, index=False)

        print(f"Merge Complete!")
        print(f"Edges saved to: {edge_output}")
        print(f"Nodes saved to: {node_output}")

        return {
            "output_dir": self.config.output_dir,
            "upstream_genes_dir": self.upstream_genes_dir,
            "path_dir": self.path_dir,
            "merged_edges_csv": edge_output,
            "merged_nodes_csv": node_output,
            "num_edges": len(df_edges_final),
            "num_shared_edges": int((df_edges_final['Pathway'] == 'SHARED').sum()) if len(df_edges_final) else 0,
            "num_nodes": len(df_nodes_final),
        }

    # ================================================================================
    # Flow distribution by --mode_run

    def execute(self) -> dict[str, Any]:

        # --mode_run can be used for more various distribution of flow.
        if "run_all" in self.config.mode_run or self.config.mode_run == [""]:
            return self.run_unify_data_for_integrated_network()

        raise ValueError(
            f"Unknown mode_run={self.config.mode_run!r} for gero_networks/unify_data_for_integrated_network. "
            "Add a branch for it in GeroNetworksUnifyDataForIntegratedNetworkCommand.execute()."
        )
