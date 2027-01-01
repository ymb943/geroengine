from __future__ import annotations

import ast
import os

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Common base command for the gero_regulators app.
# Stage 1 (gene_network_construction) is ported from
# gene_network_construction.py: download the DoRothEA mouse GRN and
# write the edge table used later for finding gero regulators.
# Stage 2 (find_geroregulators) is ported from master_regulator.py:
# personalized PageRank on the reversed network, seeded by the gero_targets
# consensus genes, to rank upstream master regulators.
# Stage 3 (filtering1_for_geroregulators) is ported from
# master_regulator_filtering.py: clean unmapped genes and apply a
# Kneedle elbow cutoff on the Topological_Score ranking.
# Stage 4 (filtering2_for_geroregulators) is ported from
# master_regulator_filtering2.py: target-coverage test on the
# network plus a ruthless min-targets / min-score cutoff.
# Stage 5 (random_seed_control) is new: it audits the saved network file,
# reproduces the current lists with the unchanged stage 2-4 code and compares
# them with the files of the earlier runs, runs the same pipeline on random
# gene sets and on rewired networks, marks the regulators that are above
# random, and shows what each proposed correction would change. On request
# (control_name_source) it first replaces the network names that are UniProt
# accessions by gene symbols. The network analysis uses pandas, NumPy,
# SciPy and NetworkX. Matplotlib renders the accompanying figures.
# All outputs go under self.config.output_dir.

class ResearchGeroengineGeroRegulatorsCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineGeroRegulatorsConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)
        # Numbers -> int/float, list literals -> ast.literal_eval.
        # "True"/"False" remain strings on purpose.

        self.time_label = self.config.time_label
        self.code_name = app.code_name

        self.omnipath_url = app.omnipath_url
        self.confidence_levels = ast.literal_eval(app.confidence_levels)
        self.edge_weight = float(app.edge_weight)
        self.request_timeout = int(app.request_timeout)

        # find_geroregulators stage
        self.gene_network = app.gene_network
        self.input_data_path = app.input_data_path
        self.pagerank_alpha = float(app.pagerank_alpha)
        self.top_print_n = int(app.top_print_n)

        # filtering1_for_geroregulators stage
        self.input_up_data_path = app.input_up_data_path
        self.input_down_data_path = app.input_down_data_path
        self.excluded_gene_prefixes = ast.literal_eval(app.excluded_gene_prefixes)
        self.save_elbow_plot = app.save_elbow_plot  # "True"/"False" string

        # filtering2_for_geroregulators stage
        self.model_name = app.model_name
        self.consensus_aging_genes_path = app.consensus_aging_genes_path
        self.upstream_gene_against_up_aging_genes = app.upstream_gene_against_up_aging_genes
        self.upstream_gene_against_down_aging_genes = app.upstream_gene_against_down_aging_genes
        self.min_targets = int(app.min_targets)
        self.min_topo_score = float(app.min_topo_score)
        self.max_path_length = int(app.max_path_length)
        self.invalid_gene_regex = app.invalid_gene_regex

        # random_seed_control stage (per-model values: comma-separated strings
        # or list literals, same order as control_model_names)
        self.control_phase = app.control_phase  # "run" / "self_test"
        self.control_model_names = self.parse_string_list(app.control_model_names)
        self.control_consensus_paths = self.parse_string_list(app.control_consensus_paths)
        self.control_final_regulator_dirs = self.parse_string_list(app.control_final_regulator_dirs)
        self.control_background_gene_files = self.parse_string_list(app.control_background_gene_files)
        self.control_min_targets = [int(value) for value in self.parse_string_list(app.control_min_targets)]
        self.control_min_topo_scores = [float(value) for value in self.parse_string_list(app.control_min_topo_scores)]
        self.control_n_random_sets = int(app.control_n_random_sets)
        self.control_random_seed = int(app.control_random_seed)
        self.control_batch_size = int(app.control_batch_size)
        self.control_q_threshold = float(app.control_q_threshold)
        self.control_refresh_network = app.control_refresh_network  # "True"/"False" string
        self.control_refresh_levels = self.parse_string_list(app.control_refresh_levels)
        self.control_refresh_levels_url = app.control_refresh_levels_url
        self.control_primary_rule = app.control_primary_rule  # "matched" / "uniform"
        self.control_matched_min_group_size = int(app.control_matched_min_group_size)
        self.control_n_rewired_networks = int(app.control_n_rewired_networks)
        self.control_rewire_switches_per_link = int(app.control_rewire_switches_per_link)
        self.control_n_workers = int(app.control_n_workers)
        self.control_find_dirs = self.parse_string_list(app.control_find_dirs)
        self.control_filtering1_dirs = self.parse_string_list(app.control_filtering1_dirs)
        self.control_path_dirs = self.parse_string_list(app.control_path_dirs)
        self.control_display_symbols = self.parse_symbol_map(app.control_display_symbols)
        self.control_copy_inputs = app.control_copy_inputs  # "True"/"False" string
        self.control_name_source = app.control_name_source  # "none" / "table" / "uniprot"
        self.control_name_table = app.control_name_table
        self.control_name_lookup_url = app.control_name_lookup_url
        self.control_name_aliases = self.parse_symbol_map(app.control_name_aliases)
        self.control_publish_figure6 = getattr(app, "control_publish_figure6", "False")
        self.control_original_network_sha256 = getattr(app, "control_original_network_sha256", "")
        self.control_mouse_evidence_path = getattr(app, "control_mouse_evidence_path", "")

        # ================================================================================
        # Output directory from --output_dir

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)

    # ================================================================================
    # "a,b" or "['a', 'b']" -> ['a', 'b'] (all values stay strings; "" -> [])

    @staticmethod
    def parse_string_list(text):
        text = str(text).strip()
        if text == "":
            return []
        if text.startswith("["):
            return [str(value).strip() for value in ast.literal_eval(text)]
        return [part.strip() for part in text.split(",")]

    # ================================================================================
    # "Tp53:Trp53,Aaa:Bbb" -> {'Tp53': 'Trp53', 'Aaa': 'Bbb'} ("" -> {})

    @staticmethod
    def parse_symbol_map(text):
        pairs = {}
        for part in ResearchGeroengineGeroRegulatorsCommand.parse_string_list(text):
            if ":" not in part:
                raise ValueError(f"Entry {part!r} must look like Name:Symbol.")
            name, symbol = part.split(":", 1)
            pairs[name.strip()] = symbol.strip()
        return pairs
