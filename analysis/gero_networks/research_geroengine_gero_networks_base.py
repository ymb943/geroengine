from __future__ import annotations

import os

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Common base command for the gero_networks app — the final geronetwork stage:
# connect the geroregulators (filtering2 survivors) to the gerotargets
# (consensus aging genes) into Cytoscape-ready edge/node tables.
# Stage 1 (paths_of_aging_genes) is ported from
# master_regulator_to_aging_gene_paths.py.
# Stage 2 (unify_data_for_integrated_network) is ported from
# unify_data_for_integrated_network.py: merge the up/down pathway
# tables into one integrated Cytoscape network with SHARED tagging and
# score-enriched node attributes.
# This app is pure pandas/networkx — no torch/scanpy, so it deliberately does
# NOT import research_geroengine_env (fast startup, runs anywhere).
# All outputs go under self.config.output_dir.

class ResearchGeroengineGeroNetworksCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineGeroNetworksConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)
        # Numbers -> int/float. "True"/"False" remain strings on purpose.

        self.time_label = self.config.time_label
        self.code_name = app.code_name
        self.model_name = app.model_name

        self.gene_network = app.gene_network
        self.consensus_aging_genes_path = app.consensus_aging_genes_path
        self.upstream_gene_against_up_aging_genes = app.upstream_gene_against_up_aging_genes
        self.upstream_gene_against_down_aging_genes = app.upstream_gene_against_down_aging_genes
        self.path_cutoff = int(app.path_cutoff)

        # unify_data_for_integrated_network stage
        self.upstream_genes_dir = app.upstream_genes_dir
        self.path_dir = app.path_dir

        # ================================================================================
        # Output directory from --output_dir

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)
