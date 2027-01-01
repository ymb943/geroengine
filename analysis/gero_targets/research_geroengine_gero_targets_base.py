from __future__ import annotations

import ast
import os

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Common base command for the gero_targets app.
# Stage 1 (consensus) is ported from concensus_genes_for_master_regulator.py
# and stage 2 (gsea) is ported from gsea.py: Enrichr pathway
# enrichment of the consensus gerotargets against the HVG background. This
# app is pandas/numpy post-processing — no torch/scanpy, so it deliberately
# does NOT import research_geroengine_env (fast startup, runs anywhere);
# gseapy/matplotlib are imported lazily only by the gsea stage.
# All outputs go under self.config.output_dir.

class ResearchGeroengineGeroTargetsCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineGeroTargetsConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)
        # Numbers -> int/float, list literals -> ast.literal_eval.
        # "True"/"False" remain strings on purpose.

        self.time_label = self.config.time_label
        self.code_name = app.code_name
        self.model_name = app.model_name
        self.data_marker = app.data_marker
        self.expression_dir = app.expression_dir

        self.threshold_val = ast.literal_eval(app.threshold)  # [up_thr, down_thr]
        self.rejuvenation = app.rejuvenation  # "True"/"False" string
        self.clamp = app.clamp                # "True"/"False" string (label only)
        self.top_n_genes = int(app.top_n_genes)
        self.consensus_threshold_folds = app.consensus_threshold_folds  # "all" or int string

        # gsea stage
        self.gene_names_file = app.gene_names_file
        self.consensus_dir = app.consensus_dir
        self.gsea_model_specs = ast.literal_eval(app.gsea_model_specs)  # [[label, marker], ...]
        self.gene_sets = ast.literal_eval(app.gene_sets)
        self.organism = app.organism
        self.enrichr_cutoff = float(app.enrichr_cutoff)
        self.fdr_threshold = float(app.fdr_threshold)
        self.top_n_pathways = int(app.top_n_pathways)

        # merge_lfc stage
        self.lfc_source_dirs = ast.literal_eval(app.lfc_source_dirs)  # {model_name: [dir, ...]}

        # ================================================================================
        # Output directory from --output_dir

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)
