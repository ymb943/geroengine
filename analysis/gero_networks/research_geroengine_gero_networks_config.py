from __future__ import annotations

# ================================================================================
# research_geroengine_gero_networks_config.py
# The gero_networks app's own config dataclass. This module must stay LIGHT
# (no heavy imports): research_geroengine_main.py imports it to auto-generate
# CLI arguments before any app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --gero_networks__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_gero_networks_base.py, list literals are parsed with
# ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings.

from dataclasses import dataclass

@dataclass
class ResearchGeroengineGeroNetworksConfig:
    code_name: str = ""
    # Recorded for provenance and used in the banner print; the output path is
    # handled by --output_dir.
    model_name: str = ""
    # Full path to the DoRothEA edge table from the gene_network_construction
    # stage (geroregulator_network_edges.csv).
    gene_network: str = ""
    # Full path to the gero_targets consensus CSV (aging genes by direction).
    consensus_aging_genes_path: str = ""
    # Full paths to the FINAL geroregulator CSVs from the
    # filtering2_for_geroregulators stage (up/down).
    upstream_gene_against_up_aging_genes: str = ""
    upstream_gene_against_down_aging_genes: str = ""
    # all_simple_paths cutoff: "1" = direct regulator->aging-gene edges only
    # (the active setting of the original), "2" = allow one intermediate gene.
    path_cutoff: str = "1"
    # ---- unify_data_for_integrated_network stage ----
    # Directory holding the FINAL geroregulator CSVs from the
    # filtering2_for_geroregulators stage (upstream_genes_{Up,Down}_...csv).
    upstream_genes_dir: str = ""
    # Directory holding the paths_of_aging_genes stage outputs
    # (edge tables + node-attribute tables for both directions).
    path_dir: str = ""
