from __future__ import annotations

# ================================================================================
# research_geroengine_gero_regulators_config.py
# The gero_regulators app's own config dataclass. This module must stay LIGHT
# (no heavy imports): research_geroengine_main.py imports it to auto-generate
# CLI arguments before any app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --gero_regulators__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_gero_regulators_base.py, list literals are parsed with
# ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings.

from dataclasses import dataclass

@dataclass
class ResearchGeroengineGeroRegulatorsConfig:
    code_name: str = ""
    # Full OmniPath API URL for the DoRothEA mouse GRN (no path composition;
    # organisms=10090 is the mouse NCBI tax id, genesymbols=yes forces gene
    # names in the response).
    omnipath_url: str = "https://omnipathdb.org/interactions?datasets=dorothea&organisms=10090&fields=dorothea_level,sources,references&genesymbols=yes"
    # DoRothEA confidence levels to keep (list literal string).
    confidence_levels: str = "['A', 'B', 'C']"
    # Uniform edge weight assigned for topological PageRank / Random Walk.
    edge_weight: str = "1.0"
    # HTTP timeout in seconds for the OmniPath download.
    request_timeout: str = "300"
    # ---- find_geroregulators stage ----
    # Full path to the DoRothEA edge table produced by the
    # gene_network_construction stage (geroregulator_network_edges.csv).
    gene_network: str = ""
    # Full path to the consensus aging genes CSV produced by the gero_targets
    # app (consensus_aging_genes_vae_simulated_old.csv).
    input_data_path: str = ""
    # Personalized-PageRank damping: probability of walking to a neighbor
    # (1 - alpha teleports back to the seed genes).
    pagerank_alpha: str = "0.85"
    # How many top upstream regulators to print per seed type.
    top_print_n: str = "10"
    # ---- filtering1_for_geroregulators stage ----
    # Full paths to the up/down upstream_genes CSVs produced by the
    # find_geroregulators stage.
    input_up_data_path: str = ""
    input_down_data_path: str = ""
    # Gene-name prefixes filtered out as unmapped/computational proteins.
    excluded_gene_prefixes: str = "['A0A', 'Gm']"
    # Save the elbow-cutoff visualization PNG per seed type.
    save_elbow_plot: str = "True"
    # ---- filtering2_for_geroregulators stage ----
    # Recorded for provenance; the output path is handled by --output_dir.
    model_name: str = ""
    # Full path to the gero_targets consensus CSV (seed genes by direction).
    consensus_aging_genes_path: str = ""
    # Full paths to the elbow-filtered up/down rankings from filtering1.
    upstream_gene_against_up_aging_genes: str = ""
    upstream_gene_against_down_aging_genes: str = ""
    # Ruthless cutoff: keep regulators controlling at least min_targets seeds
    # within max_path_length network steps AND with Topological_Score above
    # min_topo_score.
    min_targets: str = "3"
    min_topo_score: str = "0.005"
    max_path_length: str = "2"
    # Gene names fully matching this regex are rejected as UniProt-style IDs
    # (all caps/digits, length >= 6), not real mouse gene symbols.
    invalid_gene_regex: str = "[A-Z0-9]{6,}"
    # ---- random_seed_control stage ----
    # One run covers several models (cell types). The per-model values below
    # are comma-separated strings in the SAME order as control_model_names
    # (no spaces needed; a list literal such as "['a', 'b']" is also accepted).
    # "run": the full control. "self_test": only the fast, data-free checks.
    control_phase: str = "run"
    # Labels of the models, e.g. "microglia,hsc".
    control_model_names: str = ""
    # Full path of each model's gero_targets consensus CSV (seed genes).
    control_consensus_paths: str = ""
    # Directory of each model's filtering2_for_geroregulators output (the
    # FINAL regulator CSVs behind the reported network), or "none" to skip the
    # comparison with the saved lists.
    control_final_regulator_dirs: str = ""
    # Full path of each model's gene_selection gene_names.csv (the genes the
    # model could select as targets = the pool the random genes are drawn
    # from), or "none" to draw from all target genes of the network.
    control_background_gene_files: str = ""
    # The filtering2 thresholds that were used per model, e.g. "3,4" and
    # "0.005,0.01".
    control_min_targets: str = ""
    control_min_topo_scores: str = ""
    # Number of random gene sets per model, direction and drawing rule.
    control_n_random_sets: str = "10000"
    control_random_seed: str = "42"
    # Random sets scored together in one matrix (memory = nodes x batch x 8 bytes).
    control_batch_size: str = "500"
    # A regulator is reported as above random when its adjusted share (q) is
    # at or below this value.
    control_q_threshold: str = "0.05"
    # "True": download the table again (omnipath_url exactly as stage 1 uses
    # it, plus one download with the levels below named in the URL) to show
    # which confidence levels the server returns and what a corrected network
    # would give. A failed download is reported and the run continues.
    control_refresh_network: str = "True"
    # Confidence levels named in the second download, e.g. "A,B,C".
    control_refresh_levels: str = "A,B,C"
    # Optional full URL (or local file) for the second download; "" = built
    # from omnipath_url by adding &dorothea_levels=<control_refresh_levels>.
    control_refresh_levels_url: str = ""
    # The drawing rule that decides the mark (*) of a regulator: "matched"
    # (random genes with a similar number of regulators as the real seed
    # genes) or "uniform" (any gene of the pool). Both are always computed.
    control_primary_rule: str = "matched"
    # "matched" rule: the pool genes are ordered by their number of regulators
    # and neighbouring counts are merged until a group holds at least this
    # many genes (Rosenthal et al. 2021 used 10).
    control_matched_min_group_size: str = "10"
    # Third check: the REAL seed genes on rewired networks (links switched so
    # that every regulator keeps its number of targets and every gene its
    # number of regulators). Number of rewired networks; "0" skips the check.
    control_n_rewired_networks: str = "10000"
    # Attempted link switches per rewired network = this number x number of links.
    control_rewire_switches_per_link: str = "10"
    # Worker processes for the random gene sets and the rewired networks.
    # "1" = everything in one process. The results do not depend on it.
    control_n_workers: str = "1"
    # Output directories of the EARLIER runs, per model, so this run can be
    # compared with them step by step ("none" skips a comparison):
    # find_geroregulators (ranking), filtering1_for_geroregulators (list above
    # the elbow), and gero_networks paths_of_aging_genes (direct links).
    # control_final_regulator_dirs above is the filtering2 directory.
    control_find_dirs: str = ""
    control_filtering1_dirs: str = ""
    control_path_dirs: str = ""
    # Name in the network -> symbol printed in the tables for the manuscript,
    # e.g. "Tp53:Trp53" (several pairs: comma-separated). The network name is
    # never changed.
    control_display_symbols: str = "Tp53:Trp53"
    # "True": copy the input files of this run (each up to 2 MB) into
    # <output_dir>/inputs_copy, with sizes, dates and hashes.
    control_copy_inputs: str = "True"
    # Network names that are UniProt accessions (the OmniPath table gives the
    # accession where it has no gene symbol for a mouse protein).
    # "none"    : the saved network is used as it is.
    # "table"   : the accessions are replaced by the gene symbols of
    #             control_name_table.
    # "uniprot" : the UniProt service is asked for the gene symbols first; the
    #             table is used for what the service does not answer, and the
    #             run reports where the two differ.
    control_name_source: str = "none"
    # Accession -> gene symbol: a JSON file with the key "gene_symbols", or a
    # CSV file with the columns node_name and gene_symbol. "" = the table kept
    # with the code,
    # gero_regulators/resources/accession_gene_symbols_uniprot_2026_11_28.json
    control_name_table: str = ""
    # Address of the UniProt service that returns entries by accession.
    control_name_lookup_url: str = "https://rest.uniprot.org/uniprotkb/accessions"
    # Name in the network -> name of the same gene in the expression data,
    # applied after the gene symbols, e.g. "Tf:Trf" (several pairs:
    # comma-separated). Needs control_name_source "table" or "uniprot".
    control_name_aliases: str = ""
    # Optional publication output on the corrected mouse graph.
    control_publish_figure6: str = "False"
    control_original_network_sha256: str = ""
    # Optional additional, previously audited mouse accession evidence.
    control_mouse_evidence_path: str = ""
    # Directory containing the published, combined Figure 6 CSVs and their render audit.
    cytoscape_source_dir: str = ""
    # Final manuscript Figure 6 (explicit paths are inside the selected container).
    figure6_nodes_csv: str = ""
    figure6_links_csv: str = ""
    figure6_style_json: str = ""
    # URL-safe Base64 UTF-8 JSON. The "full." prefix selects a complete style.
    figure6_style_overrides: str = ""
