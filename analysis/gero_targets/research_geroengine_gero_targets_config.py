from __future__ import annotations

# ================================================================================
# research_geroengine_gero_targets_config.py
# The gero_targets app's own config dataclass. This module must stay LIGHT
# (no heavy imports): research_geroengine_main.py imports it to auto-generate
# CLI arguments before any app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --gero_targets__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_gero_targets_base.py, list literals are parsed with
# ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings (e.g. if self.rejuvenation == "True":).

from dataclasses import dataclass

@dataclass
class ResearchGeroengineGeroTargetsConfig:
    code_name: str = ""
    model_name: str = ""
    # Prefix of the simulated-expression CSVs to aggregate, e.g.
    # "vae_simulated_old", "pca_simulated_old", "als_simulated_old"
    # (or "vae_simulated_young" for the future reverse case).
    data_marker: str = ""
    # Full path to the inference expression_data directory (no base_path
    # composition; one full path per run).
    expression_dir: str = ""
    # [up_threshold, down_threshold] on the per-fold log2 fold change:
    # up candidates need LFC > threshold[0], down candidates LFC < threshold[1].
    threshold: str = "[0, 0]"
    # "False": forward simulation (simulated old vs real young).
    # "True": rejuvenation/reverse simulation (real old vs simulated young).
    rejuvenation: str = "False"
    # Label only — recorded in the per-fold LFC filenames to mark which
    # inference clamp setting produced the expression data.
    clamp: str = "True"
    # Top-N up/down genes taken per fold before the consensus count.
    top_n_genes: str = "100"
    # Folds a gene must appear in to be a consensus gene:
    # "all" = 100% consensus across the discovered folds (the original
    # hardcoded 12, which equals "all" for the 12-fold LOPO setup),
    # or an explicit integer string like "12".
    consensus_threshold_folds: str = "all"
    # ---- gsea stage ----
    # Full path to the gene_selection HVG list (gene_names.csv) used as the
    # enrichment BACKGROUND (the tested universe is the model's HVGs, not the
    # whole genome).
    gene_names_file: str = ""
    # Directory holding this model's consensus_aging_genes_{marker}.csv files
    # (the consensus-stage output directory).
    consensus_dir: str = ""
    # [label, data_marker] pairs to run GSEA on (list literal string).
    gsea_model_specs: str = "[['ls', 'als_simulated_old'], ['pca', 'pca_simulated_old'], ['vae', 'vae_simulated_old']]"
    # Enrichr gene-set libraries (list literal string).
    gene_sets: str = "['GO_Biological_Process_2021', 'KEGG_2019_Mouse']"
    organism: str = "mouse"
    enrichr_cutoff: str = "0.05"
    # FDR (adjusted p-value) threshold for the significant table and plot.
    fdr_threshold: str = "0.05"
    # Top pathways shown in the barplot.
    top_n_pathways: str = "10"

    # ---- merge_lfc stage ----
    # Dict literal string: {model_name: [LFC source directory, ...]} — the LFC/
    # subdirectories of this model's consensus runs (forward AND reverse). The
    # per-fold Reverse{R}_Clamp{C}_{marker}_simulated_*_model_XXX.csv files
    # found there are merged into one Reverse{R}_Clamp{C}_{marker}_{model_name}.csv
    # per group in the output directory (the figures app's lfc_base_dir).
    lfc_source_dirs: str = "{}"
