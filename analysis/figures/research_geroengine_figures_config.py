from __future__ import annotations

# ================================================================================
# research_geroengine_figures_config.py
# The figures app's own config dataclass. This module must stay LIGHT
# (no heavy imports): research_geroengine_main.py imports it to auto-generate
# CLI arguments before any app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --figures__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_figures_base.py, list/dict literals are parsed with
# ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings.

from dataclasses import dataclass

@dataclass
class ResearchGeroengineFiguresConfig:
    code_name: str = ""
    # Used by the per-model stages (manifolds_scatters / hyperparameter).
    model_name: str = ""
    # Bar estimator, exactly as the original experiment_name:
    # "mean_in_bar" or "median_in_bar".
    estimator: str = "mean_in_bar"

    # ---- the four inference-condition run directories per cell type ----
    # (metric CSVs sit at each directory root; expression_data/ underneath).
    microglia_main_dir: str = ""
    microglia_rejuvenation_dir: str = ""
    microglia_ood_male_dir: str = ""
    microglia_ood_female_dir: str = ""
    hsc_main_dir: str = ""
    hsc_rejuvenation_dir: str = ""
    hsc_ood_male_dir: str = ""
    hsc_ood_female_dir: str = ""
    # Optional explicit cosine-only CSVs; defaults retain legacy discovery.
    cosine_microglia_csv: str = ""
    cosine_hsc_csv: str = ""

    # ---- forward_reverse_overlap stage ----
    # Root of the gero_targets consensus outputs:
    # {consensus_base_dir}/{cell_dir}/{timestamp}/consensus_aging_genes_*.csv
    consensus_base_dir: str = ""
    # Same shape as the original CONDITION_SPECS: forward/reverse consensus
    # run timestamps per Clamped/NoClamp condition (dict literal string).
    overlap_condition_specs: str = "{'Clamped': {'forward_timestamp': '', 'reverse_timestamp': '', 'reverse_direction_mode': 'auto', 'display_name': 'Standard clamp'}, 'NoClamp': {'forward_timestamp': '', 'reverse_timestamp': '', 'reverse_direction_mode': 'auto', 'display_name': 'No-clamp ablation'}}"

    # ---- forward_reverse_lfc_correlation stage ----
    # Directory holding the merged LOPO LFC files
    # (Reverse{T/F}_Clamp{T/F}_{model}_{tissue}.csv).
    lfc_base_dir: str = ""

    # ---- manifolds_scatters stage ----
    max_plots_per_condition: str = "1"
    run_pca: str = "True"
    run_tsne: str = "False"
    run_umap: str = "False"
    # Manifold (PCA/tSNE/UMAP) 3-panel layout. "classic" = historical output
    # (per-panel "PCA 1"/"PCA 2" labels, free aspect). "square_shared" =
    # square axes boxes, ONE shared x label under the center panel and ONE
    # y label beside the left panel, legend pulled tight with long entries
    # wrapped - the same layout the female_arms_crosssex examples use.
    pca_panel_layout: str = "classic"

    # ---- hyperparameter stage ----
    hp_data_path: str = ""

    # ---- female_arms_crosssex route (audit-corrected display) ----
    # Arm identity (male_only | young_female_inclusive | female_only_lopo);
    # asserted against the input tables' own metadata before plotting.
    female_arm: str = ""
    # Declared observation level of the input tables
    # (older_target_donor = publication donor summaries; per_evaluation =
    # dependent repeated-evaluation appendix rows).
    female_row_level: str = "older_target_donor"

    # ---- global font scaling (reviewer revision) ----
    # Multiplier applied to EVERY text of every saved figure at save time,
    # without changing figsize, axes layout or panel arrangement.
    # "1.0" keeps current output; e.g. "1.5" for +50% fonts.
    font_scale: str = "1.0"
    # Physical canvas multiplier applied at save time with the axes/margin
    # FRACTIONS untouched (arrangement preserved exactly). Gives the enlarged
    # fonts room so dense figures don't collide. Net font gain at final print
    # size = font_scale / figsize_scale.
    figsize_scale: str = "1.0"

    # ---- bar border emphasis (display only) ----
    # "classic" (default) keeps the historical translucent 0.5 pt hairline
    # edges byte-for-byte. "opaque_white" restrokes every bar with one
    # unfilled fully-opaque white outline drawn AFTER all faces (no
    # blend/gradation layers; touching bars share ONE uniform separator of
    # exactly bar_edge_linewidth points). The female_arms_crosssex route
    # already forces this style via its display subclasses regardless of
    # these flags.
    bar_edge_style: str = "classic"
    # Outline width in points (float string). "0.6" matches the classic
    # 0.5 pt edge-union proportion on the current enlarged canvases.
    bar_edge_linewidth: str = "0.6"

    # ---- completed female-transfer review: no fitting or prediction changes ----
    female_review_cohorts: str = "['hsc', 'microglia']"
    female_review_hsc_dir: str = ""
    female_review_microglia_dir: str = ""
    female_review_microglia_training_dir: str = ""
    female_review_make_figures: str = "True"
    female_review_expression_diagnostics: str = "True"
    female_review_diagnostic_arms: str = "['female_only_lopo']"
    female_review_csv_chunksize: str = "128"
    female_review_expression_atol: str = "0.000002"
    female_review_expression_rtol: str = "0.00001"

    # ---- Clamped-only S8/S9-style female-transfer figures ----
    female_s8s9_review_dir: str = ""
    female_s8s9_hsc_dir: str = ""
    female_s8s9_microglia_dir: str = ""
    female_s8s9_cohorts: str = "['microglia', 'hsc']"
    female_s8s9_arms: str = "['male_only', 'young_female_inclusive', 'female_only_lopo']"
    female_s8s9_clamp: str = "True"
    female_s8s9_examples: str = "True"
    female_s8s9_example_source: str = "3_39_F"
    female_s8s9_example_seed: str = "42"
    female_s8s9_example_targets: str = "['18_46_F', '18_47_F']"
    female_s8s9_make_figures: str = "True"
    female_s8s9_csv_chunksize: str = "128"
    female_s8s9_dpi: str = "220"

    # ---- Adapter to existing figure inputs; no new metric/plot implementation ----
    female_existing_cohorts: str = "['microglia', 'hsc']"
    female_existing_arms: str = "['male_only', 'young_female_inclusive', 'female_only_lopo']"
    female_existing_hsc_dir: str = ""
    female_existing_microglia_dir: str = ""
    female_existing_clamp: str = "True"
    female_existing_examples: str = "True"
    female_existing_example_source: str = "3_39_F"
    female_existing_example_seed: str = "42"
    female_existing_example_targets: str = "['18_46_F', '18_47_F']"
    female_existing_link_mode: str = "symlink"
    female_existing_make_figures: str = "True"
    female_existing_debug: str = "False"
    female_existing_dpi: str = "600"

    # Continuous axis avoids repeating bar segments in female-transfer plates.
    female_existing_lfc_layout: str = "linear"

    # Optional frozen-checkpoint completion of the original two-reference MMD.
    # Enable explicitly to reconstruct the reference metrics.
    female_existing_reconstructed_mmd: str = "False"
    female_existing_verify_observed_mmd: str = "True"
    female_existing_save_reconstructed: str = "False"

    # Read a completed adapter export; no checkpoint restoration or MMD rerun.
    # Empty string preserves the original fresh-computation path.
    female_existing_completed_dir: str = ""

    # Reviewer-scoped, read-only reporting. New experiments are not scheduled.
    reviewer_completed_dir: str = ""
    reviewer_base_summary: str = "True"
    reviewer_method_evidence: str = "True"
    reviewer_expected_folds: str = "12"
    reviewer_run_records: str = "[]"

    # Saved-data completion for female_arms_crosssex (no training/MMD rerun).
    # Enable explicitly to complete the saved metrics.
    female_complete_metrics: str = "False"
    female_examples: str = "False"
    female_completion_phase: str = "run"
    female_completion_completed_dir: str = ""
    female_completion_hsc_inference_dir: str = ""
    female_completion_microglia_inference_dir: str = ""
    female_example_source: str = "3_39_F"
    female_example_seed: str = "42"
    female_example_targets: str = "['18_46_F', '18_47_F']"
    female_example_link_mode: str = "symlink"
    female_debug_figures: str = "False"

    # Read-only publication figures/tables for completed depth-variance runs.
    depth_cohorts: str = "['microglia', 'hsc']"
    depth_microglia_dir: str = ""
    depth_hsc_dir: str = ""
    depth_dpi: str = "600"
    depth_make_figures: str = "True"

    # ---- S-Figs. 8-10: female-arm shift-variance axis ----
    # "legacy_broken": broken y-axis, same rule as figures__all LFC_Variance_*
    #   (lower axis 0..2x max ALS, so the ~1e-4 ALS bars are visible);
    # "linear": one continuous zero-based axis (ALS bars collapse to ~0).
    female_lfc_layout: str = "legacy_broken"

    # ---- hyperparameter stage: configuration reported in the manuscript ----
    hp_used_latent_dim: str = "100"
    hp_used_kl_beta: str = "0.001"

    # ---- geroregulator_elbow stage (S-Fig. 6), read-only ----
    # find_geroregulators outputs (full reverse-directed PPR rankings,
    # upstream_genes_{Up,Down}_regulated_aging_genes.csv) per cell type.
    elbow_microglia_up_csv: str = ""
    elbow_microglia_down_csv: str = ""
    elbow_hsc_up_csv: str = ""
    elbow_hsc_down_csv: str = ""
    # Same identifier-prefix exclusion as gero_regulators filtering1.
    elbow_excluded_gene_prefixes: str = "['A0A', 'Gm']"
    # Optional filtering1 output directories; when given, the recomputed
    # retained set must equal the saved filtering1 CSVs exactly.
    elbow_microglia_filtered_dir: str = ""
    elbow_hsc_filtered_dir: str = ""
    # Maximum retained gene names listed inside a panel.
    elbow_max_listed_genes: str = "24"

    # ---- training_loss stage (S-Figs. 4-5), read-only ----
    # Parse per-fold "Epoch k/N | Train Loss | Val Loss" lines from model_train
    # output at epoch 1 and every checkpoint_every epochs.
    loss_microglia_log: str = ""
    loss_hsc_log: str = ""
    loss_expected_folds: str = "12"
    loss_log_scale: str = "False"

    # ---- hvg_variance stage (S-Fig. 1) ----
    # Dict literal of the gene_selection app arguments used for this model
    # (the --gene_selection__* arguments, without the prefix).
    # The EXISTING gene_selection QC/filter/HVG methods are re-executed on
    # that input (no fitting); only the normalized-variance table and the
    # figure are written.
    hvg_gene_selection_flags: str = "{}"
    # Optional run_manifest.json of an earlier gene_selection run (e.g. the
    # sequencing_depth_variance run): its "configuration" block supplies the
    # gene_selection arguments (h5ad path, cell type, ages, sex, exclusions,
    # cutoff); hvg_gene_selection_flags entries override single values.
    hvg_source_manifest: str = ""
    # Frozen gene_selection output (gene_names/gene_names.csv); when given,
    # the recomputed HVG set must equal it exactly.
    hvg_gene_names_csv: str = ""
    hvg_log_x: str = "True"

    # ---- classic routes: significance brackets on the metric panels ----
    # "True": historical output (paired Wilcoxon + BH stars / ns);
    # "False": no brackets (descriptive panels; mean +- SD and points only).
    statistical_annotations: str = "True"
    # Interval on the classic bar panels: "legacy" = seaborn bootstrap 95%
    # interval across rows (historical); "sd" = sample SD across the plotted
    # rows (descriptive); "none" = bars only.
    display_errorbar_mode: str = "legacy"

    # ---- paired_contrasts stage (statistics tables, no figures) ----
    # n_test / n_train mice of one LOYOPO partition (2 held-out / 5 training)
    # for the Nadeau-Bengio overlap-corrected paired t-test.
    contrast_test_train_ratio: str = "0.4"
    # Conditions whose rows are 12 distinct LOYOPO partitions of the primary
    # cohort (the corrected test applies). OOD / cross-sex rows re-evaluate
    # fixed external donors and only get descriptive summaries.
    contrast_corrected_conditions: str = "['Main (24m)', 'Main (3m)']"
    contrast_latex: str = "True"
    # Design sidecar (JSON): declared primary donors, cell types, held-out /
    # training donor counts, seed, clamp, gene panel, training complement and
    # reference policy. Required; NB eligibility is judged against it.
    contrast_design_sidecar: str = ""
    # "False": descriptive outputs only (all 56 NB slots reported as nb_disabled).
    contrast_enable_nb: str = "True"

    # Frozen source runs for figures__revision_labels. Never infer the newest run.
    revision_root: str = ""
    revision_base: str = ""
    revision_reverse: str = ""
    revision_male: str = ""
    revision_female: str = ""
    revision_network_style: str = ""
    revision_clamp_forward: str = ""
    revision_clamp_reverse: str = ""
    revision_no_clamp_forward: str = ""
    revision_no_clamp_reverse: str = ""
    revision_hvg: str = ""
    revision_depth: str = ""
    revision_find: str = ""
    revision_filter: str = ""
    revision_arms: str = ""

    # Publication assembly: validated inputs, no inference or training.
    assembly_root: str = ""
    assembly_source_label: str = ""
    assembly_figures: str = "all"
    assembly_width_mm: str = "159.2"
    assembly_dpi: str = "600"
    assembly_axis_width: str = "191"
    assembly_axis_height: str = "172"
    assembly_row_gap: str = "26"
    assembly_break_gap: str = "11"
    assembly_font_scale: str = "1.0"
    assembly_letter_size: str = "25"

    # PNG export from an existing assembled run and its verified panel inputs.
    dpi_root: str = ""
    dpi_source_label: str = ""
    dpi_panel_label: str = ""
    dpi_values: str = "700,800,900"
    dpi_backend: str = "auto"
