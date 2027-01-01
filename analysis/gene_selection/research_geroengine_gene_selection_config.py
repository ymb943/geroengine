from __future__ import annotations

# ================================================================================
# research_geroengine_gene_selection_config.py
# The gene_selection app's own config dataclass. This module must stay LIGHT
# (no torch/scanpy imports): research_geroengine_main.py imports it to
# auto-generate CLI arguments before any heavy app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --gene_selection__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_gene_selection_base.py, and "True"/"False" stay strings
# and are compared as strings.

from dataclasses import dataclass

@dataclass
class ResearchGeroengineGeneSelectionConfig:
    code_name: str = ""
    model_name: str = ""
    cell_type_name: str = ""
    tissue_type_name: str = ""
    target_platform: str = "facs"
    young_val: str = "3m"
    old_val: str = "24m"
    sex_info: str = "male"
    excluded_mouse_ids: str = "['3_10_M/3_11_M']"
    variance_cutoff: str = "1.3"
    seed: str = "42"
    cuda_visible_devices: str = "0"
    save_variance_plot: str = "True"
    bootstrap_sampling_for_validation: str = "1000"
    train_epochs: str = "100"
    n_latent: str = "100"
    train_batchsize: str = "256"
    kl_beta: str = "1e-3"
    rl_value: str = "1e-3"
    path_input_h5ad: str = ""
    path_compartment_csv: str = ""

    # Count-depth sensitivity only; original select_hvg defaults are unchanged.
    depth_phase: str = "run"  # run | preflight | self_test
    depth_gene_names_file: str = ""
    depth_reference_h5ad: str = ""  # optional exact historical normalized model input
    depth_quantiles: str = "0.10,0.25,0.50"
    depth_repeats: str = "20"
    depth_min_cells_per_mouse: str = "20"
    depth_expected_cells: str = ""
    depth_expected_donors: str = ""  # young_count,old_count, e.g. 3,4
    depth_batch_columns: str = "batch,batch_id,batch_ID,plate,plate_barcode,channel,library_id,sequencing_batch"
