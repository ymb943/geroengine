from __future__ import annotations

# ================================================================================
# research_geroengine_hyperparameter_search_config.py
# The hyperparameter_search app's own config dataclass. This module must stay
# LIGHT (no torch/scanpy imports): research_geroengine_main.py imports it to
# auto-generate CLI arguments before any heavy app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --hyperparameter_search__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_hyperparameter_search_base.py, list literals are parsed
# with ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings.

from dataclasses import dataclass

@dataclass
class ResearchGeroengineHyperparameterSearchConfig:
    code_name: str = ""
    model_name: str = ""
    cell_type_name: str = ""
    tissue_type_name: str = ""
    gene_names_file: str = ""
    target_platform: str = "facs"
    young_val: str = "3m"
    old_val: str = "24m"
    ood_val: str = ""  # only used when load_and_preprocess_data is called with ood_sex (OOD age value)
    sex_info: str = "male"
    excluded_mouse_ids: str = "['3_10_M/3_11_M']"
    # Ablation space (2D grid: latent_dims x betas)
    latent_dims: str = "[50, 100, 200]"
    betas: str = "[1e-05, 0.0001, 0.001, 0.01, 0.1]"
    # Training parameters (train_epochs kept slightly lower to speed up the massive grid search)
    train_epochs: str = "60"
    train_batchsize: str = "256"
    lr: str = "1e-3"
    seed: str = "42"
    cuda_visible_devices: str = "0"
    path_input_h5ad: str = ""
