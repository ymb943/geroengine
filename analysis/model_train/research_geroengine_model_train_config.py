from __future__ import annotations

# ================================================================================
# research_geroengine_model_train_config.py
# The model_train app's own config dataclass. This module must stay LIGHT
# (no torch/scanpy imports): research_geroengine_main.py imports it to
# auto-generate CLI arguments before any heavy app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --model_train__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_model_train_base.py, list literals are parsed with
# ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings.

from dataclasses import dataclass

@dataclass
class ResearchGeroengineModelTrainConfig:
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
    # Training parameters (ported defaults from aging_simulation_model.py)
    train_epochs: str = "100"
    n_latent: str = "100"
    # TIP: With 3 GPUs, you can likely increase this batch size (e.g., to 6144)
    # to fully utilize the memory and speed up training.
    train_batchsize: str = "256"
    kl_beta: str = "1e-3"
    rl_value: str = "1e-3"
    seed: str = "42"
    cuda_visible_devices: str = "0"
    # Checkpoints are saved (and progress printed) at epoch 1 and every
    # checkpoint_every epochs, exactly as in the original script.
    checkpoint_every: str = "10"
    spike_loss_threshold: str = "5000"
    save_loss_plot: str = "True"
    path_input_h5ad: str = ""
    path_compartment_csv: str = ""

    # Controlled female-transfer extension; original route/defaults unchanged.
    female_run_phase: str = 'preflight'
    female_protocol: str = 'young_female_inclusion'
    female_include_only_arm: str = 'False'
    female_allow_single_donor: str = 'False'
    female_seeds: str = "['42', '43', '44']"
    female_pair_limit: str = '0'
    female_require_cuda: str = 'True'
