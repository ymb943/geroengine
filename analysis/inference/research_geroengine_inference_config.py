from __future__ import annotations

# ================================================================================
# research_geroengine_inference_config.py
# The inference app's own config dataclass. This module must stay LIGHT
# (no torch/scanpy imports): research_geroengine_main.py imports it to
# auto-generate CLI arguments before any heavy app code is loaded.
#
# Adding a new argument = adding ONE string field here.
# The CLI flag --inference__{field_name} is generated automatically.
#
# All values are strings. Numbers are converted with int()/float() inside
# research_geroengine_inference_base.py, list literals are parsed with
# ast.literal_eval, and "True"/"False" stay strings and are compared as
# strings (e.g. if self.clamp == "True":).

from dataclasses import dataclass

@dataclass
class ResearchGeroengineInferenceConfig:
    code_name: str = ""
    model_name: str = ""
    cell_type_name: str = ""
    tissue_type_name: str = ""
    gene_names_file: str = ""
    # Trained model checkpoints: {model_path_dir}/trained_model_ep{model_epoch}_test_mouse_{test_old}_{test_young}.pth
    model_path_dir: str = ""
    model_epoch: str = "100"
    clamp: str = "True"
    n_latent: str = "100"
    pca_n_components: str = "100"
    target_platform: str = "facs"
    young_val: str = "3m"
    old_val: str = "24m"
    ood_val: str = "18m"  # used by the future OOD second modes (and alpha_ood)
    sex_info: str = "male"
    excluded_mouse_ids: str = "['3_10_M/3_11_M']"
    seed: str = "42"
    cuda_visible_devices: str = "0"
    # Figures (the original had these calls commented out; enable via args)
    save_manifold_plots: str = "False"
    save_scatter_plots: str = "False"
    path_input_h5ad: str = ""
    # ---- OOD second modes ----
    # Full path to the BASE inference output directory of the same model
    # (the one containing pca_models/ and als_vectors/ saved by mode "base");
    # the OOD runs reuse those frozen baseline artifacts.
    pca_als_model_dir: str = ""

    # Controlled female-transfer extension; original route/defaults unchanged.
    female_training_run_dir: str = ''
    female_clamps: str = "['True', 'False']"
    female_save_expression: str = 'True'
    female_compute_gene_cor: str = 'False'
    female_make_figures: str = 'True'
    female_infer_batchsize: str = '1024'

    # Frozen primary-male checkpoint diagnostic; does not run expression simulation.
    cosine_phase: str = 'run'  # run / discover / preflight / recover / self_test
    cosine_expected_folds: str = '12'
    cosine_existing_csv: str = ''  # explicit historical r_square CSV; never auto-select a run
    cosine_search_roots: str = '[]'  # scoped search for the original cross-sex r_square CSV
    cosine_search_max_files: str = '200'
    cosine_hash_raw_h5ad: str = 'False'  # processed matrices and checkpoints are always hashed
