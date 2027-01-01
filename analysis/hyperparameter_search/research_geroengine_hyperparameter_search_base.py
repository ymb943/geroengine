from __future__ import annotations

import ast
import os

import research_geroengine_data
import research_geroengine_stats
from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)
from research_geroengine_env import (
    set_global_seed,
    setup_compute_environment,
)

# ================================================================================
# Common base command for the hyperparameter_search app.
# Ported from aging_simulation_hyperparameter_search.py.
#
# load_and_preprocess_data() delegates to the shared, VALIDATED loader in
# research_geroengine_data.py (root level, also used by the model_train app).
# See that module for the validation notes against
# aging_simulation_model_inference_base.py.

class ResearchGeroengineHyperparameterSearchCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineHyperparameterSearchConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)
        # Numbers -> int/float, list literals -> ast.literal_eval.
        # "True"/"False" remain strings on purpose.

        self.time_label = self.config.time_label
        self.code_name = app.code_name
        self.model_name = app.model_name
        self.cell_types_to_include = [app.cell_type_name]
        self.tissues_to_include = [app.tissue_type_name]
        self.gene_names_file = app.gene_names_file

        self.target_platform = app.target_platform
        self.young_val = app.young_val
        self.old_val = app.old_val
        self.ood_val = app.ood_val
        self.sex_info = app.sex_info
        self.excluded_mouse_ids = ast.literal_eval(app.excluded_mouse_ids)

        # 2D Grid Search Parameters
        self.latent_dims = ast.literal_eval(app.latent_dims)
        self.betas = ast.literal_eval(app.betas)

        # Training Parameters
        self.epochs = int(app.train_epochs)
        self.batch_size = int(app.train_batchsize)
        self.lr = float(app.lr)
        self.seed = int(app.seed)

        self.path_input_h5ad = app.path_input_h5ad

        # ================================================================================
        # Runtime environment (seed / numba / device; ported settings)

        set_global_seed(self.seed)
        self.device, self.num_gpus = setup_compute_environment(app.cuda_visible_devices)

        # ================================================================================
        # Output directory
        # NOTE: the original used {output_base_dir}/{code_name}/{time_label} without
        # model_name, so two cell types run with the same time_label overwrote each
        # other's hyperparameter_ablation_results.csv. model_name is added here
        # (consistent with the gene_selection app) to fix that.

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)

        # Data slots (parity with AgingInferenceEngine.__init__)
        self.adata_main = None
        self.adata_ood = None
        self.gene_names = None

    # ================================================================================
    # Data loading (shared root-level loader — see research_geroengine_data.py)

    def load_and_preprocess_data(self, ood_sex=""):
        self.adata_main, self.adata_ood, self.gene_names = research_geroengine_data.load_and_preprocess_tms(
            path_input_h5ad=self.path_input_h5ad,
            target_platform=self.target_platform,
            sex_info=self.sex_info,
            excluded_mouse_ids=self.excluded_mouse_ids,
            young_val=self.young_val,
            old_val=self.old_val,
            cell_types_to_include=self.cell_types_to_include,
            tissues_to_include=self.tissues_to_include,
            gene_names_file=self.gene_names_file,
            ood_sex=ood_sex,
            ood_val=self.ood_val,
        )
        return self.adata_main

    # ================================================================================
    # Shared metrics (root-level stats module)

    def calculate_r_shift(self, old_pred, old_real, young_real):
        return research_geroengine_stats.calculate_r_shift(old_pred, old_real, young_real)
