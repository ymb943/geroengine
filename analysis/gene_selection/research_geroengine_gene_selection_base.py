from __future__ import annotations

import ast
import os

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)
from research_geroengine_env import (
    set_global_seed,
    set_plt_rcparams,
    setup_compute_environment,
)

# ================================================================================
# Common base command for the gene_selection app.
# Responsibilities kept deliberately small after the base subdivision:
#   1. Convert the app's string arguments (config.app) into typed attributes.
#   2. Set up the runtime environment (delegated to ..._env.py).
#   3. Build the app output directory.
# Statistical helpers live in research_geroengine_stats.py, model definitions in research_geroengine_models.py (root level, shared across apps).

class ResearchGeroengineGeneSelectionCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineGeneSelectionConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)
        # Numbers -> int/float here. "True"/"False" remain strings on purpose.

        self.time_label = self.config.time_label
        self.code_name = app.code_name
        self.model_name = app.model_name
        self.cell_types_to_include = [app.cell_type_name]
        self.tissues_to_include = [app.tissue_type_name]

        self.target_platform = app.target_platform
        self.young_val = app.young_val
        self.old_val = app.old_val
        self.sex_info = app.sex_info
        self.excluded_mouse_ids = ast.literal_eval(app.excluded_mouse_ids)

        self.variance_cutoff = float(app.variance_cutoff)
        self.seed = int(app.seed)
        self.save_variance_plot = app.save_variance_plot  # "True"/"False" string

        self.bootstrap_sampling_for_validation = int(app.bootstrap_sampling_for_validation)
        self.train_epochs = int(app.train_epochs)
        self.n_latent = int(app.n_latent)
        self.train_batchsize = int(app.train_batchsize)
        self.kl_beta = float(app.kl_beta)
        self.rl_value = float(app.rl_value)

        self.path_input_h5ad = app.path_input_h5ad
        self.path_compartment_csv = app.path_compartment_csv

        # ================================================================================
        # Runtime environment (ported from aging_simulation_model_gene_selection.py)

        set_global_seed(self.seed)
        self.device, self.num_gpus = setup_compute_environment(app.cuda_visible_devices)
        set_plt_rcparams()

        # ================================================================================
        # Output directory

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)
