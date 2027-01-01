from __future__ import annotations

import ast
import os

import research_geroengine_data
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
# Common base command for the model_train app.
# Ported from the active (non-commented) part of aging_simulation_model.py.
# Data loading uses the shared validated loader in
# research_geroengine_data.py, per-LOPO-fold VAE training in the run file.

class ResearchGeroengineModelTrainCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineModelTrainConfig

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

        # Training Parameters
        self.train_epochs = int(app.train_epochs)
        self.n_latent = int(app.n_latent)
        self.train_batchsize = int(app.train_batchsize)
        self.kl_beta = float(app.kl_beta)
        self.rl_value = float(app.rl_value)
        self.seed = int(app.seed)
        self.checkpoint_every = int(app.checkpoint_every)
        self.spike_loss_threshold = float(app.spike_loss_threshold)
        self.save_loss_plot = app.save_loss_plot  # "True"/"False" string

        self.path_input_h5ad = app.path_input_h5ad
        self.path_compartment_csv = app.path_compartment_csv

        # ================================================================================
        # Runtime environment (seed / numba / device / scanpy / plt rcParams,
        # ported settings from aging_simulation_model.py)

        set_global_seed(self.seed)
        self.device, self.num_gpus = setup_compute_environment(app.cuda_visible_devices)
        set_plt_rcparams()

        # ================================================================================
        # Output directory (original: .../aging_simulation_model/{model_name}/{time_label};
        # here {output_base_dir}/{code_name}/{model_name}/{time_label}, consistent
        # with the other apps)

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)

        # Data slots
        self.adata_main = None
        self.adata_ood = None
        self.gene_names = None
        self.df_compartment = None

    # ================================================================================
    # Data loading (shared root-level loader — see research_geroengine_data.py)

    def load_and_preprocess_data(self, ood_sex=""):
        if self.path_compartment_csv != "":
            self.df_compartment = self.load_csv_by_pandas(self.path_compartment_csv)
            # print(self.df_compartment)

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
