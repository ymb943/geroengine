from __future__ import annotations

# ================================================================================
# research_geroengine_models.py
# Model definitions ported from aging_simulation_model_gene_selection.py.
# Isolated in its own module so that the (slow) scvi import is only paid by
# code that actually uses the model. apps that do not train models do not import
# this module; import LowLevelSCGEN from here (used by hyperparameter_search).

import torch
import torch.nn as nn
from scvi.nn import Encoder, FCLayers

class LowLevelSCGEN(nn.Module):
    def __init__(self, n_input, n_hidden=800, n_latent=100, n_layers=2, dropout_rate=0.2):
        super().__init__()
        self.encoder = Encoder(
            n_input=n_input,
            n_output=n_latent,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            distribution="normal",
            use_batch_norm=True,
            use_layer_norm=False,
            activation_fn=torch.nn.LeakyReLU,
            # THE FIX: Use Softplus instead of the default torch.exp
            var_activation=nn.Softplus()
        )
        self.decoder_layers = FCLayers(
            n_in=n_latent,
            n_out=n_hidden,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout_rate=dropout_rate,
            use_batch_norm=True,
            use_layer_norm=False,
            activation_fn=torch.nn.LeakyReLU
        )
        self.final_layer = nn.Linear(n_hidden, n_input)

    def forward(self, x):
        qz_m, qz_v, z = self.encoder(x)
        h = self.decoder_layers(z)
        recon_x = self.final_layer(h)
        return recon_x, qz_m, qz_v, z
