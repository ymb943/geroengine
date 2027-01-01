from __future__ import annotations

# ================================================================================
# research_geroengine_env.py
# Runtime environment setup shared by the bio/ML apps (gene_selection, hyperparameter_search, future simulation): seeding, numba thread
# limit, torch device selection, scanpy settings, matplotlib rcParams.
# Free functions so any command (or a notebook) can call them explicitly,
# exactly once, instead of hiding them in a class __init__.

import os
import random
import warnings

import matplotlib.pyplot as plt
import numba
import numpy as np
import scanpy as sc
import torch

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)  # Set once, just in case subprocesses are used

def setup_compute_environment(cuda_visible_devices):
    # 1. Force Numba to use only one thread (this is the key fix for UMAP)
    numba.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    print(f"Using device: {device} with {num_gpus} GPUs available.")

    # NOTE: setting CUDA_VISIBLE_DEVICES after torch import has no real effect.
    # Kept for parity with the original script; to actually restrict GPUs, set
    # it before starting Python:
    #   CUDA_VISIBLE_DEVICES=0 python geroengine_research_main.py --research model_train train ...
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    sc.settings.verbosity = 0
    sc.logging.print_header()

    warnings.filterwarnings("ignore")

    return device, num_gpus

def set_plt_rcparams():
    plt.rcParams.update({
        # 1. Base Font Settings
        'font.size': 10,             # Base font size for the whole plot
        'font.family': 'sans-serif', # Standard for science journals

        # 2. Axes Labels (xlabel and ylabel)
        'axes.labelsize': 14,        # Size of the x and y axis labels
        'axes.titlesize': 14,        # Size of the axes title (ax.set_title)
        # 'axes.titleweight': 'bold',  # Make the title bold by default
        # 'axes.labelweight': 'bold',  # Make x/y labels bold by default

        # 3. Tick Labels (the numbers on the axes)
        'xtick.labelsize': 11,       # Font size of x-axis tick labels
        'ytick.labelsize': 11,       # Font size of y-axis tick labels

        # 4. Legend
        'legend.fontsize': 14,       # Font size of the legend items
        'legend.title_fontsize': 14, # Font size of the legend title

        # 5. Figure Title (plt.suptitle)
        'figure.titlesize': 16,      # Size of the overarching figure title
        'figure.titleweight': 'bold',

        # 6. Formatting & Line Widths
        'axes.linewidth': 1.5,       # Thickness of the plot border
        'xtick.major.width': 1.5,    # Thickness of x-ticks
        'ytick.major.width': 1.5     # Thickness of y-ticks
    })
