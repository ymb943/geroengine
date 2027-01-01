from __future__ import annotations

# ================================================================================
# research_geroengine_figures_labels.py
# Single source of truth for every display string drawn INSIDE the figures
# (panel titles, axis labels, legend entries, reference sub-titles). Wording
# follows the 2026_09_28 figure-label revision of the manuscripts
# (GeroEngine_manuscript_revised_red.tex / GeroEngine_supplementary_minimal_red.tex):
# measurement-specific names instead of interpretive ones ("Mean-Expression
# Association" rather than "Mean-State Accuracy", etc.).
#
# LIGHT module (no matplotlib/pandas imports): safe to import anywhere.
# Internal data keys (Model values such as "Real young", experiment names
# such as "Main (24m)", CSV columns) are NOT changed here; only what is drawn.
#
# Math: axis labels use mathtext ($R^2$, $R_{shift}$ ...). The publication
# style sets mathtext.default = "regular", so math renders in the same font
# as the surrounding label text (one font per axis label).

import textwrap

# --------------------------------------------------------------------------------
# Common performance panels (manuscript Figs. 2-5, panels a-h)

METRIC_TITLES = {
    "state_accuracy": "Mean-Expression Association",
    "trajectory_alignment": "Mean-Shift Correlation",
    "variance": "Predicted Expression Variance",
    "lfc_variance": "Simulated Shift Variance",
    "gene_gene_cor": "Gene–Gene Co-expression\nConcordance",
    "mmd": "Maximum Mean Discrepancy",
    "scatter": "Observed versus Predicted Mean Expression",
    "manifold": "2D {embedding} Projection",
    "cosine": "Male–Female Latent\nAging-Vector Alignment",
}

Y_LABELS = {
    "state_accuracy": "Squared Pearson\ncorrelation ($R^2$)",
    "trajectory_alignment": "Mean-shift\ncorrelation ($R_{shift}$)",
    "variance": "Mean gene-wise\nexpression variance",
    "lfc_variance": "Mean gene-wise\nshift variance",
    "gene_gene_cor": "Co-expression\nconcordance ($R_{ggc}$)",
    # compute_mmd (inference base) returns the biased V-statistic of the
    # SQUARED MMD summed over the three RBF bandwidths (no square root), so
    # the axis names the squared quantity.
    "mmd": "Squared MMD ($\\mathrm{MMD}^2$)",
    "cosine": "Cosine similarity",
}

# --------------------------------------------------------------------------------
# Evaluation conditions. Keys are the INTERNAL experiment names used by the
# loaders ("Main (24m)" ...). Every figure of a condition draws the same
# condition line under its metric title and the same observed/predicted
# population names (month-specific, as the manuscript text requires).

CONDITIONS = {
    "Main (24m)": {
        "title_line": "",                                   # primary figure: metric name only
        "young": "Observed 3-month input",
        "old": "Observed 24-month target",
        "input": "Observed 3-month input",
        "prediction": "Predicted 24-month (GeroSimOld)",
        "observed_target": "Observed\n24-Month Target",
        "reconstructed_target": "VAE-Reconstructed\n24-Month Target",
        "scatter_x": "Observed 24-month mean expression",
        "scatter_y": "Predicted 24-month\nmean expression",
    },
    "Main (3m)": {
        "title_line": "Reverse: Male 24→3 Months",
        "young": "Observed 3-month target",
        "old": "Observed 24-month input",
        "input": "Observed 24-month input",
        "prediction": "Predicted 3-month (GeroSimYoung)",
        "observed_target": "Observed\nYoung Target",
        "reconstructed_target": "VAE-Reconstructed\nYoung Target",
        "scatter_x": "Observed 3-month mean expression",
        "scatter_y": "Predicted 3-month\nmean expression",
    },
    "OOD Male (18m)": {
        "title_line": "Unseen Age: Male 3→18 Months",
        "young": "Observed 3-month input",
        "old": "Observed 18-month target",
        "input": "Observed 3-month input",
        "prediction": "Predicted 18-month (GeroSimOld)",
        "observed_target": "Observed\n18-Month Target",
        "reconstructed_target": "VAE-Reconstructed\n18-Month Target",
        "scatter_x": "Observed 18-month mean expression",
        "scatter_y": "Predicted 18-month\nmean expression",
    },
    "Cross-Sex Female (18m)": {
        "title_line": "Male-Trained: Female 3→18 Months",
        "young": "Observed 3-month female input",
        "old": "Observed 18-month female target",
        "input": "Observed 3-month female input",
        "prediction": "Predicted 18-month female (GeroSimOld)",
        "observed_target": "Observed\n18-Month Target",
        "reconstructed_target": "VAE-Reconstructed\n18-Month Target",
        "scatter_x": "Observed 18-month female mean expression",
        "scatter_y": "Predicted 18-month female\nmean expression",
    },
}

# Neutral fallback when a renderer is used without a known condition.
GENERIC_CONDITION = {
    "old": {
        "title_line": "",
        "young": "Observed young input", "old": "Observed old target",
        "input": "Observed young input", "prediction": "Predicted old (GeroSimOld)",
        "observed_target": "Observed\nOld Target",
        "reconstructed_target": "VAE-Reconstructed\nOld Target",
        "scatter_x": "Observed old mean expression",
        "scatter_y": "Predicted old\nmean expression",
    },
    "young": {
        "title_line": "",
        "young": "Observed young target", "old": "Observed old input",
        "input": "Observed old input", "prediction": "Predicted young (GeroSimYoung)",
        "observed_target": "Observed\nYoung Target",
        "reconstructed_target": "VAE-Reconstructed\nYoung Target",
        "scatter_x": "Observed young mean expression",
        "scatter_y": "Predicted young\nmean expression",
    },
}

# manifolds_scatters discovers expression folders under these names
# (FiguresManifoldsScattersCommand / expression_dirs_for_model).
DISCOVERY_EXPERIMENT_TO_CONDITION = {
    "Main (24m)": "Main (24m)",
    "Main (3m) Rejuvenation": "Main (3m)",
    "OOD Male (18m)": "OOD Male (18m)",
    "Cross-Sex Female (18m)": "Cross-Sex Female (18m)",
}


def condition_labels(experiment, direction="old"):
    """Display names for one evaluation condition (see CONDITIONS)."""
    key = DISCOVERY_EXPERIMENT_TO_CONDITION.get(experiment, experiment)
    if key in CONDITIONS:
        return CONDITIONS[key]
    return GENERIC_CONDITION["young" if direction == "young" else "old"]


def panel_title(metric, experiment=None, extra_line=None):
    """Bold panel title: metric heading + optional condition (or arm) line."""
    title = METRIC_TITLES[metric]
    line = extra_line if extra_line is not None else (
        condition_labels(experiment)["title_line"] if experiment else "")
    return title + ("\n" + line if line else "")


def wrap_label(text, width=20):
    """Wrap long legend entries; explicit newlines are kept as they are."""
    if "\n" in text:
        return text
    return textwrap.fill(text, width)


# --------------------------------------------------------------------------------
# Additional female-training arms (supplementary variance diagnostics A-C)

ARM_TITLE_LINE = {
    "male_only": "A: Male-Only Training",
    "young_female_inclusive": "B: Young-Female-Inclusive Training",
    "female_only_lopo": "C: Female-Only Training",
}

ARM_DISPLAY = {
    "male_only": "A: male-only training (3- and 24-month males); female 3→18-month prediction",
    "young_female_inclusive": ("B: male partitions plus young (3-month) females for representation "
                               "learning; older females withheld; female 3→18-month prediction"),
    "female_only_lopo": ("C: female-only training (3- and 18-month females); evaluated female pair "
                         "excluded; female 3→18-month prediction"),
}

FEMALE_HEADING = "Additional Female-Training Diagnostics: Female 3→18-Month Prediction"

# --------------------------------------------------------------------------------
# Forward-reverse analyses (manuscript Fig. 8)
# 2026-10-05: manuscript term "GeroTarget" replaces "consensus target" / "target"
# in the overlap-figure titles and y label (Forward_Reverse_Target_Overlap_*.png).

CLAMP_CONDITION_DISPLAY = {
    "Clamped": "Standard Clamp",
    "NoClamp": "No-Clamp Ablation",
}

OVERLAP_SUPTITLE = "Forward–Reverse GeroTarget Overlap"
OVERLAP_PARTITION_TITLE = "GeroTarget-Set Partition"
OVERLAP_JACCARD_TITLE = "Sign-Consistent Overlap"
# Keep machine-readable overlap categories stable in all exported data.
OVERLAP_LEGEND = {"Shared sign-conflict": "Shared sign-inconsistent"}
OVERLAP_COUNT_YLABEL = "GeroTarget count"
OVERLAP_JACCARD_YLABEL = "Sign-consistent Jaccard (%)"
DELTA_JACCARD_TITLE = "Change in GeroTarget Overlap\nafter Clamp Removal"
DELTA_JACCARD_YLABEL = "Δ Jaccard (percentage points)"
LFC_CORRELATION_SUPTITLE = "Forward–Reverse\nGene-Effect Correlation"
LFC_CORRELATION_YLABEL = "Forward–reverse log$_2$FC\ncorrelation (Pearson $r$)"

# --------------------------------------------------------------------------------
# Supplementary figures

HYPERPARAMETER_TITLE = "VAE Hyperparameter Sensitivity"
HYPERPARAMETER_XLABEL = "KL weight ($\\beta_{KL}$)"
HYPERPARAMETER_HUE_TITLE = "Latent dimension"
HYPERPARAMETER_YLABEL = "Transcriptomic-shift\ncorrelation ($R_{shift}$)"
HYPERPARAMETER_USED_LABEL = "Configuration used"

LOSS_TITLE = "VAE Training and Held-Out Loss"
LOSS_XLABEL = "Epoch"
# The training objective is reconstruction (summed squared error) + beta*KL;
# the held-out value is the SAME composite objective on the held-out mice,
# so it is not labeled a reconstruction-only loss.
LOSS_YLABEL = "Loss (reconstruction + $\\beta_{KL}$·KL)"
LOSS_TRAIN_LABEL = "Training loss"
LOSS_HELDOUT_LABEL = "Held-out loss"

ELBOW_TITLE = "PPR scores and elbow cutoff"
ELBOW_HISTORICAL_TITLE = "PPR scores and elbow cutoff on the historical network"
ELBOW_XLABEL = "Descending candidate rank"
ELBOW_YLABEL = "PPR score"
ELBOW_CUTOFF_LABEL = "Geometric elbow"
ELBOW_RETAINED_LABEL = "Retained (above elbow)"
ELBOW_SEED_DISPLAY = {
    "up": "Up-regulated {cell} GeroTargets as seeds",
    "down": "Down-regulated {cell} GeroTargets as seeds",
}

HVG_TITLE = "HVG Variance Distribution"
HVG_XLABEL = "Standardized variance"
HVG_YLABEL = "Number of genes"
HVG_THRESHOLD_LABEL = "Threshold ({cutoff})"
HVG_SELECTED_LABEL = "Retained HVGs"
HVG_EXCLUDED_LABEL = "Excluded genes"

DEPTH_DONOR_YLABEL = "Mean gene-wise\nexpression variance\nper mouse"
DEPTH_TITLES = {
    "original_full": "Observed Within-Mouse\nExpression Variance",
    "equalized": "Count-Depth-Equalized\nExpression Variance",
    "depth": "{cell}: Count-Depth Sensitivity",
    "thinning": "Thinning Effect on the Same Eligible Cells",
    "omission": "{cell}: Single-Mouse Omission",
}

CELL_DISPLAY = {
    "microglial_cell_Brain_Myeloid": "Microglia",
    "hematopoietic_stem_cell_Marrow": "HSC",
    "microglia": "Microglia",
    "hsc": "HSC",
}
