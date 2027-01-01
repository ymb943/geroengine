from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize, scaled_fontsize, tighten_suptitle_gap
from figures.research_geroengine_figures_labels import (
    CLAMP_CONDITION_DISPLAY, LFC_CORRELATION_SUPTITLE, LFC_CORRELATION_YLABEL)


class ForwardReverseContinuousCorrelationFigure(FigureGenerator):
    """
    Continuous no-thresholding companion metric.

    This class computes fold-level Pearson correlations between forward and
    reverse gene-wise LFC vectors across all HVGs / genes.

    Required CSV columns:
        - Gene
        - LFC
        - Fold

    Expected filename pattern:
        Reverse{True/False}_Clamp{True/False}_{model}_{tissue_suffix}.csv

    Example:
        ReverseFalse_ClampFalse_als_hematopoietic_stem_cell_Marrow.csv
        ReverseTrue_ClampTrue_vae_microglial_cell_Brain_Myeloid.csv

    Interpretation:
        - ReverseFalse = forward young-to-old LFC vector.
        - ReverseTrue  = reverse old-to-young LFC vector.
        - The class automatically infers whether ReverseTrue LFCs are already
          aging-oriented or need to be sign-flipped.

    Plot:
        - Bar = mean Pearson r across 12 LOPO folds.
        - Error bar = SD across folds (errorbar="sd").
        - Dots = individual LOPO folds.
    """

    MODELS = ["VAE", "PCA", "ALS"]
    CELL_TYPES = ["Microglia", "HSC"]

    TISSUE_SUFFIX = {
        "Microglia": "microglial_cell_Brain_Myeloid",
        "HSC": "hematopoietic_stem_cell_Marrow",
    }

    CONDITION_SPECS = {
        "Clamped": {
            "clamp_bool": True,
            "display_name": "Standard clamp",
        },
        "NoClamp": {
            "clamp_bool": False,
            "display_name": "No-clamp ablation",
        },
    }

    DEFAULT_LFC_BASE_DIR = "inputs/merged_lfc"

    def __init__(
        self,
        output_dir,
        lfc_base_dir=None,
    ):
        super().__init__(output_dir)
        self.lfc_base_dir = lfc_base_dir or self.DEFAULT_LFC_BASE_DIR

    # -------------------------------------------------------------------------
    # Path helpers
    # -------------------------------------------------------------------------

    def _lfc_path(self, cell_type, model, condition_key, reverse_bool):
        clamp_bool = self.CONDITION_SPECS[condition_key]["clamp_bool"]

        reverse_string = "True" if reverse_bool else "False"
        clamp_string = "True" if clamp_bool else "False"
        model_lower = model.lower()
        tissue_suffix = self.TISSUE_SUFFIX[cell_type]

        filename = (
            f"Reverse{reverse_string}_Clamp{clamp_string}_"
            f"{model_lower}_{tissue_suffix}.csv"
        )

        return os.path.join(self.lfc_base_dir, filename)

    # -------------------------------------------------------------------------
    # Loading helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _find_column(df, candidates):
        normalized = {col.lower().strip(): col for col in df.columns}

        for candidate in candidates:
            key = candidate.lower().strip()
            if key in normalized:
                return normalized[key]

        raise ValueError(f"Could not find any of these columns: {candidates}")

    def _load_lfc_df(self, csv_path):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"LFC file not found: {csv_path}")

        df = pd.read_csv(csv_path)

        gene_col = self._find_column(
            df,
            candidates=["Gene", "gene", "genes", "symbol", "gene_symbol"],
        )

        lfc_col = self._find_column(
            df,
            candidates=["LFC", "lfc", "log2FC", "log2fc", "logFC", "effect_size"],
        )

        fold_col = self._find_column(
            df,
            candidates=["Fold", "fold", "fold_id", "LOPO", "lopo_fold"],
        )

        out = df[[gene_col, lfc_col, fold_col]].copy()
        out = out.rename(
            columns={
                gene_col: "Gene",
                lfc_col: "LFC",
                fold_col: "Fold",
            }
        )

        out["Gene"] = out["Gene"].astype(str).str.strip()
        out["Fold"] = out["Fold"].astype(str).str.strip()
        out["LFC"] = pd.to_numeric(out["LFC"], errors="coerce")

        out = out.dropna(subset=["Gene", "Fold", "LFC"])

        # Collapse duplicated Gene/Fold entries if present.
        out = (
            out.groupby(["Fold", "Gene"], as_index=False)["LFC"]
            .mean()
        )

        return out

    # -------------------------------------------------------------------------
    # Correlation helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _safe_pearson(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]

        if len(x) < 3:
            return np.nan

        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan

        return stats.pearsonr(x, y)[0]

    def _infer_reverse_lfc_orientation(self, merged_df):
        """
        Infers whether reverse LFCs are raw old-to-young or already aging-oriented.

        If corr(forward, reverse) >= corr(forward, -reverse):
            reverse is aging-oriented.

        If corr(forward, -reverse) > corr(forward, reverse):
            reverse is raw old-to-young and should be flipped.
        """
        r_same = self._safe_pearson(
            merged_df["Forward_LFC"].values,
            merged_df["Reverse_LFC"].values,
        )

        r_flip = self._safe_pearson(
            merged_df["Forward_LFC"].values,
            -merged_df["Reverse_LFC"].values,
        )

        if np.isnan(r_same) and np.isnan(r_flip):
            mode = "aging_oriented"
        elif np.isnan(r_same):
            mode = "raw_reverse"
        elif np.isnan(r_flip):
            mode = "aging_oriented"
        elif r_flip > r_same:
            mode = "raw_reverse"
        else:
            mode = "aging_oriented"

        return mode, r_same, r_flip

    @staticmethod
    def _sem(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        if len(values) <= 1:
            return 0.0

        return float(np.std(values, ddof=1) / np.sqrt(len(values)))

    # -------------------------------------------------------------------------
    # Table construction
    # -------------------------------------------------------------------------

    def _merge_forward_reverse(self, forward_df, reverse_df):
        merged = pd.merge(
            forward_df.rename(columns={"LFC": "Forward_LFC"}),
            reverse_df.rename(columns={"LFC": "Reverse_LFC"}),
            on=["Fold", "Gene"],
            how="inner",
        )

        return merged

    def _summarize_one_model(self, condition_key, cell_type, model):
        forward_path = self._lfc_path(
            cell_type=cell_type,
            model=model,
            condition_key=condition_key,
            reverse_bool=False,
        )

        reverse_path = self._lfc_path(
            cell_type=cell_type,
            model=model,
            condition_key=condition_key,
            reverse_bool=True,
        )

        forward_df = self._load_lfc_df(forward_path)
        reverse_df = self._load_lfc_df(reverse_path)

        merged = self._merge_forward_reverse(forward_df, reverse_df)

        if merged.empty:
            raise ValueError(
                f"No shared Fold/Gene rows after merging:\n"
                f"Forward: {forward_path}\n"
                f"Reverse: {reverse_path}"
            )

        reverse_mode, global_r_same, global_r_flip = self._infer_reverse_lfc_orientation(
            merged
        )

        if reverse_mode == "raw_reverse":
            merged["Reverse_LFC_Aging_Oriented"] = -merged["Reverse_LFC"]
        else:
            merged["Reverse_LFC_Aging_Oriented"] = merged["Reverse_LFC"]

        fold_rows = []

        for fold, fold_df in merged.groupby("Fold"):
            r_oriented = self._safe_pearson(
                fold_df["Forward_LFC"].values,
                fold_df["Reverse_LFC_Aging_Oriented"].values,
            )

            r_raw_same = self._safe_pearson(
                fold_df["Forward_LFC"].values,
                fold_df["Reverse_LFC"].values,
            )

            r_raw_flip = self._safe_pearson(
                fold_df["Forward_LFC"].values,
                -fold_df["Reverse_LFC"].values,
            )

            fold_rows.append(
                {
                    "Condition": condition_key,
                    "Condition_Display": self.CONDITION_SPECS[condition_key]["display_name"],
                    "Cell_Type": cell_type,
                    "Model": model,
                    "Fold": fold,
                    "N_Genes": len(fold_df),
                    "Forward_Reverse_LFC_r": r_oriented,
                    "Raw_same_direction_r": r_raw_same,
                    "Raw_flipped_direction_r": r_raw_flip,
                    "Global_raw_same_direction_r": global_r_same,
                    "Global_raw_flipped_direction_r": global_r_flip,
                    "Reverse_direction_mode": reverse_mode,
                    "Forward_path": forward_path,
                    "Reverse_path": reverse_path,
                }
            )

        merged = merged.copy()
        merged["Condition"] = condition_key
        merged["Condition_Display"] = self.CONDITION_SPECS[condition_key]["display_name"]
        merged["Cell_Type"] = cell_type
        merged["Model"] = model
        merged["Reverse_direction_mode"] = reverse_mode
        merged["Forward_path"] = forward_path
        merged["Reverse_path"] = reverse_path

        return fold_rows, merged

    def _build_tables(self, condition_keys=None):
        if condition_keys is None:
            condition_keys = ["Clamped", "NoClamp"]

        fold_rows = []
        merged_tables = []

        for condition_key in condition_keys:
            for cell_type in self.CELL_TYPES:
                for model in self.MODELS:
                    rows, merged = self._summarize_one_model(
                        condition_key=condition_key,
                        cell_type=cell_type,
                        model=model,
                    )

                    fold_rows.extend(rows)
                    merged_tables.append(merged)

        corr_df = pd.DataFrame(fold_rows)
        merged_lfc_df = pd.concat(merged_tables, axis=0, ignore_index=True)

        return corr_df, merged_lfc_df

    def _save_tables(self, corr_df, merged_lfc_df, suffix):
        corr_path = os.path.join(
            self.output_dir,
            f"forward_reverse_lfc_correlation_summary_{suffix}.csv",
        )

        merged_path = os.path.join(
            self.output_dir,
            f"forward_reverse_lfc_merged_values_{suffix}.csv",
        )

        corr_df.to_csv(corr_path, index=False)
        merged_lfc_df.to_csv(merged_path, index=False)

        print(f"Saved: {corr_path}")
        print(f"Saved: {merged_path}")

    # -------------------------------------------------------------------------
    # Plotting
    # -------------------------------------------------------------------------

    def _draw_condition_panel(self, ax, corr_df, condition_key):
        """
        Draws the grouped bar plot with statistical annotations using Seaborn 
        to ensure perfect alignment between the Annotator and the elements.
        """
        model_colors = {
            "VAE": self.palette.get("VAE", "#1b9e77"),
            "PCA": self.palette.get("PCA", "#377eb8"),
            "ALS": self.palette.get("ALS", "#ff7f00"),
        }

        condition_df = corr_df[corr_df["Condition"] == condition_key].copy()
        
        # Determine which models exist to set proper order
        present_models = [m for m in self.MODELS if m in condition_df['Model'].unique()]

        # 1. Base Bar Plot
        sns.barplot(
            data=condition_df, x="Cell_Type", y="Forward_Reverse_LFC_r", hue="Model", 
            hue_order=present_models, palette=model_colors, ax=ax, 
            dodge=True, width=0.6, edgecolor="white", linewidth=0.5, alpha=0.7, 
            errorbar="sd",  # mean +/- SD over folds, as stated in the Fig. 7 caption
            capsize=0.1, err_kws={'linewidth': 1.0, "color": ".2"}, legend=False
        )
        self.apply_bar_edge_style(ax)  # opt-in opaque-white borders (--figures__bar_edge_style)
        
        # 2. Overlay Data Points (Stripplot)
        sns.stripplot(
            data=condition_df, x="Cell_Type", y="Forward_Reverse_LFC_r", hue="Model", 
            hue_order=present_models, palette=model_colors, ax=ax, 
            s=3.6, dodge=True, alpha=0.4, linewidth=0.6, edgecolor='white', legend=False, jitter=0.2
        )

        # 3. Add Stat Annotations
        self._add_stat_annotations(
            ax=ax, 
            df=condition_df, 
            x_col="Cell_Type", 
            y_col="Forward_Reverse_LFC_r", 
            hue_col="Model", 
            hue_order=present_models
        )

        # Formatting
        ax.axhline(0, color="0.25", linewidth=1.0)
        ax.set_title(
            CLAMP_CONDITION_DISPLAY.get(condition_key, self.CONDITION_SPECS[condition_key]["display_name"]),
            fontweight="bold",
            pad=10,
        )

        ax.set_ylabel(LFC_CORRELATION_YLABEL)
        ax.set_xlabel("")
        
        # Dynamic Y-Limits (pad heavily at the top to accommodate p-value brackets)
        y_max = condition_df["Forward_Reverse_LFC_r"].max()
        y_min = condition_df["Forward_Reverse_LFC_r"].min()
        # Headroom above r = 1 for the significance brackets; ticks stay
        # within the valid correlation range.
        ax.set_ylim(min(-0.05, y_min - 0.1), min(1.42, y_max + 0.42))
        ax.set_yticks([t for t in np.arange(-1.0, 1.01, 0.2) if ax.get_ylim()[0] <= t <= 1.0 + 1e-9])
        
        sns.despine(ax=ax)
        
        handles = [plt.Rectangle((0,0),1,1, facecolor=model_colors[m], edgecolor="white", alpha=0.7) for m in present_models]
        ax.legend(handles, present_models, bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)

    # -------------------------------------------------------------------------
    # Public methods
    # -------------------------------------------------------------------------

    def draw_condition(self, condition_key):
        if condition_key not in self.CONDITION_SPECS:
            raise ValueError(
                f"Unknown condition_key: {condition_key}. "
                f"Use one of {list(self.CONDITION_SPECS.keys())}."
            )

        corr_df, merged_lfc_df = self._build_tables(condition_keys=[condition_key])

        self._save_tables(
            corr_df,
            merged_lfc_df,
            suffix=condition_key.lower(),
        )

        fig, ax = plt.subplots(figsize=scaled_figsize(4.5, 3.8, extra_height=1.3))

        self._draw_condition_panel(ax, corr_df, condition_key)

        fig.suptitle(
            LFC_CORRELATION_SUPTITLE,
            fontsize=scaled_fontsize(13),
            fontweight="bold",
            y=0.96,
        )

        fig.subplots_adjust(bottom=0.18, top=0.82)
        plt.tight_layout()
        tighten_suptitle_gap(fig, pad_inches=0.14)  # keep a small clear band under the suptitle
        
        self.save_fig(
            fig,
            f"Forward_Reverse_Continuous_LFC_Correlation_{condition_key}.png",
        )

        plt.close(fig)

    def draw_all_separate(self):
        self.draw_condition("Clamped")
        self.draw_condition("NoClamp")

    def print_summary(self):
        corr_df, _ = self._build_tables(condition_keys=["Clamped", "NoClamp"])

        summary_rows = []

        for (condition, cell_type, model), sub in corr_df.groupby(
            ["Condition", "Cell_Type", "Model"]
        ):
            values = sub["Forward_Reverse_LFC_r"].dropna().values

            if len(values) == 0:
                mean_r = np.nan
                sem_r = np.nan
            else:
                mean_r = float(np.mean(values))
                sem_r = self._sem(values)

            summary_rows.append(
                {
                    "Condition": condition,
                    "Condition_Display": self.CONDITION_SPECS[condition]["display_name"],
                    "Cell_Type": cell_type,
                    "Model": model,
                    "Mean_r": mean_r,
                    "SEM_r": sem_r,
                    "N_Folds": len(values),
                    "Reverse_direction_mode": sub["Reverse_direction_mode"].iloc[0],
                    "Global_raw_same_direction_r": sub["Global_raw_same_direction_r"].iloc[0],
                    "Global_raw_flipped_direction_r": sub["Global_raw_flipped_direction_r"].iloc[0],
                }
            )

        summary_df = pd.DataFrame(summary_rows)

        printable = summary_df.copy()

        for col in [
            "Mean_r",
            "SEM_r",
            "Global_raw_same_direction_r",
            "Global_raw_flipped_direction_r",
        ]:
            printable[col] = printable[col].map(
                lambda x: f"{x:.3f}" if pd.notnull(x) else "NA"
            )

        print(printable.to_string(index=False))

        summary_path = os.path.join(
            self.output_dir,
            "forward_reverse_lfc_correlation_mean_summary.csv",
        )

        summary_df.to_csv(summary_path, index=False)
        print(f"Saved: {summary_path}")

        return summary_df
