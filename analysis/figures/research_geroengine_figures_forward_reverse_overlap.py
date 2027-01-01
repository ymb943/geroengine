from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
import os

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize, scaled_fontsize
from figures.research_geroengine_figures_labels import (
    CLAMP_CONDITION_DISPLAY, DELTA_JACCARD_TITLE, DELTA_JACCARD_YLABEL, OVERLAP_COUNT_YLABEL,
    OVERLAP_JACCARD_TITLE, OVERLAP_JACCARD_YLABEL, OVERLAP_LEGEND, OVERLAP_PARTITION_TITLE, OVERLAP_SUPTITLE)


class ForwardReverseTargetOverlapFigure(FigureGenerator):
    """
    Forward-vs-reverse GeroTarget (consensus-target) overlap visualization.

    This class generates separate figures for:
        1. Standard clamped overlap
        2. No-clamp overlap
        3. Delta Jaccard after clamp removal

    Required consensus CSV columns:
        - consensus_genes
        - direction

    The class automatically infers whether reverse-direction signs are raw
    old-to-young signs or already aging-oriented.
    """

    BASE = None  # set per instance from the consensus_base_dir argument

    CELL_DIRS = {
        "Microglia": "microglial_cell_Brain_Myeloid",
        "HSC": "hematopoietic_stem_cell_Marrow",
    }

    MODELS = ["VAE", "PCA", "ALS"]
    CELL_TYPES = ["Microglia", "HSC"]

    CONDITION_SPECS = {
        "Clamped": {
            "forward_timestamp": "2026_05_28_20_49_46",
            "reverse_timestamp": "2026_05_25_19_52_01",
            "reverse_direction_mode": "auto",
            "display_name": "Standard clamp",
        },
        "NoClamp": {
            "forward_timestamp": "2026_05_28_13_09_35",
            "reverse_timestamp": "2026_05_28_20_39_47",
            "reverse_direction_mode": "auto",
            "display_name": "No-clamp ablation",
        },
    }

    CATEGORY_ORDER = [
        "Forward-only",
        "Shared sign-consistent",
        "Shared sign-conflict",
        "Reverse-only",
    ]

    CATEGORY_COLORS = {
        "Forward-only": "#9ecae1",
        "Shared sign-consistent": "#238b45",
        "Shared sign-conflict": "#de2d26",
        "Reverse-only": "#fdae6b",
    }

    def __init__(self, output_dir, consensus_base_dir, condition_specs=None):
        super().__init__(output_dir)
        # consensus_base_dir: root holding {cell_dir}/{timestamp}/consensus_aging_genes_*.csv
        # condition_specs: same shape as the class-level CONDITION_SPECS, with the
        # forward/reverse consensus run timestamps for Clamped / NoClamp.
        self.BASE = consensus_base_dir
        if condition_specs is not None:
            self.CONDITION_SPECS = condition_specs

    # -------------------------------------------------------------------------
    # Path helpers
    # -------------------------------------------------------------------------

    def _consensus_path(self, cell_type, model, simulated_direction, timestamp):
        model_lower = model.lower()
        cell_dir = self.CELL_DIRS[cell_type]

        filename = (
            f"consensus_aging_genes_{model_lower}_simulated_"
            f"{simulated_direction}.csv"
        )

        return os.path.join(self.BASE, cell_dir, timestamp, filename)

    # -------------------------------------------------------------------------
    # Direction helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _flip_direction(direction):
        direction = str(direction).strip().lower()

        if direction == "up":
            return "down"

        if direction == "down":
            return "up"

        return direction

    def _reverse_direction_for_comparison(self, reverse_direction, reverse_direction_mode):
        reverse_direction = str(reverse_direction).strip().lower()

        if reverse_direction_mode == "raw_reverse":
            return self._flip_direction(reverse_direction)

        if reverse_direction_mode == "aging_oriented":
            return reverse_direction

        raise ValueError(
            "reverse_direction_mode must be 'raw_reverse' or 'aging_oriented'."
        )

    def _infer_reverse_direction_mode(self, forward_map, reverse_map, fallback="aging_oriented"):
        shared_genes = set(forward_map.keys()) & set(reverse_map.keys())

        raw_same = 0
        raw_opposite = 0

        for gene in shared_genes:
            forward_direction = str(forward_map[gene]).strip().lower()
            reverse_direction = str(reverse_map[gene]).strip().lower()

            if forward_direction == reverse_direction:
                raw_same += 1
            elif forward_direction == self._flip_direction(reverse_direction):
                raw_opposite += 1

        if raw_opposite > raw_same:
            inferred_mode = "raw_reverse"
        elif raw_same > raw_opposite:
            inferred_mode = "aging_oriented"
        else:
            inferred_mode = fallback if fallback in ["raw_reverse", "aging_oriented"] else "aging_oriented"

        return inferred_mode, raw_same, raw_opposite

    # -------------------------------------------------------------------------
    # CSV loading
    # -------------------------------------------------------------------------

    @staticmethod
    def _find_column(df, candidates):
        normalized = {col.lower().strip(): col for col in df.columns}

        for candidate in candidates:
            key = candidate.lower().strip()
            if key in normalized:
                return normalized[key]

        raise ValueError(f"Could not find any of these columns: {candidates}")

    def _load_gene_direction_map(self, csv_path):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Consensus gene file not found: {csv_path}")

        df = pd.read_csv(csv_path)

        gene_col = self._find_column(
            df,
            candidates=["consensus_genes", "gene", "genes", "symbol"],
        )

        direction_col = self._find_column(
            df,
            candidates=["direction", "regulation", "sign"],
        )

        df = df[[gene_col, direction_col]].dropna().copy()
        df[gene_col] = df[gene_col].astype(str).str.strip()
        df[direction_col] = df[direction_col].astype(str).str.lower().str.strip()
        df = df[df[direction_col].isin(["up", "down"])]

        direction_nunique = df.groupby(gene_col)[direction_col].nunique()
        conflicted = direction_nunique[direction_nunique > 1]

        if len(conflicted) > 0:
            conflicted_genes = ", ".join(conflicted.index[:20].tolist())
            raise ValueError(
                f"Genes with conflicting direction labels in {csv_path}: "
                f"{conflicted_genes}"
            )

        df = df.drop_duplicates(subset=[gene_col])

        return dict(zip(df[gene_col], df[direction_col]))

    # -------------------------------------------------------------------------
    # Table construction
    # -------------------------------------------------------------------------

    def _summarize_one_model(self, condition_key, cell_type, model):
        spec = self.CONDITION_SPECS[condition_key]

        forward_path = self._consensus_path(
            cell_type=cell_type,
            model=model,
            simulated_direction="old",
            timestamp=spec["forward_timestamp"],
        )

        reverse_path = self._consensus_path(
            cell_type=cell_type,
            model=model,
            simulated_direction="young",
            timestamp=spec["reverse_timestamp"],
        )

        forward_map = self._load_gene_direction_map(forward_path)
        reverse_map = self._load_gene_direction_map(reverse_path)

        configured_mode = spec.get("reverse_direction_mode", "auto")

        if configured_mode == "auto":
            inferred_mode, raw_same, raw_opposite = self._infer_reverse_direction_mode(
                forward_map=forward_map,
                reverse_map=reverse_map,
                fallback="aging_oriented",
            )
        elif configured_mode in ["raw_reverse", "aging_oriented"]:
            inferred_mode = configured_mode
            _, raw_same, raw_opposite = self._infer_reverse_direction_mode(
                forward_map=forward_map,
                reverse_map=reverse_map,
                fallback=configured_mode,
            )
        else:
            raise ValueError(
                "reverse_direction_mode must be 'auto', 'raw_reverse', or "
                "'aging_oriented'."
            )

        forward_genes = set(forward_map.keys())
        reverse_genes = set(reverse_map.keys())
        shared_genes = forward_genes & reverse_genes

        forward_only = sorted(forward_genes - reverse_genes)
        reverse_only = sorted(reverse_genes - forward_genes)

        shared_sign_consistent = []
        shared_sign_conflict = []

        for gene in sorted(shared_genes):
            forward_direction = forward_map[gene]
            reverse_direction_raw = reverse_map[gene]

            reverse_direction_aging_oriented = self._reverse_direction_for_comparison(
                reverse_direction_raw,
                reverse_direction_mode=inferred_mode,
            )

            if forward_direction == reverse_direction_aging_oriented:
                shared_sign_consistent.append(gene)
            else:
                shared_sign_conflict.append(gene)

        union_size = len(forward_genes | reverse_genes)

        summary_row = {
            "Condition": condition_key,
            "Condition_Display": spec["display_name"],
            "Cell_Type": cell_type,
            "Model": model,

            "Forward_n": len(forward_genes),
            "Reverse_n": len(reverse_genes),
            "Union_n": union_size,

            "Shared_any_n": len(shared_genes),
            "Shared_sign_consistent_n": len(shared_sign_consistent),
            "Shared_sign_conflict_n": len(shared_sign_conflict),

            "Forward_only_n": len(forward_only),
            "Reverse_only_n": len(reverse_only),

            "Jaccard_any": len(shared_genes) / union_size if union_size else np.nan,
            "Jaccard_sign_consistent": (
                len(shared_sign_consistent) / union_size if union_size else np.nan
            ),
            "Shared_fraction_of_forward": (
                len(shared_sign_consistent) / len(forward_genes)
                if len(forward_genes) else np.nan
            ),
            "Shared_fraction_of_reverse": (
                len(shared_sign_consistent) / len(reverse_genes)
                if len(reverse_genes) else np.nan
            ),

            "Raw_same_direction_shared_n": raw_same,
            "Raw_opposite_direction_shared_n": raw_opposite,
            "Reverse_direction_mode": inferred_mode,

            "Forward_path": forward_path,
            "Reverse_path": reverse_path,
        }

        count_rows = [
            {
                "Condition": condition_key,
                "Condition_Display": spec["display_name"],
                "Cell_Type": cell_type,
                "Model": model,
                "Category": "Forward-only",
                "Count": len(forward_only),
            },
            {
                "Condition": condition_key,
                "Condition_Display": spec["display_name"],
                "Cell_Type": cell_type,
                "Model": model,
                "Category": "Shared sign-consistent",
                "Count": len(shared_sign_consistent),
            },
            {
                "Condition": condition_key,
                "Condition_Display": spec["display_name"],
                "Cell_Type": cell_type,
                "Model": model,
                "Category": "Shared sign-conflict",
                "Count": len(shared_sign_conflict),
            },
            {
                "Condition": condition_key,
                "Condition_Display": spec["display_name"],
                "Cell_Type": cell_type,
                "Model": model,
                "Category": "Reverse-only",
                "Count": len(reverse_only),
            },
        ]

        gene_rows = []

        def append_gene_row(
            gene,
            overlap_class,
            forward_direction,
            reverse_direction_raw,
            sign_consistent,
        ):
            reverse_oriented = (
                self._reverse_direction_for_comparison(reverse_direction_raw, inferred_mode)
                if pd.notnull(reverse_direction_raw)
                else np.nan
            )

            gene_rows.append({
                "Condition": condition_key,
                "Condition_Display": spec["display_name"],
                "Cell_Type": cell_type,
                "Model": model,
                "Gene": gene,
                "Overlap_Class": overlap_class,
                "Forward_Direction": forward_direction,
                "Reverse_Direction_Raw": reverse_direction_raw,
                "Reverse_Direction_Aging_Oriented": reverse_oriented,
                "Sign_Consistent": sign_consistent,
                "Reverse_direction_mode": inferred_mode,
            })

        for gene in forward_only:
            append_gene_row(
                gene=gene,
                overlap_class="Forward-only",
                forward_direction=forward_map[gene],
                reverse_direction_raw=np.nan,
                sign_consistent=np.nan,
            )

        for gene in reverse_only:
            append_gene_row(
                gene=gene,
                overlap_class="Reverse-only",
                forward_direction=np.nan,
                reverse_direction_raw=reverse_map[gene],
                sign_consistent=np.nan,
            )

        for gene in shared_sign_consistent:
            append_gene_row(
                gene=gene,
                overlap_class="Shared sign-consistent",
                forward_direction=forward_map[gene],
                reverse_direction_raw=reverse_map[gene],
                sign_consistent=True,
            )

        for gene in shared_sign_conflict:
            append_gene_row(
                gene=gene,
                overlap_class="Shared sign-conflict",
                forward_direction=forward_map[gene],
                reverse_direction_raw=reverse_map[gene],
                sign_consistent=False,
            )

        return summary_row, count_rows, gene_rows

    def _build_tables(self, condition_keys=None):
        if condition_keys is None:
            condition_keys = ["Clamped", "NoClamp"]

        summary_rows = []
        count_rows = []
        gene_rows = []

        for condition_key in condition_keys:
            for cell_type in self.CELL_TYPES:
                for model in self.MODELS:
                    summary, counts, genes = self._summarize_one_model(
                        condition_key=condition_key,
                        cell_type=cell_type,
                        model=model,
                    )

                    summary_rows.append(summary)
                    count_rows.extend(counts)
                    gene_rows.extend(genes)

        summary_df = pd.DataFrame(summary_rows)
        count_df = pd.DataFrame(count_rows)
        gene_df = pd.DataFrame(gene_rows)

        return summary_df, count_df, gene_df

    def _save_tables(self, summary_df, count_df, gene_df, suffix):
        summary_path = os.path.join(
            self.output_dir,
            f"forward_reverse_overlap_summary_{suffix}.csv",
        )

        count_path = os.path.join(
            self.output_dir,
            f"forward_reverse_overlap_counts_{suffix}.csv",
        )

        gene_path = os.path.join(
            self.output_dir,
            f"forward_reverse_overlap_gene_lists_{suffix}.csv",
        )

        summary_df.to_csv(summary_path, index=False)
        count_df.to_csv(count_path, index=False)
        gene_df.to_csv(gene_path, index=False)

        print(f"Saved: {summary_path}")
        print(f"Saved: {count_path}")
        print(f"Saved: {gene_path}")

    # -------------------------------------------------------------------------
    # Plotting helpers
    # -------------------------------------------------------------------------

    def _draw_partition_panel(self, ax, count_df, title):
        bar_width = 0.74
        group_gap = 0.85

        x_positions = {}
        xticks = []
        xticklabels = []

        current_x = 0
        group_centers = {}

        for cell_type in self.CELL_TYPES:
            group_start = current_x

            for model in self.MODELS:
                x_positions[(cell_type, model)] = current_x
                xticks.append(current_x)
                xticklabels.append(model)
                current_x += 1

            group_end = current_x - 1
            group_centers[cell_type] = (group_start + group_end) / 2
            current_x += group_gap

        max_total = 0

        for cell_type in self.CELL_TYPES:
            for model in self.MODELS:
                x = x_positions[(cell_type, model)]

                sub = count_df[
                    (count_df["Cell_Type"] == cell_type)
                    & (count_df["Model"] == model)
                ]

                total = int(sub["Count"].sum())
                max_total = max(max_total, total)

                bottom = 0

                for category in self.CATEGORY_ORDER:
                    value = int(sub.loc[sub["Category"] == category, "Count"].sum())

                    if value == 0:
                        continue

                    ax.bar(
                        x,
                        value,
                        bottom=bottom,
                        width=bar_width,
                        color=self.CATEGORY_COLORS[category],
                        edgecolor="white",
                        linewidth=0.5,
                        capsize=1.8,
                        alpha=0.7
                    )

                    if category in ["Shared sign-consistent", "Shared sign-conflict"]:
                        ax.text(
                            x,
                            bottom + value / 2,
                            str(value),
                            ha="center",
                            va="center",
                            fontsize=scaled_fontsize(9),
                            fontweight="bold",
                            color="white",
                        )

                    bottom += value

                ax.text(
                    x,
                    bottom + max(1.0, max_total * 0.015),
                    f"n={total}",
                    ha="center",
                    va="bottom",
                    fontsize=scaled_fontsize(8),
                )

        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, rotation=0)
        ax.set_ylabel(OVERLAP_COUNT_YLABEL)
        ax.set_xlabel("")
        ax.set_title(title, fontweight="bold", pad=16)

        ax.set_ylim(0, max_total * 1.18 if max_total > 0 else 1)

        for cell_type, center in group_centers.items():
            ax.text(
                center,
                -0.18,
                cell_type,
                ha="center",
                va="top",
                fontweight="bold",
                transform=ax.get_xaxis_transform(),
            )

        divider_x = (
            x_positions[(self.CELL_TYPES[0], self.MODELS[-1])]
            + x_positions[(self.CELL_TYPES[1], self.MODELS[0])]
        ) / 2

        ax.axvline(
            divider_x,
            color="0.85",
            linestyle="--",
            linewidth=1.0,
            zorder=0,
        )

        sns.despine(ax=ax)

    def _draw_jaccard_panel(self, ax, summary_df, title):
        model_colors = {
            "VAE": self.palette.get("VAE", "#1b9e77"),
            "PCA": self.palette.get("PCA", "#377eb8"),
            "ALS": self.palette.get("ALS", "#ff7f00"),
        }

        # x_base = np.arange(len(self.CELL_TYPES))
        x_base = np.array([0.0, 0.8])
        width = 0.21

        offsets = {
            "VAE": -width,
            "PCA": 0.0,
            "ALS": width,
        }

        for model in self.MODELS:
            heights = []

            for cell_type in self.CELL_TYPES:
                row = summary_df[
                    (summary_df["Cell_Type"] == cell_type)
                    & (summary_df["Model"] == model)
                ]

                if row.empty:
                    heights.append(np.nan)
                else:
                    heights.append(float(row.iloc[0]["Jaccard_sign_consistent"]) * 100.0)

            x = x_base + offsets[model]

            ax.bar(
                x,
                heights,
                width=width,
                color=model_colors[model],
                edgecolor="white",
                linewidth=0.5,
                capsize=1.8,
                label=model,
                alpha=0.7
            )

            for xpos, height in zip(x, heights):
                if np.isnan(height) or height < 1e-9:
                    continue

                ax.text(
                    xpos,
                    height + 2.0,
                    f"{height:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=scaled_fontsize(6.5),
                )

        ax.set_title(title, fontweight="bold", pad=16)
        ax.set_ylabel(OVERLAP_JACCARD_YLABEL)
        ax.set_xlabel("")
        ax.set_xticks(x_base)
        ax.set_xticklabels(self.CELL_TYPES)
        ax.set_ylim(0, 105)
        ax.legend(bbox_to_anchor=(1.01, 1), frameon=False, loc="upper left", fontsize=scaled_fontsize(9))

        sns.despine(ax=ax)

    def _draw_delta_jaccard_panel(self, ax, summary_df):
        model_colors = {
            "VAE": self.palette.get("VAE", "#1b9e77"),
            "PCA": self.palette.get("PCA", "#377eb8"),
            "ALS": self.palette.get("ALS", "#ff7f00"),
        }

        # x_base = np.arange(len(self.CELL_TYPES))
        x_base = np.array([0.0, 0.5])
        width = 0.13

        offsets = {
            "VAE": -width,
            "PCA": 0.0,
            "ALS": width,
        }

        all_deltas = []

        for model in self.MODELS:
            deltas = []

            for cell_type in self.CELL_TYPES:
                row_clamped = summary_df[
                    (summary_df["Condition"] == "Clamped")
                    & (summary_df["Cell_Type"] == cell_type)
                    & (summary_df["Model"] == model)
                ]

                row_noclamp = summary_df[
                    (summary_df["Condition"] == "NoClamp")
                    & (summary_df["Cell_Type"] == cell_type)
                    & (summary_df["Model"] == model)
                ]

                if row_clamped.empty or row_noclamp.empty:
                    delta = np.nan
                else:
                    clamped = float(row_clamped.iloc[0]["Jaccard_sign_consistent"])
                    noclamp = float(row_noclamp.iloc[0]["Jaccard_sign_consistent"])
                    delta = (noclamp - clamped) * 100.0

                deltas.append(delta)
                if np.isfinite(delta):
                    all_deltas.append(delta)

            x = x_base + offsets[model]

            ax.bar(
                x,
                deltas,
                width=width,
                color=model_colors[model],
                edgecolor="white",
                linewidth=0.5,
                capsize=1.8,
                label=model,
                alpha=0.7
            )

            for xpos, delta in zip(x, deltas):
                if not np.isfinite(delta):
                    continue

                # label = f"{delta:+.0f} pp"
                label = f"{delta:+.0f}"
                va = "bottom" if delta >= 0 else "top"
                y = delta + 1.5 if delta >= 0 else delta - 1.5

                ax.text(
                    xpos,
                    y,
                    label,
                    ha="center",
                    va=va,
                    fontsize=scaled_fontsize(9),
                    # rotation=90,
                )

        if all_deltas:
            ymin = min(-10, min(all_deltas) - 8)
            ymax = max(10, max(all_deltas) + 8)
        else:
            ymin, ymax = -10, 10

        ax.axhline(0, color="0.25", linewidth=1.0)
        ax.set_title(DELTA_JACCARD_TITLE, fontweight="bold", pad=16)
        ax.set_ylabel(DELTA_JACCARD_YLABEL)
        ax.set_xlabel("")
        ax.set_xticks(x_base)
        ax.set_xticklabels(self.CELL_TYPES)
        ax.set_ylim(ymin, ymax)
        ax.legend(bbox_to_anchor=(1.23, 1),frameon=False, loc="upper right", fontsize=scaled_fontsize(9))

        sns.despine(ax=ax)

    # -------------------------------------------------------------------------
    # Public drawing methods
    # -------------------------------------------------------------------------

    def draw_condition(self, condition_key):
        if condition_key not in self.CONDITION_SPECS:
            raise ValueError(
                f"Unknown condition_key: {condition_key}. "
                f"Use one of {list(self.CONDITION_SPECS.keys())}."
            )

        summary_df, count_df, gene_df = self._build_tables(condition_keys=[condition_key])

        suffix = condition_key.lower()
        self._save_tables(summary_df, count_df, gene_df, suffix=suffix)

        # Condition qualifier drawn under the suptitle: the shared display name
        # for the known keys (Clamped / NoClamp), else the supplied option.
        display_name = CLAMP_CONDITION_DISPLAY.get(
            condition_key, self.CONDITION_SPECS[condition_key]["display_name"])

        fig = plt.figure(figsize=scaled_figsize(7.8, 3.8, extra_width=1.3))

        gs = fig.add_gridspec(
            nrows=1,
            ncols=2,
            width_ratios=[1.75, 1.0],
            wspace=0.42,
        )

        ax_partition = fig.add_subplot(gs[0, 0])
        ax_jaccard = fig.add_subplot(gs[0, 1])

        self._draw_partition_panel(
            ax_partition,
            count_df,
            title=OVERLAP_PARTITION_TITLE,
        )

        self._draw_jaccard_panel(
            ax_jaccard,
            summary_df,
            title=OVERLAP_JACCARD_TITLE,
        )

        handles = [
            mpatches.Patch(color=self.CATEGORY_COLORS[c], label=OVERLAP_LEGEND.get(c, c))
            for c in self.CATEGORY_ORDER
        ]

        fig.legend(
            handles=handles,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.96),
            ncol=4,
            fontsize=scaled_fontsize(8),
        )

        fig.suptitle(
            f"{OVERLAP_SUPTITLE}\n{display_name}",
            fontsize=scaled_fontsize(13),
            fontweight="bold",
            y=0.985,
            va="bottom",   # two-line title grows upward, clear of the category legend
        )

        fig.subplots_adjust(bottom=0.22, top=0.78)

        self.save_fig(fig, f"Forward_Reverse_Target_Overlap_{condition_key}.png")
        plt.close(fig)

    def draw_delta_jaccard(self):
        summary_df, count_df, gene_df = self._build_tables(
            condition_keys=["Clamped", "NoClamp"]
        )

        self._save_tables(
            summary_df,
            count_df,
            gene_df,
            suffix="clamp_and_noclamp",
        )

        fig, ax = plt.subplots(figsize=scaled_figsize(3.8, 3.8, extra_height=1.15))

        self._draw_delta_jaccard_panel(ax, summary_df)

        # fig.suptitle(
        #     "Clamp Ablation Effect on Target Symmetry",
        #     fontsize=scaled_fontsize(13),
        #     fontweight="bold",
        #     y=1.03,
        # )

        fig.subplots_adjust(bottom=0.18, top=0.84)

        self.save_fig(fig, "Forward_Reverse_Target_Overlap_DeltaJaccard.png")
        plt.close(fig)

    def draw_all_separate(self):
        self.draw_condition("Clamped")
        self.draw_condition("NoClamp")
        self.draw_delta_jaccard()

    def print_summary(self):
        summary_df, _, _ = self._build_tables(condition_keys=["Clamped", "NoClamp"])

        cols = [
            "Condition_Display",
            "Cell_Type",
            "Model",
            "Forward_n",
            "Reverse_n",
            "Union_n",
            "Shared_sign_consistent_n",
            "Shared_sign_conflict_n",
            "Forward_only_n",
            "Reverse_only_n",
            "Jaccard_sign_consistent",
            "Shared_fraction_of_forward",
            "Shared_fraction_of_reverse",
            "Raw_same_direction_shared_n",
            "Raw_opposite_direction_shared_n",
            "Reverse_direction_mode",
        ]

        printable = summary_df[cols].copy()

        for col in [
            "Jaccard_sign_consistent",
            "Shared_fraction_of_forward",
            "Shared_fraction_of_reverse",
        ]:
            printable[col] = printable[col].map(
                lambda x: f"{x:.3f}" if pd.notnull(x) else "NA"
            )

        print(printable.to_string(index=False))

        return summary_df[cols]

    def validate_orientation(self):
        summary_df, _, _ = self._build_tables(condition_keys=["Clamped", "NoClamp"])

        suspicious = summary_df[summary_df["Shared_sign_conflict_n"] > 0]

        if suspicious.empty:
            print("Orientation check passed: no sign-conflict shared genes detected.")
        else:
            print("Orientation check: sign-conflict genes detected.")
            print(
                suspicious[
                    [
                        "Condition_Display",
                        "Cell_Type",
                        "Model",
                        "Shared_sign_consistent_n",
                        "Shared_sign_conflict_n",
                        "Reverse_direction_mode",
                    ]
                ].to_string(index=False)
            )

        return suspicious

