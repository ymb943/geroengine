"""Publication panels using the existing variance figure's palette and base.

One axes per figure. No automatic tests, decorative annotations, artificial
replication, or reuse of VAE/PCA/ALS colors for non-model categories.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from figures.research_geroengine_figures_variance import VarianceFigure
from figures.research_geroengine_figures_lib_base import scaled_figsize, scaled_fontsize
from figures.research_geroengine_figures_labels import DEPTH_DONOR_YLABEL, DEPTH_TITLES


class DepthVarianceFigure(VarianceFigure):
    real_young_label = "Young (3m)"
    real_old_label = "Older (24m)"
    publication_strip_titles = "False"

    def __init__(self, output_dir, tables, runs, dpi="600"):
        # Empty metric paths: inherit styling/palette without feeding donor rows
        # into the original inference-fold loader or its statistical tests.
        super().__init__(str(output_dir), {})
        self.tables, self.runs = tables, runs
        self.configure_export(publication="True", debug="False", statistical_annotations="False", dpi=dpi)
        self.panels, self.specifications = [], []
        self.light = self.variance_palette[self.real_young_label]
        self.dark = self.variance_palette[self.real_old_label]
        self.outline = ".2"  # same outline/error-bar tone as VarianceFigure
        self.cell_order = list(dict.fromkeys(tables["donor_values"].cell_type))

    def finish(self, fig, stem, values):
        fig.tight_layout(pad=0.85)
        # Native base exporter provides PNG and editable-text SVG.
        self.save_fig(fig, stem + ".png")
        # Local PDF extension only: do not alter shared export behavior.
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(Path(self.output_dir)/(stem + ".pdf"), dpi=int(self.export_options["dpi"]), bbox_inches="tight")
        values.to_csv(Path(self.output_dir)/(stem + ".csv"), index=False, float_format="%.17g")
        self.panels.append(stem)
        self.specifications.append({"panel": stem, "nominal_size_inches": fig.get_size_inches().tolist(),
            "font_family": list(plt.rcParams["font.sans-serif"]), "font_size_pt": float(plt.rcParams["font.size"]),
            "titles": [ax.get_title() for ax in fig.axes], "n_data_rows": len(values),
            "n_axes": len(fig.axes), "formats": ["png", "svg", "pdf"],
            "young_color": self.light, "older_color": self.dark,
            "statistical_annotations": "False"})
        plt.close(fig)

    def draw_donors(self, state, stem):
        d = self.tables["donor_values"]
        d = d.loc[d.state == state].copy()
        if state == "equalized":
            d = d.loc[d.target_depth == d.lowest_target].copy()
        fig, ax = plt.subplots(figsize=scaled_figsize(5, 3.5, extra_width=1.35))
        width = .28
        limits = []
        for index, cell in enumerate(self.cell_order):
            for age, shift, label, color in (("3m", -.18, self.real_young_label, self.light),
                                              ("24m", .18, self.real_old_label, self.dark)):
                group = d.loc[(d.cell_type == cell) & (d.age == age)].sort_values("mouse.id")
                y = group.variance.to_numpy()
                center = index + shift
                mean, sd = y.mean(), y.std(ddof=1)
                ax.bar(center, mean, width, color=color, alpha=.7, edgecolor="white", linewidth=.5,
                       label=label if index == 0 else None, zorder=1)
                ax.errorbar(center, mean, yerr=sd, fmt="none", ecolor=self.outline,
                            elinewidth=.8, capsize=3, capthick=.8, zorder=2)
                offsets = np.linspace(-.07, .07, len(y))  # display-only; no RNG or donor pairing
                ax.scatter(center+offsets, y, s=30, facecolor=color, edgecolor=self.outline, linewidth=.65, zorder=3)
                limits.extend([mean+sd, *y])
        self.apply_bar_edge_style(ax)
        ax.set_xticks(range(len(self.cell_order)), self.cell_order)
        ax.set_xlim(-.6, len(self.cell_order)-.4)
        # Identical scale for the original and lowest-depth donor panels.
        both = self.tables["donor_values"]
        both = both.loc[(both.state == "original_full") |
                        ((both.state == "equalized") & (both.target_depth == both.lowest_target))]
        common_max = max(float(g.variance.mean()+g.variance.std(ddof=1))
                         for _, g in both.groupby(["state", "cell_type", "age"]))
        ax.set_ylim(0, max(common_max, float(both.variance.max()))*1.13)
        ax.set_ylabel(DEPTH_DONOR_YLABEL)
        ax.set_title(DEPTH_TITLES["original_full" if state == "original_full" else "equalized"],
                     fontweight="bold", pad=15)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        self.finish(fig, stem, d)

    def draw_depth(self, label, stem):
        r = self.tables["robustness"].loc[self.tables["robustness"].cell_type == label].sort_values("target_depth")
        s = self.tables["variance_summary"]
        s = s.loc[(s.cell_type == label) & (s.state == "equalized")].set_index("target_depth")
        x = np.arange(len(r), dtype=float)
        before = r.eligible_contrast.to_numpy()
        after = r.equalized_contrast.to_numpy()
        low = s.loc[r.target_depth, "thinning_min"].to_numpy()
        high = s.loc[r.target_depth, "thinning_max"].to_numpy()
        full = float(r.full_contrast.iloc[0])
        fig, ax = plt.subplots(figsize=scaled_figsize(5, 3.5, extra_width=1.35))
        ax.axhline(0, color=self.outline, linewidth=.7, zorder=0)
        ax.axhline(full, color=self.outline, linestyle=":", linewidth=1.4, label="Full cohort")
        # Offsets make near-identical values visible without exaggerating y-axis scale.
        ax.plot(x-.055, before, marker="s", markersize=5.5, color=self.dark,
                markerfacecolor="white", linestyle="--", linewidth=1.2, label="Eligible, unthinned")
        ax.errorbar(x+.055, after, yerr=np.vstack([np.maximum(0, after-low), np.maximum(0, high-after)]),
                    marker="o", markersize=5, color=self.dark, linestyle="-", linewidth=1.2,
                    elinewidth=.85, capsize=3, label="Equalized")
        span = max(abs(np.r_[full, before, low, high])).item() or .001
        ax.set_ylim(min(0, full, *low, *before)-.06*span, max(0, full, *high, *before)+.10*span)
        ax.set_xticks(x, [f"{int(d):,}" for d in r.target_depth])
        ax.set_xlim(-.35, len(r)-.65)
        ax.set_xlabel("Target counts per cell")
        ax.set_ylabel("Older - young\nvariance contrast")
        ax.set_title(DEPTH_TITLES["depth"].format(cell=label), fontweight="bold", pad=15)
        ax.legend(loc="center right", bbox_to_anchor=(1.0, .30), frameon=False, fontsize=scaled_fontsize(10))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        exported = r.copy()
        exported["thinning_min"] = low
        exported["thinning_max"] = high
        self.finish(fig, stem, exported)

    def draw_thinning(self, stem):
        d = self.tables["robustness"].copy()
        fig, ax = plt.subplots(figsize=scaled_figsize(7.4, 3.7, extra_width=1.15))
        x = np.arange(len(d))
        mean, low, high = [d[c].to_numpy() for c in ("thinning_change", "thinning_change_min", "thinning_change_max")]
        ax.axhline(0, color=self.outline, linestyle=":", linewidth=1.3)
        ax.errorbar(x, mean, yerr=np.vstack([np.maximum(0, mean-low), np.maximum(0, high-mean)]),
                    fmt="o", color=self.dark, markersize=5, capsize=3, elinewidth=1)
        ax.set_xticks(x, [f"{r.cell_type}\n{r.target_depth:,}" for r in d.itertuples()])
        ax.set_xlabel("Cell type and target counts per cell")
        ax.set_ylabel("Change in\nolder - young\ncontrast")
        ax.set_title(DEPTH_TITLES["thinning"], fontweight="bold", pad=15)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        self.finish(fig, stem, d)

    def draw_omission(self, key, label, stem):
        run = self.runs[key]
        low = int(run["depth_plan.csv"].target_depth.min())
        d = run["leave_one_mouse_out.csv"]
        d = d.loc[(d.state == "equalized") & (d.target_depth == low)].copy()
        inventory = run["donor_inventory.csv"].copy()
        inventory["age_order"] = inventory.age.map({"3m":0, "24m":1})
        ids = inventory.sort_values(["age_order", "mouse.id"])["mouse.id"].tolist()
        order = ["NONE"] + ids
        d = d.set_index("omitted_mouse").loc[order].reset_index()
        y = d.old_minus_young.to_numpy()
        fig, ax = plt.subplots(figsize=scaled_figsize(6.7, 3.5, extra_width=1.15))
        ax.axhline(0, color=self.outline, linewidth=.7)
        ax.axhline(y[0], color=self.outline, linestyle=":", linewidth=1.2)
        ax.scatter([0], [y[0]], marker="D", color=self.dark, s=42, zorder=3)
        for i, mouse in enumerate(ids, start=1):
            age = inventory.set_index("mouse.id").loc[mouse, "age"]
            ax.scatter([i], [y[i]], s=35, facecolor=self.light if age == "3m" else self.dark,
                       edgecolor=self.outline, linewidth=.7, zorder=3)
        ax.set_xticks(range(len(order)), ["None"] + ids, rotation=35, ha="right")
        span = max(abs(y).max(), .001)
        ax.set_ylim(min(0, y.min())-.05*span, max(0, y.max())+.12*span)
        ax.set_xlabel("Omitted mouse")
        ax.set_ylabel("Older - young\nvariance contrast")
        ax.set_title(DEPTH_TITLES["omission"].format(cell=label), fontweight="bold", pad=15)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        self.finish(fig, stem, d)

    def draw_all(self):
        self.draw_donors("original_full", "01_Donor_variance_original")
        self.draw_donors("equalized", "02_Donor_variance_equalized")
        for key in self.runs:
            label = "Microglia" if key == "microglia" else "HSC"
            self.draw_depth(label, ("03" if key == "microglia" else "04") + "_Depth_sensitivity_" + label)
        self.draw_thinning("05_Same_cell_thinning_effect")
        for key in self.runs:
            label = "Microglia" if key == "microglia" else "HSC"
            self.draw_omission(key, label, ("06" if key == "microglia" else "07") + "_Donor_omission_" + label)
        Path(self.output_dir, "figure_specifications.json").write_text(json.dumps(self.specifications, indent=2) + "\n")


def make_captions(tables, runs):
    d = tables["depth_design"]
    descriptions = []
    for label in dict.fromkeys(d.cell_type):
        sub = d.loc[d.cell_type == label].sort_values("target_depth")
        r = sub.iloc[0]
        descriptions.append(f"{label}: {int(r.target_depth):,} counts per cell at the lowest target, "
                            f"{int(r.young_retained):,} young and {int(r.old_retained):,} older cells "
                            f"({r.total_retained_percent:.1f}% retained), {int(r.n_young_mice)} young and "
                            f"{int(r.n_old_mice)} older mice, {int(r.n_genes):,} selected genes; "
                            f"{int(r.n_repeats)} thinning repetitions per target")
    return """# Figure captions

## Shared definition and scope
Primary male 3-month and 24-month cohorts; the selected gene panel is held fixed within each cell type.
For each mouse, sample variance across its cells (ddof=1) is calculated for each gene in normalized
natural-log expression and averaged across genes. Mice are then weighted equally within each age group.
Equalized donor values average the thinning repetitions within each mouse before between-mouse summaries.
No significance tests are added. Technical-thinning repetitions and donor-omission estimates are not
independent biological replicates. These panels assess count-depth robustness, not causal origins of variance.

## 01 - Original full cohort
Bars show the mean across mice; dots show individual mice; whiskers show sample SD across mice (ddof=1).
Light and dark gray denote young and older mice, matching the existing real-reference variance colors.
Original, full-cohort cells are shown, not a thinned subset.

## 02 - Equalized at the lowest predefined target
Same display and observation units as 01. Every donor point is the mean of its independently thinned
realizations; the whiskers are between-mouse sample SD, not thinning uncertainty. Lowest targets are
chosen from the saved depth plan without using the direction or magnitude of any age effect.

""" + "\n\n".join(descriptions) + """

## 03 and 04 - Depth sensitivity (Microglia and HSC, respectively)
The vertical axis is the older-minus-young difference in equal-mouse mean within-mouse gene variance.
The dotted horizontal line is the original full-cohort contrast. Open squares/dashed lines show each
eligible subset before thinning; filled circles/solid lines show the mean across equalized repetitions.
Whiskers are the minimum and maximum across repetitions (often too narrow to distinguish visually),
not biological confidence intervals. Horizontal offsets separate overlapping symbols; each offset pair
uses the same count-depth target and the same cells. Eligibility changes between depth targets, so
connecting lines are visual guides, not an age trajectory or causal sequencing-depth response curve.

## 05 - Same-cell thinning effect
For each target, the plotted change is the equalized minus eligible-unthinned older-young variance
contrast. Points are means; whiskers are minima and maxima across count-thinning repetitions.
The zero line represents no change induced by thinning. This does not estimate the fraction of aging
variance attributable to all technical effects. Exact data are supplied alongside each panel.

## 06 and 07 - Single-mouse omission (Microglia and HSC, respectively)
Shown at the lowest predefined target. A diamond with 'None' is the no-omission reference; circles
show recalculated contrasts after omission of each mouse. Repeat values are averaged within each
mouse before omission. Light/dark points indicate whether the omitted mouse is young/older.
The dotted line is the all-donor estimate. No interval or inferential test is attached to these
mutually dependent sensitivity estimates. Other depths are retained in source_data and tables.

## Recommended assembly
Panels 01-04 form a compact supplementary figure: original donor values, equalized donor values,
Microglia depth sensitivity, and HSC depth sensitivity. Panels 05-07 are optional explanatory detail.
The CSV and LaTeX tables retain eligibility counts, all targets, individual donors, and omission ranges.
All five original variance estimands remain available in source_data; the main displays intentionally
label the donor-balanced within-mouse estimand instead of treating it as the pooled Figure-2 statistic.
"""
