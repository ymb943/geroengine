from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ================================================================================
# Ported VERBATIM from figure_generator_base.py + the FigureGenerator
# orchestrator and file-discovery helpers of figure_generator.py.
# Only FigureGenerator.__init__ changed: the hardcoded metric-CSV path block
# became an injected data_paths parameter.

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ================================================================================
# Reviewer-revision font scaling. One global multiplier applied to EVERY text
# object of a finished figure at save time (rcParams-derived AND explicit
# fontsize= texts alike), so the axes arrangement, figsize and panel layout
# stay exactly as tuned — only the text grows. Set once per run from
# --figures__font_scale by the app base; "1.0" reproduces current output.

FONT_SCALE = 1.0


def set_font_scale(scale):
    global FONT_SCALE
    FONT_SCALE = float(scale)


FIGSIZE_SCALE = 1.0


def set_figsize_scale(scale):
    global FIGSIZE_SCALE
    FIGSIZE_SCALE = float(scale)



# Default bar-edge emphasis for figures whose class does not set its own
# bar_edge_style/bar_edge_linewidth attributes (the classic figure classes).
# Driven by --figures__bar_edge_style/--figures__bar_edge_linewidth through
# set_bar_edge_style() in research_geroengine_figures_base.py, exactly like
# FONT_SCALE/FIGSIZE_SCALE above. "classic" keeps the historical output
# byte-for-byte; the female subclasses carry explicit class attributes and
# are unaffected by these globals.
BAR_EDGE_STYLE = "classic"
BAR_EDGE_LINEWIDTH = "0.6"

# Default for the classic figure classes' significance brackets (stars / ns
# from the paired Wilcoxon + BH overlay). Driven by
# --figures__statistical_annotations through set_statistical_annotations();
# "True" keeps the historical output. Classes that set their own
# statistical_annotations attribute (female route, supplementary) are unaffected.
STATISTICAL_ANNOTATIONS = "True"

def set_statistical_annotations(value):
    global STATISTICAL_ANNOTATIONS
    if type(value) is not str or value not in ("True", "False"):
        raise ValueError("statistical_annotations must be 'True' or 'False'.")
    STATISTICAL_ANNOTATIONS = value


# Interval drawn on the bar summaries of the classic metric panels (variance,
# shift variance, gene-gene correlation, MMD). Driven by
# --figures__display_errorbar_mode: "legacy" = seaborn default bootstrap 95%
# interval across rows (historical output); "sd" = sample SD across the
# plotted rows (descriptive, matches the manuscript's "mean +- SD");
# "none" = bars only. Boxplots (R^2, R_shift) draw quartiles and are unaffected.
DISPLAY_ERRORBAR_MODE = "legacy"

def set_display_errorbar_mode(mode):
    global DISPLAY_ERRORBAR_MODE
    if type(mode) is not str or mode not in ("legacy", "sd", "none"):
        raise ValueError("display_errorbar_mode must be 'legacy', 'sd' or 'none'.")
    DISPLAY_ERRORBAR_MODE = mode

def set_bar_edge_style(style, linewidth):
    """Set the process-wide default consumed by apply_bar_edge_style().
    Both values are True/False-style STRING config values: style is
    'classic' or 'opaque_white'; linewidth is a float string in points."""
    global BAR_EDGE_STYLE, BAR_EDGE_LINEWIDTH
    if type(style) is not str or style not in ("classic", "opaque_white"):
        raise ValueError("bar_edge_style must be 'classic' or 'opaque_white'.")
    float(linewidth)  # validate float string
    BAR_EDGE_STYLE = style
    BAR_EDGE_LINEWIDTH = linewidth

def scaled_figsize(width, height, extra_width=1.0, extra_height=1.0):
    """PRE-LAYOUT canvas scaling: every figure is created at
    (width * FIGSIZE_SCALE [* extra_width], height * FIGSIZE_SCALE) so that
    tight_layout()/subplots_adjust() distribute the ENLARGED fonts over the
    enlarged canvas from the start. Post-layout resizing does not work: the
    layout computed on the small canvas squeezes the axes into a sliver that
    proportional resizing merely magnifies. extra_width is per-figure relief
    for narrow single panels whose long centered titles / two category labels
    need horizontal room; it activates only when fonts are scaled.
    Net font gain at final print size = font_scale / figsize_scale."""
    effective_extra_w = extra_width if FONT_SCALE > 1.0 else 1.0
    effective_extra_h = extra_height if FONT_SCALE > 1.0 else 1.0
    return (width * FIGSIZE_SCALE * effective_extra_w,
            height * FIGSIZE_SCALE * effective_extra_h)


def scaled_fontsize(pt):
    """Pre-layout scaling for the few explicit fontsize= call sites: returns
    pt * FONT_SCALE so tight_layout()/subplots_adjust() reserve space for the
    TRUE text size (post-hoc scaling after layout caused label overlaps)."""
    return float(pt) * FONT_SCALE


def scale_fig_fonts(fig, scale=None):
    """Multiply the font size of every text artist of fig once (idempotent).
    Used ONLY by figure code that does not go through FigureGeneratorBase's
    pre-layout rcParams scaling (the female_review / female_s8s9 modules);
    FigureGeneratorBase-styled figures are scaled BEFORE layout instead."""
    import matplotlib.text as mtext
    effective_scale = FONT_SCALE if scale is None else float(scale)
    if effective_scale == 1.0 or getattr(fig, "_geroengine_fonts_scaled", False):
        return fig
    for text in fig.findobj(mtext.Text):
        text.set_fontsize(text.get_fontsize() * effective_scale)
    fig._geroengine_fonts_scaled = True
    return fig


def clear_suptitle_overlap(fig, pad_inches=0.08, max_iter=8):
    """Push the axes block DOWN only when the suptitle overlaps the panels.

    A multi-line suptitle (e.g. the female examples' second arm line) grows
    downward from its anchor and collided with the VAE/PCA/ALS panel titles
    under the fixed subplots_adjust(top=...) of the 3-panel renderers. This
    measures the suptitle's bottom edge against the highest panel content
    (axes box or its title) and lowers subplotpars.top by exactly the
    overlap plus pad_inches. Iterates because fixed-aspect boxes (equal /
    box_aspect) re-center inside their slot after each adjust. When nothing
    overlaps - every existing single-line title - it returns without
    touching the layout, so those figures are pixel-identical."""
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is None or not suptitle.get_text() or not fig.axes:
        return fig
    fig_height_in = fig.get_size_inches()[1]
    pad = pad_inches / fig_height_in
    for _ in range(max_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_height_px = fig_height_in * fig.dpi
        suptitle_bottom = suptitle.get_window_extent(renderer).y0 / fig_height_px
        highest_content = 0.0
        for ax in fig.axes:
            highest_content = max(highest_content, ax.get_position().y1)
            if ax.title.get_text():
                highest_content = max(
                    highest_content,
                    ax.title.get_window_extent(renderer).y1 / fig_height_px)
        overlap = highest_content - (suptitle_bottom - pad)
        if overlap <= 1e-4:
            return fig
        fig.subplots_adjust(top=fig.subplotpars.top - overlap)
    return fig

def tighten_suptitle_gap(fig, pad_inches=0.06):
    """Reduce the whitespace between the suptitle and the panel titles by
    measuring both and shifting the axes block up (subplots_adjust top).
    Layout-safe: runs after the figure is fully laid out, moves the axes grid
    uniformly (hspace/wspace ratios preserved), and only ever shrinks the gap."""
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is None or not fig.axes:
        return fig
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_height_px = fig.get_size_inches()[1] * fig.dpi
    suptitle_bottom = suptitle.get_window_extent(renderer).y0 / fig_height_px
    highest_content = 0.0
    for ax in fig.axes:
        highest_content = max(highest_content, ax.get_position().y1)
        title = ax.title
        if title.get_text():
            highest_content = max(
                highest_content,
                title.get_window_extent(renderer).y1 / fig_height_px,
            )
    pad = pad_inches / fig.get_size_inches()[1]
    shift = (suptitle_bottom - pad) - highest_content
    if shift <= 0:
        return fig
    current_top = max(ax.get_position().y1 for ax in fig.axes)
    fig.subplots_adjust(top=min(0.99, current_top + shift))
    return fig


class FigureGeneratorBase:
    """
    Base class for generating publication-quality figures.
    Handles global styling, configurations, and I/O operations.
    """
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._set_publication_style()

    def _set_publication_style(self):
        """Sets global matplotlib and seaborn configurations for plots."""
        sns.set_theme(style="ticks", context="paper")
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            # Math ($R^2$, $R_{shift}$, $\log_2$...) is drawn in the SAME
            # font as the surrounding label text: one font per axis label.
            "mathtext.default": "regular",
            # Font sizes are multiplied by the global FONT_SCALE *here*, before
            # any drawing, so tight_layout()/subplots_adjust() reserve space for
            # the true text size (scaling after layout caused label overlaps).
            "font.size": 12 * FONT_SCALE,
            "axes.titlesize": 12 * FONT_SCALE,
            "axes.labelsize": 12 * FONT_SCALE,
            "xtick.labelsize": 12 * FONT_SCALE,
            "ytick.labelsize": 12 * FONT_SCALE,
            "legend.fontsize": 12 * FONT_SCALE,
            
            "axes.linewidth": 1.2,
            "lines.linewidth": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.transparent": False
        })
        
        # Modernized, colorblind-friendly high-impact palette
        self.palette = {
            "VAE": "#1b9e77",  # Deep emerald green
            "PCA": "#377eb8",  # Bold blue
            "ALS": "#ff7f00"    # Sharp orange
        }

    def apply_bar_edge_style(self, *axes):
        """Opt-in white-border emphasis for the high-dpi publication export.

        The classic figures draw bar edges as 0.5 pt white at alpha 0.7 and
        save at rcParams dpi 300 (legacy save path), where the separator
        survives screen downscaling as a crisp line. The female route exports
        through configure_export at dpi 600 onto a wider canvas; there the
        same translucent hairline blends away when the PNG is viewed
        fit-to-window.

        Emphasis mechanics: restroking the patches' own edges layers badly,
        because siblings are painted in order - a bar's opaque white edge gets
        partially over-painted by the NEXT bar's alpha-0.7 face, leaving a
        white core plus a tinted blend band (the "layered / gradation" look).
        So when bar_edge_style == "opaque_white" this instead sets the stock
        translucent edges to linewidth 0 and adds one unfilled outline
        Rectangle per bar AFTER all faces exist, fully opaque white at
        bar_edge_linewidth (string, points). Where two bars touch, the two
        outlines coincide white-on-white into ONE uniform band of exactly
        linewidth points - no blend layers, and the width is directly
        comparable to the classic 0.5 pt edge union. Outlines share the bar's
        zorder, so anything drawn later (error bars, observation dots) still
        paints on top. Default "classic" returns immediately: classic callers
        are untouched byte-for-byte. Call it right after the sns.barplot()
        call so only bar patches exist on the axes."""
        mode = getattr(self, "bar_edge_style", BAR_EDGE_STYLE)
        if type(mode) is not str or mode not in ("classic", "opaque_white"):
            raise ValueError("bar_edge_style must be 'classic' or 'opaque_white'.")
        if mode == "classic":
            return
        linewidth = float(getattr(self, "bar_edge_linewidth", BAR_EDGE_LINEWIDTH))
        import matplotlib.patches as mpatches_module
        for ax in axes:
            bar_patches = [patch for patch in list(ax.patches)
                           if isinstance(patch, mpatches_module.Rectangle)
                           and not getattr(patch, "_geroengine_bar_outline", False)]
            for patch in bar_patches:
                patch.set_linewidth(0.0)  # kill the translucent stock edge: no under-layer
                outline = mpatches_module.Rectangle(
                    (patch.get_x(), patch.get_y()),
                    patch.get_width(), patch.get_height(),
                    fill=False, edgecolor=(1.0, 1.0, 1.0, 1.0),
                    linewidth=linewidth, zorder=patch.get_zorder())
                outline._geroengine_bar_outline = True
                ax.add_patch(outline)

    def save_fig(self, fig, filename):
        """Standardized method to save figures and confirm output.
        Font AND canvas scaling both happen BEFORE layout (rcParams in
        _set_publication_style, scaled_fontsize()/scaled_figsize() at the
        call sites), so nothing is resized here."""
        filepath = os.path.join(self.output_dir, filename)
        options = getattr(self, "export_options", None)
        if options is None:
            # Legacy callers retain their original save behavior.
            fig.savefig(filepath)
            self.last_saved_files = [filepath]
            self.all_saved_files = getattr(self, "all_saved_files", []) + [filepath]
            print(f"Saved: {filepath}")
            return

        stem = os.path.splitext(filename)[0]
        outputs = []
        def save_variant(directory):
            os.makedirs(directory, exist_ok=True)
            # Text stays editable in SVG; no font files are bundled.
            with plt.rc_context({"svg.fonttype": "none"}):
                for extension in ("png", "svg"):
                    path = os.path.join(directory, stem + "." + extension)
                    fig.savefig(path, dpi=int(options["dpi"]), bbox_inches="tight")
                    outputs.append(path)

        if options["debug"] == "True":
            save_variant(os.path.join(self.output_dir, "debug"))
        if options["publication"] == "True":
            # Remove commentary, statistical annotations and scatter score boxes.
            # Keep quantitative axes, legends, and VAE/PCA/ALS column identifiers.
            # publication_strip_titles "False" (opt-in) keeps titles/suptitle/
            # texts as drawn, unifying the export with the figures__all look
            # while still writing PNG+SVG at the export dpi. Default "True"
            # keeps the original stripping behavior, with the optional
            # publication_keep_titles whitelist for required identities.
            if getattr(self, "publication_strip_titles", "True") == "True":
                keep_titles = tuple(getattr(self, "publication_keep_titles", ()))
                for ax in fig.axes:
                    for text in ax.texts:
                        text.set_visible(False)
                    if ax.get_title() not in ("VAE", "PCA", "ALS") + keep_titles:
                        ax.set_title("")
                if getattr(fig, "_suptitle", None) is not None:
                    fig._suptitle.set_visible(False)
                fig.tight_layout()
            save_variant(self.output_dir)
        self.last_saved_files = outputs
        # every file this figure object saved during its lifetime (manifest)
        self.all_saved_files = getattr(self, "all_saved_files", []) + list(outputs)
        print("Saved: " + ", ".join(outputs))

    def configure_export(self, publication="True", debug="False",
                         statistical_annotations="False", dpi="600"):
        """Opt-in presentation controls. Existing callers need no changes."""
        for key, value in (("publication", publication), ("debug", debug),
                           ("statistical_annotations", statistical_annotations)):
            if type(value) is not str or value not in ("True", "False"):
                raise ValueError(key + " must be a True/False string.")
        if publication == "False" and debug == "False":
            raise ValueError("At least one export variant must be enabled.")
        if type(dpi) is not str or not dpi.isdigit() or int(dpi) < 100:
            raise ValueError("dpi must be an integer string >= 100.")
        self.export_options = {"publication": publication, "debug": debug, "dpi": dpi}
        self.statistical_annotations = statistical_annotations
        return self

    def errorbar_mode(self):
        """Interval policy of THIS figure: a per-instance display_errorbar_mode
        attribute (female / dedicated routes pin "legacy") wins over the global
        run setting; disable_errorbars = "True" (female gene-gene) means none."""
        if getattr(self, "disable_errorbars", "False") == "True":
            return "none"
        mode = getattr(self, "display_errorbar_mode", None)
        return mode if mode in ("legacy", "sd", "none") else DISPLAY_ERRORBAR_MODE

    def errorbar_kwargs(self):
        """seaborn barplot interval for errorbar_mode()."""
        mode = self.errorbar_mode()
        if mode == "sd":
            return {"errorbar": "sd"}
        if mode == "none":
            return {"errorbar": None}
        return {}

    def errorbar_description(self):
        return {"legacy": "seaborn bootstrap 95% interval across the plotted rows",
                "sd": "sample SD across the plotted rows",
                "none": "no interval"}[self.errorbar_mode()]

    @staticmethod
    def drawn_interval_extent(ax):
        """(lowest, highest) y of the error-bar line artists seaborn drew on ax
        (NaN, NaN when there are none). SD intervals can extend beyond the
        observed scores, so axis limits must be checked against these."""
        lows, highs = [], []
        for line in ax.lines:
            if getattr(line, "_geroengine_not_interval", False):
                continue
            y = np.asarray(line.get_ydata(), dtype=float)
            x = np.asarray(line.get_xdata(), dtype=float)
            y = y[np.isfinite(y)]
            # seaborn error bars: one NaN-separated line per bar (vertical
            # segment + caps); a vertical segment has repeated x values.
            finite_x = x[np.isfinite(x)]
            if len(y) >= 2 and len(finite_x) >= 2 and len(set(np.round(finite_x, 9))) < len(finite_x):
                lows.append(y.min()); highs.append(y.max())
        if not highs:
            return np.nan, np.nan
        return float(min(lows)), float(max(highs))

    def ensure_ylim_covers_intervals(self, ax, factor=1.04):
        """Raise the upper (and lower, when negative) y-limit so no drawn
        interval endpoint is clipped. Returns the new limits."""
        low, high = self.drawn_interval_extent(ax)
        bottom, top = ax.get_ylim()
        if np.isfinite(high) and high * factor > top:
            top = high * factor
        # Only a NEGATIVE interval endpoint widens the bottom (zero-based axes
        # stay zero-based; a broken-axis upper segment keeps its break bottom).
        if np.isfinite(low) and low < 0 and low < bottom:
            bottom = low * factor
        ax.set_ylim(bottom, top)
        return bottom, top

    @staticmethod
    def interval_top_within(ax, ceiling):
        """Highest endpoint among drawn intervals that lie ENTIRELY at or below
        ceiling (the bars of a broken axis' lower segment); NaN when none."""
        tops = []
        for line in ax.lines:
            y = np.asarray(line.get_ydata(), dtype=float); y = y[np.isfinite(y)]
            x = np.asarray(line.get_xdata(), dtype=float); x = x[np.isfinite(x)]
            if len(y) >= 2 and len(x) >= 2 and len(set(np.round(x, 9))) < len(x) and y.max() <= ceiling:
                tops.append(y.max())
        return float(max(tops)) if tops else np.nan

class FigureGenerator(FigureGeneratorBase):
    """
    Intermediate class handling data paths and dynamic data loading.
    Inherits global styling from FigureGeneratorBase.
    """
    def __init__(self, output_dir, data_paths=None):
        super().__init__(output_dir)

        # data_paths: {cell_type: {experiment_name: metric_csv_path}} — built by
        # the app base from the eight condition-directory arguments.
        # Classes that construct their own paths omit it.
        self.data_paths = data_paths if data_paths is not None else {}

    def _load_and_prep_metric_data(self, metric_prefix):
        all_data = []
        for cell_type, experiments in self.data_paths.items():
            for exp_name, path in experiments.items():
                try:
                    df = pd.read_csv(path)
                    df.columns = df.columns.str.upper()
                    metric_cols = [c for c in df.columns if c.startswith(metric_prefix)]
                    if not metric_cols: continue
                    
                    df_melt = df[metric_cols].melt(var_name="Model", value_name="Score")
                    df_melt['Model'] = df_melt['Model'].str.replace(metric_prefix, '')
                    df_melt['Model'] = df_melt['Model'].replace({'LS': 'ALS'})
                    
                    df_melt['Cell_Type'] = cell_type
                    df_melt['Experiment'] = exp_name
                    
                    all_data.append(df_melt)
                except FileNotFoundError:
                    print(f"Warning: File not found - {path}")
        
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    def _add_stat_annotations(self, ax, df, x_col="Cell_Type", y_col="Score", hue_col="Model", hue_order=None, include_real_baseline=False):
        # The command-line switch and the per-instance attribute (female /
        # supplementary routes) each suffice to suppress the overlay.
        if STATISTICAL_ANNOTATIONS == "False" or getattr(self, "statistical_annotations", "True") == "False":
            return
        from statannotations.Annotator import Annotator
        cell_types = df[x_col].unique()
        models = df[hue_col].unique()
        
        pairs = []
        for ct in cell_types:
            if "VAE" in models and "PCA" in models:
                pairs.append(((ct, "VAE"), (ct, "PCA")))
            if "VAE" in models and "ALS" in models:
                pairs.append(((ct, "VAE"), (ct, "ALS")))
            
            if include_real_baseline and "Real young" in models and "Real old ref." in models:
                pairs.append(((ct, "Real young"), (ct, "Real old ref.")))
                
        if not pairs:
            return
            
        annotator = Annotator(ax, pairs, data=df, x=x_col, y=y_col, hue=hue_col, hue_order=hue_order)
        annotator.configure(test='Wilcoxon', text_format='star', loc='inside', 
                            comparisons_correction='BH', verbose=0, correction_format="replace")
        try:
            annotator.apply_and_annotate()
        except Exception as e:
            print(f"Stat annotation skipped/failed for {y_col}: {e}")

# ================================================================================
# ====================================================================================
# Qualitative/File Loaders for Scatter and Manifolds
# ====================================================================================
def get_latest_dir(pattern):
    dirs = glob.glob(pattern)
    if not dirs:
        print(f"Warning: No directories found matching {pattern}")
        return None
    return sorted(dirs)[-1] 

def discover_plot_configs(exp_name, data_dir, max_plots=1):
    if data_dir is None: return []
    
    search_pattern = os.path.join(data_dir, "*_simulated_*_*_to_*_model_*.csv")
    found_files = glob.glob(search_pattern)
    
    configs = []
    seen_folds = set() 
    
    for file_path in sorted(found_files):
        basename = os.path.basename(file_path)
        match = re.search(r"(?:vae|pca|als)_simulated_(old|young)_(.*)_to_(.*)_model_(\d+)\.csv", basename)
        
        if match:
            direction = match.group(1)
            source_id = match.group(2)
            target_id = match.group(3)
            fold_id = match.group(4)
            
            fold_signature = (source_id, target_id, fold_id, direction)
            
            if fold_signature not in seen_folds:
                seen_folds.add(fold_signature)
                configs.append({
                    "exp_name": exp_name,
                    "dir": data_dir,
                    "source": source_id,
                    "target": target_id,
                    "fold": fold_id,
                    "direction": direction
                })
                    
    return configs


# ================================================================================
# Condition -> metric filename maps (the only thing that differed between the
# repeated hardcoded path dicts of the original classes).

METRIC_FILE_MAPS = {
    "r_square": {
        "Main (24m)": "r_square_main.csv",
        "Main (3m)": "r_square_rejuvenation.csv",
        "OOD Male (18m)": "r_square_ood_18m_male.csv",
        "Cross-Sex Female (18m)": "r_square_ood_18m_female_cross_sex.csv",
    },
    "variance": {
        "Main (24m)": "variance_main.csv",
        "Main (3m)": "variance_rejuvenation.csv",
        "OOD Male (18m)": "variance_ood_18m_male.csv",
        "Cross-Sex Female (18m)": "variance_ood_18m_female_cross_sex.csv",
    },
    "gene_gene_cor": {
        "Main (24m)": "gene_gene_cor.csv",
        "Main (3m)": "gene_gene_cor_rejuvenation.csv",
        "OOD Male (18m)": "gene_gene_cor_ood_18m_male.csv",
        "Cross-Sex Female (18m)": "gene_gene_cor_ood_18m_female_cross_sex.csv",
    },
    "mmd": {
        "Main (24m)": "mmd_main.csv",
        "Main (3m)": "mmd_rejuvenation.csv",
        "OOD Male (18m)": "mmd_ood_18m_male.csv",
        "Cross-Sex Female (18m)": "mmd_ood_18m_female_cross_sex.csv",
    },
}

def build_data_paths(condition_dirs, metric_key):
    """condition_dirs: {cell_type: {experiment_name: run_dir}} -> metric CSV paths."""
    file_map = METRIC_FILE_MAPS[metric_key]
    return {
        cell_type: {exp_name: f"{run_dir}/{file_map[exp_name]}"
                    for exp_name, run_dir in experiments.items() if exp_name in file_map}
        for cell_type, experiments in condition_dirs.items()
    }
