from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize, scaled_fontsize, tighten_suptitle_gap
from figures.research_geroengine_figures_labels import Y_LABELS, condition_labels, panel_title, wrap_label


class MMDFigure(FigureGenerator):
    # Internal Model key of the unshifted-input baseline bar (palette key; not
    # drawn). Reference sub-titles and the baseline legend entry come from
    # the shared label table per condition ("Observed 24-Month Target",
    # "VAE-Reconstructed 24-Month Target", "Observed 3-month input", ...).
    # Setting a *_title_template attribute to a string with "{target}"
    # restores the old template wording for a subclass.
    baseline_young_label = "Real young"
    observed_ref_title_template = None
    reconstructed_ref_title_template = None
    ylabel_text = Y_LABELS["mmd"]
    condition_legend_labels = "True"

    def reference_titles(self, experiment, target_term):
        """(observed, reconstructed) sub-titles of the two MMD references."""
        if self.observed_ref_title_template is not None:
            return (self.observed_ref_title_template.format(target=target_term.lower()),
                    self.reconstructed_ref_title_template.format(target=target_term.lower()))
        names = condition_labels(experiment, "young" if target_term == "Young" else "old")
        return names["observed_target"], names["reconstructed_target"]

    def legend_display(self, labels, experiment):
        """Legend text: the unshifted-input baseline is named per condition."""
        if getattr(self, 'condition_legend_labels', 'True') != 'True':
            return list(labels)
        names = condition_labels(experiment)
        display = {self.baseline_young_label: names['input'], "Real old ref.": names['input']}
        return [wrap_label(display.get(l, l), 18) for l in labels]
    def __init__(self, output_dir, estimator_list, data_paths):
        super().__init__(output_dir)
        self.estimator_obj=estimator_list[0]
        self.estimator_string=estimator_list[1]
        self.data_paths = data_paths
        self.mmd_palette = {
            self.baseline_young_label: "#d9d9d9", 
            "Real old ref.": "#525252",
            "VAE": self.palette["VAE"], 
            "PCA": self.palette["PCA"], 
            "ALS": self.palette["ALS"]
        }
        self.df_mmd = self._load_and_prep_mmd_data()

    def _load_and_prep_mmd_data(self):
        all_data = []
        for cell_type, experiments in self.data_paths.items():
            for exp_name, path in experiments.items():
                try:
                    df = pd.read_csv(path)
                    df.columns = df.columns.str.upper()
                    
                    # Dynamically set the baseline label depending on Rejuvenation vs Aging
                    base_label = "Real old ref." if "3m" in exp_name else self.baseline_young_label
                    
                    col_mapping = {
                        'MMD_BASE_VS_NOISED': (base_label, 'Noised Target'), 
                        'MMD_VAE_VS_NOISED': ('VAE', 'Noised Target'),
                        'MMD_PCA_VS_NOISED': ('PCA', 'Noised Target'), 
                        'MMD_LS_VS_NOISED': ('ALS', 'Noised Target'),
                        'MMD_BASE_VS_DENOISED': (base_label, 'Denoised Target'), 
                        'MMD_VAE_VS_DENOISED': ('VAE', 'Denoised Target'),
                        'MMD_PCA_VS_DENOISED': ('PCA', 'Denoised Target'), 
                        'MMD_LS_VS_DENOISED': ('ALS', 'Denoised Target')
                    }
                    
                    existing_cols = [c for c in col_mapping.keys() if c in df.columns]
                    if not existing_cols: continue
                    df_melt = df[existing_cols].melt(var_name="Raw_Col", value_name="MMD_Score")
                    df_melt['Model'] = df_melt['Raw_Col'].apply(lambda x: col_mapping[x][0])
                    df_melt['Target'] = df_melt['Raw_Col'].apply(lambda x: col_mapping[x][1])
                    df_melt['Cell_Type'] = cell_type
                    df_melt['Experiment'] = exp_name
                    all_data.append(df_melt)
                except FileNotFoundError:
                    pass
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    def _draw_split_barplot(self, df_subset, title, filename):
        if df_subset.empty: return
        # Some producers supply only observed-target MMD. Render that one
        # available reference, never a fabricated reconstructed-target panel.
        finite = df_subset[np.isfinite(df_subset["MMD_Score"])].copy()
        targets = list(finite["Target"].unique())
        if not targets:
            return
        if len(targets) == 1:
            fig, ax = plt.subplots(figsize=scaled_figsize(4.6, 3.5))
            order = [m for m in [self.baseline_young_label, "Real old ref.", "VAE", "PCA", "ALS"]
                     if m in finite["Model"].unique()]
            sns.barplot(**self.errorbar_kwargs(), data=finite, x="Cell_Type", y="MMD_Score", hue="Model",
                        hue_order=order, palette=self.mmd_palette, ax=ax,
                        edgecolor="white", linewidth=0.5, alpha=0.7, width=0.6,
                        capsize=0.2, err_kws={"linewidth": 0.5, "color": ".2"},
                        estimator=self.estimator_obj)
            self.apply_bar_edge_style(ax)  # opt-in opaque-white borders (female export)
            upper = max(float(finite["MMD_Score"].max()), 0.01)
            ax.set_ylim(0, upper * 1.10)
            self.ensure_ylim_covers_intervals(ax)
            ax.set_xlabel("")
            ax.set_ylabel(self.ylabel_text)
            ax.set_title(title, fontweight="bold", pad=12)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, self.legend_display(labels, str(finite['Experiment'].iloc[0])),
                      bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
            self._add_stat_annotations(ax, finite, y_col="MMD_Score", hue_order=order)
            plt.tight_layout()
            self.save_fig(fig, filename)
            plt.close(fig)
            return
        noised_break_window = (0.2, 0.3)

        fig = plt.figure(figsize=scaled_figsize(8.5, 4.5, extra_width=getattr(self, 'split_extra_width', 1.0)))  # opt-in width relief for long panel titles
        gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])

        ax_top_left = fig.add_subplot(gs[0, 0])
        ax_bot_left = fig.add_subplot(gs[1, 0], sharex=ax_top_left)
        ax_right = fig.add_subplot(gs[:, 1]) 

        # Include both possible baselines so it dynamically filters the present one
        model_order = [self.baseline_young_label, "Real old ref.", "VAE", "PCA", "ALS"]

        df_noised = df_subset[df_subset['Target'] == "Noised Target"]
        present_models_noised = [m for m in model_order if m in df_noised['Model'].unique()]

        for ax in [ax_top_left, ax_bot_left]:
            sns.barplot(data=df_noised, x="Cell_Type", y="MMD_Score", hue="Model", hue_order=present_models_noised, palette=self.mmd_palette, ax=ax, edgecolor="white", linewidth=0.5, alpha=0.7, width=0.6, capsize=0.2, err_kws={'linewidth': 0.5, "color": ".2"}, estimator=self.estimator_obj, **self.errorbar_kwargs())
            self.apply_bar_edge_style(ax)  # opt-in opaque-white borders (female export)
            if ax.get_legend() is not None: ax.get_legend().remove()
            ax.set_xlabel("")

        ax_top_left.spines['bottom'].set_visible(False)
        ax_bot_left.spines['top'].set_visible(False)
        # Hide the top panel's x tick LABELS explicitly: tick_params(bottom=False)
        # removes the tick marks but, on some matplotlib versions, not the
        # labels — their letter tops rendered into the axis-break band (the
        # "black artifacts": lowercase tops of "Microglia", uppercase "HSC").
        ax_top_left.tick_params(axis='x', which='both', top=False, bottom=False,
                                labeltop=False, labelbottom=False)
        plt.setp(ax_top_left.get_xticklabels(), visible=False)
        ax_bot_left.xaxis.tick_bottom()

        # Axis-break cut marks drawn as explicit short diagonal LINES (the
        # canonical matplotlib recipe). The previous custom 2-vertex path
        # marker rendered stray dot artifacts around the break on some
        # matplotlib versions (round caps at the path endpoints).
        cut = 0.015
        cut_kwargs = dict(color='k', linewidth=1.2, clip_on=False,
                          solid_capstyle='butt')
        for cut_line in ax_top_left.plot((-cut, +cut), (-cut * 2.2, +cut * 2.2),
                                          transform=ax_top_left.transAxes, **cut_kwargs):
            cut_line._geroengine_cut_mark = True
        for cut_line in ax_bot_left.plot((-cut, +cut), (1 - cut * 2.2, 1 + cut * 2.2),
                                         transform=ax_bot_left.transAxes, **cut_kwargs):
            cut_line._geroengine_cut_mark = True

        ax_top_left.set_xlim(-0.5, 1.5)
        ax_bot_left.set_xlim(-0.5, 1.5)

        y_max_noised = df_noised['MMD_Score'].max()
        ax_top_left.set_ylim(noised_break_window[1],
            max(1.0, float(y_max_noised) * 1.10) if getattr(self, 'auto_mmd_ylim', 'False') == 'True' else 1)
        ax_bot_left.set_ylim(0, noised_break_window[0])
        self.ensure_ylim_covers_intervals(ax_top_left)
        # lower segment: intervals of the bars that live there must stay inside it
        lower_interval_top = self.interval_top_within(ax_bot_left, noised_break_window[1])
        if np.isfinite(lower_interval_top) and lower_interval_top * 1.04 > noised_break_window[0]:
            ax_bot_left.set_ylim(0, lower_interval_top * 1.04)

        self._add_stat_annotations(ax_top_left, df_noised, y_col="MMD_Score", hue_order=present_models_noised)
        
        # FIX: Dynamically update title Target depending on Rejuvenation vs Aging
        exp_name = df_subset['Experiment'].iloc[0]
        target_term = "Young" if "3m" in exp_name else "Old"
        
        observed_title, reconstructed_title = self.reference_titles(exp_name, target_term)
        ax_top_left.set_title(observed_title, fontweight='bold', pad=12)
        ax_top_left.set_ylabel("")
        ax_bot_left.set_ylabel("")

        df_denoised = df_subset[df_subset['Target'] == "Denoised Target"]
        present_models_denoised = [m for m in model_order if m in df_denoised['Model'].unique()]

        sns.barplot(data=df_denoised, x="Cell_Type", y="MMD_Score", hue="Model", hue_order=present_models_denoised, palette=self.mmd_palette, ax=ax_right, edgecolor="white", linewidth=0.5, alpha=0.7, width=0.6, capsize=0.2, err_kws={'linewidth': 0.5, "color": ".2"}, estimator=self.estimator_obj, **self.errorbar_kwargs())
        self.apply_bar_edge_style(ax_right)  # opt-in opaque-white borders (female export)
        ax_right.set_xlabel("")
        ax_right.set_ylabel("")
        
        ax_right.set_title(reconstructed_title, fontweight='bold', pad=12)
        ax_right.set_ylim(0,
            max(1.0, float(df_denoised['MMD_Score'].max()) * 1.10) if getattr(self, 'auto_mmd_ylim', 'False') == 'True' else 1)
        self.ensure_ylim_covers_intervals(ax_right)

        self._add_stat_annotations(ax_right, df_denoised, y_col="MMD_Score", hue_order=present_models_denoised)
        if ax_right.get_legend() is not None: ax_right.get_legend().remove()

        fig.text(0.01, 0.5, self.ylabel_text, va='center', rotation='vertical', fontsize=scaled_fontsize(12))
        fig.suptitle(title, fontweight='bold')
        handles, labels = ax_right.get_legend_handles_labels()
        ax_right.legend(handles, self.legend_display(labels, exp_name),
                        bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        plt.tight_layout(rect=[0.04, 0, 1, 1])
        # wspace 0.28: room between the two two-line reference sub-titles
        # ("Observed / 24-Month Target" | "VAE-Reconstructed / 24-Month Target").
        fig.subplots_adjust(hspace=getattr(self, 'split_hspace', 0.05), wspace=getattr(self, 'split_wspace', 0.28))  # opt-in narrower break band
        tighten_suptitle_gap(fig, pad_inches=0.14)  # keep a small clear band under the suptitle

        # Defensive sweep: nothing on the split axes may draw beyond its own
        # panel into the break band (whatever the matplotlib version), except
        # the intended cut marks.
        for split_axis in (ax_top_left, ax_bot_left):
            for artist in (list(split_axis.lines) + list(split_axis.texts)
                           + list(split_axis.collections)):
                if getattr(artist, "_geroengine_cut_mark", False):
                    continue
                artist.set_clip_on(True)
        self.save_fig(fig, filename)
        plt.close(fig)

    def draw_main(self):
        if self.df_mmd.empty: return
        df = self.df_mmd[self.df_mmd['Experiment'] == "Main (24m)"]
        self._draw_split_barplot(df, panel_title("mmd", "Main (24m)"), "MMD_Main.png")

    def draw_rejuvenation(self):
        if self.df_mmd.empty: return
        df = self.df_mmd[self.df_mmd['Experiment'] == "Main (3m)"]
        self._draw_split_barplot(df, panel_title("mmd", "Main (3m)"), "MMD_Rejuvenation.png")

    def draw_ood_18m_male(self):
        if self.df_mmd.empty: return
        df = self.df_mmd[self.df_mmd['Experiment'] == "OOD Male (18m)"]
        self._draw_split_barplot(df, panel_title("mmd", "OOD Male (18m)"), "MMD_Age_Gen.png")

    def draw_ood_18m_female(self):
        if self.df_mmd.empty: return
        df = self.df_mmd[self.df_mmd['Experiment'] == "Cross-Sex Female (18m)"]
        self._draw_split_barplot(df, panel_title("mmd", "Cross-Sex Female (18m)"), "MMD_CrossSex_Gen.png")
