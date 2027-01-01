"""Existing figure classes fed by an explicit, donor-aware schema adapter."""
from __future__ import annotations

import dataclasses
from pathlib import Path
import numpy as np
import pandas as pd

from figures.research_geroengine_figures_base import ResearchGeroengineFiguresCommand
from figures import research_geroengine_figures_female_adapter as adapter


class FemaleTransferExistingCommand(ResearchGeroengineFiguresCommand):
    def execute(self):
        # 1. Validate settings and protect all source directories before writes.
        self.roots, self.cohorts, self.arms, self.targets, self.output_root = adapter.validate_config(self.config)
        self.app = self.config.app
        self.tracked_inputs = {}
        self.output_root.mkdir(parents=True, exist_ok=True)
        try:
            # 2. Verify the actual shared implementations, including the small patch.
            self.project_root = Path(__file__).resolve().parents[1]
            self.source_identity = adapter.verify_source_modules(self.project_root)
            self.source_identity.to_csv(self.output_root/'source_identity.csv', index=False)

            # 3. Record the exact in-file execution settings; no target-based tuning.
            adapter.write_json(self.output_root/'context.json', {
                'time_label': self.config.time_label, 'mode_main': self.config.mode_main,
                'config': dataclasses.asdict(self.app), 'sources': {c: str(p) for c, p in self.roots.items()},
                'metric_policy': 'Original metric fields only; RMSE is not a plotting input.',
                'aggregation': 'Original producer hierarchy: model fits, seeds, young sources, older target donor.',
                'figure_policy': 'Shared original renderers; commentary outside publication panels.'})

            # 4. Read hash-verified tables and reconcile target-donor summaries.
            self.completed_source = self.app.female_existing_completed_dir
            self.cached_reference_summaries = {}; self.cached_reference_locks = {}
            if self.completed_source:
                (self.metrics, self.pair_table, self.donor_metrics, self.completed_lock,
                 self.integrity_records, self.reconciliation, self.run_status,
                 self.cached_reference_summaries, self.cached_reference_locks) = adapter.load_completed_result(
                    Path(self.completed_source), self.cohorts, self.arms, self.tracked_inputs)
                self.input_locks = {}  # No expression access or inference in reuse mode.
            else:
                (self.metrics, self.pair_table, self.donor_metrics, self.input_locks,
                 self.integrity_records, self.reconciliation, self.run_status) = adapter.load_sources(
                    self.roots, self.arms, self.tracked_inputs)
            self.reconciliation.to_csv(self.output_root/'summary_reconciliation.csv', index=False)
            self.run_status.to_csv(self.output_root/'source_run_status.csv', index=False)

            # 5. Optional INFERENCE completion: freeze weights, reconstruct older
            #    targets and calculate the original MMD. No renderer computes metrics.
            self.reference_commands = {}; self.reference_summaries = {}; self.reference_tables = []
            if self.app.female_existing_reconstructed_mmd == 'True' and not self.completed_source:
                from inference.research_geroengine_inference_female_reference import make_reference_command
                for self.reference_cohort in self.cohorts:
                    self.reference_command = make_reference_command(
                        self.config, self.reference_cohort, self.roots[self.reference_cohort],
                        self.metrics, self.output_root/'reconstructed_reference'/self.reference_cohort)
                    self.reference_commands[self.reference_cohort] = self.reference_command
                    self.reference_result = self.reference_command.execute()
                    self.reference_tables.append(self.reference_result)
                    self.reference_summaries[self.reference_cohort] = self.reference_command.result
                    self.tracked_inputs.update(self.reference_command.tracked)
                self.reconstructed_metrics = pd.concat(self.reference_tables, ignore_index=True)
                self.metrics, self.donor_metrics = adapter.merge_reconstructed_mmd(
                    self.metrics, self.donor_metrics, self.reconstructed_metrics)
                self.reconstructed_metrics.to_csv(self.output_root/'mmd_reference_metrics.csv', index=False)

            if self.completed_source:
                # Export validated supported-method views; no new reconstruction or MMD.
                self.reference_copy_manifest = adapter.copy_completed_reference_reports(
                    Path(self.completed_source), self.output_root, self.cached_reference_locks)
                self.reference_copy_manifest.to_csv(self.output_root/'reference_reuse_manifest.csv',index=False)
                self.reference_summaries = {c: adapter.read_json(self.output_root/'reconstructed_reference'/c/'run_summary.json') for c in self.cohorts}
                self.reconstructed_metrics = adapter.select_prediction_methods(
                    adapter.csv(Path(self.completed_source)/'mmd_reference_metrics.csv'), 'completed MMD export')
                self.reconstructed_metrics.to_csv(self.output_root/'mmd_reference_metrics.csv',index=False)

            # 6. Prespecify illustrative donor/seed examples, independently of scores.
            self.selected_examples = []
            if self.app.female_existing_examples == 'True':
                self.selected_examples = adapter.example_plan(
                    self.pair_table, self.cohorts, self.arms,
                    self.app.female_existing_example_source, self.app.female_existing_example_seed, self.targets)

            # 7. Verify and link expression inputs using their original filenames.
            #    Means/variances are checked with original metric helpers, not replacements.
            self.example_records = []; self.example_checks = pd.DataFrame(); self.real_old_variance = pd.DataFrame()
            if self.selected_examples:
                self.example_records, self.example_checks, self.real_old_variance = adapter.export_examples(
                    self.selected_examples, self.roots, self.input_locks, self.metrics,
                    self.output_root, self.tracked_inputs, self.integrity_records,
                    self.app.female_existing_link_mode)
            adapter.write_json(self.output_root/'example_manifest.json', self.example_records)
            self.example_checks.to_csv(self.output_root/'example_metric_reconciliation.csv', index=False)
            self.real_old_variance.to_csv(self.output_root/'observed_old_variance.csv', index=False)

            # 8. Produce both faithful per-evaluation and donor-summary legacy CSVs.
            self.data_paths, self.coverage, self.export_inventory = adapter.export_metric_inputs(
                self.metrics, self.donor_metrics, self.real_old_variance,
                self.cohorts, self.arms, self.output_root)
            adapter.write_json(self.output_root/'data_paths.json', self.data_paths)
            self.coverage.to_csv(self.output_root/'METRIC_COVERAGE.csv', index=False)
            self.export_inventory.to_csv(self.output_root/'export_inventory.csv', index=False)

            # 9. Retain controls and exact evaluation identities as external tables.
            self.metrics.to_csv(self.output_root/'original_metric_evaluations.csv.gz', index=False)
            self.donor_metrics.to_csv(self.output_root/'original_metric_donor_summary.csv', index=False)
            self.pair_table.to_csv(self.output_root/'evaluation_identity.csv', index=False)
            self.control_metrics = self.donor_metrics[self.donor_metrics.method.isin(['identity'])].copy()
            self.control_metrics.to_csv(self.output_root/'original_metric_controls.csv', index=False)
            # Original-metric contrasts and split stability appendix; no extra
            # scientific metric, model fit, p-value or plotting implementation.
            self.comparisons = adapter.build_original_metric_comparisons(
                self.metrics, self.donor_metrics, self.output_root)
            self.arm_contrasts = self.comparisons['arm_contrasts']
            self.control_contrasts = self.comparisons['control_contrasts']
            self.lopo_seed_averaged = self.comparisons['lopo_seed_averaged']

            # 10. Instantiate the ORIGINAL figure classes with the exported file paths.
            #    No plot_metric/scatter_panel/manifold_panel implementation is used.
            self.figure_generators = {}; self.figure_records = []; self.captions = []
            if self.app.female_existing_make_figures == 'True':
                from figures.research_geroengine_figures_state_accuracy import StateAccuracyFigure
                from figures.research_geroengine_figures_trajectory_alignment import TrajectoryAlignmentFigure
                from figures.research_geroengine_figures_variance import VarianceFigure
                from figures.research_geroengine_figures_lfc_variance import LFCVarianceFigure
                from figures.research_geroengine_figures_mmd import MMDFigure
                from figures.research_geroengine_figures_gene_gene_cor import GeneGeneCorFigure
                for arm in self.arms:
                    out = self.output_root/'publication'/arm/'metrics'
                    paths = self.data_paths[arm]
                    self.figure_generators[arm] = {
                        'state': StateAccuracyFigure(str(out), paths['r_square']),
                        'shift': TrajectoryAlignmentFigure(str(out), paths['r_square']),
                        'variance': VarianceFigure(str(out), paths['variance']),
                        'shift_variance': LFCVarianceFigure(str(out), paths['variance']),
                        'mmd': MMDFigure(str(out), [np.mean, 'Mean'], paths['mmd'])}
                    self.figure_generators[arm]['shift_variance'].shift_variance_layout = self.app.female_existing_lfc_layout
                    self.figure_generators[arm]['mmd'].auto_mmd_ylim = 'True'
                    if 'gene_gene_cor' in paths:
                        self.figure_generators[arm]['gene_gene_cor'] = GeneGeneCorFigure(str(out), [np.mean, 'Mean'], paths['gene_gene_cor'])
                    for renderer in self.figure_generators[arm].values():
                        renderer.configure_export(publication='True', debug=self.app.female_existing_debug,
                                                  statistical_annotations='False', dpi=self.app.female_existing_dpi)

            # 11. Call the original rendering methods; only titles/input paths vary.
            self.render_specs = [
                ('state', 'df_r2', '_draw_horizontal_boxplot', 'State_Accuracy_Female18.png'),
                ('shift', 'df_r_shift', '_draw_horizontal_boxplot', 'Trajectory_Alignment_Female18.png'),
                ('variance', 'df_variance', '_draw_horizontal_boxplot', 'Variance_Female18.png'),
                ('shift_variance', 'df_lfc', '_draw_horizontal_barplot', 'LFC_Variance_Female18.png'),
                ('mmd', 'df_mmd', '_draw_split_barplot', 'MMD_Female18.png'),
                ('gene_gene_cor', 'df_ggcor', '_draw_horizontal_barplot', 'Gene_Gene_Cor_Female18.png')]
            for arm, renderers in self.figure_generators.items():
                for name, attr, method, filename in self.render_specs:
                    if name not in renderers:
                        continue
                    self.renderer = renderers[name]
                    self.plot_data = getattr(self.renderer, attr)
                    if self.plot_data.empty:
                        raise ValueError('Available table did not load into original class: ' + name)
                    # Deterministic original jitter and seaborn bootstrap draws.
                    np.random.seed(42)
                    getattr(self.renderer, method)(self.plot_data, f'{arm}: female 3 to 18 months', filename)
                    self.figure_records.append({'arm': arm, 'kind': name,
                        'axis_layout': self.app.female_existing_lfc_layout if name == 'shift_variance' else 'original',
                        'class': self.renderer.__class__.__name__, 'files': self.renderer.last_saved_files})
                    self.captions.append(f'{arm}/{filename}: Original {self.renderer.__class__.__name__}; each input row is one older-target-donor summary. Repeated model fits and seeds are averaged before plotting. Original estimators and bootstrap display conventions are retained; the shift-variance axis layout is recorded separately. No significance test is applied.')

            self.captions.append('Shift-variance layout: ' + self.app.female_existing_lfc_layout + '. Values and estimator are unchanged. A/B output and shift variances are source/prediction properties; repeated older-target rows do not represent independent variance measurements.')

            # 12. Use the ORIGINAL expression loaders, scatter renderer and PCA helper.
            self.example_renderers = []
            if self.app.female_existing_make_figures == 'True' and self.example_records:
                from figures.research_geroengine_figures_correlation_scatter import CorrelationScatterFigure
                from figures.research_geroengine_figures_manifold import ManifoldFigure
                for self.example in self.example_records:
                    ex = self.example
                    out = self.output_root/'publication'/ex['arm']/ex['cohort']/ex['Target_Old_Female']
                    self.scatter_renderer = CorrelationScatterFigure(ex['data_dir'], str(out))
                    self.scatter_renderer.configure_export(debug=self.app.female_existing_debug, dpi=self.app.female_existing_dpi)
                    self.gene_averages = self.scatter_renderer.load_and_calc_averages(
                        ex['Input_Young_Female'], ex['Target_Old_Female'], ex['fold_id'], 'old')
                    if self.gene_averages is None:
                        raise ValueError('Original scatter loader could not load the verified alias set.')
                    title = f"{ex['arm']} | {ex['cohort']} | {ex['Input_Young_Female']} to {ex['Target_Old_Female']} | seed {ex['seed']}"
                    self.scatter_renderer._draw_3_panel_scatter(self.gene_averages, title, 'Scatter_Female18.png', 'old')
                    self.figure_records.append({'arm': ex['arm'], 'cohort': ex['cohort'], 'target': ex['Target_Old_Female'],
                        'kind': 'scatter', 'class': 'CorrelationScatterFigure', 'files': self.scatter_renderer.last_saved_files})
                    self.manifold_renderer = ManifoldFigure(ex['data_dir'], str(out))
                    self.manifold_renderer.configure_export(debug=self.app.female_existing_debug, dpi=self.app.female_existing_dpi)
                    self.manifold_renderer.source_display_label = ('Young female input (seen)' if ex['young_input_seen'] == 'True'
                                                                 else 'Young female input (held out)')
                    self.example_adata = self.manifold_renderer.load_and_concat_fold(
                        ex['Input_Young_Female'], ex['Target_Old_Female'], ex['fold_id'], 'old')
                    if self.example_adata is None:
                        raise ValueError('Original manifold loader could not load the verified alias set.')
                    # Library helper accepts booleans; CLI configuration remains string-valued.
                    self.example_adata = self.manifold_renderer.compute_embeddings(self.example_adata, run_pca=True, run_tsne=False, run_umap=False)
                    self.manifold_renderer._draw_3_panel_plot(self.example_adata, 'X_pca', title, 'Manifold_PCA_Female18.png', 'old')
                    self.figure_records.append({'arm': ex['arm'], 'cohort': ex['cohort'], 'target': ex['Target_Old_Female'],
                        'kind': 'pca', 'class': 'ManifoldFigure', 'files': self.manifold_renderer.last_saved_files})
                    pd.DataFrame(self.example_adata.obsm['X_pca'][:, :2], columns=['PC1', 'PC2']).assign(
                        Group=self.example_adata.obs['Group'].to_numpy()).to_csv(out/'pca_coordinates.csv', index=False)
                    pd.DataFrame(self.gene_averages).to_csv(out/'gene_means.csv', index=False)
                    self.captions.append(title + ': Prespecified illustration, not a selected best-performing fit. PCA was fitted jointly to observed and predicted cells for display only. Young-input training exposure is recorded in example_manifest.json; the target remains held out from model fitting for this evaluation.')
                    self.example_renderers.append((self.scatter_renderer, self.manifold_renderer))

            # 13. Write notes and coverage OUTSIDE the publication panels.
            adapter.write_json(self.output_root/'figure_manifest.json', self.figure_records)
            (self.output_root/'CAPTIONS.md').write_text('# Figure captions and interpretation scope\n\n' + '\n\n'.join(self.captions) + '''\n\nThe legacy key Cross-Sex Female (18m) is a loader/schema key, not an assertion that all three arms are unseen-sex tests. Male-only and young-female-inclusive arms use a male 3-to-24-month vector scaled by 5/7; female-only uses a 3-to-18-month vector. The inclusive arm has seen young female inputs.\n\nMissing latent-vector cosine or gene-correlation are recorded in METRIC_COVERAGE.csv, not replaced by other quantities or placeholder panels. When reconstructed-reference MMD is enabled, the left MMD panel is observed older-target expression and the right panel is its same-checkpoint VAE reconstruction. Every method uses the same reconstructed reference within that evaluation; across training arms the reference is model-conditioned, not an independent noise-free ground truth. RMSE is not used by this export. Existing diagnostic files remain untouched.\n\nNo stars, p-values, run identifiers, fitted score boxes, or explanatory notes appear inside publication panels. Axis labels, ticks, model column identifiers, and legends remain. Optional debug copies are for review only.\n''')
            (self.output_root/'FORMAT.md').write_text('''# Legacy-format adapter\n\n`legacy_inputs/per_evaluation`: original saved metric values, one row per prediction/source/target; `fold` preserves pair_number. These rows are dependent and are not the default plotting observations.\n\n`legacy_inputs/older_target_donor`: same metric-column schema, one row per older target after the existing averaging hierarchy. Here `fold` is a compatibility row ordinal, NOT a training fold. Target_Old_Female and aggregation_unit identify the true unit. These files drive the publication figures.\n\n`data_paths.json` is passed to the existing figure classes. Every arm has separate directories; no arm is relabeled as PCA or ALS. LS is the historical column suffix for ALS. `*_vs_noised` denotes observed normalized target expression and does not claim all remaining variability is noise. Missing optional columns are omitted, not filled with invented values.\n\nExpression examples use original filenames and full cell-by-gene CSVs. Symlinks avoid copying large matrices, are read-only by convention, and are not portable without their source files. Use the explicit copy setting for a portable example bundle.\n''')

            if self.completed_source:
                with (self.output_root/'CAPTIONS.md').open('a',encoding='utf-8') as stream:
                    stream.write('\n\nThis export reuses completed, locked scores from '+self.completed_source+
                        '. No new model predictions, target reconstructions or MMD values were computed. '
                        'comparisons/lopo_seed_averaged_metrics.csv is a dependent split-stability appendix, '
                        'not the point unit of the publication figures.\n')

            # 14. Verify immutability, record exact scope, and seal the new export.
            adapter.immutable_inputs(self.tracked_inputs)
            adapter.write_json(self.output_root/'source_files_sha256.json', self.tracked_inputs)
            pd.DataFrame(self.integrity_records).drop_duplicates('path').to_csv(self.output_root/'artifact_integrity.csv', index=False)
            self.result = {'status': 'EXPORTED_LEGACY_INPUTS_AND_PUBLICATION_FIGURES' if self.app.female_existing_make_figures == 'True' else 'EXPORTED_LEGACY_INPUTS',
                'clamp': 'True', 'cohorts': self.cohorts, 'arms': self.arms,
                'analysis_methods': list(adapter.METHODS),
                'metric_rows': len(self.metrics), 'donor_method_rows': len(self.donor_metrics),
                'legacy_metric_csvs': len(self.export_inventory), 'expression_examples': len(self.example_records),
                'expression_scalar_checks': len(self.example_checks), 'figure_groups': len(self.figure_records),
                'publication_annotations': 'disabled; model labels, axes and legends retained',
                'RMSE_plotted': 'False', 'statistical_tests': 'not performed',
                'lfc_axis_layout': self.app.female_existing_lfc_layout,
                'missing_metrics': 'See METRIC_COVERAGE.csv; not filled or substituted',
                'reconstructed_reference_mmd': self.app.female_existing_reconstructed_mmd,
                'reconstructed_reference_results': self.reference_summaries,
                'input_mode': 'completed_result_reuse' if self.completed_source else 'inference_artifacts',
                'completed_result_source': self.completed_source,
                'reconstruction_executed_this_run': 'False' if self.completed_source else self.app.female_existing_reconstructed_mmd,
                'new_mmd_scores_computed': 'False' if self.completed_source else self.app.female_existing_reconstructed_mmd,
                'integrity_scope': ('Completed output and reference locks, table reconciliation and recorded checks; no checkpoints or expression arrays reread' if self.completed_source else ('Complete training locks verified by the reference evaluator; consumed inference files verified; unused duplicate CSVs not read' if self.app.female_existing_reconstructed_mmd == 'True' else 'Consumed locked artifacts only; unconsumed checkpoints/CSVs not verified')),
                'comparison_tables': 'comparisons/',
                'lopo_appendix_rows': len(self.lopo_seed_averaged),
                'output_dir': str(self.output_root)}
            adapter.write_json(self.output_root/'run_summary.json', self.result)
            self.output_lock_count = adapter.seal_output(self.output_root)
            return self.result
        except Exception as exc:
            adapter.write_json(self.output_root/'FAILURE.json', {'type': type(exc).__name__, 'message': str(exc)})
            raise
