"""Explicit stage-by-stage review inside the existing figures app."""
from __future__ import annotations
import dataclasses
from pathlib import Path
import traceback
import importlib.metadata
import pandas as pd

from figures.research_geroengine_figures_base import ResearchGeroengineFiguresCommand
from figures import research_geroengine_figures_female_review as review


class FemaleTransferReviewCommand(ResearchGeroengineFiguresCommand):
    def execute(self):
        # 1. Validate routing, settings, input paths, and fresh output destination.
        self.roots, self.diagnostic_arms = review.validate_config(self.config)
        self.output_root = Path(self.config.output_dir).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.tracked_inputs = {}
        self.integrity_rows = []
        try:
            # 2. Record current review configuration, not a new model configuration.
            self.review_context = {
                'time_label': self.config.time_label,
                'settings': dataclasses.asdict(self.config.app),
                'scope': 'read-only review of completed predictions; no refitting or calibration',
                'analysis_methods': review.METHODS,
                'review_source_sha256': {p.name: review.sha256(p) for p in Path(__file__).parent.glob('research_geroengine_figures_*review*.py')},
                'packages': {name: importlib.metadata.version(name) for name in ['numpy','pandas','matplotlib']},
            }
            review.write_json(self.output_root/'review_context.json', self.review_context)

            # 3. Verify every supplied compact report artifact against the report locks.
            self.runs = {}
            for self.cohort, self.root in self.roots.items():
                self.runs[self.cohort] = review.load_run(
                    self.root, self.cohort, self.tracked_inputs, self.integrity_rows)

            review.write_json(self.output_root/'method_selection.json', {
                cohort: run['method_scope'] for cohort, run in self.runs.items()})

            # 4. Check complete job/seed/donor/method/clamp coverage and fixed controls.
            self.run_status = pd.DataFrame([
                review.validate_run(run) for run in self.runs.values()])

            # 5. Independently reconstruct the saved hierarchical scalar summaries.
            self.reconstructed = {}
            for self.cohort, self.run in self.runs.items():
                self.reconstructed[self.cohort] = review.summarize(self.run['frames']['long_metrics'])

            # 6. Reconcile the six retained summary/pair tables, preserving undefined metrics.
            self.reconciliation = pd.DataFrame([
                row for cohort, run in self.runs.items()
                for row in review.reconcile(run, self.reconstructed[cohort])])
            self.donor_metrics = pd.concat([
                tables['target_donor_metrics'].assign(cohort=cohort)
                for cohort, tables in self.reconstructed.items()], ignore_index=True)
            self.descriptive_summary = pd.concat([
                tables['descriptive_summary'].assign(cohort=cohort)
                for cohort, tables in self.reconstructed.items()], ignore_index=True)
            self.seed_source_target_metrics = pd.concat([
                tables['seed_source_target_metrics'].assign(cohort=cohort)
                for cohort, tables in self.reconstructed.items()], ignore_index=True)

            # 7. Compute all-arm donor contrasts and matched linear/unchanged-input baselines.
            control_frames, arm_frames, repetition_frames, count_frames = [], [], [], []
            for self.cohort, self.run in self.runs.items():
                self.current_controls, self.current_arm_contrasts = review.donor_contrasts(
                    self.reconstructed[self.cohort]['target_donor_metrics'], self.cohort)
                self.current_repetition_deltas, self.current_repetition_counts = review.evaluation_control_deltas(
                    self.run['frames']['long_metrics'], self.cohort)
                control_frames.append(self.current_controls); arm_frames.append(self.current_arm_contrasts)
                repetition_frames.append(self.current_repetition_deltas); count_frames.append(self.current_repetition_counts)
            self.donor_control_contrasts = pd.concat(control_frames, ignore_index=True)
            self.donor_arm_contrasts = pd.concat(arm_frames, ignore_index=True)
            self.evaluation_control_deltas = pd.concat(repetition_frames, ignore_index=True)
            self.repetition_control_counts = pd.concat(count_frames, ignore_index=True)

            # 8. Audit optional microglial training diagnostics without reading checkpoints.
            self.training_diagnostics = pd.DataFrame()
            self.training_donor_inventory = pd.DataFrame()
            self.training_composition = pd.DataFrame()
            self.training_scope = {'status': 'not_requested'}
            training = self.config.app.female_review_microglia_training_dir
            if training:
                self.training_root = Path(training).resolve()
                (self.training_diagnostics, self.training_donor_inventory,
                 self.training_composition, self.training_scope) = review.audit_training(
                    self.training_root, self.tracked_inputs, self.integrity_rows)

            # 9. Save compact scalar-level tables before optional large-file diagnostics.
            self.tables_to_save = {
                'run_status': self.run_status, 'summary_reconciliation': self.reconciliation,
                'target_donor_metrics': self.donor_metrics, 'descriptive_summary': self.descriptive_summary,
                'seed_source_target_metrics': self.seed_source_target_metrics,
                'donor_control_contrasts': self.donor_control_contrasts,
                'donor_arm_contrasts': self.donor_arm_contrasts,
                'repetition_control_counts': self.repetition_control_counts,
            }
            if training:
                self.tables_to_save.update(training_diagnostics=self.training_diagnostics,
                    training_donor_inventory=self.training_donor_inventory,
                    training_composition=self.training_composition)
            for name, table in self.tables_to_save.items():
                table.to_csv(self.output_root/f'{name}.csv', index=False)
            self.evaluation_control_deltas.to_csv(
                self.output_root/'evaluation_control_deltas.csv.gz', index=False, compression='gzip')

            # 10. OPTIONAL: stream only the requested arms' SAVED expression CSVs.
            # No checkpoint restoration, neural-network training, MMD rerun, or alpha search.
            self.expression_diagnostics = pd.DataFrame()
            self.expression_metric_checks = pd.DataFrame()
            if self.config.app.female_review_expression_diagnostics == 'True':
                expr, checks = [], []
                for self.cohort, self.run in self.runs.items():
                    self.current_expression_diagnostics, self.current_expression_checks = review.expression_diagnostics(
                        self.run, self.diagnostic_arms, self.config, self.tracked_inputs, self.output_root)
                    expr.append(self.current_expression_diagnostics); checks.append(self.current_expression_checks)
                self.expression_diagnostics = pd.concat(expr, ignore_index=True)
                self.expression_metric_checks = pd.concat(checks, ignore_index=True)
                self.expression_diagnostics.to_csv(self.output_root/'expression_prediction_checks.csv', index=False)
                self.expression_metric_checks.to_csv(self.output_root/'expression_metric_reconciliation.csv', index=False)
            review.write_json(self.output_root/'expression_diagnostic_scope.json', {
                'requested': self.config.app.female_review_expression_diagnostics,
                'arms': self.diagnostic_arms, 'evaluations': len(self.expression_diagnostics),
                'note': 'No expression means were recomputed when requested=False. MMD is never recomputed here.'})

            # 11. Plot every configured cohort and BOTH clamp settings, without p-values.
            self.figure_files = []
            if self.config.app.female_review_make_figures == 'True':
                self.figure_files = review.make_figures(self.donor_metrics, self.output_root/'figures')

            # 12. Rehash all files actually consumed; update the verification inventory.
            for path, expected in self.tracked_inputs.items():
                if review.sha256(Path(path)) != expected:
                    raise ValueError(f'Input changed during review: {path}')
            self.input_labels = {c+'_inference': root for c, root in self.roots.items()}
            if training: self.input_labels['microglia_training'] = self.training_root
            for row in self.integrity_rows:
                path = str(review.safe_path(self.input_labels[row['input']], row['relative_path']))
                if path in self.tracked_inputs:
                    row['actual_sha256'] = self.tracked_inputs[path]; row['status'] = 'verified'
            self.integrity = pd.DataFrame(self.integrity_rows)
            self.integrity.to_csv(self.output_root/'artifact_integrity.csv', index=False)
            review.write_json(self.output_root/'source_files_sha256.json', self.tracked_inputs)

            # 13. Write a scoped report and seal new outputs only; keep old results intact.
            self.result = {
                'status': 'REVIEWED_WITH_EXPRESSION_DIAGNOSTICS' if len(self.expression_diagnostics) else 'REVIEWED_TABLES_ONLY',
                'cohorts': list(self.runs), 'jobs': int(self.run_status.jobs.sum()),
                'metric_rows': int(self.run_status.metric_rows.sum()),
                'summary_tables_reconciled': len(self.reconciliation),
                'finite_summary_values_checked': int(self.reconciliation.finite_values_checked.sum()),
                'maximum_summary_difference': float(self.reconciliation.max_absolute_difference.max()),
                'verified_locked_artifacts': int((self.integrity.status=='verified').sum()),
                'files_actually_read_and_rehashed': len(self.tracked_inputs),
                'expression_evaluations': len(self.expression_diagnostics),
                'expression_metric_checks': len(self.expression_metric_checks),
                'training_diagnostics': self.training_scope,
                'old_female_donors': sorted(set(self.donor_metrics.Target_Old_Female)),
                'biological_scope': 'Two older female mice shared across cell types, not independent cell-type cohorts.',
                'MMD_recomputed': 'False', 'gene_gene_correlation': 'not requested in supplied inference runs',
                'scientific_conclusion': 'No automated assertion of good accuracy, sexual dimorphism, or need for separate sex-specific models.',
                'output_dir': str(self.output_root),
            }
            review.write_json(self.output_root/'report_summary.json', self.result)
            lines = ['# Completed female-transfer comparison', '', 'Status: '+self.result['status'], '',
                'All summaries below are recomputed from saved long_metrics.csv. This is not independent metric recomputation from expression, except for the explicitly requested mean-vector diagnostics.', '',
                '## Training-arm meanings', '',
                'A = male-only M3/M24, scaled male vector. B = the same male training donors plus F3 representation data, male-only vector. C = female-only F3/F18 donor-pair holdout, including a different older female in training. B is not a fully pooled age/sex model.', '',
                '## Clamped VAE summary (descriptive)', '',
                '| Cohort | Arm | RMSE | Shift r | Original MMD |',
                '|---|---|---:|---:|---:|']
            for cohort in self.runs:
                d=self.descriptive_summary[(self.descriptive_summary.cohort==cohort)&(self.descriptive_summary.clamp=='True')]
                for arm in review.ARMS:
                    v=d[(d.arm==arm)&(d.method=='vae')].iloc[0]
                    lines.append(f'| {cohort} | {arm} | {v["mean_rmse__mean"]:.6f} | {v["shift_pearson__mean"]:.6f} | {v["mmd_legacy__mean"]:.6f} |')
            lines += ['', '## Read next', '',
                'donor_control_contrasts.csv compares shifted predictions with unchanged young, PCA and ALS controls. Negative RMSE/MMD differences favor the first method. donor_arm_contrasts.csv includes C versus A/B on matched outcome donors, not mismatched fold indices.', '',
                'repetition_control_counts.csv reports dependent computational repetition counts, not independent sample sizes. No p-values, confidence intervals from seeds, or favorable-seed selection are performed.', '',
                '## Optional prediction checks', '',
                'Mean-expression RMSE, squared Pearson and shift correlation are checked against the observed target using locked saved predictions. No target-optimized scaling is fitted.', '',
                'Correlation measures direction after centering and is not a substitute for absolute error. The source tables do not identify the mechanism of a failure, biological sexual dimorphism, or necessity of separate decoders.', '',
                '## Limits', '',
                'The input report locks are retained unchanged. Missing heavy artifacts in a compact bundle are listed, not declared verified. Optional expression reading checks only those files opened. Full adaptive MMD and gene-correlation/network fidelity are not recomputed. Pooled-sex matched-age models are not present in these runs.', '',
                'Prioritize reporting all observed outcomes. Additional experiments must separate representation, age coverage, training information, data volume and sex composition rather than tuning on these test targets.']
            (self.output_root/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
            self.output_hashes = {str(p.relative_to(self.output_root)):review.sha256(p)
                                 for p in self.output_root.rglob('*') if p.is_file()}
            review.write_json(self.output_root/'REVIEW_LOCK.json', self.output_hashes)
            return self.result
        except Exception as exc:
            review.write_json(self.output_root/'FAILURE.json', {'status':'FAILED','error':str(exc),
                'type':type(exc).__name__,'traceback':traceback.format_exc(),
                'note':'Source files were not altered. Partial diagnostic tables may be present; this is not a completed report.'})
            raise
