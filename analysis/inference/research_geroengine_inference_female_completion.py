"""Complete female R_ggc and original expression-file adapters, without fitting.

Called by figures/female_arms_crosssex through research_geroengine_main.py.
Uses the ORIGINAL gene_gene_correlation function. Historical results/locks are
read-only. Only new correlation scores, tables and illustration inputs are made.
"""
from __future__ import annotations

import csv as csv_module
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import warnings

import numpy as np
import pandas as pd

from research_geroengine_base import ResearchGeroengineBaseCommand
from research_geroengine_stats import (
    gene_gene_correlation, calc_r_square, calculate_r_shift, variance_analysis,
)
from figures import research_geroengine_figures_female_adapter as adapter

COHORTS = ('microglia', 'hsc')
METHODS = tuple(adapter.METHODS)
SCALARS = ('pearson_squared', 'shift_pearson', 'output_variance', 'shift_variance')
ATOL, RTOL = 2e-6, 1e-5


def flag(value, name):
    if type(value) is not str or value not in ('True', 'False'):
        raise ValueError(name + ' must be a True/False string.')
    return value


def validate_parent_config(config):
    """Validate before the project base class creates the output directory."""
    a = config.app
    if config.mode != 'figures' or config.mode_main != ['figures', 'female_arms_crosssex']:
        raise ValueError('Use the existing figures / female_arms_crosssex route.')
    if config.mode_main_joined != '__'.join(config.mode_main):
        raise ValueError('mode_main_joined must use __.')
    if config.mode_run_joined != '__'.join(config.mode_run):
        raise ValueError('mode_run_joined must use __.')
    if a.female_arm not in adapter.ARMS:
        raise ValueError('Unknown female_arm: ' + a.female_arm)
    if a.female_row_level not in ('older_target_donor', 'per_evaluation'):
        raise ValueError('Unknown female_row_level.')
    for name in ('female_complete_metrics', 'female_examples', 'female_debug_figures'):
        flag(getattr(a, name), name)
    if a.female_completion_phase not in ('run', 'preflight'):
        raise ValueError('female_completion_phase must be run or preflight.')
    if a.female_example_link_mode not in ('symlink', 'copy'):
        raise ValueError('female_example_link_mode must be symlink or copy.')
    if not a.female_example_seed.isdigit():
        raise ValueError('female_example_seed must be an integer string.')
    targets = adapter.list_string(a.female_example_targets, 'female_example_targets')
    if not re.fullmatch(r'3_[A-Za-z0-9]+_F', a.female_example_source):
        raise ValueError('Use a 3-month female source identifier.')
    if any(not re.fullmatch(r'18_[A-Za-z0-9]+_F', t) for t in targets):
        raise ValueError('Use 18-month female target identifiers.')
    out = Path(config.output_dir)
    if not out.is_absolute():
        raise ValueError('An absolute output_dir is required.')
    out = out.resolve()
    sources = []
    for name in ('female_completion_completed_dir', 'female_completion_hsc_inference_dir',
                 'female_completion_microglia_inference_dir'):
        p = Path(getattr(a, name))
        if not p.is_absolute() or not p.is_dir():
            raise ValueError(name + ' must be an absolute path to an existing directory: ' + str(p))
        p = p.resolve(); sources.append(p)
        if p == out or p in out.parents or out in p.parents:
            raise ValueError('Output overlaps a read-only input: ' + str(p))
    if len(set(sources)) != len(sources):
        raise ValueError('Completed export and the two inference sources must be distinct.')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new empty output directory; existing runs are never overwritten.')
    # Native display dependencies are checked before a long correlation run.
    if a.female_examples == 'True' and a.female_completion_phase == 'run':
        try:
            import anndata  # noqa: F401
            import scanpy  # noqa: F401
        except ImportError as exc:
            raise ImportError('The existing PCA renderer requires the project AnnData/Scanpy environment. '
                              'No package is installed or replaced automatically.') from exc
    return sources


def verify_release(project_root):
    """A NEW release manifest; do not rewrite historical plotting/training locks."""
    resource = Path(__file__).parent.parent/'figures/resources/female_completion_source_lock.json'
    record = adapter.read_json(resource)
    for relative, expected in record['files'].items():
        path = adapter.safe_child(project_root, relative)
        if not path.is_file() or adapter.sha256(path) != expected:
            raise ValueError('Female-completion source mismatch: ' + relative)
    return record


def matrix_fingerprint(frame):
    # np.corrcoef's effective precision is float64. Retain shape AND ordered genes.
    x = np.ascontiguousarray(frame.to_numpy(), dtype=np.float64)
    h = hashlib.sha256(str(x.shape).encode() + '\n'.join(frame.columns).encode())
    h.update(x.tobytes())
    return h.hexdigest()


class FemaleFigureCompletionCommand(ResearchGeroengineBaseCommand):
    """Saved-data worker; invoked inside the figures command."""

    def __init__(self, config):
        # Parent has already guarded source/output overlap.
        self.config = config
        self.app = config.app
        self.arm = self.app.female_arm
        self.output_root = Path(config.output_dir)/'completion'
        self.roots = {c: Path(getattr(self.app, 'female_completion_' + c + '_inference_dir'))
                      for c in COHORTS}
        self.completed = Path(self.app.female_completion_completed_dir)
        self.tracked = {}; self.audit = []; self.metric_rows = []
        self.scalar_rows = []; self.progress_rows = []; self.file_rows = []
        self.score_cache = {}; self.latest_matrices = {}; self.example_records = []

    def plan_files(self):
        plan = []
        for row in self.pairs.sort_values(['cohort', 'pair_number']).to_dict('records'):
            c, source, target = row['cohort'], row['Input_Young_Female'], row['Target_Old_Female']
            if not re.fullmatch(r'3_[A-Za-z0-9]+_F', source) or not re.fullmatch(r'18_[A-Za-z0-9]+_F', target):
                raise ValueError('Evaluation donor age/sex mismatch.')
            scale = 1.0 if self.arm == 'female_only_lopo' else 5.0/7.0
            if not np.isclose(float(row['age_scale']), scale, atol=1e-12, rtol=1e-12):
                raise ValueError('Recorded age scale disagrees with the arm label.')
            seen = 'True' if self.arm == 'young_female_inclusive' else 'False'
            if str(row['young_input_seen']) != seen:
                raise ValueError('Young-input exposure disagrees with the arm label.')
            if not re.fullmatch(r'[A-Za-z0-9_]+', row['job_id']):
                raise ValueError('Unsafe job identifier.')
            num = f"{int(row['pair_number']):03d}"
            prefix = f"jobs/{row['job_id']}/clamp_True/expression_data/"
            files = {'source': prefix + f'real_young_{source}_{num}.csv',
                     'target': prefix + f'real_old_{target}_{num}.csv'}
            for method in METHODS:
                if method != 'identity':
                    files[method] = prefix + f'{method}_simulated_old_{source}_to_{target}_model_{num}.csv'
            if self.app.female_complete_metrics == 'True':
                for relative in files.values():
                    if relative not in self.locks[c]:
                        raise ValueError('Required expression absent from REPORT_LOCK.json: ' + relative)
                    path = adapter.safe_child(self.roots[c], relative)
                    if not path.is_file():
                        raise FileNotFoundError('Missing saved expression: ' + str(path))
            plan.append({**row, 'fold_id': num, 'files': files})
        return plan

    def read_matrix(self, cohort, relative, dtype=None):
        path = adapter.checked_file(self.roots[cohort], relative, self.locks[cohort], self.tracked, self.audit)
        # Header inspection catches duplicate genes BEFORE Pandas can rename them.
        with path.open(newline='') as stream:
            header = next(csv_module.reader(stream))
        genes = header[1:]
        if len(genes) < 3 or len(set(genes)) != len(genes) or any(not s for s in genes):
            raise ValueError('Invalid/duplicate gene header: ' + str(path))
        frame = pd.read_csv(path, index_col=0, float_precision='round_trip')
        frame.index = frame.index.astype(str)
        if frame.index.has_duplicates or frame.columns.tolist() != genes or len(frame) < 2:
            raise ValueError('Invalid expression identities/dimensions: ' + str(path))
        if not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
            raise ValueError('Non-numeric expression: ' + str(path))
        x = frame.to_numpy()
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('Non-finite or negative clamped expression: ' + str(path))
        if dtype is not None:
            if dtype not in ('float32', 'float64'):
                raise ValueError('Unsupported recorded producer dtype.')
            x = np.ascontiguousarray(x, dtype=dtype)
            if not np.isfinite(x).all():
                raise ValueError('Non-finite value after restoring the recorded dtype.')
            frame = pd.DataFrame(x, index=frame.index, columns=frame.columns)
        self.file_rows.append({'cohort': cohort, 'relative_path': relative, 'sha256': self.tracked[str(path)],
                               'n_cells': len(frame), 'n_genes': len(genes), 'array_dtype': str(frame.values.dtype)})
        return frame

    def calculate_pair(self, row):
        c = row['cohort']; files = row['files']
        source = self.read_matrix(c, files['source'], self.cohort_dtypes[c])
        target = self.read_matrix(c, files['target'], self.cohort_dtypes[c])
        if source.columns.tolist() != self.gene_names[c]:
            raise ValueError('CSV genes differ from the frozen training panel.')
        if not source.columns.equals(target.columns):
            raise ValueError('Ordered source/target genes differ.')
        if len(source) != int(row['n_source_cells']) or len(target) != int(row['n_target_cells']):
            raise ValueError('Recorded source/target cell counts differ from CSV.')
        source_ids, target_ids = set(source.index), set(target.index)
        if source_ids & target_ids:
            raise ValueError('Young/older cell identifiers overlap.')
        target_key = matrix_fingerprint(target)
        old_key = (c, row['Target_Old_Female'])
        target_identity = (target_key, tuple(target.index))
        if old_key in self.target_identities and self.target_identities[old_key] != target_identity:
            raise ValueError('Observed target changed across model evaluations.')
        self.target_identities[old_key] = target_identity
        selected = self.raw_metrics[(self.raw_metrics.cohort == c) &
                                    (self.raw_metrics.pair_number == row['pair_number'])].set_index('method')
        for method in METHODS:
            if method == 'identity':
                pred = source
            else:
                dtype_key = (c, row['job_id'], row['Input_Young_Female'], method)
                dtype = self.producer_dtypes.get(dtype_key)
                if dtype is None:
                    raise ValueError('Missing verified producer dtype: ' + str(dtype_key))
                pred = self.read_matrix(c, files[method], dtype)
            if not pred.columns.equals(source.columns):
                raise ValueError('Prediction gene order differs from source.')
            ids = pred.index
            if not (ids.equals(source.index) or ids.equals(pd.Index([s + '_simulated' for s in source.index]))):
                raise ValueError('Prediction/source cell order mismatch.')
            x, y, z = pred.to_numpy(), target.to_numpy(), source.to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                var, shift_var = variance_analysis(x, z)
                calculated = {'pearson_squared': calc_r_square(x, y),
                              'shift_pearson': calculate_r_shift(x, y, z)[0],
                              'output_variance': var, 'shift_variance': shift_var}
            for metric, got in calculated.items():
                wanted = float(selected.loc[method, metric])
                if not np.isclose(got, wanted, atol=ATOL, rtol=RTOL, equal_nan=True):
                    raise ValueError(f"Scalar reconciliation failed: {c}/{row['pair_number']}/{method}/{metric}: {got} vs {wanted}")
                self.scalar_rows.append({'cohort': c, 'pair_number': row['pair_number'], 'method': method,
                                         'metric': metric, 'saved': wanted, 'recomputed': float(got),
                                         'atol': ATOL, 'rtol': RTOL})
            key = (matrix_fingerprint(pred), target_key)
            cached = key in self.score_cache
            if not cached:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    score = float(gene_gene_correlation(x, y)[0])
                if np.isinf(score) or (np.isfinite(score) and not -1.00000001 <= score <= 1.00000001):
                    raise ValueError('Invalid original gene-gene score.')
                self.score_cache[key] = (score, ' | '.join(sorted({str(w.message) for w in caught})))
            score, warning_text = self.score_cache[key]
            old_score = float(selected.loc[method, 'gene_gene_correlation'])
            if np.isfinite(old_score) and not np.isclose(score, old_score, atol=ATOL, rtol=RTOL):
                raise ValueError('Existing nonmissing gene-gene score failed reconciliation.')
            record = {k: row[k] for k in ['cohort'] + adapter.KEYS}
            record.update({'method': method, 'gene_gene_correlation': score,
                           'metric_status': 'FINITE' if np.isfinite(score) else 'UNDEFINED_FINAL_CORRELATION',
                           'n_genes': x.shape[1], 'n_gene_pairs': x.shape[1]*(x.shape[1]-1)//2,
                           'prediction_constant_genes': int((np.var(x, axis=0) == 0).sum()),
                           'target_constant_genes': int((np.var(y, axis=0) == 0).sum()),
                           'exact_array_score_cache_hit': str(cached), 'warnings': warning_text})
            self.metric_rows.append(record)
            self.latest_matrices = {'source': z, 'target': y, 'prediction': x}
        self.progress_rows.append({'cohort': c, 'pair_number': row['pair_number'], 'job_id': row['job_id'],
                                   'status': 'EVALUATED', 'methods': len(METHODS)})
        pd.DataFrame(self.progress_rows).to_csv(self.output_root/'evaluation_progress.csv', index=False)
        print(f"[female completion] {self.arm} {c} pair={row['pair_number']} completed {len(self.progress_rows)}/{len(self.file_plan)}", flush=True)

    def export_legacy_tables(self):
        """Copy frozen wide metrics byte-for-byte; add ONLY the missing GG table."""
        paths = {}; inventory = []
        for c in COHORTS:
            paths[c] = {}
            for unit in ('per_evaluation', 'older_target_donor'):
                destination = self.output_root/'legacy_inputs'/unit/self.arm/c
                destination.mkdir(parents=True, exist_ok=True)
                for kind in ('r_square', 'variance', 'mmd'):
                    relative = f'legacy_inputs/{unit}/{self.arm}/{c}/' + adapter.FILES[kind]
                    path = adapter.checked_file(self.completed, relative, self.completed_lock, self.tracked, self.audit)
                    dest = destination/path.name; shutil.copy2(path, dest)
                    if adapter.sha256(dest) != adapter.sha256(path):
                        raise ValueError('Frozen metric table changed during copying.')
                if self.app.female_complete_metrics == 'True':
                    frame = self.gg_metrics if unit == 'per_evaluation' else self.gg_donors
                    local = frame[frame.cohort == c]
                    key = 'pair_number' if unit == 'per_evaluation' else 'Target_Old_Female'
                    metadata = adapter.KEYS if unit == 'per_evaluation' else ['Target_Old_Female']
                    wide = local[metadata].drop_duplicates().set_index(key).sort_index()
                    wide.insert(0, 'fold', wide.index if unit == 'per_evaluation' else np.arange(1, len(wide)+1))
                    wide['aggregation_unit'] = unit
                    for method in ('vae', 'pca', 'als'):
                        values = local[local.method == method].set_index(key)['gene_gene_correlation']
                        if values.index.has_duplicates or set(values.index) != set(wide.index):
                            raise ValueError('Incomplete gene-gene wide-table conversion.')
                        wide['GG_COR_' + method.upper()] = values.reindex(wide.index)
                    if unit == 'older_target_donor':
                        wide = wide.reset_index()
                    else:
                        # Keep the original producer pair_number in addition to fold.
                        wide = wide.reset_index()
                    wide.to_csv(destination/adapter.FILES['gene_gene_cor'], index=False)
                    inventory.append({'cohort': c, 'arm': self.arm, 'unit': unit,
                                      'path': str(destination/adapter.FILES['gene_gene_cor']), 'rows': len(wide)})
                paths[c][unit] = str(destination)
        pd.DataFrame(inventory).to_csv(self.output_root/'legacy_export_inventory.csv', index=False)
        return paths

    def execute(self):
        self.output_root.mkdir(parents=True, exist_ok=False)
        try:
            # 1. Verify the current source release, independently of old source locks.
            self.source_release = verify_release(Path(__file__).resolve().parent.parent)
            # 2. Verify the ENTIRE completed export and its recorded two-reference summaries.
            completed = adapter.load_completed_result(self.completed, list(COHORTS), adapter.ARMS, self.tracked)
            self.completed_metrics, _, _, self.completed_lock, self.audit, self.completed_checks, *_ = completed
            # 3. Load/reconcile original inference identities and recorded metrics for this arm.
            raw = adapter.load_sources(self.roots, [self.arm], self.tracked)
            self.raw_metrics, self.pairs, _, self.locks, audit, self.raw_checks, self.raw_statuses = raw
            self.audit.extend(audit)
            selected = self.completed_metrics[self.completed_metrics.arm == self.arm]
            self.source_metric_check = adapter.compare_tables(self.raw_metrics, selected,
                ['cohort','pair_number','method'], adapter.METRICS, 'inference_to_completed')
            # 4. Recover producer dtypes from the already-verified reconstruction report.
            self.producer_dtypes = {}; self.cohort_dtypes = {}; self.gene_names = {}
            import h5py
            for c in COHORTS:
                saved_config = adapter.read_json(self.roots[c]/'inference_config.json')
                train = Path(saved_config['female_training_run_dir'])
                if not train.is_absolute() or not train.is_dir():
                    raise ValueError('Recorded training snapshot directory is absent: ' + str(train))
                out = self.output_root.resolve(); tr = train.resolve()
                if out == tr or out in tr.parents or tr in out.parents:
                    raise ValueError('Completion output overlaps the frozen training snapshot.')
                training_lock_path = train/'TRAINING_LOCK.json'
                training_lock = adapter.read_json(training_lock_path)
                self.tracked[str(training_lock_path)] = adapter.sha256(training_lock_path)
                snapshot = adapter.checked_file(train,'selected_cohort.h5ad',training_lock,self.tracked,self.audit)
                gene_path = adapter.checked_file(train,'gene_names.csv',training_lock,self.tracked,self.audit)
                self.gene_names[c] = pd.read_csv(gene_path)['gene_names'].astype(str).tolist()
                if len(set(self.gene_names[c])) != len(self.gene_names[c]):
                    raise ValueError('Duplicated frozen genes.')
                # Inspect dtype ONLY; no AnnData restoration and no checkpoint loading.
                with h5py.File(snapshot,'r') as handle:
                    obj = handle['X']
                    dtype = obj.dtype if isinstance(obj,h5py.Dataset) else obj['data'].dtype
                if str(dtype) not in ('float32','float64'):
                    raise ValueError('Unsupported frozen expression dtype.')
                self.cohort_dtypes[c] = str(dtype)
                p = self.completed/'reconstructed_reference'/c/'prediction_layout.csv'
                layout = pd.read_csv(p)
                for key, group in layout.groupby(['cohort','job_id','Input_Young_Female','method'], observed=True):
                    dtypes = group.dtype_after.unique()
                    if len(dtypes) != 1 or dtypes[0] not in ('float32','float64'):
                        raise ValueError('Inconsistent recorded producer dtype.')
                    self.producer_dtypes[key] = str(dtypes[0])
            # 5. Preflight EVERY required expression path before any expensive correlation.
            self.file_plan = self.plan_files()
            self.example_plan = adapter.example_plan(self.pairs, list(COHORTS), [self.arm],
                self.app.female_example_source, self.app.female_example_seed,
                adapter.list_string(self.app.female_example_targets, 'targets')) if self.app.female_examples == 'True' else []
            for example in self.example_plan:
                for rel in example['files'].values():
                    if rel not in self.locks[example['cohort']] or not adapter.safe_child(self.roots[example['cohort']],rel).is_file():
                        raise FileNotFoundError('Missing locked illustration input: ' + rel)
            adapter.write_json(self.output_root/'preflight.json', {'arm': self.arm,
                'evaluations': len(self.file_plan), 'planned_scores': len(self.file_plan)*len(METHODS),
                'example_evaluations': len(self.example_plan),
                'gene_cor_requested': self.app.female_complete_metrics, 'phase': self.app.female_completion_phase})
            if self.app.female_completion_phase == 'preflight':
                self.result = {'status': 'FEMALE_COMPLETION_PREFLIGHT_READY', 'arm': self.arm,
                               'evaluations': len(self.file_plan), 'planned_scores': len(self.file_plan)*len(METHODS)}
                adapter.write_json(self.output_root/'run_summary.json', self.result)
                return self.result
            # 6. Evaluate full gene panels with the original helper; no model fitting.
            self.target_identities = {}
            if self.app.female_complete_metrics == 'True':
                for self.current_pair in self.file_plan:
                    self.calculate_pair(self.current_pair)
            # 7. Preserve the original fits -> seeds -> sources -> target hierarchy.
            self.gg_metrics = pd.DataFrame(self.metric_rows)
            self.gg_donors = pd.DataFrame()
            if not self.gg_metrics.empty:
                self.gg_fits, self.gg_donors, self.gg_summary = adapter.aggregate_metric_rows(
                    self.gg_metrics, ['gene_gene_correlation'])
                self.gg_metrics.to_csv(self.output_root/'gene_gene_metrics.csv',index=False)
                self.gg_fits.to_csv(self.output_root/'gene_gene_seed_source_target.csv',index=False)
                self.gg_donors.to_csv(self.output_root/'gene_gene_target_donor.csv',index=False)
                self.gg_summary.to_csv(self.output_root/'gene_gene_summary.csv',index=False)
                self.gg_coverage = self.gg_metrics.groupby(
                    ['cohort','arm','method','Target_Old_Female'], observed=True)['gene_gene_correlation'].agg(
                        evaluation_rows='size', finite_scores='count').reset_index()
                self.gg_coverage['undefined_scores'] = self.gg_coverage.evaluation_rows - self.gg_coverage.finite_scores
                self.gg_coverage.to_csv(self.output_root/'gene_gene_coverage.csv',index=False)
                pd.DataFrame(self.scalar_rows).to_csv(self.output_root/'scalar_reconciliation.csv',index=False)
            # 8. Export EXACT original wide-table filenames and column contracts.
            self.legacy_paths = self.export_legacy_tables()
            # 9. Prepare the prespecified FULL expression matrices for original loaders.
            if self.example_plan:
                self.example_records, self.example_checks, self.old_reference_variances = adapter.export_examples(
                    self.example_plan, self.roots, self.locks, self.raw_metrics,
                    self.output_root, self.tracked, self.audit, self.app.female_example_link_mode)
                self.example_checks.to_csv(self.output_root/'example_scalar_reconciliation.csv',index=False)
                self.old_reference_variances.to_csv(self.output_root/'observed_reference_variance_diagnostic.csv',index=False)
            adapter.write_json(self.output_root/'example_manifest.json',self.example_records)
            # 10. Verify unchanged inputs and save provenance/missing-score records.
            adapter.immutable_inputs(self.tracked)
            adapter.write_json(self.output_root/'input_hashes.json',self.tracked)
            pd.DataFrame(self.file_rows).drop_duplicates(['cohort','relative_path']).to_csv(
                self.output_root/'expression_input_inventory.csv',index=False)
            pd.DataFrame(self.audit).drop_duplicates('path').to_csv(self.output_root/'artifact_integrity.csv',index=False)
            # 11. Seal ONLY this new output, leaving all historical artifacts intact.
            self.result = {'status': 'COMPLETED_FEMALE_SAVED_DATA', 'arm': self.arm,
                'clamp': 'True', 'metric_rows': len(self.gg_metrics), 'scalar_checks': len(self.scalar_rows),
                'undefined_gene_cor_rows': int(self.gg_metrics.gene_gene_correlation.isna().sum()) if not self.gg_metrics.empty else 0,
                'example_evaluations': len(self.example_records), 'new_model_training': 'False',
                'new_expression_predictions': 'False', 'new_mmd': 'False',
                'array_policy': 'CSV round-trip values; source/target dtype from the locked selected-cohort snapshot; prediction dtype from the locked producer-layout report; row-contiguous storage',
                'undefined_policy': 'Original helper replaces undefined matrix entries by zero; an undefined FINAL score remains NaN, never zero',
                'row_unit': self.app.female_row_level, 'legacy_paths': self.legacy_paths,
                'versions': {n: importlib.metadata.version(n) for n in ('numpy','pandas','scipy')}}
            adapter.write_json(self.output_root/'run_summary.json',self.result)
            return self.result
        except Exception as error:
            adapter.write_json(self.output_root/'FAILURE.json', {'error_type': type(error).__name__,
                'error': str(error), 'arm': self.arm, 'completed_evaluations': len(self.progress_rows),
                'pair': {k:v for k,v in getattr(self,'current_pair',{}).items() if k != 'files'}})
            raise
