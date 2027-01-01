"""Frozen older-female references for the existing two-reference MMD protocol.

Called by the existing figures app's explicit adapter orchestration. Scientific
MMD and checkpoint loading are inherited unchanged from the inference app.
No fitting, baseline refitting, new age vectors, gene selection, or test tuning.
The old inference router/configuration stay byte-identical to preserve training
extension locks. New results are written only beneath a new output directory.
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
from pathlib import Path
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from model_train.research_geroengine_model_train_female_support import PREDICTION_METHODS, select_prediction_methods, verify_extension_sources
import torch

from inference.research_geroengine_inference_config import ResearchGeroengineInferenceConfig
from inference.research_geroengine_inference_female_run import FemaleTransferInferenceCommand
from model_train.research_geroengine_model_train_female_support import (
    bool_string, data_identity, dense, extension_identity, new_output,
    package_versions, read_json, sha256, take, verify_lock, verify_sources,
    write_json, lock_files,
)

METHODS = PREDICTION_METHODS
KEYS = ['cohort', 'pair_number', 'job_id', 'arm', 'seed', 'pair_index',
        'Input_Young_Female', 'Target_Old_Female', 'clamp']
MMD_COLUMNS = ['mmd_legacy', 'mmd_reconstructed_ref']
ATOL, RTOL = 2e-6, 1e-5  # fixed reconciliation tolerances, never auto-relaxed


def safe_file(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    path = (root / rel).resolve()
    if rel.is_absolute() or '..' in rel.parts or root not in path.parents or not path.is_file():
        raise ValueError('Missing or unsafe input artifact: ' + str(path))
    return path


def array_hash(array):
    x = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(x.dtype).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
    return h.hexdigest()


def checked_report_file(root, name, lock, tracked):
    if name not in lock:
        raise ValueError('Required artifact absent from REPORT_LOCK.json: ' + name)
    path = safe_file(root, name)
    actual = sha256(path)
    if actual != lock[name]:
        raise ValueError('Inference artifact hash mismatch: ' + str(path))
    tracked[str(path)] = actual
    return path


def make_reference_command(parent_config, cohort, inference_root, metrics, output_root):
    """Create an inference worker without changing the existing CLI/router contract."""
    root = Path(inference_root).resolve()
    lock_path = root / 'REPORT_LOCK.json'
    lock = read_json(lock_path)
    tracked = {str(lock_path): sha256(lock_path)}
    path = checked_report_file(root, 'inference_config.json', lock, tracked)
    saved = read_json(path)
    if any(type(v) is not str for v in saved.values()):
        raise ValueError('Saved inference settings must all be strings.')
    unknown = set(saved) - {f.name for f in dataclasses.fields(ResearchGeroengineInferenceConfig)}
    if unknown:
        raise ValueError('Unrecognized saved inference settings: ' + repr(sorted(unknown)))
    train = Path(saved['female_training_run_dir'])
    if not train.is_absolute() or not train.is_dir():
        raise ValueError('Recorded training directory is missing: ' + str(train))
    out = Path(output_root).resolve()
    for source in [root, train.resolve()]:
        if out == source or out in source.parents or source in out.parents:
            raise ValueError('Reference output overlaps an input directory.')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Reference output must be new and empty: ' + str(out))
    # Only output/routing is adapted. Scientific/device settings come from the
    # hash-verified completed inference, not from guessed training defaults.
    cfg = dataclasses.replace(parent_config, mode='inference', app_name='inference',
        mode_main=['inference', 'female_transfer'], mode_main_joined='inference__female_transfer',
        mode_run=[''], mode_run_joined='', output_dir=str(out),
        app=ResearchGeroengineInferenceConfig(**saved))
    command = FemaleReconstructedReferenceCommand(cfg)
    command.cohort_label = cohort
    command.inference_root = root
    command.report_lock = lock
    command.tracked = tracked
    command.requested_metrics = metrics[metrics.cohort == cohort].copy()
    command.verify_observed = bool_string(parent_config.app.female_existing_verify_observed_mmd,
                                          'female_existing_verify_observed_mmd')
    command.save_references = bool_string(parent_config.app.female_existing_save_reconstructed,
                                          'female_existing_save_reconstructed')
    return command


def aggregate_references(frame):
    """Same producer hierarchy: fits -> seeds -> young sources -> old donors."""
    frame = select_prediction_methods(frame, 'older-reference summaries')
    grouping = ['cohort', 'arm', 'clamp', 'method', 'Target_Old_Female', 'Input_Young_Female', 'seed']
    fits = frame.groupby(grouping, observed=True)[MMD_COLUMNS].mean().reset_index()
    seeds = fits.groupby([c for c in grouping if c != 'seed'], observed=True)[MMD_COLUMNS].mean().reset_index()
    donors = seeds.groupby(['cohort', 'arm', 'clamp', 'method', 'Target_Old_Female'], observed=True)[MMD_COLUMNS].mean().reset_index()
    summary = donors.groupby(['cohort', 'arm', 'clamp', 'method'], observed=True)[MMD_COLUMNS].agg(['mean', 'std', 'count'])
    summary.columns = ['__'.join(c) for c in summary.columns]
    return fits, donors, summary.reset_index()


class FemaleReconstructedReferenceCommand(FemaleTransferInferenceCommand):
    def saved_prediction_dtypes(self, job_id, source):
        """Recover original output dtypes from hash-verified frozen baseline arrays.

        Original VAE outputs are float32. PCA/ALS arithmetic dtypes follow the
        saved fitted arrays and source expression; no fit or prediction occurs.
        """
        if job_id not in self.prediction_dtype_cache:
            path = checked_report_file(self.inference_root,
                f'jobs/{job_id}/baselines.npz', self.report_lock, self.tracked)
            with np.load(path, allow_pickle=False) as bundle:
                arrays = {k: bundle[k] for k in
                    ('pca_mean', 'pca_components', 'delta_pca', 'delta_ambient')}
            if any(a.dtype not in (np.dtype('float32'), np.dtype('float64')) or
                   not np.isfinite(a).all() for a in arrays.values()):
                raise ValueError('Frozen baseline dtypes/values are invalid.')
            g = self.cohort.n_vars
            if (arrays['pca_components'].ndim != 2 or
                arrays['pca_components'].shape[1] != g or
                arrays['pca_mean'].shape != (g,) or
                arrays['delta_ambient'].shape != (g,) or
                arrays['delta_pca'].shape != (arrays['pca_components'].shape[0],)):
                raise ValueError('Frozen baseline shapes differ from the gene panel.')
            source_dtype = dense(source.X).dtype
            if source_dtype not in (np.dtype('float32'), np.dtype('float64')):
                raise ValueError('Expected floating-point normalized source expression.')
            pca_dtype = np.result_type(source_dtype, arrays['pca_mean'].dtype,
                                       arrays['pca_components'].dtype)
            self.prediction_dtype_cache[job_id] = {
                'vae': np.dtype('float32'),
                'pca': np.result_type(pca_dtype, arrays['delta_pca'].dtype),
                'als': np.result_type(source_dtype, arrays['delta_ambient'].dtype),
            }
        return self.prediction_dtype_cache[job_id]

    def runtime_numerics(self):
        """Read numerical runtime settings for diagnostics; never modify them."""
        return {
            'torch': str(torch.__version__), 'device': str(self.device),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'cpu_threads': torch.get_num_threads(),
            'deterministic_algorithms': str(torch.are_deterministic_algorithms_enabled()),
        }

    def record_reconciliation_failure(self, pred, target, source, expected, metric, value, wanted):
        """Keep a compact failure record; no alternate score is accepted."""
        def finite_number(x):
            return float(x) if np.isfinite(x) else str(x)
        def description(x):
            a = np.asarray(x)
            return {'shape': list(a.shape), 'dtype': str(a.dtype),
                    'strides': list(a.strides),
                    'c_contiguous': str(a.flags.c_contiguous),
                    'f_contiguous': str(a.flags.f_contiguous)}
        write_json(self.output_root/'reconciliation_failure.json', {
            **{k: str(expected[k]) for k in KEYS},
            'method': str(expected['method']), 'metric': metric,
            'recorded': finite_number(wanted), 'recomputed': finite_number(value),
            'absolute_difference': finite_number(abs(value-wanted)),
            'allowed_difference': finite_number(ATOL + RTOL*abs(wanted)),
            'atol': ATOL, 'rtol': RTOL,
            'prediction': description(pred), 'observed_target': description(target),
            'young_source': description(source), 'runtime_numerics': self.runtime_numerics(),
            'action': 'Stopped. No score substitution, tolerance relaxation, or skipped comparison.',
        })

    def reconstruct_older_reference(self, target):
        """Same posterior-mean -> decoder -> final_layer -> clamp as run_ood_18female.

        The complete target donor is passed in one batch, matching the original
        operation. Evaluation targets do not update weights or define age vectors.
        """
        if self.model.training:
            raise ValueError('Reference reconstruction requires model.eval().')
        with torch.no_grad():
            x = torch.tensor(dense(target.X), dtype=torch.float32).to(self.device)
            reference = torch.clamp(self.model.final_layer(self.model.decoder_layers(
                self.model.encoder(x)[0])), min=0).cpu().numpy()
        if reference.shape != (target.n_obs, self.cohort.n_vars) or not np.isfinite(reference).all():
            raise ValueError('Invalid older-female reconstructed reference.')
        return reference

    def validate_plan(self, job, pairs):
        for field in ['train_cell_ids', 'target_cell_ids', 'prediction_cell_ids', 'vector_cell_ids']:
            ids = job[field]
            if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(self.cohort.obs_names):
                raise ValueError('Invalid recorded cell membership: ' + field)
        target = take(self.cohort, job['target_cell_ids'])
        source = take(self.cohort, job['prediction_cell_ids'])
        if set(target.obs.sex.astype(str)) != {'female'} or set(target.obs.age.astype(str)) != {'18m'}:
            raise ValueError('Reference must be observed 18-month females.')
        if set(source.obs.sex.astype(str)) != {'female'} or set(source.obs.age.astype(str)) != {'3m'}:
            raise ValueError('Prediction source must be 3-month females.')
        train_donors = set(take(self.cohort, job['train_cell_ids']).obs['mouse.id'].astype(str))
        vector_donors = set(take(self.cohort, job['vector_cell_ids']).obs['mouse.id'].astype(str))
        target_donors = set(target.obs['mouse.id'].astype(str))
        if train_donors & target_donors or vector_donors & target_donors:
            raise ValueError('Older target donor appears in training/vector population.')
        if set(pairs.Target_Old_Female) != target_donors or set(pairs.Input_Young_Female) != set(source.obs['mouse.id'].astype(str)):
            raise ValueError('Incomplete input/target coverage for job.')
        if len(pairs) != source.obs['mouse.id'].nunique() * target.obs['mouse.id'].nunique():
            raise ValueError('Expected every recorded source/target combination.')
        for row in pairs.itertuples(index=False):
            if str(row.arm) != str(job['arm']) or int(row.seed) != int(job['seed']) or int(row.pair_index) != int(job['pair_index']):
                raise ValueError('Inference and training job metadata disagree.')
        return source, target

    def load_source_predictions(self, pair, source):
        """Load the unchanged predictions, with only one copy per source/job.

        The original inference generated predictions outside its old-target loop.
        Identical source predictions are reused across the recorded target pairs;
        each target's old metric values are separately reconciled below.
        """
        prediction_dtypes = self.saved_prediction_dtypes(pair['job_id'], source)
        number = f"{int(pair['pair_number']):03d}"
        young, old, jid = pair['Input_Young_Female'], pair['Target_Old_Female'], pair['job_id']
        prefix = f'jobs/{jid}/clamp_True/expression_data/'
        values = {'identity': dense(source.X)}
        artifacts = {'identity': {'path': str(self.train_root / 'selected_cohort.h5ad'),
                                  'sha256': self.training_lock['selected_cohort.h5ad']}}
        for method in METHODS:
            if method == 'identity':
                continue
            name = prefix + f'{method}_simulated_old_{young}_to_{old}_model_{number}.csv'
            path = checked_report_file(self.inference_root, name, self.report_lock, self.tracked)
            frame = pd.read_csv(path, index_col=0, float_precision='round_trip')
            if frame.index.has_duplicates or frame.columns.has_duplicates:
                raise ValueError('Duplicated prediction identifiers: ' + str(path))
            if list(frame.columns) != self.gene_names:
                raise ValueError('Prediction gene order differs from frozen checkpoint.')
            expected = [str(i) + '_simulated' for i in source.obs_names]
            if list(frame.index.astype(str)) != expected:
                raise ValueError('Prediction/source cell order mismatch.')
            parsed = frame.to_numpy()
            # CSV does not preserve the original numerical dtype or strides.
            # Recover dtype from the frozen producer (not from test scores),
            # and row-contiguous storage used by original prediction arithmetic.
            # The inherited MMD already casts to float32: verify that this
            # restoration does not change any value as seen by that metric.
            pred = np.ascontiguousarray(parsed, dtype=prediction_dtypes[method])
            if not np.array_equal(parsed.astype(np.float32), pred.astype(np.float32)):
                raise ValueError('Prediction dtype restoration changed float32 MMD input values.')
            if pred.shape != (source.n_obs, self.cohort.n_vars) or not np.isfinite(pred).all() or (pred < 0).any():
                raise ValueError('Invalid clamped prediction matrix.')
            self.prediction_layout_rows.append({
                'cohort': self.cohort_label, 'job_id': jid, 'method': method,
                'Input_Young_Female': young, 'loaded_target_alias': old,
                'path': str(path), 'sha256': self.tracked[str(path)],
                'dtype_before': str(parsed.dtype), 'dtype_after': str(pred.dtype),
                'shape': str(pred.shape), 'strides_before': str(parsed.strides),
                'strides_after': str(pred.strides),
                'c_contiguous_before': str(parsed.flags.c_contiguous),
                'c_contiguous_after': str(pred.flags.c_contiguous),
                'same_float32_values': 'True',
                'max_decimal_to_producer_delta': float(np.max(np.abs(parsed-pred))),
            })
            values[method] = pred
            artifacts[method] = {'path': str(path), 'sha256': self.tracked[str(path)]}
        return values, artifacts

    def reconcile(self, pred, target, source, expected):
        """Check saved predictions against original metric definitions, without RMSE."""
        if int(expected['n_source_cells']) != len(source) or int(expected['n_target_cells']) != len(target):
            raise ValueError('Saved metric cell counts differ from the frozen cohort.')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            var, shiftvar = self.variance_analysis(pred, source)
            got = {'pearson_squared': self.calc_r_square(pred, target),
                   'shift_pearson': self.calculate_r_shift(pred, target, source)[0],
                   'output_variance': var, 'shift_variance': shiftvar}
        if self.verify_observed == 'True':
            got['mmd_legacy'] = self.compute_mmd(pred, target)
        rows = []
        for metric, value in got.items():
            wanted = float(expected[metric])
            if not np.isclose(value, wanted, atol=ATOL, rtol=RTOL, equal_nan=True):
                self.record_reconciliation_failure(pred, target, source, expected, metric, value, wanted)
                raise ValueError(f'Reconstructed-reference input reconciliation failed: {expected["job_id"]}/{expected["pair_number"]}/{expected["method"]}/{metric}: {value} vs {wanted}. No tolerance changes or input substitutions applied.')
            rows.append({**{k: expected[k] for k in KEYS}, 'method': expected['method'],
                         'metric': metric, 'recorded': wanted, 'recomputed': float(value),
                         'atol': ATOL, 'rtol': RTOL})
        return rows

    def execute(self):
        # 1. Validate requested complete clamped evaluation grid and reserve output.
        self.metrics = select_prediction_methods(self.requested_metrics, 'older-reference request')
        if self.metrics.empty or set(self.metrics.clamp) != {'True'}:
            raise ValueError('Reconstructed-reference evaluation is clamped-only.')
        if self.metrics.duplicated(['pair_number', 'method']).any():
            raise ValueError('Duplicate prediction/metric keys.')
        if any(set(g.method) != set(METHODS) for _, g in self.metrics.groupby('pair_number')):
            raise ValueError('Missing prediction/control methods.')
        if any(not re.fullmatch(r'[A-Za-z0-9_\-]+', str(v)) for col in ['job_id', 'Input_Young_Female', 'Target_Old_Female'] for v in self.metrics[col].unique()):
            raise ValueError('Unsafe job/donor identifier.')
        self.train_root = Path(self.config.app.female_training_run_dir).resolve()
        self.output_root = new_output(self.config.output_dir, [self.train_root, self.inference_root])
        try:
            # 2. Verify frozen scientific code, complete training lock and environment.
            self.original_sources = verify_sources()
            self.training_lock = verify_lock(self.train_root, 'TRAINING_LOCK.json')
            required = {'training_manifest.json', 'selected_cohort.h5ad', 'gene_names.csv', 'job_plan.json', 'environment.json'}
            if not required.issubset(self.training_lock):
                raise ValueError('Required training metadata absent from lock.')
            self.tracked[str(self.train_root/'TRAINING_LOCK.json')] = sha256(self.train_root/'TRAINING_LOCK.json')
            for name in required:
                self.tracked[str(safe_file(self.train_root, name))] = self.training_lock[name]
            self.training = read_json(self.train_root/'training_manifest.json')
            if self.training.get('status') != 'TRAINED_FULL':
                raise ValueError('Only a complete full training run is accepted.')
            self.extension_check = verify_extension_sources(
                self.training['extension_identity'], extension_identity(), Path(__file__).resolve().parents[1])
            write_json(self.output_root/'training_extension_compatibility.json', self.extension_check)
            if package_versions() != read_json(self.train_root/'environment.json'):
                raise ValueError('Dependency versions differ from training.')
            summary = read_json(checked_report_file(self.inference_root, 'run_summary.json', self.report_lock, self.tracked))
            if summary.get('status') != 'EVALUATED_FULL' or Path(summary['training_input']).resolve() != self.train_root:
                raise ValueError('Inference report and training input do not match.')
            # 3. Restore the exact normalized cohort and ordered historical panel.
            self.cohort = ad.read_h5ad(self.train_root/'selected_cohort.h5ad')
            if data_identity(self.cohort) != self.training['cohort_identity']:
                raise ValueError('Frozen selected-cohort fingerprint mismatch.')
            self.gene_names = pd.read_csv(self.train_root/'gene_names.csv')['gene_names'].tolist()
            if list(self.cohort.var_names) != self.gene_names or not self.cohort.obs_names.is_unique:
                raise ValueError('Gene or cell identity mismatch.')
            # 4. Match every selected inference job to its locked plan/checkpoint.
            plan = read_json(self.train_root/'job_plan.json')
            self.jobs = {j['job_id']: j for j in plan}
            self.records = {j['job_id']: j for j in self.training['jobs']}
            if len(self.jobs) != len(plan) or len(self.records) != len(self.training['jobs']):
                raise ValueError('Duplicate training job identifier.')
            selected = set(self.metrics.job_id)
            requested_arms = set(self.metrics.arm)
            expected = {jid for jid, j in self.jobs.items() if j['arm'] in requested_arms}
            if selected != expected or not selected.issubset(self.records):
                raise ValueError('Partial or missing selected-arm checkpoint coverage.')
            self.rows = []; self.checks = []; self.reference_rows = []; self.progress = []
            self.prediction_layout_rows = []
            self.prediction_dtype_cache = {}
            write_json(self.output_root/'context.json', {'cohort': self.cohort_label,
                'training_input': str(self.train_root), 'inference_input': str(self.inference_root),
                'original_sources': self.original_sources, 'extension_identity': extension_identity(),
                'packages': package_versions(), 'device': str(self.device),
                'clamp': 'True', 'verify_observed_mmd': self.verify_observed,
                'save_reconstructed_arrays': self.save_references,
                'mmd_implementation': 'inherited ResearchGeroengineInferenceCommand.compute_mmd, unchanged',
                'saved_prediction_layout': 'Frozen-producer dtype and C-contiguous storage; float32 MMD values unchanged',
                'runtime_numerics': self.runtime_numerics(),
                'reference': 'same-checkpoint posterior-mean reconstruction of held-out older-female target, no age displacement'})
            for self.job_id in sorted(selected):
                # 5. Load a frozen state_dict through the EXISTING restore_model.
                self.job = self.jobs[self.job_id]; self.record = self.records[self.job_id]
                cp = safe_file(self.train_root, self.record['checkpoint'])
                if self.record['checkpoint'] not in self.training_lock or self.training_lock[self.record['checkpoint']] != self.record['checkpoint_sha256']:
                    raise ValueError('Checkpoint record and training lock disagree.')
                self.tracked[str(cp)] = self.record['checkpoint_sha256']
                self.model = self.restore_model(self.record)
                # 6. Confirm older-female donors are held out; no new split is made.
                jobframe = self.metrics[self.metrics.job_id == self.job_id]
                pairs = jobframe[KEYS].drop_duplicates().sort_values('pair_number')
                self.sources, self.targets = self.validate_plan(self.job, pairs)
                self.references = {}; self.reference_info = {}
                for self.old_id in pairs.Target_Old_Female.unique():
                    # 7. Reconstruct each older target ONCE within this checkpoint.
                    self.target = self.targets[self.targets.obs['mouse.id'].astype(str) == self.old_id].copy()
                    self.reference = self.reconstruct_older_reference(self.target)
                    refkey = self.job_id + '/' + self.old_id
                    info = {'cohort': self.cohort_label, 'job_id': self.job_id, 'arm': self.job['arm'],
                            'seed': self.job['seed'], 'Target_Old_Female': self.old_id,
                            'checkpoint_sha256': self.record['checkpoint_sha256'],
                            'reference_key': refkey, 'reference_sha256': array_hash(self.reference),
                            'observed_sha256': array_hash(dense(self.target.X)),
                            'n_target_cells': self.target.n_obs, 'n_genes': self.cohort.n_vars,
                            'reference_mmd_to_observed': float(self.compute_mmd(self.reference, dense(self.target.X))),
                            'saved_array': ''}
                    if self.save_references == 'True':
                        dest = self.output_root/'reconstructed_targets'/self.job_id/(self.old_id + '.npz')
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(dest, X=self.reference, cell_ids=np.asarray(self.target.obs_names, dtype=str),
                                            gene_names=np.asarray(self.gene_names, dtype=str))
                        info['saved_array'] = str(dest.relative_to(self.output_root))
                    self.references[self.old_id] = self.reference
                    self.reference_info[self.old_id] = info
                    self.reference_rows.append(info)
                for self.young_id, source_pairs in pairs.groupby('Input_Young_Female', sort=False):
                    # 8. Read locked SAVED predictions; do not regenerate or refit them.
                    self.source = self.sources[self.sources.obs['mouse.id'].astype(str) == self.young_id].copy()
                    self.predictions, self.prediction_artifacts = self.load_source_predictions(source_pairs.iloc[0], self.source)
                    for _, pair in source_pairs.iterrows():
                        self.old_id = str(pair.Target_Old_Female)
                        self.target = self.targets[self.targets.obs['mouse.id'].astype(str) == self.old_id].copy()
                        self.reference = self.references[self.old_id]
                        for self.method in METHODS:
                            expected = jobframe[(jobframe.pair_number == pair.pair_number) & (jobframe.method == self.method)].iloc[0]
                            self.pred = self.predictions[self.method]
                            # 9. Reconcile original observed-reference scores, not a new accuracy metric.
                            self.checks.extend(self.reconcile(self.pred, dense(self.target.X), dense(self.source.X), expected))
                            # 10. All methods/controls use THIS SAME older reconstruction.
                            self.new_mmd = float(self.compute_mmd(self.pred, self.reference))
                            if not np.isfinite(self.new_mmd):
                                raise ValueError('Nonfinite reconstructed-reference MMD.')
                            self.rows.append({**{k: expected[k] for k in KEYS}, 'method': self.method,
                                'mmd_legacy': float(expected.mmd_legacy), 'mmd_reconstructed_ref': self.new_mmd,
                                'reference_key': self.reference_info[self.old_id]['reference_key'],
                                'reference_sha256': self.reference_info[self.old_id]['reference_sha256'],
                                'checkpoint_sha256': self.record['checkpoint_sha256'],
                                'prediction_path': self.prediction_artifacts[self.method]['path'],
                                'prediction_sha256': self.prediction_artifacts[self.method]['sha256']})
                # 11. Save compact progress after EACH complete job; never edit originals.
                self.progress.append({'job_id': self.job_id, 'status': 'EVALUATED', 'targets': len(self.references)})
                pd.DataFrame(self.rows).to_csv(self.output_root/'mmd_reference_metrics.csv', index=False)
                pd.DataFrame(self.reference_rows).to_csv(self.output_root/'reference_manifest.csv', index=False)
                pd.DataFrame(self.checks).to_csv(self.output_root/'prediction_reconciliation.csv', index=False)
                pd.DataFrame(self.progress).to_csv(self.output_root/'job_progress.csv', index=False)
                pd.DataFrame(self.prediction_layout_rows).to_csv(self.output_root/'prediction_layout.csv', index=False)
                print(f'[{self.cohort_label}] reconstructed-reference MMD: {len(self.progress)}/{len(selected)} jobs completed', flush=True)
                del self.model
            # 12. Apply the existing aggregation unit to the declared prediction methods.
            self.result_metrics = pd.DataFrame(self.rows)
            if len(self.result_metrics) != len(self.metrics):
                raise ValueError('Not all requested metrics were evaluated.')
            self.fitmeans, self.donors, self.summary = aggregate_references(self.result_metrics)
            for name, frame in [('seed_source_target_mmd', self.fitmeans), ('target_donor_mmd', self.donors),
                                 ('descriptive_mmd', self.summary)]:
                frame.to_csv(self.output_root/(name + '.csv'), index=False)
            # 13. Verify read inputs stayed unchanged and seal the evaluation output.
            for name, expected_hash in self.tracked.items():
                if sha256(name) != expected_hash:
                    raise ValueError('Read input changed during evaluation: ' + name)
            write_json(self.output_root/'source_files_sha256.json', self.tracked)
            self.result = {'status': 'EVALUATED_RECONSTRUCTED_REFERENCE_MMD', 'cohort': self.cohort_label,
                'analysis_methods': list(METHODS), 'jobs': len(selected), 'metric_rows': len(self.result_metrics),
                'reconstructed_targets': len(self.reference_rows), 'prediction_checks': len(self.checks),
                'training_locked_files_verified': len(self.training_lock), 'clamp': 'True',
                'observed_mmd_recomputed': self.verify_observed, 'reference_arrays_saved': self.save_references,
                'reference_policy': 'same frozen checkpoint for every method within each evaluation; model-conditioned across arms',
                'prediction_layout_policy': 'Frozen-producer dtype, C-contiguous; same float32 MMD values',
                'prediction_layout_records': len(self.prediction_layout_rows),
                'output_dir': str(self.output_root)}
            write_json(self.output_root/'run_summary.json', self.result)
            lock_files(self.output_root, 'REFERENCE_MMD_LOCK.json')
            return self.result_metrics
        except Exception as exc:
            # Preserve the attempted job's layouts even when its scores fail.
            # Scientific result tables still contain only fully completed jobs.
            if hasattr(self, 'prediction_layout_rows'):
                pd.DataFrame(self.prediction_layout_rows).to_csv(
                    self.output_root/'prediction_layout.csv', index=False)
            write_json(self.output_root/'FAILURE.json', {'type': type(exc).__name__, 'message': str(exc)})
            raise
