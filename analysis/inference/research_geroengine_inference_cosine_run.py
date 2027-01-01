"""Recover/recompute the ORIGINAL primary-male cross-sex cosine diagnostic.

Entry point: research_geroengine_main.py -> inference -> gerovector_cosine.
The original OOD command is used as a backend ONLY for its unchanged loader,
checkpoint loader and mouse-balanced posterior-mean encoder. Its execute/run
method is NEVER called. No training, decoding, MMD, PCA/ALS fitting, or expression
CSV export occurs in this command. All configuration switches remain strings.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research_geroengine_base import ResearchGeroengineBaseCommand
from research_geroengine_sources import check_sources, require_matches

LEGACY_FILENAME = 'r_square_ood_18m_female_cross_sex.csv'
FOLD_COLUMN = 'Male_Model_Fold'
SCORE_COLUMN = 'Vector_Cosine_Sim'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Atomic, standards-compliant JSON; do not hide nonfinite results."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def require_absolute(value: str, field: str) -> Path:
    path = Path(value)
    if not value or not path.is_absolute():
        raise ValueError(f'{field} must be a nonempty absolute runtime-visible path: {value!r}')
    return path


def normalize_legacy_table(frame: pd.DataFrame, expected_folds: int) -> pd.DataFrame:
    """One score per CHECKPOINT, not one per female source/reference evaluation.

    Differing repeated scores are an error; they are NOT silently averaged.
    Female-only/inclusive tables without a primary male fold key are not accepted.
    """
    needed = [FOLD_COLUMN, SCORE_COLUMN]
    if any(column not in frame.columns for column in needed):
        raise ValueError(f'Required legacy columns missing: {needed}')
    if frame.empty or frame[FOLD_COLUMN].isna().any():
        raise ValueError('Legacy table has no rows or has missing primary male fold identifiers.')
    values = pd.to_numeric(frame[SCORE_COLUMN], errors='raise').to_numpy(dtype=float)
    if not np.isfinite(values).all() or (np.abs(values) > 1.000001).any():
        raise ValueError('Legacy cosine values must be finite and within [-1, 1] up to float rounding.')
    checked = frame.copy()
    checked[SCORE_COLUMN] = values
    rows = []
    for key, group in checked.groupby(FOLD_COLUMN, sort=False):
        text = str(key)
        pair = text.split('/')
        if len(pair) != 2 or not all(part.endswith('_M') for part in pair):
            raise ValueError(f'Not a primary-male old/young fold identifier: {key!r}')
        repeated = group[SCORE_COLUMN].to_numpy(dtype=float)
        if not np.allclose(repeated, repeated[0], rtol=0.0, atol=1e-7):
            raise ValueError(f'Inconsistent repeated cosine values for {key}; possible mixed runs.')
        rows.append({'fold': len(rows) + 1, FOLD_COLUMN: text,
                     SCORE_COLUMN: float(repeated[0]), 'legacy_evaluation_rows': int(len(group))})
    result = pd.DataFrame(rows)
    if len(result) != expected_folds:
        raise ValueError(f'Expected {expected_folds} primary male checkpoints, found {len(result)}.')
    return result


def cosine_summary(frame: pd.DataFrame, model_name: str, provenance: str) -> dict[str, Any]:
    values = frame[SCORE_COLUMN].to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('At least two finite fold scores are required for the descriptive summary.')
    return {
        'model_name': model_name, 'provenance': provenance, 'n_fold_scores': len(values),
        'mean': float(values.mean()), 'sd_sample_ddof1': float(values.std(ddof=1)),
        'sd_population_ddof0': float(values.std(ddof=0)),
        'minimum': float(values.min()), 'maximum': float(values.max()),
        'n_negative': int((values < 0).sum()), 'n_positive': int((values > 0).sum()),
        'unit': 'one frozen primary-male checkpoint / young-old donor holdout pair',
        'replication_note': 'Overlapping folds and reused female donors are not independent biological replicates.',
        'interpretation': 'Observed female 3-to-18-month contrast versus primary male 3-to-24-month contrast in the SAME frozen encoder. Not an age-matched sex-only causal comparison.',
    }


def checked_cosines(male: Any, female: Any, scale: float) -> dict[str, float]:
    """Use exactly the torch operator in run_ood_18female; never compare encoders."""
    import torch
    import torch.nn.functional as F
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('The interpolation multiplier must be finite and positive.')
    if male.ndim != 1 or female.shape != male.shape:
        raise ValueError('GeroVectors must have equal one-dimensional shapes.')
    scaled = male * scale
    for name, value in [('male', male), ('female', female), ('scaled_male', scaled)]:
        if not torch.isfinite(value).all().item():
            raise ValueError(f'{name} vector is not finite.')
        if float(torch.linalg.vector_norm(value).item()) <= 1e-8:
            raise ValueError(f'{name} norm is zero/near-zero; a directional cosine is undefined or epsilon-sensitive.')
    actual = F.cosine_similarity(scaled.unsqueeze(0), female.unsqueeze(0)).item()
    unscaled = F.cosine_similarity(male.unsqueeze(0), female.unsqueeze(0)).item()
    m, f = male.detach().cpu().numpy().astype(np.float64), female.detach().cpu().numpy().astype(np.float64)
    reference = float(np.dot(m, f) / (np.linalg.norm(m) * np.linalg.norm(f)))
    if not np.isclose(actual, reference, atol=2e-6, rtol=1e-5):
        raise ValueError('Torch cosine and independent float64 dot/norm calculation disagree.')
    if not np.isclose(actual, unscaled, atol=2e-6, rtol=1e-5):
        raise ValueError('Unexpected cosine change under positive male-vector scaling.')
    return {SCORE_COLUMN: float(actual), 'cosine_unscaled_male': float(unscaled),
            'cosine_float64_check': reference,
            'male_vector_norm': float(torch.linalg.vector_norm(male).item()),
            'female_vector_norm': float(torch.linalg.vector_norm(female).item()),
            'male_scaled_vector_norm': float(torch.linalg.vector_norm(scaled).item())}


def matrix_fingerprint(matrix: Any) -> dict[str, Any]:
    from scipy import sparse
    h = hashlib.sha256()
    metadata = {'shape': list(matrix.shape), 'dtype': str(matrix.dtype)}
    if sparse.issparse(matrix):
        view = matrix.tocsr(copy=True)
        view.sum_duplicates()
        view.sort_indices()
        metadata['representation'] = 'canonical CSR'
        arrays = [view.indptr, view.indices, view.data]
    else:
        metadata['representation'] = 'C-contiguous dense'
        arrays = [np.ascontiguousarray(matrix)]
    h.update(json.dumps(metadata, sort_keys=True).encode())
    for value in arrays:
        h.update(str(value.dtype).encode())
        h.update(memoryview(np.ascontiguousarray(value)).cast('B'))
    metadata['sha256'] = h.hexdigest()
    return metadata


class GeroVectorCosineCommand(ResearchGeroengineBaseCommand):
    """Light orchestration around the existing inference backend; notebook-friendly."""

    def execute(self) -> dict[str, Any]:
        # 1. Parse string-only options and allocate a fresh child output directory.
        self.options = self.read_options(self.config.app)
        self.output = self.prepare_output(self.config.output_dir)
        self.fold_rows: list[dict[str, Any]] = []
        self.fold_artifacts: list[dict[str, Any]] = []
        try:
            # 2. Verify unchanged scientific helpers against this release's source lock.
            self.source_checks = self.check_scientific_sources()
            # 3. Search only the configured historical directories; never select a run silently.
            self.existing_candidates = self.find_existing_results(self.options['search_roots'])
            if self.options['phase'] == 'discover':
                return self.finish('DISCOVERY_COMPLETED', {'candidates': self.existing_candidates, 'scope': 'Configured search roots only; no automatic candidate selected.'})
            if self.options['phase'] == 'self_test':
                self.self_test_report = self.run_self_tests()
                write_json(self.output / 'self_test.json', self.self_test_report)
                return self.finish('SELF_TEST_PASSED', self.self_test_report)
            if self.options['phase'] == 'recover':
                # Recovery deliberately has no vector files or claims of new numerical validation.
                self.fold_table = self.recover_explicit_legacy(self.options['existing_csv'])
                self.summary = self.export_tables(self.fold_table, 'recovered_legacy_scores_only')
                return self.finish('RECOVERED_LEGACY_COSINE', self.summary)
            # 4. Check input paths BEFORE paying the full atlas preprocessing cost.
            self.input_files = self.inspect_input_paths()
            # 5. Reuse the existing OOD command's shared preprocessing without invoking its run().
            self.backend = self.create_original_backend()
            self.backend.load_and_preprocess_data(ood_sex='female')
            self.adata_main = self.backend.adata_main
            self.adata_female = self.backend.adata_ood
            self.gene_names = self.backend.gene_names
            # 6. Record every retained donor/cell, ordered genes, and processed-matrix fingerprints.
            self.cohort_audit = self.audit_cohorts()
            # 7. Enumerate the original old x young male order and validate ALL checkpoints first.
            self.fold_plan = self.build_fold_plan()
            self.checkpoint_table = pd.DataFrame(self.fold_plan)
            write_csv(self.output / 'checkpoint_inventory.csv', self.checkpoint_table)
            if self.options['phase'] == 'preflight':
                return self.finish('PREFLIGHT_PASSED', {'n_folds': len(self.fold_plan),
                                                     'cohort_audit': self.cohort_audit})
            # 8. Per checkpoint: exclude its male pair, encode four populations using shared helpers,
            #    compute the two deltas and cosine, and save vectors/centroids immediately.
            self.fold_table = self.compute_all_folds(self.fold_plan)
            # 9. Produce ONE row per checkpoint, descriptive statistics, and optional old/new comparison.
            self.summary = self.export_tables(self.fold_table, 'fresh_frozen_primary_male_checkpoint_diagnostic')
            self.comparison = self.compare_explicit_legacy(self.fold_table)
            # 10. Re-hash checkpoints/gene list/source files and record a successful completion marker.
            self.post_run_checks = self.verify_inputs_unchanged()
            return self.finish('COMPLETED_GEROVECTOR_COSINE', self.summary)
        except Exception as error:
            write_json(self.output / 'run_summary.json', {
                'status': 'FAILED', 'error_type': type(error).__name__, 'message': str(error),
                'completed_folds': len(self.fold_rows), 'time_label': self.config.time_label,
                'traceback': traceback.format_exc(), 'partial_outputs_are_not_a_complete_experiment': 'True'})
            raise

    def read_options(self, app: Any) -> dict[str, Any]:
        phase = app.cosine_phase
        if phase not in ('run', 'discover', 'preflight', 'recover', 'self_test'):
            raise ValueError('cosine_phase must be run, discover, preflight, recover, or self_test.')
        if app.cosine_hash_raw_h5ad not in ('True', 'False'):
            raise ValueError('cosine_hash_raw_h5ad must be the string True or False.')
        roots = ast.literal_eval(app.cosine_search_roots)
        if not isinstance(roots, list) or not all(isinstance(p, str) for p in roots):
            raise ValueError('cosine_search_roots must be a string literal representing a list of paths.')
        for path in roots:
            require_absolute(path, 'cosine_search_roots item')
        expected, maximum = int(app.cosine_expected_folds), int(app.cosine_search_max_files)
        if expected < 2 or maximum < 1:
            raise ValueError('Expected folds must be at least 2; search maximum must be positive.')
        if phase in ('run', 'preflight'):
            if (app.sex_info, app.young_val, app.old_val, app.ood_val) != ('male', '3m', '24m', '18m'):
                raise ValueError('This command targets the original male 3/24 vs female 3/18 diagnostic only.')
            if len(ast.literal_eval(app.excluded_mouse_ids)) != 1:
                raise ValueError('The unchanged shared loader uses one excluded composite mouse ID; preserve that scope.')
        return {'phase': phase, 'search_roots': roots, 'expected_folds': expected,
                'max_files': maximum, 'existing_csv': app.cosine_existing_csv,
                'hash_raw': app.cosine_hash_raw_h5ad}

    def prepare_output(self, value: str) -> Path:
        parent = require_absolute(value, 'output_dir')
        destination = parent / 'gerovector_cosine'
        if destination.exists():
            raise FileExistsError(f'Refusing to reuse {destination}; use a new time_label.')
        destination.mkdir(parents=True)
        write_json(destination / 'run_config.json', {'time_label': self.config.time_label,
                   'mode_main': self.config.mode_main, 'mode_run': self.config.mode_run,
                   'app': vars(self.config.app), 'new_models_trained': 0,
                   'new_expression_predictions_generated': 0})
        return destination

    def check_scientific_sources(self) -> list[dict[str, str]]:
        checks = check_sources("gerovector_cosine")
        write_json(self.output / "source_checks.json", checks)
        require_matches(checks)
        return checks

    def find_existing_results(self, roots: list[str]) -> list[dict[str, Any]]:
        results, seen = [], set()
        for value in roots:
            path = Path(value)
            if not path.exists():
                results.append({'path': value, 'status': 'SEARCH_ROOT_MISSING'})
                continue
            if not path.is_dir():
                results.append({'path': value, 'status': 'SEARCH_ROOT_NOT_DIRECTORY'})
                continue
            try:
                def walk_error(error: OSError) -> None:
                    results.append({'path': str(error.filename), 'status': 'SEARCH_ACCESS_ERROR', 'detail': str(error)})
                for directory, _, files in os.walk(path, onerror=walk_error, followlinks=False):
                    if LEGACY_FILENAME not in files:
                        continue
                    candidate = Path(directory) / LEGACY_FILENAME
                    key = str(candidate.resolve())
                    if key in seen:
                        continue
                    if len(seen) >= self.options['max_files']:
                        results.append({'path': value, 'status': 'SEARCH_LIMIT_REACHED_PARTIAL_LISTING'})
                        break
                    seen.add(key)
                    record = {'path': str(candidate), 'status': 'UNREAD'}
                    try:
                        frame = pd.read_csv(candidate)
                        record.update({'sha256': sha256_file(candidate), 'rows': len(frame)})
                        normalized = normalize_legacy_table(frame, self.options['expected_folds'])
                        record.update({'status': 'READABLE_CANDIDATE_NOT_CHECKPOINT_VERIFIED', 'n_unique_folds': len(normalized),
                                       'mean': float(normalized[SCORE_COLUMN].mean())})
                    except (ValueError, OSError, KeyError, pd.errors.ParserError) as error:
                        record.update({'status': 'UNUSABLE_OR_UNREADABLE_CANDIDATE', 'detail': str(error)})
                    results.append(record)
            except OSError as error:
                results.append({'path': value, 'status': 'SEARCH_ACCESS_ERROR', 'detail': str(error)})
        write_json(self.output / 'existing_cosine_candidates.json', results)
        write_csv(self.output / 'existing_cosine_candidates.csv', pd.DataFrame(results, columns=sorted(set().union(*(r.keys() for r in results))) if results else ['path', 'status']))
        return results

    def recover_explicit_legacy(self, value: str) -> pd.DataFrame:
        path = require_absolute(value, 'cosine_existing_csv for recover')
        normalized = normalize_legacy_table(pd.read_csv(path), self.options['expected_folds'])
        write_json(self.output / 'recovered_source.json', {'path': str(path), 'sha256': sha256_file(path),
                   'limitation': 'Legacy scores recovered without checking original checkpoint bytes, preprocessing or gene order.'})
        return normalized

    def inspect_input_paths(self) -> dict[str, Any]:
        app = self.config.app
        result = {}
        for field in ('path_input_h5ad', 'gene_names_file'):
            path = require_absolute(getattr(app, field), field)
            if not path.is_file():
                raise FileNotFoundError(f'{field} not found in this runtime: {path}')
            stat = path.stat()
            result[field] = {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                             'sha256': sha256_file(path) if field != 'path_input_h5ad' or self.options['hash_raw'] == 'True' else 'NOT_HASHED'}
        model_root = require_absolute(app.model_path_dir, 'model_path_dir')
        if not model_root.is_dir():
            raise FileNotFoundError(f'Checkpoint directory not found: {model_root}')
        if self.output.resolve().is_relative_to(model_root.resolve()):
            raise ValueError('The diagnostic output must not be inside the checkpoint directory.')
        if not list(model_root.glob(f'trained_model_ep{int(app.model_epoch)}_test_mouse_*.pth')):
            raise FileNotFoundError(f'No epoch-{app.model_epoch} primary checkpoint names found in {model_root}')
        if self.options['existing_csv']:
            existing = require_absolute(self.options['existing_csv'], 'cosine_existing_csv')
            normalize_legacy_table(pd.read_csv(existing), self.options['expected_folds'])
            result['legacy_comparison'] = {'path': str(existing), 'sha256': sha256_file(existing)}
        write_json(self.output / 'input_files.json', result)
        return result

    def create_original_backend(self) -> Any:
        # Import only for a live run. Config/root routing/recovery do not require scvi/scanpy.
        from inference.research_geroengine_inference_run import InferenceOod18femaleCommand
        return InferenceOod18femaleCommand(self.config)

    def audit_cohorts(self) -> dict[str, Any]:
        from scipy import sparse
        main, female = self.adata_main, self.adata_female
        if female is None or main.n_obs == 0 or female.n_obs == 0:
            raise ValueError('Primary male and female OOD cohorts must both be nonempty.')
        if not main.obs_names.is_unique or not female.obs_names.is_unique:
            raise ValueError('Duplicate cell identifiers within a cohort.')
        if set(main.obs_names) & set(female.obs_names):
            raise ValueError('Male training pool and female evaluation pool overlap in cell IDs.')
        if len(self.gene_names) != len(set(self.gene_names)):
            raise ValueError('The frozen gene panel contains duplicate names.')
        if list(main.var_names) != self.gene_names or list(female.var_names) != self.gene_names:
            raise ValueError('Ordered feature names differ from the supplied frozen panel.')
        tables, groups = [], []
        for role, adata, sex, ages in [('male_pool', main, 'male', ['3m', '24m']),
                                        ('female_evaluation', female, 'female', ['3m', '18m'])]:
            obs = adata.obs[['mouse.id', 'age', 'sex']].copy()
            if obs.isna().any().any() or set(obs['sex']) != {sex} or set(obs['age']) != set(ages):
                raise ValueError(f'Unexpected sex/age/missing metadata in {role}.')
            if obs.groupby('mouse.id', observed=True)['age'].nunique().max() != 1:
                raise ValueError(f'A donor has multiple ages in {role}.')
            for mouse_id, age in obs[['mouse.id', 'age']].drop_duplicates().itertuples(index=False, name=None):
                expected = f"{str(age).removesuffix('m')}_"
                suffix = '_M' if sex == 'male' else '_F'
                if not str(mouse_id).startswith(expected) or not str(mouse_id).endswith(suffix):
                    raise ValueError(f'Donor ID disagrees with metadata: {mouse_id}, {age}, {sex}')
            values = adata.X.data if sparse.issparse(adata.X) else np.asarray(adata.X)
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite transformed expression in {role}.')
            obs.insert(0, 'cell_id', obs.index.astype(str))
            obs.insert(1, 'role', role)
            tables.append(obs.reset_index(drop=True))
            group = obs.groupby(['role', 'mouse.id', 'age', 'sex'], observed=True, sort=False).size().reset_index(name='n_cells')
            groups.append(group)
        self.donor_inventory = pd.concat(groups, ignore_index=True)
        self.membership = pd.concat(tables, ignore_index=True)
        write_csv(self.output / 'donor_inventory.csv', self.donor_inventory)
        self.membership.to_csv(self.output / 'retained_cells.csv.gz', index=False, compression='gzip')
        write_csv(self.output / 'gene_names.csv', pd.DataFrame({'gene_names': self.gene_names}))
        audit = {'male_cells': main.n_obs, 'female_cells': female.n_obs, 'n_genes': main.n_vars,
                 'male_matrix': matrix_fingerprint(main.X), 'female_matrix': matrix_fingerprint(female.X),
                 'membership_sha256': sha256_file(self.output / 'retained_cells.csv.gz'),
                 'gene_names_sha256': sha256_file(self.output / 'gene_names.csv'),
                 'small_donor_policy': 'No additional donor/cell threshold; all retained female donors enter the original mouse-balanced cosine.',
                 'preprocessing': 'Unchanged shared loader. Includes its original cohort-level QC and frozen ordered feature selection; not a new nested preprocessing procedure.'}
        write_json(self.output / 'cohort_audit.json', audit)
        return audit

    def build_fold_plan(self) -> list[dict[str, Any]]:
        app, obs = self.config.app, self.adata_main.obs
        older = obs.loc[obs['age'] == app.old_val, 'mouse.id'].unique()
        younger = obs.loc[obs['age'] == app.young_val, 'mouse.id'].unique()
        pairs = list(itertools.product(older, younger))
        if len(pairs) != self.options['expected_folds']:
            raise ValueError(f'Expected {self.options["expected_folds"]} folds, observed {len(pairs)}. Check cohort provenance; do not silently reduce the experiment.')
        plan, missing = [], []
        for index, (old, young) in enumerate(pairs, start=1):
            checkpoint = Path(app.model_path_dir) / f'trained_model_ep{int(app.model_epoch)}_test_mouse_{old}_{young}.pth'
            if not checkpoint.is_file():
                missing.append(str(checkpoint))
                continue
            keep = ~obs['mouse.id'].isin([old, young])
            train = obs.loc[keep]
            young_ids = list(train.loc[train['age'] == app.young_val, 'mouse.id'].unique())
            old_ids = list(train.loc[train['age'] == app.old_val, 'mouse.id'].unique())
            if not young_ids or not old_ids or set([young, old]) & set(young_ids + old_ids):
                raise ValueError('Invalid donor exclusion in the fold plan.')
            plan.append({'fold': index, FOLD_COLUMN: f'{old}/{young}', 'held_out_old_male': str(old),
                         'held_out_young_male': str(young), 'checkpoint': str(checkpoint),
                         'checkpoint_sha256': sha256_file(checkpoint),
                         'male_train_cells': int(keep.sum()),
                         'male_train_young_ids': json.dumps([str(x) for x in young_ids]),
                         'male_train_old_ids': json.dumps([str(x) for x in old_ids])})
        if missing:
            write_json(self.output / 'missing_checkpoints.json', missing)
            raise FileNotFoundError(f'{len(missing)} expected checkpoints are missing; see missing_checkpoints.json')
        return plan

    def compute_all_folds(self, plan: list[dict[str, Any]]) -> pd.DataFrame:
        import torch
        vector_dir = self.output / 'vectors'
        vector_dir.mkdir()
        app = self.config.app
        self.female_young = self.adata_female[self.adata_female.obs['age'] == app.young_val]
        self.female_old = self.adata_female[self.adata_female.obs['age'] == app.ood_val]
        for item in plan:
            self.current_fold = item
            print(f"[GeroVector cosine] fold {item['fold']}/{len(plan)}: {item[FOLD_COLUMN]}", flush=True)
            if sha256_file(Path(item['checkpoint'])) != item['checkpoint_sha256']:
                raise ValueError('A checkpoint changed after preflight.')
            # The exact original mask and exact original helper call order are preserved.
            keep = ~self.adata_main.obs['mouse.id'].isin([item['held_out_old_male'], item['held_out_young_male']])
            self.train_sub = self.adata_main[keep]
            self.train_young = self.train_sub[self.train_sub.obs['age'] == app.young_val]
            self.train_old = self.train_sub[self.train_sub.obs['age'] == app.old_val]
            self.current_model = self.backend.load_trained_model(item['held_out_old_male'], item['held_out_young_male'])
            self.centroids = {
                'male_old': self.backend.get_latent_mean(self.current_model, self.train_old),
                'male_young': self.backend.get_latent_mean(self.current_model, self.train_young),
                'female_young': self.backend.get_latent_mean(self.current_model, self.female_young),
                'female_old': self.backend.get_latent_mean(self.current_model, self.female_old),
            }
            if any(value is None for value in self.centroids.values()):
                raise ValueError('A required latent centroid could not be computed.')
            self.male_vector = self.centroids['male_old'] - self.centroids['male_young']
            self.female_vector = self.centroids['female_old'] - self.centroids['female_young']
            if len(self.male_vector) != int(app.n_latent):
                raise ValueError('Latent dimension differs from the configured checkpoint architecture.')
            self.fold_cosines = checked_cosines(self.male_vector, self.female_vector, self.backend.alpha_ood)
            vector_path = vector_dir / f"fold_{item['fold']:03d}.npz"
            arrays = {f'{name}_centroid': value.detach().cpu().numpy() for name, value in self.centroids.items()}
            arrays.update({'male_vector_unscaled': self.male_vector.detach().cpu().numpy(),
                           'male_vector_scaled': (self.male_vector * self.backend.alpha_ood).detach().cpu().numpy(),
                           'female_vector': self.female_vector.detach().cpu().numpy()})
            np.savez_compressed(vector_path, **arrays)
            row = dict(item, **self.fold_cosines, age_scale=float(self.backend.alpha_ood),
                       female_young_cells=self.female_young.n_obs, female_old_cells=self.female_old.n_obs,
                       female_young_ids=json.dumps([str(x) for x in self.female_young.obs['mouse.id'].unique()]),
                       female_old_ids=json.dumps([str(x) for x in self.female_old.obs['mouse.id'].unique()]),
                       vector_file=str(vector_path.relative_to(self.output)), vector_sha256=sha256_file(vector_path))
            self.fold_rows.append(row)
            # CPU arrays remain available for every fold in the same Jupyter command instance.
            self.fold_artifacts.append({'fold': item['fold'], 'Male_Model_Fold': item[FOLD_COLUMN], 'arrays': arrays})
            write_csv(self.output / 'cosine_by_fold.partial.csv', pd.DataFrame(self.fold_rows))
            write_json(self.output / 'progress.json', {'completed_folds': len(self.fold_rows), 'expected_folds': len(plan)})
            print(f"  cosine={row[SCORE_COLUMN]:.9f}; male norm={row['male_vector_norm']:.6g}; female norm={row['female_vector_norm']:.6g}", flush=True)
            # Keep small CPU intermediates; do not retain all large GPU checkpoint objects.
            del self.current_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return pd.DataFrame(self.fold_rows)

    def export_tables(self, frame: pd.DataFrame, provenance: str) -> dict[str, Any]:
        if len(frame) != self.options['expected_folds'] or frame[FOLD_COLUMN].duplicated().any():
            raise ValueError('The final output is incomplete or duplicates a primary checkpoint.')
        write_csv(self.output / 'cosine_by_fold.csv', frame)
        # Original figure class reads only Vector_Cosine_Sim. Do NOT fabricate r2/MMD columns.
        write_csv(self.output / 'cosine_for_existing_figure.csv', frame[['fold', FOLD_COLUMN, SCORE_COLUMN]])
        summary = cosine_summary(frame, self.config.app.model_name, provenance)
        write_json(self.output / 'cosine_summary.json', summary)
        write_csv(self.output / 'cosine_summary.csv', pd.DataFrame([summary]))
        return summary

    def compare_explicit_legacy(self, new: pd.DataFrame) -> dict[str, Any]:
        value = self.options['existing_csv']
        if not value:
            record = {'status': 'NO_EXPLICIT_LEGACY_COMPARATOR',
                      'note': 'Search candidates are recorded but not automatically selected or treated as original ground truth.'}
        else:
            old = normalize_legacy_table(pd.read_csv(value), self.options['expected_folds'])
            if set(old[FOLD_COLUMN]) != set(new[FOLD_COLUMN]):
                raise ValueError('Legacy and recomputed checkpoint identities differ.')
            merged = new[[FOLD_COLUMN, SCORE_COLUMN]].merge(old[[FOLD_COLUMN, SCORE_COLUMN]], on=FOLD_COLUMN, suffixes=('_new', '_legacy'), validate='one_to_one')
            merged['difference'] = merged[SCORE_COLUMN + '_new'] - merged[SCORE_COLUMN + '_legacy']
            write_csv(self.output / 'legacy_comparison.csv', merged)
            record = {'status': 'COMPARED', 'maximum_absolute_difference': float(merged['difference'].abs().max()),
                      'within_2e_minus_6': str(np.allclose(merged[SCORE_COLUMN + '_new'], merged[SCORE_COLUMN + '_legacy'], rtol=0, atol=2e-6)),
                      'note': 'A difference is reported, not adjusted to match the old result.'}
        write_json(self.output / 'legacy_comparison.json', record)
        return record

    def verify_inputs_unchanged(self) -> dict[str, Any]:
        self.check_scientific_sources()
        for item in self.fold_plan:
            if sha256_file(Path(item['checkpoint'])) != item['checkpoint_sha256']:
                raise ValueError('A checkpoint changed during this run.')
        for field, item in self.input_files.items():
            path = Path(item['path'])
            if field == 'path_input_h5ad':
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != (item['bytes'], item['mtime_ns']):
                    raise ValueError('The atlas file changed during this run.')
            if item.get('sha256') not in (None, 'NOT_HASHED') and sha256_file(path) != item['sha256']:
                raise ValueError(f'Input changed during run: {field}')
        checks = {'checkpoint_hashes_unchanged': len(self.fold_plan),
                  'scientific_helper_hashes_unchanged': len(self.source_checks),
                  'raw_atlas_hashed': self.options['hash_raw']}
        write_json(self.output / 'post_run_checks.json', checks)
        return checks

    def finish(self, status: str, payload: dict[str, Any]) -> dict[str, Any]:
        from importlib import metadata
        versions = {}
        for name in ('torch', 'numpy', 'pandas', 'scipy', 'scanpy', 'anndata', 'scvi-tools'):
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = 'NOT_INSTALLED'
        write_json(self.output / 'runtime_versions.json', versions)
        result = {'status': status, 'time_label': self.config.time_label, 'output_dir': str(self.output),
                  'python': platform.python_version(), 'payload': payload}
        write_json(self.output / 'run_summary.json', result)
        return result

    def run_self_tests(self) -> dict[str, Any]:
        """Pure arithmetic/legacy-table contracts; no atlas, network access, or fitting."""
        import torch
        checks = []
        m = torch.tensor([1., 0.], dtype=torch.float32)
        for name, f, expected in [('same', [2., 0.], 1.), ('opposite', [-2., 0.], -1.), ('orthogonal', [0., 2.], 0.)]:
            value = checked_cosines(m, torch.tensor(f), 5 / 7)[SCORE_COLUMN]
            assert np.isclose(value, expected, atol=1e-6), name
            checks.append(name)
        for name, m0, f0, scale in [('zero_norm', torch.zeros(2), m, 1.),
                                   ('bad_scale', m, m, -1.), ('nonfinite', m, torch.tensor([float('nan'), 0.]), 1.)]:
            try:
                checked_cosines(m0, f0, scale)
            except ValueError:
                checks.append(name + '_rejected')
            else:
                raise AssertionError(name)
        good = pd.DataFrame({FOLD_COLUMN: ['24_1_M/3_3_M'] * 3 + ['24_2_M/3_3_M'] * 2,
                             SCORE_COLUMN: [.2] * 3 + [.6] * 2})
        normalized = normalize_legacy_table(good, 2)
        assert len(normalized) == 2 and np.isclose(normalized[SCORE_COLUMN].mean(), .4)
        checks.append('deduplicate_by_checkpoint_not_value_or_evaluation')
        for name, bad, count in [('mixed_scores', good.assign(Vector_Cosine_Sim=[.1,.2,.2,.6,.6]), 2),
                                 ('wrong_count', good, 3), ('missing_column', good.drop(columns=[FOLD_COLUMN]), 2),
                                 ('nonfinite_csv', good.assign(Vector_Cosine_Sim=np.nan), 2)]:
            try:
                normalize_legacy_table(bad, count)
            except ValueError:
                checks.append(name + '_rejected')
            else:
                raise AssertionError(name)
        summary = cosine_summary(normalized, 'synthetic', 'self_test')
        assert np.isclose(summary['sd_sample_ddof1'], np.std([.2,.6], ddof=1))
        checks.append('sample_sd_not_standard_error')
        return {'n_checks': len(checks), 'checks': checks, 'torch_version': torch.__version__,
                'scope': 'Synthetic arithmetic and recovery contracts only; not a real-checkpoint or biological test.'}
