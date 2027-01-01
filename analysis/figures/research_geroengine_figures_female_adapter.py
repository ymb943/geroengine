"""Data adaptation only: completed female-transfer results -> legacy figure CSVs.

No training, metric replacement, test-based selection, or new plot implementation.
Clamped rows only. Original per-evaluation values and target-donor summaries are
exported separately so legacy schemas do not hide the actual reporting unit.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
from model_train.research_geroengine_model_train_female_support import PREDICTION_METHODS, select_prediction_methods

ARMS = ['male_only', 'young_female_inclusive', 'female_only_lopo']
COHORTS = {'microglia': 'Microglia', 'hsc': 'HSC'}
METHODS = list(PREDICTION_METHODS)
METRICS = ['pearson_squared', 'shift_pearson', 'output_variance',
           'shift_variance', 'mmd_legacy', 'gene_gene_correlation']
FILES = {'r_square': 'r_square_ood_18m_female_cross_sex.csv',
         'variance': 'variance_ood_18m_female_cross_sex.csv',
         'mmd': 'mmd_ood_18m_female_cross_sex.csv',
         'gene_gene_cor': 'gene_gene_cor_ood_18m_female_cross_sex.csv'}
REQUIRED = ['run_summary.json', 'inference_config.json', 'long_metrics.csv',
            'pair_manifest.csv', 'target_donor_metrics.csv']
KEYS = ['pair_number', 'job_id', 'arm', 'seed', 'pair_index', 'Input_Young_Female',
        'Target_Old_Female', 'clamp', 'age_scale', 'evaluation_design',
        'young_input_seen', 'n_source_cells', 'n_target_cells']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                                    default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def list_string(value, name, allowed=None):
    if type(value) is not str:
        raise ValueError(name + ' must be a string containing a list.')
    result = ast.literal_eval(value)
    if (not isinstance(result, list) or not result or
            any(type(x) is not str or not x for x in result) or len(set(result)) != len(result)):
        raise ValueError('Invalid or duplicate values in ' + name)
    if allowed is not None and not set(result).issubset(set(allowed)):
        raise ValueError('Unsupported values in ' + name)
    return result


def safe_child(root, relative):
    name = Path(relative)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError('Unsafe relative path: ' + str(relative))
    root = Path(root).resolve(); path = (root / name).resolve()
    if root not in path.parents:
        raise ValueError('Input path escapes its run: ' + str(path))
    return path


def validate_config(config):
    a = config.app
    if config.mode_main != ['figures', 'female_transfer_existing'] or config.mode != 'figures':
        raise ValueError('Expected figures / female_transfer_existing routing.')
    if config.mode_main_joined != '__'.join(config.mode_main):
        raise ValueError('mode_main_joined must use __.')
    if config.mode_run != [''] or config.mode_run_joined != '':
        raise ValueError('This aggregate adapter uses mode_run=[\'\'].')
    cohorts = list_string(a.female_existing_cohorts, 'cohorts', COHORTS)
    arms = list_string(a.female_existing_arms, 'arms', ARMS)
    targets = list_string(a.female_existing_example_targets, 'targets')
    for key in ['female_existing_examples', 'female_existing_make_figures', 'female_existing_debug',
                'female_existing_reconstructed_mmd', 'female_existing_verify_observed_mmd',
                'female_existing_save_reconstructed']:
        if type(getattr(a, key)) is not str or getattr(a, key) not in ('True', 'False'):
            raise ValueError(key + ' must be a True/False string.')
    if type(a.female_existing_lfc_layout) is not str or a.female_existing_lfc_layout not in ('linear', 'legacy_broken'):
        raise ValueError('female_existing_lfc_layout must be linear or legacy_broken.')
    if a.female_existing_clamp != 'True':
        raise ValueError('This publication adapter is clamped-only.')
    if a.female_existing_link_mode not in ('symlink', 'copy'):
        raise ValueError('link_mode must explicitly be symlink or copy.')
    for key in ['female_existing_dpi', 'female_existing_example_seed']:
        if type(getattr(a, key)) is not str or not getattr(a, key).isdigit():
            raise ValueError(key + ' must be a nonnegative integer string.')
    if int(a.female_existing_dpi) < 100:
        raise ValueError('DPI must be >=100.')
    for value in [a.female_existing_example_source] + targets:
        if not re.fullmatch(r'[A-Za-z0-9_\-]+', value):
            raise ValueError('Invalid donor identifier.')
    completed = a.female_existing_completed_dir
    if type(completed) is not str:
        raise ValueError('female_existing_completed_dir must be a string.')
    if completed:
        root = Path(completed)
        if not root.is_absolute() or not root.is_dir():
            raise ValueError('Completed result must be an existing absolute directory.')
        if a.female_existing_examples != 'False' or a.female_existing_save_reconstructed != 'False':
            raise ValueError('Completed-result reuse does not load expression examples or save reconstructed arrays.')
        if a.female_existing_reconstructed_mmd != 'True':
            raise ValueError('Completed-result reuse preserves BOTH recorded MMD references; keep reconstructed_mmd=True.')
        output = Path(config.output_dir)
        if not output.is_absolute():
            raise ValueError('output_dir must be an absolute path.')
        root = root.resolve(); output = output.resolve()
        if output == root or output in root.parents or root in output.parents:
            raise ValueError('Output/source overlap.')
        if output.exists() and any(output.iterdir()):
            raise ValueError('Use a new empty output directory; no overwrite.')
        return {c: root for c in cohorts}, cohorts, arms, targets, output
    roots = {c: Path(getattr(a, 'female_existing_' + c + '_dir')) for c in cohorts}
    if any(not p.is_absolute() or not p.is_dir() for p in roots.values()):
        raise ValueError('Every selected cohort needs an existing absolute inference directory.')
    if len({p.resolve() for p in roots.values()}) != len(roots):
        raise ValueError('Duplicate cohort source directories.')
    output = Path(config.output_dir)
    if not output.is_absolute():
        raise ValueError('output_dir must be absolute.')
    output = output.resolve()
    for p in roots.values():
        p = p.resolve()
        if output == p or output in p.parents or p in output.parents:
            raise ValueError('Output/source overlap.')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty output directory; no overwrite.')
    return {c: p.resolve() for c, p in roots.items()}, cohorts, arms, targets, output


def verify_source_modules(project_root):
    resource = Path(__file__).parent / 'resources/female_existing_source_lock.json'
    lock = read_json(resource); rows = []
    for name, wanted in lock['files'].items():
        path = Path(project_root) / name
        actual = sha256(path)
        if actual != wanted:
            raise ValueError('Figure adapter source mismatch: ' + name + '; do not rewrite the lock.')
        rows.append({'relative_path': name, 'sha256': actual, 'status': 'MATCH'})
    return pd.DataFrame(rows)


def checked_file(root, name, lock, tracked, audit):
    path = safe_child(root, name)
    if name not in lock:
        raise ValueError('File absent from REPORT_LOCK.json: ' + name)
    actual = sha256(path)
    if actual != lock[name]:
        raise ValueError('Changed source artifact: ' + str(path))
    tracked[str(path)] = actual
    audit.append({'path': str(path), 'sha256': actual, 'status': 'MATCH'})
    return path


def csv(path):
    return pd.read_csv(path, dtype={'clamp': str, 'young_input_seen': str,
                                   'Input_Young_Female': str, 'Target_Old_Female': str},
                       float_precision='round_trip')


def compare_tables(expected, actual, keys, metrics, label):
    if expected.duplicated(keys).any() or actual.duplicated(keys).any():
        raise ValueError('Duplicate summary keys: ' + label)
    x = expected.set_index(keys).sort_index(); y = actual.set_index(keys).sort_index()
    if not x.index.equals(y.index):
        raise ValueError('Summary coverage mismatch: ' + label)
    p = x[metrics].to_numpy(float); q = y[metrics].to_numpy(float)
    if not np.allclose(p, q, rtol=1e-10, atol=1e-12, equal_nan=True):
        raise ValueError('Summary numerical mismatch: ' + label)
    mask = np.isfinite(p) & np.isfinite(q)
    return {'table': label, 'rows': len(x), 'finite_checks': int(mask.sum()),
            'max_abs_difference': float(np.max(np.abs(p[mask]-q[mask]))) if mask.any() else 0.0}


def load_sources(roots, arms, tracked):
    frames = []; pairs = []; donors = []; audit = []; checks = []; locks = {}; statuses = []
    for cohort, root in roots.items():
        lock_path = root / 'REPORT_LOCK.json'; lock = read_json(lock_path)
        if not isinstance(lock, dict):
            raise ValueError('Expected path/hash mapping in REPORT_LOCK.json.')
        tracked[str(lock_path)] = sha256(lock_path); locks[cohort] = lock
        paths = {n: checked_file(root, n, lock, tracked, audit) for n in REQUIRED}
        summary = read_json(paths['run_summary.json'])
        if summary.get('status') != 'EVALUATED_FULL':
            raise ValueError('A completed full inference report is required.')
        raw = csv(paths['long_metrics.csv']); pair = csv(paths['pair_manifest.csv'])
        if len(raw) != int(summary['metric_rows']) or raw.job_id.nunique() != int(summary['jobs']):
            raise ValueError('Run-summary coverage mismatch.')
        if not set(KEYS + ['method'] + METRICS).issubset(raw.columns):
            raise ValueError('Missing original metric or identity columns.')
        if not set(raw.clamp).issubset({'True', 'False'}):
            raise ValueError('Unexpected clamp spelling.')
        if not set(arms).issubset(raw.arm.unique()):
            raise ValueError('Requested arm absent.')
        d = select_prediction_methods(raw[(raw.clamp == 'True') & raw.arm.isin(arms)], cohort + '/inference')
        pm = pair[(pair.clamp == 'True') & pair.arm.isin(arms)].copy()
        if d.duplicated(['pair_number', 'method']).any() or pm.duplicated('pair_number').any():
            raise ValueError('Duplicate evaluation/method or pair record.')
        if set(d.method) != set(METHODS):
            raise ValueError('Expected all original prediction and control methods.')
        if any(set(g.method) != set(METHODS) for _, g in d.groupby('pair_number')):
            raise ValueError('Incomplete methods for an evaluation.')
        actual_pairs = d[KEYS].drop_duplicates().sort_values('pair_number').reset_index(drop=True)
        expected_pairs = pm[KEYS].sort_values('pair_number').reset_index(drop=True)
        pd.testing.assert_frame_equal(actual_pairs, expected_pairs, check_dtype=False)
        if np.isinf(d[METRICS].to_numpy(float)).any():
            raise ValueError('Infinite metrics.')
        # Preserve the producer's exact hierarchy: fits -> seeds -> source donors.
        group = ['arm', 'clamp', 'method', 'Target_Old_Female', 'Input_Young_Female', 'seed']
        fitmean = d.groupby(group, observed=True)[METRICS].mean().reset_index()
        seedmean = fitmean.groupby([k for k in group if k != 'seed'], observed=True)[METRICS].mean().reset_index()
        targetmean = seedmean.groupby(['arm', 'clamp', 'method', 'Target_Old_Female'], observed=True)[METRICS].mean().reset_index()
        reported = csv(paths['target_donor_metrics.csv'])
        reported = select_prediction_methods(reported[(reported.clamp == 'True') & reported.arm.isin(arms)], cohort + '/donor summaries')
        checks.append(compare_tables(targetmean, reported, ['arm', 'clamp', 'method', 'Target_Old_Female'], METRICS, cohort))
        for arm, g in targetmean.groupby('arm'):
            targets = set(g.Target_Old_Female)
            if len(targets) < 2 or targets != set(summary['target_donors']):
                raise ValueError('Incomplete target donor coverage: ' + cohort + '/' + arm)
            for method in METHODS:
                if set(g[g.method == method].Target_Old_Female) != targets:
                    raise ValueError('Incomplete method/target grid.')
        for f in [d, pm, targetmean]:
            f['cohort'] = cohort
        # Do not export the assistant-added RMSE as an original metric.
        frames.append(d[KEYS + ['cohort', 'method'] + METRICS]); pairs.append(pm)
        donors.append(targetmean)
        statuses.append({'cohort': cohort, 'source': str(root), 'status': summary['status'],
                         'source_rows': len(raw), 'selected_clamped_rows': len(d),
                         'method_scope': json.dumps(d.attrs.get('method_scope', {})),
                         'older_target_donors': len(summary['target_donors'])})
    return (pd.concat(frames, ignore_index=True), pd.concat(pairs, ignore_index=True),
            pd.concat(donors, ignore_index=True), locks, audit, pd.DataFrame(checks), pd.DataFrame(statuses))


def example_plan(pair_table, cohorts, arms, source, seed, targets):
    chosen = []
    for c in cohorts:
        for arm in arms:
            for target in targets:
                d = pair_table[(pair_table.cohort == c) & (pair_table.arm == arm) &
                    (pair_table.Input_Young_Female == source) &
                    (pair_table.Target_Old_Female == target) & (pair_table.seed == int(seed))]
                if d.empty:
                    raise ValueError('No prespecified example: ' + '/'.join([c, arm, source, target, seed]))
                row = d.sort_values(['pair_index', 'pair_number']).iloc[0].to_dict()
                number = str(int(row['pair_number'])).zfill(3)
                prefix = 'jobs/' + row['job_id'] + '/clamp_True/expression_data/'
                row['files'] = {'source': prefix + f'real_young_{source}_{number}.csv',
                    'target': prefix + f'real_old_{target}_{number}.csv'}
                for method in ['vae', 'pca', 'als']:
                    row['files'][method] = prefix + f'{method}_simulated_old_{source}_to_{target}_model_{number}.csv'
                row['fold_id'] = number
                chosen.append(row)
    return chosen


def export_examples(plan, roots, locks, data, output, tracked, audit, link_mode):
    from research_geroengine_stats import calc_r_square, calculate_r_shift, variance_analysis
    records = []; numerical = []; reference_rows = []; identities = {}
    for row in plan:
        c = row['cohort']; root = roots[c]; arm = row['arm']; target = row['Target_Old_Female']
        paths = {name: checked_file(root, rel, locks[c], tracked, audit) for name, rel in row['files'].items()}
        frames = {name: pd.read_csv(path, index_col=0) for name, path in paths.items()}
        source = frames['source']; old = frames['target']
        if any(f.index.has_duplicates or f.columns.has_duplicates for f in frames.values()):
            raise ValueError('Duplicate gene/cell identifier in example.')
        if any(not source.columns.equals(f.columns) for f in frames.values()):
            raise ValueError('Ordered example genes differ.')
        if len(source) != int(row['n_source_cells']) or len(old) != int(row['n_target_cells']):
            raise ValueError('Example cell count mismatch.')
        values = {name: f.to_numpy() for name, f in frames.items()}
        if any(not np.isfinite(x).all() or (x < -1e-8).any() for x in values.values()):
            raise ValueError('Nonfinite or negative clamped expression.')
        for method in ['vae', 'pca', 'als']:
            idx = frames[method].index.astype(str)
            src = source.index.astype(str)
            if not (idx.equals(src) or idx.equals(pd.Index([x + '_simulated' for x in src]))):
                raise ValueError('Prediction/source cell order mismatch.')
            expected = data[(data.cohort == c) & (data.pair_number == row['pair_number']) & (data.method == method)]
            if len(expected) != 1:
                raise ValueError('Example metric record is not unique.')
            var, shiftvar = variance_analysis(values[method], values['source'])
            metrics = {'pearson_squared': calc_r_square(values[method], values['target']),
                'shift_pearson': calculate_r_shift(values[method], values['target'], values['source'])[0],
                'output_variance': var, 'shift_variance': shiftvar}
            for metric, got in metrics.items():
                wanted = float(expected.iloc[0][metric])
                if not np.isclose(got, wanted, atol=2e-6, rtol=1e-5, equal_nan=True):
                    raise ValueError('Example/scalar mismatch: ' + c + '/' + metric)
                numerical.append({'cohort': c, 'arm': arm, 'target': target,
                    'pair_number': row['pair_number'], 'method': method, 'metric': metric,
                    'reported': wanted, 'recomputed': float(got), 'atol': 2e-6, 'rtol': 1e-5})
        # Complete observed-old variance only when the same target identity and
        # ordered gene/cell observations recur across all selected examples.
        fingerprint = hashlib.sha256(pd.util.hash_pandas_object(old, index=True).values.tobytes() +
                                     '\n'.join(old.columns.astype(str)).encode()).hexdigest()
        key = (c, target)
        if key in identities and identities[key] != fingerprint:
            raise ValueError('Observed older target differs between selected models.')
        identities[key] = fingerprint
        oldvar = float(variance_analysis(values['target'], values['target'])[0])
        reference_rows.append({'cohort': c, 'arm': arm, 'Target_Old_Female': target,
                               'real_old_variance': oldvar, 'reference_sha256': fingerprint})
        dest = output / 'legacy_inputs/examples' / arm / c / target / 'expression_data'
        dest.mkdir(parents=True)
        for name, path in paths.items():
            target_path = dest / path.name
            if link_mode == 'symlink':
                target_path.symlink_to(path)
            else:
                shutil.copy2(path, target_path)
            if sha256(target_path) != tracked[str(path)]:
                raise ValueError('Expression alias/copy hash mismatch.')
        entry = {k: v for k, v in row.items() if k != 'files'}
        entry.update({'data_dir': str(dest), 'direction': 'old', 'link_mode': link_mode,
                      'input_hashes': {k: tracked[str(p)] for k, p in paths.items()}})
        records.append(entry)
    return records, pd.DataFrame(numerical), pd.DataFrame(reference_rows)


def legacy_frames(frame, row_unit, real_old=None):
    """Map column names without recomputing any saved prediction metric."""
    if row_unit == 'per_evaluation':
        key = 'pair_number'; metadata = KEYS
        meta = frame[metadata].drop_duplicates().set_index(key).sort_index()
    elif row_unit == 'older_target_donor':
        key = 'Target_Old_Female'; meta = frame[[key]].drop_duplicates().set_index(key).sort_index()
    else:
        raise ValueError('Unknown aggregation unit.')
    common = meta.copy(); common['aggregation_unit'] = row_unit
    # "fold" is a legacy schema key; the manifest documents its exact meaning.
    common.insert(0, 'fold', common.index.to_numpy() if row_unit == 'per_evaluation' else np.arange(1, len(common)+1))
    def values(method, metric):
        d = frame[frame.method == method].set_index(key)[metric]
        if d.index.has_duplicates or set(d.index) != set(meta.index):
            raise ValueError('Incomplete wide conversion: ' + method + '/' + metric)
        return d.reindex(meta.index)
    r = common.copy(); v = common.copy(); m = common.copy(); g = common.copy()
    for method, suffix in [('vae', 'vae'), ('pca', 'pca'), ('als', 'ls')]:
        r['r2_' + suffix] = values(method, 'pearson_squared')
        r['r_shift_' + suffix] = values(method, 'shift_pearson')
        v['mean_of_18m_pred_gene_variances_' + suffix] = values(method, 'output_variance')
        v['mean_of_gene_shift_variances_' + suffix] = values(method, 'shift_variance')
        m['mmd_' + suffix + '_vs_noised'] = values(method, 'mmd_legacy')
        g['gg_cor_' + ('als' if method == 'als' else method)] = values(method, 'gene_gene_correlation')
    v['mean_of_young_real_gene_variances'] = values('identity', 'output_variance')
    if real_old is not None:
        ids = meta.index if row_unit == 'older_target_donor' else meta['Target_Old_Female']
        mapped = pd.Series([real_old.get(t, np.nan) for t in ids], index=meta.index)
        if mapped.isna().any():
            raise ValueError('Observed-old variance must cover every target, not just one example.')
        v['mean_of_18m_real_gene_variances'] = mapped
    m['mmd_base_vs_noised'] = values('identity', 'mmd_legacy')
    # These columns exist ONLY after actual frozen-checkpoint evaluation.
    # All algorithms were scored against the same checkpoint-specific reference.
    if 'mmd_reconstructed_ref' in frame:
        if not np.isfinite(frame['mmd_reconstructed_ref'].to_numpy(float)).all():
            raise ValueError('Reconstructed-reference MMD must be complete and finite.')
        for method, suffix in [('vae', 'vae'), ('pca', 'pca'), ('als', 'ls'), ('identity', 'base')]:
            m['mmd_' + suffix + '_vs_denoised'] = values(method, 'mmd_reconstructed_ref')
    # No p-values, cosine substitutes, or reconstructed-target placeholders.
    result = {'r_square': r, 'variance': v, 'mmd': m}
    if np.isfinite(g.filter(like='gg_cor_').to_numpy()).any():
        result['gene_gene_cor'] = g
    return {kind: d.reset_index(drop=(row_unit == 'per_evaluation')) for kind, d in result.items()}


def export_metric_inputs(data, donor_table, real_variance, cohorts, arms, output):
    data_paths = {}; coverage = []; emitted = []
    for arm in arms:
        data_paths[arm] = {}
        for c in cohorts:
            old = None
            if not real_variance.empty:
                ref = real_variance[(real_variance.cohort == c) & (real_variance.arm == arm)]
                old = dict(zip(ref.Target_Old_Female, ref.real_old_variance))
            for unit, full in [('per_evaluation', data), ('older_target_donor', donor_table)]:
                f = full[(full.cohort == c) & (full.arm == arm)]
                tables = legacy_frames(f, unit, old)
                target = output / 'legacy_inputs' / unit / arm / c
                target.mkdir(parents=True)
                for metric, table in tables.items():
                    path = target / FILES[metric]; table.to_csv(path, index=False)
                    emitted.append({'arm': arm, 'cohort': c, 'unit': unit, 'metric': metric,
                                    'path': str(path), 'rows': len(table), 'sha256': sha256(path)})
                    if unit == 'older_target_donor':
                        data_paths[arm].setdefault(metric, {})[COHORTS[c]] = {'Cross-Sex Female (18m)': str(path)}
                # Preserve full pairing metadata separately; never relabel training-fold IDs.
                if unit == 'per_evaluation':
                    f[KEYS].drop_duplicates().to_csv(target/'pair_manifest.csv', index=False)
            coverage.extend([{'arm': arm, 'cohort': c, 'metric': x, 'status': y, 'reason': z} for x,y,z in [
                ('mean_expression_R2', 'AVAILABLE', 'Original squared Pearson correlation'),
                ('mean_shift_R', 'AVAILABLE', 'Original shift Pearson correlation'),
                ('expression_and_shift_variance', 'AVAILABLE', 'Original saved variance metrics'),
                ('observed_old_variance', 'AVAILABLE' if old is not None else 'NOT_EXPORTED',
                 'Original variance_analysis on verified target CSVs' if old is not None else 'Expression examples disabled'),
                ('MMD_observed_target', 'AVAILABLE', 'Legacy noised column names mean observed reference'),
                ('MMD_reconstructed_target', 'AVAILABLE' if 'mmd_reconstructed_ref' in data else 'NOT_COMPUTED',
                 'Frozen same-checkpoint older-target reconstruction; model-conditioned reference' if 'mmd_reconstructed_ref' in data else 'No substitution or empty figure panel'),
                ('latent_vector_cosine', 'NOT_COMPUTED', 'No expression-space surrogate'),
                ('gene_gene_correlation', 'AVAILABLE' if 'gene_gene_cor' in tables else 'NOT_COMPUTED', 'Only finite saved results are exported'),
                ('RMSE', 'OUTSIDE_ORIGINAL_METRIC_EXPORT', 'Previous diagnostics remain unchanged at their original source')]])
    return data_paths, pd.DataFrame(coverage), pd.DataFrame(emitted)


def immutable_inputs(tracked):
    for name, expected in tracked.items():
        if sha256(name) != expected:
            raise ValueError('Input changed during export: ' + name)


def seal_output(output):
    # Symlink entries hash their target bytes but the source run remains external.
    lock = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob('*'))
            if p.is_file() and p.name != 'ADAPTER_LOCK.json'}
    write_json(output/'ADAPTER_LOCK.json', lock)
    return len(lock)


def merge_reconstructed_mmd(metrics, donors, references):
    """Add one new quantity without changing any previous metric or row weights."""
    from inference.research_geroengine_inference_female_reference import aggregate_references
    keys = ['cohort', 'pair_number', 'method']
    if references.duplicated(keys).any() or not np.isfinite(references['mmd_reconstructed_ref'].to_numpy(float)).all():
        raise ValueError('Invalid reconstructed-reference table.')
    old = metrics.copy()
    merged = metrics.merge(references[keys + ['mmd_reconstructed_ref']], on=keys, how='left', validate='one_to_one', sort=False)
    if len(merged) != len(old) or len(references) != len(old) or merged['mmd_reconstructed_ref'].isna().any():
        raise ValueError('Reconstructed reference does not cover the original selected evaluations.')
    pd.testing.assert_frame_equal(old.reset_index(drop=True), merged[old.columns].reset_index(drop=True))
    _, new_donors, _ = aggregate_references(references)
    dkeys = ['cohort', 'arm', 'clamp', 'method', 'Target_Old_Female']
    completed = donors.merge(new_donors[dkeys + ['mmd_reconstructed_ref']], on=dkeys, how='left', validate='one_to_one', sort=False)
    if len(completed) != len(donors) or completed['mmd_reconstructed_ref'].isna().any():
        raise ValueError('Incomplete reconstructed target-donor summaries.')
    pd.testing.assert_frame_equal(donors.reset_index(drop=True), completed[donors.columns].reset_index(drop=True))
    return merged, completed


# Completed-result input support: summaries of recorded original metrics only.
# No reconstructed array, prediction, kernel, bandwidth, or rendering function
# is reimplemented by this branch.
def aggregate_metric_rows(frame, columns):
    """Preserve the producer's fit -> seed -> source -> target hierarchy."""
    keys = ['cohort', 'arm', 'clamp', 'method', 'Target_Old_Female',
            'Input_Young_Female', 'seed']
    fits = frame.groupby(keys, observed=True)[columns].mean().reset_index()
    sources = fits.groupby([k for k in keys if k != 'seed'], observed=True)[columns].mean().reset_index()
    donors = sources.groupby(keys[:5], observed=True)[columns].mean().reset_index()
    summary = donors.groupby(keys[:4], observed=True)[columns].agg(['mean', 'std', 'count'])
    summary.columns = ['__'.join(x) for x in summary.columns]
    return fits, donors, summary.reset_index()


def verify_completed_lock(root, lock_name, tracked, audit):
    """Require every byte listed in this completed report, without editing locks."""
    root = Path(root)
    lock_path = safe_child(root, lock_name)
    lock = read_json(lock_path)
    if not isinstance(lock, dict) or not lock:
        raise ValueError('Invalid or empty completed-result lock: ' + str(lock_path))
    if any(p.name == 'FAILURE.json' for p in root.rglob('FAILURE.json')):
        raise ValueError('Completed-result source contains a failure record.')
    tracked[str(lock_path)] = sha256(lock_path)
    for rel, wanted in lock.items():
        if type(wanted) is not str or not re.fullmatch(r'[0-9a-f]{64}', wanted):
            raise ValueError('Invalid locked hash: ' + rel)
        checked_file(root, rel, lock, tracked, audit)
    return lock


def load_completed_result(root, cohorts, arms, tracked):
    """Validate compact completed evidence; never claim to reread absent models."""
    root = Path(root)
    audit = []; checks = []
    lock = verify_completed_lock(root, 'ADAPTER_LOCK.json', tracked, audit)
    required = ['run_summary.json', 'original_metric_evaluations.csv.gz',
                'original_metric_donor_summary.csv', 'evaluation_identity.csv',
                'mmd_reference_metrics.csv']
    for name in required:
        if name not in lock:
            raise ValueError('Incomplete completed-result export: ' + name)
    summary = read_json(root/'run_summary.json')
    if summary.get('status') not in ('EXPORTED_LEGACY_INPUTS_AND_PUBLICATION_FIGURES', 'EXPORTED_LEGACY_INPUTS'):
        raise ValueError('Source is not a completed adapter result.')
    if summary.get('clamp') != 'True' or summary.get('reconstructed_reference_mmd') != 'True':
        raise ValueError('A complete clamped two-reference export is required.')
    if set(cohorts) != set(summary['cohorts']) or set(arms) != set(summary['arms']):
        raise ValueError('Reuse the complete recorded cohort/arm scope; do not silently select a subset.')
    data = csv(root/'original_metric_evaluations.csv.gz')
    donors = csv(root/'original_metric_donor_summary.csv')
    pair = csv(root/'evaluation_identity.csv')
    references = csv(root/'mmd_reference_metrics.csv')
    columns = METRICS + ['mmd_reconstructed_ref']
    keys = ['cohort', 'pair_number', 'method']
    if not set(KEYS + ['cohort', 'method'] + columns).issubset(data.columns):
        raise ValueError('Missing original metric or identity columns in completed data.')
    if (len(data) != int(summary['metric_rows']) or len(donors) != int(summary['donor_method_rows'])
            or data.duplicated(keys).any() or set(data.clamp) != {'True'}
            or set(data.cohort) != set(cohorts) or set(data.arm) != set(arms)):
        raise ValueError('Completed metric coverage/identity mismatch.')
    source_counts = {'metric_rows': len(data), 'donor_rows': len(donors)}
    data = select_prediction_methods(data, 'completed evaluations')
    donors = select_prediction_methods(donors, 'completed donor summaries')
    references = select_prediction_methods(references, 'completed reference metrics')
    if np.isinf(data[columns].to_numpy(float)).any():
        raise ValueError('Infinite original metrics.')
    if not np.isfinite(data[['mmd_legacy','mmd_reconstructed_ref']].to_numpy(float)).all():
        raise ValueError('Both MMD references must be finite and complete.')
    for _, g in data.groupby(['cohort','pair_number'], observed=True):
        if set(g.method) != set(METHODS) or len(g) != len(METHODS):
            raise ValueError('Incomplete method/control grid.')
    expected_pairs = data[['cohort'] + KEYS].drop_duplicates().sort_values(['cohort','pair_number']).reset_index(drop=True)
    actual_pairs = pair[['cohort'] + KEYS].sort_values(['cohort','pair_number']).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected_pairs, actual_pairs, check_dtype=False)
    _, rebuilt, _ = aggregate_metric_rows(data, columns)
    dk = ['cohort','arm','clamp','method','Target_Old_Female']
    checks.append(compare_tables(rebuilt, donors, dk, columns, 'completed/original_metric_donors'))
    checks.append(compare_tables(data, references, keys, ['mmd_legacy','mmd_reconstructed_ref'], 'completed/reference_values'))
    summaries = {}; reference_locks = {}; statuses = []
    for cohort in cohorts:
        child = root/'reconstructed_reference'/cohort
        child_lock = verify_completed_lock(child, 'REFERENCE_MMD_LOCK.json', tracked, audit)
        reference_locks[cohort] = child_lock
        needed = ['run_summary.json','mmd_reference_metrics.csv','seed_source_target_mmd.csv',
                  'target_donor_mmd.csv','descriptive_mmd.csv',
                  'reference_manifest.csv','prediction_reconciliation.csv']
        if not set(needed).issubset(child_lock):
            raise ValueError('Missing locked reference summary for ' + cohort)
        cs = read_json(child/'run_summary.json'); summaries[cohort] = cs
        if cs.get('status') != 'EVALUATED_RECONSTRUCTED_REFERENCE_MMD' or cs.get('clamp') != 'True':
            raise ValueError('Incomplete reconstructed-reference cohort: ' + cohort)
        ref = csv(child/'mmd_reference_metrics.csv'); local = data[data.cohort == cohort]
        if ref.job_id.nunique() != int(cs['jobs']) or len(ref) != int(cs['metric_rows']):
            raise ValueError('Reference job/row coverage mismatch.')
        ref = select_prediction_methods(ref, cohort + '/reference metrics')
        identities = ['cohort'] + [k for k in KEYS if k in ref] + ['method']
        pd.testing.assert_frame_equal(local[identities].sort_values(keys).reset_index(drop=True),
            ref[identities].sort_values(keys).reset_index(drop=True), check_dtype=False)
        checks.append(compare_tables(local, ref, keys, ['mmd_legacy','mmd_reconstructed_ref'], cohort+'/reference_values'))
        fits, rd, ds = aggregate_metric_rows(ref, ['mmd_legacy','mmd_reconstructed_ref'])
        fk = dk + ['Input_Young_Female','seed']
        checks.append(compare_tables(fits, select_prediction_methods(csv(child/'seed_source_target_mmd.csv'), cohort + '/seed_source_target_mmd.csv'), fk,
            ['mmd_legacy','mmd_reconstructed_ref'], cohort+'/seed_source_target_mmd'))
        checks.append(compare_tables(rd, select_prediction_methods(csv(child/'target_donor_mmd.csv'), cohort + '/target_donor_mmd.csv'), dk,
            ['mmd_legacy','mmd_reconstructed_ref'], cohort+'/target_donor_mmd'))
        checks.append(compare_tables(ds, select_prediction_methods(csv(child/'descriptive_mmd.csv'), cohort + '/descriptive_mmd.csv'), dk[:4],
            [k for k in ds if k not in dk[:4]], cohort+'/descriptive_mmd'))
        references_by_target = csv(child/'reference_manifest.csv')
        rk = ['cohort','job_id','Target_Old_Female']
        if len(references_by_target) != int(cs['reconstructed_targets']) or references_by_target.duplicated(rk).any():
            raise ValueError('Reconstruction target coverage mismatch.')
        idfields = rk + ['reference_key','reference_sha256','checkpoint_sha256']
        pd.testing.assert_frame_equal(ref[idfields].drop_duplicates().sort_values(rk).reset_index(drop=True),
            references_by_target[idfields].sort_values(rk).reset_index(drop=True), check_dtype=False)
        q = csv(child/'prediction_reconciliation.csv')
        qkeys = keys + ['metric']
        if len(q) != int(cs['prediction_checks']) or q.duplicated(qkeys).any():
            raise ValueError('Numerical reconciliation coverage mismatch.')
        q = select_prediction_methods(q, cohort + '/recorded reconciliation')
        if cs.get('observed_mmd_recomputed') != 'True':
            raise ValueError('This cache branch requires the original observed MMD reconciliation.')
        scalar_metrics = ['pearson_squared','shift_pearson','output_variance','shift_variance','mmd_legacy']
        recorded = local[keys + scalar_metrics].melt(id_vars=keys, var_name='metric',value_name='recorded')
        checks.append(compare_tables(recorded, q, qkeys, ['recorded'], cohort+'/recorded_scalar_values'))
        if not np.isclose(q.recorded.to_numpy(float),q.recomputed.to_numpy(float),
            atol=q.atol.to_numpy(float),rtol=q.rtol.to_numpy(float),equal_nan=True).all():
            raise ValueError('Source records a failed numerical reconciliation.')
        statuses.append({'cohort':cohort,'source':str(root),'status':cs['status'],
            'source_metric_rows':source_counts['metric_rows'],
            'selected_clamped_rows':len(local),'jobs':int(cs['jobs']),
            'older_target_donors':local.Target_Old_Female.nunique(),
            'verification_scope':'Completed artifact bytes and recorded checks, not models or expression arrays'})
    return data, pair, donors, lock, audit, pd.DataFrame(checks), pd.DataFrame(statuses), summaries, reference_locks


def copy_completed_reference_reports(source, destination, locks):
    """Export supported-method views of already verified reference records.

    Original source tables and locks remain read-only. This creates a derived
    report with its own row counts and lock; no model or MMD is recomputed.
    """
    records = []
    table_names = ['mmd_reference_metrics.csv', 'seed_source_target_mmd.csv',
                   'target_donor_mmd.csv', 'descriptive_mmd.csv',
                   'reference_manifest.csv', 'prediction_reconciliation.csv']
    for cohort, lock in locks.items():
        src_root = Path(source)/'reconstructed_reference'/cohort
        out_root = Path(destination)/'reconstructed_reference'/cohort
        out_root.mkdir(parents=True, exist_ok=False)
        frames = {}
        for name in table_names:
            src = safe_child(src_root, name)
            if name not in lock or sha256(src) != lock[name]:
                raise ValueError('Reference source changed before export: ' + str(src))
            frame = csv(src)
            if 'method' in frame.columns:
                frame = select_prediction_methods(frame, cohort + '/' + name)
            frames[name] = frame
            out = out_root/name
            frame.to_csv(out, index=False, float_format='%.17g')
            records.append({'cohort': cohort, 'source': str(src), 'copy': str(out),
                            'source_sha256': lock[name], 'sha256': sha256(out),
                            'export': 'SUPPORTED_METHOD_VIEW'})
        summary_path = safe_child(src_root, 'run_summary.json')
        if sha256(summary_path) != lock.get('run_summary.json'):
            raise ValueError('Reference summary changed before export.')
        summary = read_json(summary_path)
        summary['metric_rows'] = len(frames['mmd_reference_metrics.csv'])
        summary['prediction_checks'] = len(frames['prediction_reconciliation.csv'])
        summary['analysis_methods'] = list(PREDICTION_METHODS)
        summary['source_output_dir'] = summary.get('output_dir', '')
        summary['output_dir'] = str(out_root)
        summary.pop('prediction_layout_records', None)
        summary['export_kind'] = 'SUPPORTED_METHOD_VIEW_OF_EXISTING_RESULTS'
        summary['source_report'] = str(src_root)
        write_json(out_root/'run_summary.json', summary)
        write_json(out_root/'SOURCE_PROVENANCE.json', {
            'source_directory': str(src_root), 'source_files_modified': 'False',
            'source_lock_sha256': sha256(src_root/'REFERENCE_MMD_LOCK.json'),
            'source_table_sha256': {name: lock[name] for name in table_names + ['run_summary.json']},
            'method_selection': list(PREDICTION_METHODS),
            'metrics_recomputed': 'False',
        })
        new_lock = {p.name: sha256(p) for p in sorted(out_root.iterdir()) if p.is_file()}
        write_json(out_root/'REFERENCE_MMD_LOCK.json', new_lock)
    return pd.DataFrame(records)


def build_original_metric_comparisons(data, donors, output):
    """Contrasts of existing metrics, not additional metrics or hypothesis tests."""
    data = select_prediction_methods(data, 'comparison evaluations')
    donors = select_prediction_methods(donors, 'comparison donors')
    output = Path(output)/'comparisons'; output.mkdir(parents=True,exist_ok=True)
    columns = METRICS + (['mmd_reconstructed_ref'] if 'mmd_reconstructed_ref' in data else [])
    _, rebuilt, summary = aggregate_metric_rows(data, columns)
    checks = compare_tables(rebuilt, donors, ['cohort','arm','clamp','method','Target_Old_Female'],
                            columns,'comparison/donor_rebuild')
    summary.to_csv(output/'original_metric_arm_summary.csv',index=False)
    selected = [k for k in ['pearson_squared','shift_pearson','mmd_legacy','mmd_reconstructed_ref'] if k in columns]
    arms = []; controls = []
    for cohort in data.cohort.unique():
        d = donors[donors.cohort == cohort]
        # A/B/C are matched only by evaluated donor and method, not by training pair.
        for candidate, baseline in [('young_female_inclusive','male_only'),
                                     ('female_only_lopo','male_only'),
                                     ('female_only_lopo','young_female_inclusive')]:
            key = ['cohort','clamp','method','Target_Old_Female']
            joint = d[d.arm == candidate][key+selected].merge(d[d.arm == baseline][key+selected],
                    on=key,suffixes=('_candidate','_baseline'),validate='one_to_one')
            for row in joint.to_dict('records'):
                for metric in selected:
                    x,y=row[metric+'_candidate'],row[metric+'_baseline']
                    arms.append({**{k:row[k] for k in key},'candidate_arm':candidate,'baseline_arm':baseline,
                        'metric':metric,'candidate':x,'baseline':y,'candidate_minus_baseline':x-y,
                        'comparison_scope':'Same target donor; training information and model-conditioned reference can differ'})
        for arm in d.arm.unique():
            for control in ['pca','als','identity']:
                key = ['cohort','arm','clamp','Target_Old_Female']
                joint=d[(d.arm==arm)&(d.method=='vae')][key+selected].merge(
                    d[(d.arm==arm)&(d.method==control)][key+selected],on=key,
                    suffixes=('_vae','_control'),validate='one_to_one')
                for row in joint.to_dict('records'):
                    for metric in selected:
                        x,y=row[metric+'_vae'],row[metric+'_control']
                        controls.append({**{k:row[k] for k in key},'control':control,'metric':metric,
                            'vae_shifted':x,'control_value':y,'shifted_minus_control':x-y})
    arm_table=pd.DataFrame(arms); control_table=pd.DataFrame(controls)
    arm_table.to_csv(output/'target_donor_arm_contrasts.csv',index=False)
    control_table.to_csv(output/'target_donor_control_contrasts.csv',index=False)
    # This is a stability appendix: folds are NOT independent biological units.
    lkeys=['cohort','arm','clamp','pair_index','Input_Young_Female','Target_Old_Female','method']
    lopo=data.groupby(lkeys,observed=True)[columns].mean().reset_index()
    coverage=data.groupby(lkeys,observed=True).agg(n_seeds=('seed','nunique'),
               n_fits=('job_id','nunique'),n_rows=('pair_number','size')).reset_index()
    lopo=lopo.merge(coverage,on=lkeys,validate='one_to_one')
    lopo['unit']='Training holdout pair x source x target, seeds averaged; dependent rows'
    lopo.to_csv(output/'lopo_seed_averaged_metrics.csv',index=False)
    scope={'clamp':'True','RMSE_used':'False','new_scores_computed':'False','statistical_tests':'None',
        'reference':'Checkpoint-specific older-target reconstruction shared by all methods WITHIN that checkpoint',
        'between_arms':'Own-reference distributions can differ. Lower own-reference MMD is not a common-reference causal comparison.',
        'point_unit':'Older target donor, not number of fits. Seed-averaged LOPO rows remain dependent.',
        'aggregation':'Mean across fits within seed/source/target, then seeds, then sources; target donors shown separately.',
        'interpretation':'Improvement, no improvement and mixed controls are all retained.',
        'checks':checks}
    write_json(output/'analysis_scope.json',scope)
    view=summary[summary.method.isin(['vae','pca','als'])][['cohort','arm','method']+
                    [k+'__mean' for k in selected]]
    # Standard-library text generation: no second plotting implementation.
    header=' | '.join(view.columns)
    table='| '+header+' |\n|'+'|'.join(['---']*len(view.columns))+'|\n'
    for row in view.itertuples(index=False,name=None):
        table+='| '+' | '.join(f'{v:.6f}' if isinstance(v,float) else str(v) for v in row)+' |\n'
    (output/'REPORT.md').write_text('# Original-metric comparison\n\n'+table+
        '\nLower MMD and higher squared Pearson / shift correlation describe different aspects of agreement. '
        'Both target references and the linear comparators are retained. No universal good-accuracy cutoff is imposed. '
        'Different arms use different training information and may reconstruct different references.\n\n'
        'The LOPO appendix reports training-split stability; its rows are not additional animals. '
        'The publication plots retain older-target-donor aggregation, and the existing classes render them.\n',encoding='utf-8')
    return {'arm_summary':summary,'arm_contrasts':arm_table,'control_contrasts':control_table,
            'lopo_seed_averaged':lopo,'scope':scope}
