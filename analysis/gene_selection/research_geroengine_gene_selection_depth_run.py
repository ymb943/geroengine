"""Matched-cell count-depth sensitivity; invoked only through the project router.

No model fitting or HVG selection. The existing shared loader defines the cohort.
Thinning uses the exact multivariate-hypergeometric marginal over selected genes
plus one 'other normalization genes' category, avoiding read-level expansion.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from research_geroengine_base import ResearchGeroengineBaseCommand


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_array(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sha_names(values):
    return hashlib.sha256(json.dumps(list(map(str, values)), ensure_ascii=False).encode()).hexdigest()


def write_json(path, data):
    # No NaN/Infinity JSON: failures must be explicit, not hidden invalid numbers.
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def integer_counts(matrix) -> sp.csr_matrix:
    matrix = sp.csr_matrix(matrix, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    values = matrix.data
    require(np.isfinite(values).all(), 'Raw counts contain nonfinite values.')
    require((values >= 0).all(), 'Raw counts contain negative values.')
    require((values < 10**9).all(), 'Raw count exceeds supported exact-thinning range.')
    require(np.equal(values, np.floor(values)).all(), 'Raw X must contain integer counts, not normalized/log data.')
    matrix = matrix.astype(np.int64)
    matrix.eliminate_zeros()
    return matrix


def log_selected(counts, totals) -> np.ndarray:
    """ln(1 + 1e4 * count / full-normalization-universe total), then selected genes.

    Selected-gene normalization is NOT used: totals include unselected genes.
    This algebraic path is compared with the existing Scanpy loader at runtime.
    """
    totals = np.asarray(totals, dtype=np.float64)
    require(np.isfinite(totals).all() and (totals > 0).all(), 'Every normalization total must be positive.')
    x = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    return np.log1p(x.astype(np.float64) * (10000.0 / totals[:, None]))


def thin_selected(counts, totals, target: int, seed: int, cell_ids) -> tuple[np.ndarray, np.ndarray]:
    """Jointly sample selected genes and the remaining-gene category without replacement.

    Aggregating unselected categories has exactly the marginal distribution of
    thinning all normalization genes. The unsaved remainder is NOT biological
    zero and is included in the verified achieved total and denominator.
    Seeds are derived from run seed + depth + cell ID, not age or row position.
    """
    counts = integer_counts(counts)
    totals = np.asarray(totals, dtype=np.int64)
    require(len(totals) == counts.shape[0] == len(cell_ids), 'Thinning input lengths disagree.')
    require(target > 0 and (totals >= target).all(), 'Exact thinning requires every cell total >= target > 0.')
    require((totals < 10**9).all(), 'NumPy marginals requires each total < 10**9.')
    selected_totals = np.asarray(counts.sum(axis=1)).ravel()
    require((selected_totals <= totals).all(), 'Selected counts exceed normalization-universe total.')
    output = np.zeros(counts.shape, dtype=np.int64)
    remainder = np.empty(counts.shape[0], dtype=np.int64)
    for row, cell in enumerate(cell_ids):
        lo, hi = counts.indptr[row:row + 2]
        indices, values = counts.indices[lo:hi], counts.data[lo:hi]
        other = int(totals[row] - selected_totals[row])
        if totals[row] == target:
            sample = np.append(values, other)
        else:
            digest = hashlib.sha256(str(cell).encode()).digest()
            words = np.frombuffer(digest[:16], dtype='<u4').astype(np.uint32).tolist()
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, target, *words])))
            sample = rng.multivariate_hypergeometric(np.append(values, other), target, method='marginals')
        require((sample >= 0).all() and (sample <= np.append(values, other)).all(), 'Invalid thinned counts.')
        require(int(sample.sum()) == target, 'An achieved count total differs from the requested depth.')
        output[row, indices] = sample[:-1]
        remainder[row] = sample[-1]
    require(np.equal(output.sum(axis=1) + remainder, target).all(), 'Exact-depth invariant failed.')
    return output, remainder


def moments_by_mouse(x: np.ndarray, obs: pd.DataFrame, mice: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, variances, sizes = [], [], []
    for mouse in mice:
        values = x[obs['mouse.id'].astype(str).to_numpy() == mouse]
        require(len(values) >= 2, f'{mouse}: fewer than two cells for within-mouse variance.')
        require(np.isfinite(values).all(), f'{mouse}: nonfinite expression.')
        means.append(np.mean(values, axis=0, dtype=np.float64))
        variances.append(np.var(values, axis=0, ddof=0, dtype=np.float64))
        sizes.append(len(values))
    return np.stack(means), np.stack(variances), np.asarray(sizes, dtype=np.int64)


def summarize_moments(means, variances, sizes) -> dict[str, float]:
    """Separate cell-weighted pooled variance from equal-donor within/between terms."""
    weights = sizes / sizes.sum()
    pooled_mean = np.sum(weights[:, None] * means, axis=0)
    pooled = np.sum(weights[:, None] * (variances + (means - pooled_mean)**2), axis=0)
    within = np.mean(variances, axis=0)
    between = np.var(means, axis=0, ddof=0)
    sample = np.mean(variances * (sizes / (sizes - 1))[:, None], axis=0)
    return {
        'pooled_cell_variance_ddof0': float(pooled.mean()),
        'mean_within_mouse_variance_ddof0': float(within.mean()),
        'mean_within_mouse_variance_ddof1': float(sample.mean()),
        'between_mouse_mean_variance_ddof0': float(between.mean()),
        'balanced_mixture_variance_ddof0': float((within + between).mean()),
    }


class SequencingDepthVarianceCommand(ResearchGeroengineBaseCommand):
    """CPU-only diagnostic: the light shared base avoids GPU/model initialization."""

    def execute(self) -> dict[str, Any]:
        self.started = time.monotonic()
        self.output = Path(self.config.output_dir)
        require(self.config.output_dir != '', 'output_dir is required.')
        self.output.mkdir(parents=True, exist_ok=True)
        require(not (self.output / 'run_summary.json').exists(), 'Use a new runtime output directory; refusing to overwrite a prior run.')
        self.stage = 'configure'
        write_json(self.output / 'run_summary.json', {'status': 'RUNNING', 'stage': self.stage})
        try:
            # 1. Inputs: string-valued app configuration. Output: validated settings.
            self.settings = self.read_settings()
            if self.settings['phase'] == 'self_test':
                self.tests = self.self_test()
                write_json(self.output / 'self_test.json', self.tests)
                return self.finish('PASSED_DEPTH_SOFTWARE_TESTS')
            # 2. Existing loader -> exact current cohort, ordered model genes, log expression.
            self.stage = 'load_current_baseline'
            self.baseline, self.genes = self.load_baseline()
            # 3. Backed raw X -> same rows, full normalization totals, selected raw counts.
            self.stage = 'recover_counts_and_check_parity'
            self.counts, self.totals, self.normalization_genes = self.recover_counts()
            self.baseline_log = log_selected(self.counts, self.totals)
            self.parity = self.check_parity(self.baseline_log)
            # 4. Save memberships / actual metadata; choose depths BEFORE computing effects.
            self.stage = 'audit_donors_and_plan_depths'
            self.obs = self.baseline.obs.copy()
            self.mice = sorted(self.obs['mouse.id'].astype(str).unique())
            self.mouse_ages = np.array([str(self.obs.loc[self.obs['mouse.id'].astype(str) == m, 'age'].iloc[0]) for m in self.mice])
            self.inventory = self.audit_inputs()
            self.depth_plan, self.eligible = self.plan_depths()
            self.provenance = self.save_manifest()
            if self.settings['phase'] == 'preflight':
                return self.finish('COMPLETED_DEPTH_PREFLIGHT')
            # 5. Original, eligible-unthinned, and exact-thinned states; persist each repeat.
            self.stage = 'measure_and_thin'
            self.records, self.gene_statistics = [], []
            self.thinning_audit = []
            self.add_state('original_full', 0, -1, self.baseline_log, self.obs)
            self.run_depths()
            # 6. Summaries: Monte Carlo spread separate from mice; leave-one-mouse-out checks.
            self.stage = 'summarize'
            self.variance_summary, self.mouse_summary, self.contrasts = self.build_summaries()
            self.depth_effects, self.robustness = self.build_robustness()
            # 7. Final machine-readable tables and a small text report; optional plots.
            self.stage = 'export'
            self.export_results()
            if self.config.app.save_variance_plot == 'True':
                self.plot_results()
            status = 'COMPLETED_DEPTH_VARIANCE'
            if (self.depth_plan['status'] != 'READY').any():
                status = 'COMPLETED_DEPTH_VARIANCE_WITH_SKIPPED_TARGETS'
            return self.finish(status)
        except Exception as error:
            write_json(self.output / 'run_summary.json', {
                'status': 'FAILED', 'stage': self.stage,
                'error_type': type(error).__name__, 'error': str(error),
                'elapsed_seconds': time.monotonic() - self.started})
            raise

    def read_settings(self):
        a = self.config.app
        require(a.depth_phase in ['run', 'preflight', 'self_test'], 'depth_phase must be run, preflight, or self_test.')
        require(a.save_variance_plot in ['True', 'False'], 'save_variance_plot must be a string True/False.')
        qs = [float(v) for v in a.depth_quantiles.split(',')]
        require(len(qs) > 0 and len(set(qs)) == len(qs) and all(0 <= q <= 1 for q in qs), 'Invalid/duplicate depth_quantiles.')
        repeats, seed, minimum = int(a.depth_repeats), int(a.seed), int(a.depth_min_cells_per_mouse)
        require(repeats > 0 and seed >= 0 and minimum >= 2, 'Repeats must be positive, seed nonnegative, minimum cells >=2.')
        excluded = ast.literal_eval(a.excluded_mouse_ids)
        require(isinstance(excluded, list) and len(excluded) == 1 and isinstance(excluded[0], str), 'Shared loader currently accepts one excluded ID; provide exactly one string in the list.')
        require(a.young_val != a.old_val, 'Young/older ages must differ.')
        return {'phase': a.depth_phase, 'quantiles': qs, 'repeats': repeats,
                'seed': seed, 'min_cells': minimum, 'excluded': excluded}

    def load_baseline(self):
        from research_geroengine_data import load_and_preprocess_tms
        a = self.config.app
        for path in [a.path_input_h5ad, a.depth_gene_names_file]:
            require(Path(path).is_absolute() and Path(path).is_file(), f'Missing absolute input file: {path}')
        genes = pd.read_csv(a.depth_gene_names_file, dtype=str)['gene_names']
        require(len(genes) > 0 and genes.notna().all(), 'Empty or missing gene_names entries.')
        require(genes.is_unique and genes.str.strip().eq(genes).all(), 'Duplicate/whitespace gene identifiers are not allowed.')
        baseline, ood, ordered = load_and_preprocess_tms(
            a.path_input_h5ad, a.target_platform, a.sex_info, self.settings['excluded'],
            a.young_val, a.old_val, [a.cell_type_name], [a.tissue_type_name], a.depth_gene_names_file)
        require(ood is None, 'This diagnostic must not create an OOD cohort.')
        require(baseline.obs_names.is_unique and baseline.var_names.is_unique, 'Duplicate baseline cell/gene IDs.')
        require(ordered == genes.tolist() == baseline.var_names.tolist(), 'Ordered model genes differ from the named CSV column.')
        for column in ['mouse.id', 'age', 'sex', 'method', 'cell_ontology_class', 'tissue']:
            require(column in baseline.obs and baseline.obs[column].notna().all(), f'Missing {column} metadata.')
        require(set(baseline.obs['age'].astype(str)) == {a.young_val, a.old_val}, 'One age group is missing.')
        require(set(baseline.obs['sex'].astype(str)) == {a.sex_info}, 'Unexpected sex in baseline.')
        if a.depth_expected_cells != '':
            require(baseline.n_obs == int(a.depth_expected_cells), f'Expected {a.depth_expected_cells} cells, got {baseline.n_obs}; investigate preprocessing before running.')
        return baseline, ordered

    def recover_counts(self):
        import anndata as ad
        raw = ad.read_h5ad(self.config.app.path_input_h5ad, backed='r')
        try:
            require(raw.obs_names.is_unique and raw.var_names.is_unique, 'Raw atlas has duplicate cell/gene IDs.')
            rows = raw.obs_names.get_indexer(self.baseline.obs_names)
            require((rows >= 0).all(), 'Baseline cells are absent from raw atlas.')
            keep = ~(raw.var_names.str.startswith('Olfr') | raw.var_names.str.startswith('Vmn'))
            universe = raw.var_names[keep].tolist()
            positions = pd.Index(universe).get_indexer(self.genes)
            require((positions >= 0).all(), 'Model gene absent from normalization gene universe.')
            # Single backed row-axis slice; restore original baseline order explicitly.
            order = np.argsort(rows)
            raw_rows = raw.X[rows[order], :]
            full = integer_counts(raw_rows)[np.argsort(order)][:, np.asarray(keep)]
            totals = np.asarray(full.sum(axis=1)).ravel().astype(np.int64)
            require((totals > 0).all() and (totals < 10**9).all(), 'Normalization totals must be positive and <10**9.')
            selected = full[:, positions].tocsr()
            saved = integer_counts(self.baseline.layers['counts'])
            require(saved.shape == selected.shape and (saved != selected).nnz == 0,
                    'Shared-loader counts layer differs from raw X; refusing ambiguous count provenance.')
            return selected, totals, universe
        finally:
            raw.file.close()

    def check_parity(self, calculated):
        reference = self.baseline.X.toarray() if sp.issparse(self.baseline.X) else np.asarray(self.baseline.X)
        matches = np.allclose(calculated, reference, rtol=2e-6, atol=2e-6)
        report = {
            'current_shared_loader': 'PASS' if matches else 'FAIL',
            'max_abs_difference': float(np.max(np.abs(calculated - reference))),
            'rtol': 2e-6, 'atol': 2e-6,
            'cell_ids_sha256': sha_names(self.baseline.obs_names),
            'ordered_genes_sha256': sha_names(self.genes),
            'historical_reference': 'NOT_SUPPLIED',
            'normalization': 'ln(1+10000*count/sum_over_all_non_Olfr_non_Vmn_genes)',
            'variance_accumulation': 'float64; matches np.var ddof=0 mathematically'}
        write_json(self.output / 'baseline_parity.json', report)
        require(matches, 'Reconstructed normalization does not match the current shared loader; see baseline_parity.json.')
        # Optional exact historical input matrix; never relabel current-loader parity as history.
        if self.config.app.depth_reference_h5ad != '':
            import anndata as ad
            path = Path(self.config.app.depth_reference_h5ad)
            require(path.is_absolute() and path.is_file(), f'Missing historical reference: {path}')
            ref = ad.read_h5ad(path)
            require(ref.obs_names.equals(self.baseline.obs_names), 'Historical reference ordered cell IDs differ.')
            require(ref.var_names.equals(self.baseline.var_names), 'Historical reference ordered genes differ.')
            for column in ['mouse.id', 'age', 'sex']:
                require(column in ref.obs, f'Historical reference lacks {column} metadata.')
                require(np.array_equal(ref.obs[column].astype(str).to_numpy(), self.baseline.obs[column].astype(str).to_numpy()),
                        f'Historical reference {column} assignments differ.')
            values = ref.X.toarray() if sp.issparse(ref.X) else np.asarray(ref.X)
            require(np.allclose(values, reference, rtol=2e-6, atol=2e-6), 'Historical reference transformed values differ.')
            report['historical_reference'] = 'PASS'
            report['historical_reference_sha256'] = sha_file(path)
            report['historical_max_abs_difference'] = float(np.max(np.abs(values - reference)))
            write_json(self.output / 'baseline_parity.json', report)
        return report

    def audit_inputs(self):
        rows = []
        for mouse in self.mice:
            mask = self.obs['mouse.id'].astype(str).to_numpy() == mouse
            sub = self.obs.loc[mask]
            require(sub['age'].nunique() == 1, f'{mouse}: inconsistent donor age.')
            require(mask.sum() >= self.settings['min_cells'], f'{mouse}: insufficient baseline cells; do not silently remove donors.')
            d = self.totals[mask]
            rows.append({'mouse.id': mouse, 'age': str(sub['age'].iloc[0]), 'sex': str(sub['sex'].iloc[0]),
                         'n_cells': int(mask.sum()), 'depth_min': int(d.min()), 'depth_median': float(np.median(d)),
                         'depth_max': int(d.max()), 'depth_mean': float(d.mean())})
        inventory = pd.DataFrame(rows)
        for age in [self.config.app.young_val, self.config.app.old_val]:
            require((inventory['age'] == age).sum() >= 2, 'At least two independent donors per age are required.')
        if self.config.app.depth_expected_donors != '':
            expected = [int(x) for x in self.config.app.depth_expected_donors.split(',')]
            actual = [(inventory['age'] == a).sum() for a in [self.config.app.young_val, self.config.app.old_val]]
            require(expected == actual, f'Expected young/old donor counts {expected}, got {actual}.')
        inventory.to_csv(self.output / 'donor_inventory.csv', index=False)
        cols = [c for c in ['mouse.id', 'age', 'sex', 'method', 'cell_ontology_class', 'tissue', 'total_counts',
                            'n_genes_by_counts', 'pct_counts_mt'] if c in self.obs]
        cells = self.obs[cols].copy()
        cells.insert(0, 'cell_id', self.obs.index.astype(str))
        cells['normalization_universe_total'] = self.totals
        cells['selected_gene_total'] = np.asarray(self.counts.sum(axis=1)).ravel()
        cells.to_csv(self.output / 'cell_inventory.csv.gz', index=False)
        pd.DataFrame({'gene_names': self.genes}).to_csv(self.output / 'model_genes.csv', index=False)
        pd.DataFrame({'gene_names': self.normalization_genes}).to_csv(self.output / 'normalization_genes.csv', index=False)
        fields = [c.strip() for c in self.config.app.depth_batch_columns.split(',') if c.strip()]
        batches, availability = [], {}
        for field in fields:
            if field not in self.obs:
                availability[field] = 'ABSENT'
                continue
            subset = self.obs[['mouse.id', 'age', field]].astype('string').fillna('<missing>')
            grouped = subset.groupby(['mouse.id', 'age', field], observed=True).size().reset_index(name='n_cells')
            grouped = grouped.rename(columns={field: 'batch_value'})
            grouped.insert(0, 'metadata_field', field)
            batches.append(grouped)
            vals = [set(subset.loc[subset['age'] == age, field]) - {'<missing>'} for age in [self.config.app.young_val, self.config.app.old_val]]
            availability[field] = 'CROSS_AGE_VALUES_PRESENT' if vals[0] & vals[1] else 'NO_CROSS_AGE_OVERLAP_OR_MISSING'
        self.batch_status = availability
        table = pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=['metadata_field', 'mouse.id', 'age', 'batch_value', 'n_cells'])
        table.to_csv(self.output / 'batch_audit.csv', index=False)
        return inventory

    def plan_depths(self):
        plan, eligibility = [], {}
        cells = []
        for quantile in self.settings['quantiles']:
            donor_q = [float(np.quantile(self.totals[self.obs['mouse.id'].astype(str).to_numpy() == m], quantile)) for m in self.mice]
            depth = int(np.floor(min(donor_q)))
            require(depth > 0, 'Depth rule generated a nonpositive target.')
            mask = self.totals >= depth
            counts = [int(np.sum(mask & (self.obs['mouse.id'].astype(str).to_numpy() == m))) for m in self.mice]
            status = 'READY' if min(counts) >= self.settings['min_cells'] else 'SKIPPED_INSUFFICIENT_CELLS'
            plan.append({'quantile': quantile, 'target_depth': depth, 'n_eligible': int(mask.sum()),
                         'min_cells_per_mouse': min(counts), 'min_retained_fraction': float(min(n / len(self.obs[self.obs['mouse.id'].astype(str) == m]) for n, m in zip(counts, self.mice))),
                         'status': status, 'rule': 'floor(min donor-specific quantile)'
                         })
            if depth not in eligibility:
                eligibility[depth] = mask
                for cell, donor, age, total, included in zip(self.obs.index, self.obs['mouse.id'], self.obs['age'], self.totals, mask):
                    cells.append((depth, str(cell), str(donor), str(age), int(total), 'True' if included else 'False'))
        result = pd.DataFrame(plan)
        result.to_csv(self.output / 'depth_plan.csv', index=False)
        pd.DataFrame(cells, columns=['target_depth', 'cell_id', 'mouse.id', 'age', 'normalization_total', 'eligible']).to_csv(self.output / 'eligible_cells.csv.gz', index=False)
        require((result['status'] == 'READY').any(), 'No target retains the required cell count in every donor.')
        return result, eligibility

    def save_manifest(self):
        import research_geroengine_data as data_module
        versions = {}
        for name in ['numpy', 'pandas', 'scipy', 'scanpy', 'anndata', 'h5py', 'matplotlib']:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = 'NOT_INSTALLED'
        raw = Path(self.config.app.path_input_h5ad)
        manifest = {
            'time_label': self.config.time_label, 'mode_main': self.config.mode_main,
            'model_name': self.config.app.model_name, 'configuration': asdict(self.config.app),
            'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions,
            'raw_file': {'path': str(raw), 'size': raw.stat().st_size, 'mtime_ns': raw.stat().st_mtime_ns,
                         'whole_file_hash': 'NOT_COMPUTED; relevant subset fingerprinted below'},
            'source_sha256': {Path(__file__).name: sha_file(__file__), Path(data_module.__file__).name: sha_file(data_module.__file__)},
            'gene_csv_sha256': sha_file(self.config.app.depth_gene_names_file),
            'selected_counts_data_sha256': sha_array(self.counts.data), 'selected_counts_indices_sha256': sha_array(self.counts.indices),
            'selected_counts_indptr_sha256': sha_array(self.counts.indptr), 'counts_shape': list(self.counts.shape),
            'normalization_totals_sha256': sha_array(self.totals), 'normalization_genes_sha256': sha_names(self.normalization_genes),
            'baseline_log_sha256': sha_array(self.baseline_log), 'batch_metadata_status': self.batch_status,
            'parity': self.parity, 'seeds': list(range(self.settings['seed'], self.settings['seed'] + self.settings['repeats'])),
            'thinning': 'PCG64 multivariate_hypergeometric(marginals); selected genes + aggregated other genes',
            'inference_scope': 'Count-depth sensitivity only; no causal attribution or biological significance test.'}
        write_json(self.output / 'run_manifest.json', manifest)
        return manifest

    def add_state(self, state, depth, seed, x, obs):
        means, variances, sizes = moments_by_mouse(x, obs, self.mice)
        index = len(self.records)
        self.records.append({'state_index': index, 'state': state, 'target_depth': depth, 'seed': seed,
                             'n_cells': len(obs), 'cell_ids_sha256': sha_names(obs.index)})
        self.gene_statistics.append((means, variances, sizes))
        # Reconcile pooled variance independently, not only through a tautological sum.
        for age in [self.config.app.young_val, self.config.app.old_val]:
            mask = self.mouse_ages == age
            value = summarize_moments(means[mask], variances[mask], sizes[mask])['pooled_cell_variance_ddof0']
            direct = float(np.var(x[obs['age'].astype(str).to_numpy() == age], axis=0, dtype=np.float64).mean())
            require(np.isclose(value, direct, rtol=1e-10, atol=1e-12), 'Pooled variance decomposition failed.')
        return index

    def run_depths(self):
        depths = self.depth_plan.loc[self.depth_plan['status'] == 'READY', 'target_depth'].drop_duplicates().tolist()
        for depth in depths:
            mask = self.eligible[depth]
            obs = self.obs.loc[mask]
            counts, totals = self.counts[mask], self.totals[mask]
            self.add_state('eligible_unthinned', depth, -1, self.baseline_log[mask], obs)
            for seed in self.provenance['seeds']:
                started = time.monotonic()
                self.last_thinned_counts, self.last_other_counts = thin_selected(counts, totals, depth, seed, obs.index)
                self.last_thinned_log = log_selected(self.last_thinned_counts, np.full(len(obs), depth))
                index = self.add_state('equalized', depth, seed, self.last_thinned_log, obs)
                self.thinning_audit.append({
                    'state_index': index, 'target_depth': depth, 'seed': seed, 'n_cells': len(obs),
                    'achieved_total_min': int((self.last_thinned_counts.sum(axis=1) + self.last_other_counts).min()),
                    'achieved_total_max': int((self.last_thinned_counts.sum(axis=1) + self.last_other_counts).max()),
                    'selected_counts_sha256': sha_array(self.last_thinned_counts),
                    'other_counts_sha256': sha_array(self.last_other_counts), 'cell_ids_sha256': sha_names(obs.index),
                    'elapsed_seconds': time.monotonic() - started, 'status': 'PASS'})
                pd.DataFrame(self.records).to_csv(self.output / 'state_index.csv', index=False)
                pd.DataFrame(self.thinning_audit).to_csv(self.output / 'thinning_audit.csv', index=False)
                # Small progress checkpoint, not a retained expression matrix.
                variance, mice, contrasts = self.build_summaries()
                contrasts.to_csv(self.output / 'age_contrast_summary.csv', index=False)
                mice.to_csv(self.output / 'variance_by_mouse.csv', index=False)
                print(f'[depth variance] {self.config.app.model_name}: depth={depth}, seed={seed}, cells={len(obs)}, {time.monotonic()-started:.2f}s', flush=True)

    def build_summaries(self):
        population, mouse_rows, contrasts = [], [], []
        for record, (means, variances, sizes) in zip(self.records, self.gene_statistics):
            age_results = {}
            for age in [self.config.app.young_val, self.config.app.old_val]:
                mask = self.mouse_ages == age
                values = summarize_moments(means[mask], variances[mask], sizes[mask])
                age_results[age] = values
                population.append({**record, 'age': age, 'n_mice': int(mask.sum()), 'n_cells_age': int(sizes[mask].sum()), **values})
            for metric, young in age_results[self.config.app.young_val].items():
                old = age_results[self.config.app.old_val][metric]
                contrasts.append({**record, 'metric': metric, 'young': young, 'old': old,
                                  'old_minus_young': old - young, 'old_over_young': old / young if young > 0 else np.nan})
            for j, mouse in enumerate(self.mice):
                mouse_rows.append({**record, 'mouse.id': mouse, 'age': self.mouse_ages[j], 'n_cells_mouse': int(sizes[j]),
                                   'variance_ddof0': float(variances[j].mean()),
                                   'variance_ddof1': float(variances[j].mean() * sizes[j] / (sizes[j] - 1))})
        return pd.DataFrame(population), pd.DataFrame(mouse_rows), pd.DataFrame(contrasts)

    def build_robustness(self):
        effects, jackknife = [], []
        for (depth, metric), group in self.contrasts[self.contrasts['state'] == 'equalized'].groupby(['target_depth', 'metric'], sort=False):
            full = self.contrasts[(self.contrasts['state'] == 'original_full') & (self.contrasts['metric'] == metric)].iloc[0]
            eligible = self.contrasts[(self.contrasts['state'] == 'eligible_unthinned') & (self.contrasts['target_depth'] == depth) & (self.contrasts['metric'] == metric)].iloc[0]
            d = group['old_minus_young']
            effects.append({'target_depth': int(depth), 'metric': metric, 'n_repeats': len(d),
                            'full_contrast': full['old_minus_young'], 'eligible_unthinned_contrast': eligible['old_minus_young'],
                            'equalized_contrast_mean': d.mean(), 'equalized_contrast_min': d.min(), 'equalized_contrast_max': d.max(),
                            'thinning_SD_ddof1': d.std(ddof=1) if len(d) > 1 else np.nan,
                            'fraction_repeats_old_gt_young': (d > 0).mean(),
                            'selection_change': eligible['old_minus_young'] - full['old_minus_young'],
                            'mean_thinning_change_on_same_cells': d.mean() - eligible['old_minus_young']})
        for (state, depth), group in self.mouse_summary.groupby(['state', 'target_depth'], sort=False):
            # Only average repeats within a mouse before donor-based sensitivity.
            per_mouse = group.groupby(['mouse.id', 'age'], sort=True)['variance_ddof1'].mean().reset_index()
            for omitted in ['NONE', *self.mice]:
                used = per_mouse[per_mouse['mouse.id'] != omitted]
                means = used.groupby('age')['variance_ddof1'].mean()
                jackknife.append({'state': state, 'target_depth': int(depth), 'omitted_mouse': omitted,
                                  'young': means[self.config.app.young_val], 'old': means[self.config.app.old_val],
                                  'old_minus_young': means[self.config.app.old_val] - means[self.config.app.young_val]})
        return pd.DataFrame(effects), pd.DataFrame(jackknife)

    def export_results(self):
        for name, table in [('variance_summary', self.variance_summary), ('variance_by_mouse', self.mouse_summary),
                            ('age_contrast_summary', self.contrasts), ('depth_effect_summary', self.depth_effects),
                            ('leave_one_mouse_out', self.robustness)]:
            table.to_csv(self.output / f'{name}.csv', index=False)
        np.savez_compressed(self.output / 'gene_statistics.npz',
                            means=np.stack([x[0] for x in self.gene_statistics]),
                            variance_ddof0=np.stack([x[1] for x in self.gene_statistics]),
                            n_cells=np.stack([x[2] for x in self.gene_statistics]),
                            mouse_ids=np.array(self.mice), gene_names=np.array(self.genes))
        write_json(self.output / 'QC_checks.json', {
            'current_baseline_parity': 'PASS', 'raw_integer_counts': 'PASS',
            'matched_cells_and_features': 'PASS', 'exact_depths_and_counts_bounds': 'PASS',
            'pooled_decomposition': 'PASS', 'n_thinning_repeats': len(self.thinning_audit),
            'historical_reference': self.parity['historical_reference'],
            'skipped_targets': self.depth_plan.loc[self.depth_plan['status'] != 'READY'].to_dict('records'),
            'effect_sign_is_NOT_a_pass_condition': 'True', 'biological_significance_test': 'NOT_PERFORMED'})
        rows = [f'# Count-depth variance sensitivity: {self.config.app.model_name}', '',
                f'Current shared-loader parity: PASS; historical reference: {self.parity["historical_reference"]}.',
                'Normalization: ln(1+10000*counts/normalization-universe total); fixed original genes and cells.',
                'Depth targets were selected from donor count quantiles, not from variance effects.', '',
                '| Depth | Readout | Full old-young | Eligible old-young | Equalized mean [MC min, max] |',
                '|---:|---|---:|---:|---|']
        for row in self.depth_effects.itertuples():
            if row.metric in ['pooled_cell_variance_ddof0', 'mean_within_mouse_variance_ddof1']:
                rows.append(f'| {row.target_depth} | {row.metric} | {row.full_contrast:.6g} | {row.eligible_unthinned_contrast:.6g} | {row.equalized_contrast_mean:.6g} [{row.equalized_contrast_min:.6g}, {row.equalized_contrast_max:.6g}] |')
        rows += ['', 'MC spread is count-thinning variability, NOT biological confidence intervals.',
                 'Mouse-level values and omit-one-mouse sensitivity are reported separately. No cell-level age p-value is calculated.',
                 'A positive effect means older > younger for this defined variance, not exclusion of all technical confounding.',
                 'Inspect batch_audit.csv / run_manifest.json: missing metadata or complete age-batch confounding cannot be repaired by count thinning.',
                 'Negative, mixed, or disappearing effects are valid results. No models were retrained or original data overwritten.']
        (self.output / 'SUMMARY.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')

    def plot_results(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        # Distinct plots, default palette; markers are mouse estimates, not cells.
        table = self.mouse_summary[self.mouse_summary['state'] == 'original_full']
        fig, ax = plt.subplots(figsize=(7, 5))
        for pos, age in enumerate([self.config.app.young_val, self.config.app.old_val]):
            sub = table[table['age'] == age]
            offsets = np.linspace(-0.13, 0.13, len(sub))
            ax.scatter(pos + offsets, sub['variance_ddof1'], label=age)
            for offset, (_, row) in zip(offsets, sub.iterrows()):
                ax.annotate(row['mouse.id'], (pos + offset, row['variance_ddof1']), xytext=(4, 5), textcoords='offset points', fontsize=8)
        ax.set(xticks=[0, 1], xticklabels=[self.config.app.young_val, self.config.app.old_val],
               ylabel='Mean within-mouse gene variance (ddof=1)', title=self.config.app.model_name)
        fig.tight_layout(); fig.savefig(self.output / 'Donor_variance.png', dpi=180); plt.close(fig)
        sub = self.depth_effects[self.depth_effects['metric'] == 'mean_within_mouse_variance_ddof1'].sort_values('target_depth')
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.axhline(0, linestyle=':', label='No age difference')
        ax.plot(sub['target_depth'], sub['eligible_unthinned_contrast'], marker='o', label='Eligible unthinned')
        ax.plot(sub['target_depth'], sub['equalized_contrast_mean'], marker='o', label='Exact-equalized: mean across seeds')
        ax.fill_between(sub['target_depth'].to_numpy(), sub['equalized_contrast_min'].to_numpy(), sub['equalized_contrast_max'].to_numpy(), alpha=0.2, label='Thinning min-max (not biological CI)')
        ax.set(xlabel='Target count depth', ylabel='Older - young within-mouse gene variance', title=self.config.app.model_name)
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(self.output / 'Depth_sensitivity.png', dpi=180); plt.close(fig)

    def finish(self, status):
        result = {'status': status, 'output_dir': str(self.output), 'elapsed_seconds': time.monotonic() - self.started}
        if hasattr(self, 'records'):
            result.update(n_states=len(self.records), n_thinning_repeats=len(self.thinning_audit),
                          skipped_targets=self.depth_plan.loc[self.depth_plan['status'] != 'READY'].to_dict('records'))
        write_json(self.output / 'run_summary.json', result)
        return result

    def self_test(self):
        """Fast, data-free checks through the SAME project root; no training libraries."""
        checks = []
        def test(name, condition):
            require(condition, f'Self-test failed: {name}')
            checks.append(name)
        counts = sp.csr_matrix([[3, 4, 0], [1, 5, 3], [9, 0, 2]])
        totals = np.array([10, 15, 12])
        a, r = thin_selected(counts, totals, 6, 42, ['c1', 'c2', 'c3'])
        b, s = thin_selected(counts, totals, 6, 42, ['c1', 'c2', 'c3'])
        test('exact_depth', np.equal(a.sum(axis=1) + r, 6).all())
        test('bounded_counts', (a <= counts.toarray()).all() and (a >= 0).all())
        test('same_seed_reproducible', np.array_equal(a, b) and np.array_equal(r, s))
        reorder = np.array([2, 0, 1])
        c, t = thin_selected(counts[reorder], totals[reorder], 6, 42, np.array(['c1', 'c2', 'c3'])[reorder])
        test('row_order_independent', np.array_equal(a[reorder], c) and np.array_equal(r[reorder], t))
        no_change, other = thin_selected(counts[:1], totals[:1], 10, 42, ['c1'])
        test('equal_original_depth_unchanged', np.array_equal(no_change, counts[:1].toarray()) and other[0] == 3)
        log = log_selected(counts, totals)
        test('full_universe_normalization', np.allclose(log, np.log1p(counts.toarray() * (10000 / totals[:, None]))))
        for name, bad in [('fractional', [[0.5, 1]]), ('negative', [[-1, 1]]), ('nonfinite', [[np.nan, 1]])]:
            try:
                integer_counts(bad)
            except ValueError:
                checks.append('reject_' + name)
            else:
                raise ValueError(f'Self-test accepted {name} counts.')
        x = np.array([[0., 0.], [2., 2.], [8., 8.], [10., 10.]])
        obs = pd.DataFrame({'mouse.id': ['a', 'a', 'b', 'b']})
        mean, var, n = moments_by_mouse(x, obs, ['a', 'b'])
        result = summarize_moments(mean, var, n)
        test('within_between_distinction', result['mean_within_mouse_variance_ddof0'] == 1 and result['pooled_cell_variance_ddof0'] == 17)
        test('ddof1', result['mean_within_mouse_variance_ddof1'] == 2)
        test('constant_genes_valid', np.isfinite(log_selected([[0, 1], [0, 2]], [2, 3])).all())
        # Analytic marginal expectation check, all realizations use explicit seed.
        draws = np.array([thin_selected(counts[:1], totals[:1], 6, seed, ['c1'])[0][0] for seed in range(2000)])
        test('hypergeometric_mean', np.allclose(draws.mean(axis=0), 6 * counts.toarray()[0] / totals[0], atol=0.07))
        return {'status': 'PASS', 'n_checks': len(checks), 'checks': checks, 'biological_data_used': 'False'}
