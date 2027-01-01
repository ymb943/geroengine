"""Read-only review of completed female_transfer outputs.

No model fitting, target-based calibration, or change to original metric definitions.
Summary checks use saved scalar metrics; optional expression diagnostics verify
reported prediction-to-observed mean-based metrics without component ablations.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from model_train.research_geroengine_model_train_female_support import PREDICTION_METHODS, select_prediction_methods

ARMS = ['male_only', 'young_female_inclusive', 'female_only_lopo']
METHODS = list(PREDICTION_METHODS)
METRICS = ['mean_rmse', 'pearson_squared', 'shift_pearson', 'mmd_legacy',
           'output_variance', 'shift_variance', 'gene_gene_correlation']
META = ['pair_number', 'job_id', 'arm', 'seed', 'pair_index', 'Input_Young_Female',
        'Target_Old_Female', 'clamp', 'age_scale', 'evaluation_design',
        'young_input_seen', 'n_source_cells', 'n_target_cells']
REQUIRED = ['run_summary.json', 'inference_config.json', 'REPORT.md', 'STARTED.json',
            'long_metrics.csv', 'target_donor_metrics.csv', 'descriptive_summary.csv',
            'paired_target_donor_improvements.csv',
            'paired_inclusive_vs_male.csv', 'seed_source_target_metrics.csv', 'pair_manifest.csv']
DTYPES = {k: str for k in ['job_id', 'arm', 'clamp', 'method', 'Input_Young_Female',
                          'Target_Old_Female', 'evaluation_design', 'young_input_seen']}
DTYPES.update({k: 'int64' for k in ['pair_number', 'pair_index', 'seed']})


def string_list(value: str, name: str) -> list[str]:
    if not isinstance(value, str):
        raise ValueError(f'{name} must be a string containing a list.')
    result = ast.literal_eval(value)
    if not isinstance(result, list) or not result or any(not isinstance(x, str) or not x for x in result):
        raise ValueError(f'{name} must contain a nonempty list of nonempty strings.')
    if len(result) != len(set(result)):
        raise ValueError(f'{name} must not contain duplicates.')
    return result


def bool_string(value: str, name: str) -> str:
    if not isinstance(value, str) or value not in ('True', 'False'):
        raise ValueError(f'{name} must be the string True or False.')
    return value


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'Unsafe relative path in manifest: {relative!r}')
    path = root / rel
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes source root: {path}')
    return path


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES, float_precision='round_trip')


def validate_config(config) -> tuple[dict[str, Path], list[str]]:
    if config.mode_main != ['figures', 'female_transfer_review'] or config.mode != 'figures':
        raise ValueError('Run through research_geroengine_main.py: figures / female_transfer_review.')
    if config.mode_main_joined != '__'.join(config.mode_main):
        raise ValueError('mode_main_joined must use __.')
    if not isinstance(config.mode_run, list) or not config.mode_run or any(not isinstance(x, str) for x in config.mode_run):
        raise ValueError('mode_run must be a string list, normally [\'\'].')
    if config.mode_run_joined != '__'.join(config.mode_run):
        raise ValueError('mode_run_joined must use __.')
    if not isinstance(config.time_label, str) or not config.time_label or any(x in config.time_label for x in ['/', '\\', '\n', '\r']):
        raise ValueError('A nonempty time_label is required.')
    a = config.app
    for key in ['female_review_make_figures', 'female_review_expression_diagnostics']:
        bool_string(getattr(a, key), key)
    arms = string_list(a.female_review_diagnostic_arms, 'female_review_diagnostic_arms')
    if any(arm not in ARMS for arm in arms):
        raise ValueError('Unsupported diagnostic arm.')
    cohorts = string_list(a.female_review_cohorts, 'female_review_cohorts')
    if any(c not in ('hsc', 'microglia') for c in cohorts):
        raise ValueError('Only hsc and microglia are supported.')
    if not isinstance(a.female_review_csv_chunksize, str) or int(a.female_review_csv_chunksize) < 1:
        raise ValueError('CSV chunk size must be a positive integer string.')
    for key in ['female_review_expression_atol', 'female_review_expression_rtol']:
        v = getattr(a, key)
        if not isinstance(v, str) or not math.isfinite(float(v)) or float(v) < 0:
            raise ValueError(f'{key} must be a finite nonnegative number string.')
    roots = {}
    for cohort in cohorts:
        value = getattr(a, f'female_review_{cohort}_dir')
        if not isinstance(value, str) or not value or not Path(value).is_absolute():
            raise ValueError(f'Set an absolute, runtime-visible {cohort} inference directory.')
        root = Path(value).resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        roots[cohort] = root
    if len(set(roots.values())) != len(roots):
        raise ValueError('Input run directories must be distinct.')
    if not isinstance(config.output_dir, str) or not Path(config.output_dir).is_absolute():
        raise ValueError('An absolute output_dir is required.')
    out = Path(config.output_dir).resolve()
    all_inputs = list(roots.values())
    training = a.female_review_microglia_training_dir
    if training:
        if not isinstance(training, str) or not Path(training).is_absolute() or not Path(training).is_dir():
            raise ValueError('Microglial training directory must be empty or an existing absolute path.')
        all_inputs.append(Path(training).resolve())
    for root in all_inputs:
        if out == root or out.is_relative_to(root) or root.is_relative_to(out):
            raise ValueError('Output directory must not overlap any input tree.')
    # The base class may already have created an EMPTY directory.
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output is not empty; use a new directory: {out}')
    return roots, arms


def audit_lock(root: Path, lock_name: str, label: str, required: list[str],
               tracked: dict[str, str], inventory: list[dict]) -> dict[str, str]:
    lock_path = root / lock_name
    lock = read_json(lock_path)
    if not isinstance(lock, dict) or not lock:
        raise ValueError(f'Empty/malformed lock: {lock_path}')
    tracked[str(lock_path)] = sha256(lock_path)
    for relative in required:
        if relative not in lock or not safe_path(root, relative).is_file():
            raise ValueError(f'Missing required locked input: {root / relative}')
    for relative, expected in lock.items():
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError(f'Invalid SHA-256 entry: {relative}')
        path = safe_path(root, relative)
        # Do not read heavy files only to rediscover that they are unnecessary.
        selected = (relative in required or len(Path(relative).parts) == 1 or
                    relative.endswith('/training_history.csv') or relative.endswith('/COMPLETED.json') or
                    (relative.startswith('figures/') and relative.endswith('.png')))
        status = 'not_present_in_this_input_bundle'
        actual = ''
        if path.is_file():
            status = 'present_not_read'
            if selected:
                actual = sha256(path)
                if actual != expected:
                    raise ValueError(f'Input hash mismatch: {path}')
                tracked[str(path)] = actual
                status = 'verified'
        inventory.append({'input': label, 'relative_path': relative, 'status': status,
                          'expected_sha256': expected, 'actual_sha256': actual})
    return lock


def load_run(root: Path, cohort: str, tracked: dict, inventory: list) -> dict:
    lock = audit_lock(root, 'REPORT_LOCK.json', cohort + '_inference', REQUIRED, tracked, inventory)
    summary = read_json(root/'run_summary.json')
    if summary.get('status') != 'EVALUATED_FULL':
        raise ValueError(f'{cohort}: only a complete EVALUATED_FULL run is accepted.')
    frames = {Path(name).stem: read_table(root/name) for name in REQUIRED if name.endswith('.csv')}
    raw = frames['long_metrics']
    if len(raw) != summary['metric_rows'] or raw.job_id.nunique() != summary['jobs']:
        raise ValueError('Raw run summary disagrees with saved metrics.')
    method_scope = {}
    for name, frame in list(frames.items()):
        if 'method' in frame:
            frames[name] = select_prediction_methods(frame, cohort + '/' + name)
            method_scope[name] = frames[name].attrs['method_scope']
    return {'method_scope': method_scope, 'source_metric_rows': len(raw),
            'cohort': cohort, 'root': root, 'lock': lock, 'summary': summary,
            'config': read_json(root/'inference_config.json'), 'frames': frames}


def validate_run(run: dict) -> dict:
    d = run['frames']['long_metrics']; summary = run['summary']
    if set(d.columns) != set(META + ['method'] + METRICS):
        raise ValueError('Unexpected long_metrics schema; review explicitly before adapting.')
    keys = ['job_id', 'Input_Young_Female', 'Target_Old_Female', 'clamp', 'method']
    if d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError('Missing or duplicated evaluation keys.')
    if set(d.arm) != set(ARMS) or set(d.method) != set(METHODS) or set(d.clamp) != {'True', 'False'}:
        raise ValueError('This review requires all three arms, four retained methods and both clamp settings.')
    if run.get('source_metric_rows', len(d)) != summary['metric_rows'] or d.job_id.nunique() != summary['jobs']:
        raise ValueError('Run summary coverage disagrees with long_metrics.')
    targets = sorted(d.Target_Old_Female.unique()); sources = sorted(d.Input_Young_Female.unique())
    if targets != sorted(summary['target_donors']):
        raise ValueError('Target identities disagree with completion summary.')
    if any(not x.endswith('_F') or not x.startswith('18_') for x in targets):
        raise ValueError('Unexpected female target identifiers.')
    if any(not x.endswith('_F') or not x.startswith('3_') for x in sources) or set(sources) & set(targets):
        raise ValueError('Source/target donor identity problem.')
    for col in ['mean_rmse','pearson_squared','mmd_legacy','output_variance','shift_variance']:
        if not np.isfinite(d[col]).all():
            raise ValueError(f'Nonfinite {col}.')
    if d[['n_source_cells','n_target_cells']].le(0).any().any():
        raise ValueError('Nonpositive cell counts.')
    if not np.isfinite(d.loc[d.method != 'identity', 'shift_pearson']).all():
        raise ValueError('Unexpected undefined shift correlation: inspect before summarizing.')
    if not d.loc[d.method == 'identity', 'shift_pearson'].isna().all():
        raise ValueError('Identity zero shift should have undefined correlation.')
    if summary.get('gene_gene_correlation') == 'not_requested' and not d.gene_gene_correlation.isna().all():
        raise ValueError('Gene-correlation request flag disagrees with recorded metrics.')
    if not np.all((d.pearson_squared >= -1e-8) & (d.pearson_squared <= 1+1e-8)):
        raise ValueError('Pearson-squared value outside [0, 1].')
    for col in ['Input_Young_Female','Target_Old_Female']:
        countcol = 'n_source_cells' if col == 'Input_Young_Female' else 'n_target_cells'
        if d.groupby(col)[countcol].nunique().max() != 1:
            raise ValueError(f'Inconsistent cell counts for {col}.')
    pair_meta = d[META].drop_duplicates()
    if pair_meta.pair_number.duplicated().any() or len(pair_meta)*len(METHODS) != len(d):
        raise ValueError('Each pair_number must have one metadata row and all four retained methods.')
    for jid, j in d.groupby('job_id', sort=False):
        for col in ['arm','seed','pair_index','age_scale','evaluation_design','young_input_seen']:
            if j[col].nunique() != 1:
                raise ValueError(f'{jid}: inconsistent job metadata {col}.')
        arm = j.arm.iloc[0]
        expected = 1.0 if arm == 'female_only_lopo' else 5/7
        if not np.allclose(j.age_scale, expected, rtol=0, atol=1e-12):
            raise ValueError(f'{jid}: unexpected age scale.')
        if set(j.young_input_seen) != ({'True'} if arm == 'young_female_inclusive' else {'False'}):
            raise ValueError(f'{jid}: incorrect young-input training status.')
        actual = set(j[keys[1:]].itertuples(index=False, name=None))
        pairs = list(itertools.product(sources, targets))
        if arm == 'female_only_lopo':
            pairs = list(j[['Input_Young_Female','Target_Old_Female']].drop_duplicates().itertuples(index=False, name=None))
            if len(pairs) != 1 or j.evaluation_design.iloc[0] != 'heldout_female_donors':
                raise ValueError(f'{jid}: invalid female-only evaluation design.')
        wanted = {(s,t,c,m) for s,t in pairs for c in ['True','False'] for m in METHODS}
        if actual != wanted:
            raise ValueError(f'{jid}: missing or extra evaluation combinations.')
    seeds = sorted(d.seed.unique())
    cjobs = d[d.arm=='female_only_lopo'][['job_id','Input_Young_Female','Target_Old_Female','seed']].drop_duplicates()
    if len(cjobs) != len(sources)*len(targets)*len(seeds):
        raise ValueError('Female-only donor-pair/seed coverage is incomplete.')
    if set(cjobs[['Input_Young_Female','Target_Old_Female','seed']].itertuples(index=False,name=None)) != set(itertools.product(sources,targets,seeds)):
        raise ValueError('Female-only donor combinations do not form the expected full grid.')
    # Identity must not depend on fitted arm, model split, or seed.
    identity = d[d.method=='identity']
    for _, g in identity.groupby(['Input_Young_Female','Target_Old_Female','clamp']):
        values = g[[m for m in METRICS if m not in ('shift_pearson','gene_gene_correlation')]].to_numpy(float)
        if not np.allclose(values, values[0], atol=1e-10, rtol=1e-10):
            raise ValueError('Identity control differs across models on the same observation pair.')
    return {'cohort':run['cohort'], 'status':summary['status'], 'jobs':int(summary['jobs']),
            'metric_rows':len(d), 'source_donors':sources, 'target_donors':targets,
            'seeds':seeds, 'arm_jobs':d.groupby('arm').job_id.nunique().to_dict(),
            'observed_reference':summary['reference'], 'gene_gene_correlation':summary['gene_gene_correlation']}


def summarize(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = select_prediction_methods(d, 'review summaries')
    group = ['arm','clamp','method','Target_Old_Female','Input_Young_Female','seed']
    foldavg = d.groupby(group, observed=True)[METRICS].mean().reset_index()
    seedavg = foldavg.groupby([k for k in group if k!='seed'], observed=True)[METRICS].mean().reset_index()
    donors = seedavg.groupby(['arm','clamp','method','Target_Old_Female'], observed=True)[METRICS].mean().reset_index()
    desc = donors.groupby(['arm','clamp','method'],observed=True)[METRICS].agg(['mean','std','count'])
    desc.columns = ['__'.join(c) for c in desc.columns]; desc = desc.reset_index()
    key = ['seed','pair_index','Input_Young_Female','Target_Old_Female','clamp','method']
    a=d[d.arm=='male_only']; b=d[d.arm=='young_female_inclusive']
    pair=a[key+METRICS].merge(b[key+METRICS],on=key,suffixes=('_male','_inclusive'),validate='one_to_one')
    if len(pair)!=len(a) or len(pair)!=len(b):
        raise ValueError('A/B fitted-split comparisons are incomplete.')
    for m in METRICS:
        pair[m+'__inclusive_minus_male']=pair[m+'_inclusive']-pair[m+'_male']
    # ALS age-vector populations are identical in A/B.
    als=pair[pair.method=='als']
    if not np.allclose(als['mean_rmse__inclusive_minus_male'],0,rtol=0,atol=1e-10):
        raise ValueError('A/B ALS control discrepancy; inspect vector population handling.')
    paired_donors=pair.groupby(['clamp','method','Target_Old_Female'],observed=True)[[m+'__inclusive_minus_male' for m in METRICS]].mean().reset_index()
    return {'seed_source_target_metrics':foldavg,'target_donor_metrics':donors,
            'descriptive_summary':desc,'paired_inclusive_vs_male':pair,
            'paired_target_donor_improvements':paired_donors,
            'pair_manifest':d[META].drop_duplicates()}


def compare_table(expected: pd.DataFrame, actual: pd.DataFrame, keys: list[str], name: str) -> dict:
    if set(expected.columns) != set(actual.columns) or len(expected)!=len(actual):
        raise ValueError(f'{name}: schema or row-count mismatch.')
    if expected.duplicated(keys).any() or actual.duplicated(keys).any():
        raise ValueError(f'{name}: duplicate summary keys.')
    e=expected.set_index(keys).sort_index(); a=actual.set_index(keys).sort_index().reindex(columns=e.columns)
    if not e.index.equals(a.index):
        raise ValueError(f'{name}: mismatched summary identities.')
    maximum=0.0; n=0; undefined=0
    for column in e:
        if pd.api.types.is_numeric_dtype(e[column]):
            x=e[column].to_numpy(float); y=a[column].to_numpy(float)
            if not np.allclose(x,y,rtol=1e-10,atol=1e-10,equal_nan=True):
                raise ValueError(f'{name}: numeric reconciliation failed for {column}.')
            ok=np.isfinite(x)&np.isfinite(y); n+=int(ok.sum()); undefined+=int((np.isnan(x)&np.isnan(y)).sum())
            if ok.any(): maximum=max(maximum,float(np.max(np.abs(x[ok]-y[ok]))))
        elif not e[column].astype(str).equals(a[column].astype(str)):
            raise ValueError(f'{name}: metadata mismatch in {column}.')
    return {'table':name,'status':'PASS','rows':len(e),'finite_values_checked':n,
            'undefined_values_preserved':undefined,'max_absolute_difference':maximum}


def reconcile(run: dict, tables: dict) -> list[dict]:
    keys={
      'seed_source_target_metrics':['arm','clamp','method','Target_Old_Female','Input_Young_Female','seed'],
      'target_donor_metrics':['arm','clamp','method','Target_Old_Female'],
      'descriptive_summary':['arm','clamp','method'],
      'paired_inclusive_vs_male':['seed','pair_index','Input_Young_Female','Target_Old_Female','clamp','method'],
      'paired_target_donor_improvements':['clamp','method','Target_Old_Female'],
      'pair_manifest':['pair_number']}
    result=[]
    for name,kk in keys.items():
        result.append({'cohort':run['cohort'],**compare_table(tables[name],run['frames'][name],kk,name)})
    return result


def donor_contrasts(donors: pd.DataFrame, cohort: str) -> tuple[pd.DataFrame,pd.DataFrame]:
    control=[]; between=[]
    for (clamp,target), g in donors.groupby(['clamp','Target_Old_Female']):
        data=g.set_index(['arm','method'])
        for arm in ARMS:
            for lhs,rhs in [('vae','identity'),('vae','pca'),('vae','als')]:
                l=data.loc[(arm,lhs)]; r=data.loc[(arm,rhs)]
                row={'cohort':cohort,'clamp':clamp,'Target_Old_Female':target,'arm':arm,'method':lhs,'reference_method':rhs}
                for m in METRICS:row[m+'__difference']=l[m]-r[m]
                row['rmse_relative_change_percent']=100*(l.mean_rmse/r.mean_rmse-1) if r.mean_rmse>0 else np.nan
                row['method_rmse']=l.mean_rmse;row['reference_rmse']=r.mean_rmse
                control.append(row)
        for lhs,rhs in [('young_female_inclusive','male_only'),('female_only_lopo','male_only'),('female_only_lopo','young_female_inclusive')]:
            for method in METHODS:
                l=data.loc[(lhs,method)];r=data.loc[(rhs,method)]
                row={'cohort':cohort,'clamp':clamp,'Target_Old_Female':target,'method':method,'arm':lhs,'reference_arm':rhs,
                     'comparison_scope':'same test donors; unequal training information, age interval and/or data exposure'}
                for m in METRICS:row[m+'__difference']=l[m]-r[m]
                row['arm_rmse']=l.mean_rmse;row['reference_arm_rmse']=r.mean_rmse
                row['rmse_relative_change_percent']=100*(l.mean_rmse/r.mean_rmse-1) if r.mean_rmse>0 else np.nan
                between.append(row)
    return pd.DataFrame(control),pd.DataFrame(between)


def evaluation_control_deltas(d: pd.DataFrame, cohort: str) -> tuple[pd.DataFrame,pd.DataFrame]:
    keys=['job_id','arm','seed','pair_index','Input_Young_Female','Target_Old_Female','clamp']
    frames=[]
    for lhs,rhs in [('vae','identity'),('vae','pca'),('vae','als')]:
        x=d[d.method==lhs][keys+METRICS].merge(d[d.method==rhs][keys+METRICS],on=keys,suffixes=('_prediction','_reference'),validate='one_to_one')
        x['cohort']=cohort;x['comparison']=lhs+'_minus_'+rhs
        for m in METRICS:x[m+'__difference']=x[m+'_prediction']-x[m+'_reference']
        # Square each evaluation RMSE FIRST, not a donor-averaged RMSE.
        x['mean_squared_error_difference']=x.mean_rmse_prediction**2-x.mean_rmse_reference**2
        frames.append(x)
    long=pd.concat(frames,ignore_index=True)
    rows=[]
    for kk,g in long.groupby(['cohort','arm','clamp','comparison','Target_Old_Female']):
        diff=g['mean_rmse__difference'].to_numpy(float)
        rows.append(dict(zip(['cohort','arm','clamp','comparison','Target_Old_Female'],kk),
            evaluated_repetitions=len(diff),rmse_better=int((diff<0).sum()),rmse_worse=int((diff>0).sum()),
            rmse_tied=int((diff==0).sum()),n_unique_old_donors=1,
            interpretation='descriptive repetition counts; not independent replicates or a binomial test'))
    return long,pd.DataFrame(rows)


def audit_training(root: Path, tracked: dict, inventory: list) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,dict]:
    required=['training_manifest.json','donor_inventory.csv','job_plan.csv','gene_names.csv',
              'source_identity.json','environment.json','cohort_metadata.csv.gz','STARTED.json']
    manifest=read_json(root/'training_manifest.json')
    if manifest.get('status')!='TRAINED_FULL':raise ValueError('Training run is not TRAINED_FULL.')
    for rec in manifest['jobs']:
        required.extend([f"jobs/{rec['job_id']}/training_history.csv",f"jobs/{rec['job_id']}/COMPLETED.json"])
    audit_lock(root,'TRAINING_LOCK.json','microglia_training',required,tracked,inventory)
    plan=read_table(root/'job_plan.csv')
    if set(plan.job_id)!=set(x['job_id'] for x in manifest['jobs']) or plan.job_id.duplicated().any():
        raise ValueError('Training plan/completed job identities differ.')
    rows=[]
    for record in manifest['jobs']:
        jid=record['job_id']; c=read_json(root/'jobs'/jid/'COMPLETED.json');h=read_table(root/'jobs'/jid/'training_history.csv')
        if c['job_id']!=jid or len(h)!=int(c['epochs']) or h.epoch.tolist()!=list(range(1,len(h)+1)):
            raise ValueError(f'{jid}: missing/duplicate training epochs.')
        if not np.isfinite(h[['train_loss','heldout_reconstruction_loss']]).all().all():
            raise ValueError(f'{jid}: nonfinite training losses.')
        if not np.isclose(h.train_loss.iloc[-1],c['fold_summary']['final_train_loss'],atol=1e-10,rtol=1e-10):
            raise ValueError(f'{jid}: final training loss disagreement.')
        if not np.isclose(h.heldout_reconstruction_loss.iloc[-1],c['fold_summary']['final_val_loss'],atol=1e-10,rtol=1e-10):
            raise ValueError(f'{jid}: final validation loss disagreement.')
        rows.append({'cohort':'microglia','job_id':jid,'arm':c['arm'],'seed':c['seed'],'epochs':len(h),
                     'final_train_objective':h.train_loss.iloc[-1],
                     'final_heldout_objective':h.heldout_reconstruction_loss.iloc[-1],
                     'n_train_cells':c['n_train_cells'],'optimizer_steps_per_epoch':c['optimizer_steps_per_epoch'],
                     'objective_label':'reconstruction plus KL; not aging-simulation accuracy'})
    donors=pd.read_csv(root/'donor_inventory.csv',dtype={'mouse.id':str,'age':str,'sex':str})
    meta=pd.read_csv(root/'cohort_metadata.csv.gz',index_col=0)
    genes=pd.read_csv(root/'gene_names.csv',dtype=str)
    if genes.columns.tolist()!=['gene_names'] or len(genes)!=manifest['cohort_identity']['n_genes'] or genes.gene_names.isna().any() or genes.gene_names.duplicated().any():
        raise ValueError('Recorded gene-list schema/count/identity problem.')
    if len(meta)!=manifest['cohort_identity']['n_cells'] or meta.index.duplicated().any():
        raise ValueError('Saved cohort metadata size/identity problem.')
    counts=meta.groupby(['sex','age','mouse.id'],observed=True).size().rename('n_cells').reset_index()
    if not counts.sort_values(['sex','age','mouse.id']).reset_index(drop=True).equals(donors.sort_values(['sex','age','mouse.id']).reset_index(drop=True)):
        raise ValueError('Microglial donor inventory and saved metadata disagree.')
    comps=[]
    for column in ['subtissue','free_annotation','FACS.selection','method']:
        if column in meta:
            # Whitespace is normalized in a reporting copy only, not training data.
            z=meta[['mouse.id','sex','age',column]].copy()
            z[column]=z[column].fillna('<missing>').astype(str).str.strip()
            v=z.groupby(['mouse.id','sex','age',column],observed=True).size().rename('n_cells').reset_index()
            v=v.rename(columns={column:'category'});v['annotation']=column;comps.append(v)
    return pd.DataFrame(rows),donors,pd.concat(comps,ignore_index=True) if comps else pd.DataFrame(),{
        'jobs':len(rows),'n_cells':len(meta),'n_genes_recorded':manifest['cohort_identity']['n_genes'],
        'matrix_recomputed':'False','checkpoint_restored':'False','training_membership_rechecked':'False',
        'reason':'compact bundle does not contain matrix, checkpoints, or per-job membership arrays'}


def locked_expression_mean(root: Path, relative: str, lock: dict, tracked: dict, chunk: int) -> tuple[np.ndarray,list[str],list[str]]:
    if relative not in lock:raise ValueError(f'Expression input absent from report lock: {relative}')
    path=safe_path(root,relative)
    if not path.is_file():raise FileNotFoundError(f'Saved expression file required for requested diagnostic: {path}')
    actual=sha256(path)
    if actual!=lock[relative]:raise ValueError(f'Expression hash mismatch: {path}')
    tracked[str(path)]=actual
    with path.open(newline='') as stream:
        header=next(csv.reader(stream))
    genes=header[1:]
    if not genes or len(genes)!=len(set(genes)) or any(not g for g in genes):
        raise ValueError(f'Invalid or duplicated expression gene names: {path}')
    total=np.zeros(len(genes),dtype=np.float64);ids=[];n=0
    for frame in pd.read_csv(path,index_col=0,chunksize=chunk,float_precision='round_trip'):
        if frame.columns.tolist()!=genes:raise ValueError('Expression columns changed during reading.')
        x=frame.to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():raise ValueError(f'Nonfinite saved expression: {path}')
        total+=x.sum(axis=0);n+=len(x);ids.extend(frame.index.astype(str).tolist())
    if n<1 or len(ids)!=len(set(ids)):raise ValueError(f'Empty or duplicate expression cell IDs: {path}')
    return total/n,genes,ids


def correlation(x: np.ndarray,y: np.ndarray) -> float:
    a=x-x.mean();b=y-y.mean();den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/den) if den>0 else np.nan





def expression_diagnostics(run: dict, arms: list[str], config, tracked: dict, output: Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    a=config.app; chunk=int(a.female_review_csv_chunksize)
    atol=float(a.female_review_expression_atol);rtol=float(a.female_review_expression_rtol)
    d=run['frames']['long_metrics']; wanted=d[(d.arm.isin(arms))&(d.method=='vae')]
    rows=[];checks=[];reference_genes=None
    for number, r in enumerate(wanted.to_dict('records'),1):
        if number==1 or number%20==0:
            print(f"Expression mean diagnostics: {run['cohort']} {number}/{len(wanted)}",flush=True)
        source_id=r['Input_Young_Female'];target_id=r['Target_Old_Female'];pair=f"{int(r['pair_number']):03d}"
        rel=f"jobs/{r['job_id']}/clamp_{r['clamp']}/expression_data/"
        names={'source':f'real_young_{source_id}_{pair}.csv','target':f'real_old_{target_id}_{pair}.csv',
               'aged':f'vae_simulated_old_{source_id}_to_{target_id}_model_{pair}.csv'}
        vectors={};cell_ids={}
        for label,name in names.items():
            vectors[label],genes,cell_ids[label]=locked_expression_mean(run['root'],rel+name,run['lock'],tracked,chunk)
            if reference_genes is None:reference_genes=genes
            if genes!=reference_genes:raise ValueError('Ordered gene identities differ across saved expression inputs.')
        if len(cell_ids['source'])!=r['n_source_cells'] or len(cell_ids['target'])!=r['n_target_cells']:
            raise ValueError('Expression and metric cell counts disagree.')
        expected=[x+'_simulated' for x in cell_ids['source']]
        if cell_ids['aged']!=expected:
            raise ValueError('Prediction cell order/identity does not match original source cells.')
        vals={'shifted_rmse':float(np.sqrt(np.mean((vectors['aged']-vectors['target'])**2))),
              'shift_pearson_recomputed':correlation(vectors['aged']-vectors['source'],vectors['target']-vectors['source']),
              'pearson_squared_recomputed':correlation(vectors['aged'],vectors['target'])**2}
        meta={k:r[k] for k in META};meta['cohort']=run['cohort'];meta['n_genes']=len(reference_genes)
        targets={'shifted_rmse':r['mean_rmse'],
                 'shift_pearson_recomputed':r['shift_pearson'],
                 'pearson_squared_recomputed':r['pearson_squared']}
        for name,reported in targets.items():
            value=vals[name]
            if not np.isclose(value,reported,atol=atol,rtol=rtol,equal_nan=True):
                raise ValueError(f'Saved-expression metric mismatch: {r["job_id"]}/{pair}/{name}: {value} vs {reported}')
            checks.append({'cohort':run['cohort'],'job_id':r['job_id'],'pair_number':r['pair_number'],
                           'metric':name,'reported':reported,'recomputed':value,
                           'absolute_difference':abs(value-reported),'atol':atol,'rtol':rtol})
        rows.append({**meta,**vals})
        # Preserve completed diagnostic rows on failure; no expression copies.
        pd.DataFrame(rows).to_csv(output/f"{run['cohort']}__expression_prediction_checks.csv",index=False)
    return pd.DataFrame(rows),pd.DataFrame(checks)


def make_figures(donors: pd.DataFrame, output: Path) -> list[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(exist_ok=True)
    names=[]
    labels={'male_only':'A: male-only','young_female_inclusive':'B: young-F-inclusive','female_only_lopo':'C: female-only'}
    keys=[(arm,method) for arm in ARMS for method in ['vae','pca','als']]+[('male_only','identity')]
    ticklabels=[f'{labels[arm]}\n'+method.upper() for arm,method in keys[:-1]]+['Unchanged\nyoung input']
    for (cohort,clamp), frame in donors.groupby(['cohort','clamp']):
        for metric in ['mean_rmse','shift_pearson','mmd_legacy']:
            fig,ax=plt.subplots(figsize=(12,5.5))
            for target,g in frame.groupby('Target_Old_Female'):
                v=g.set_index(['arm','method'])[metric]
                ax.plot(range(len(keys)),[v.loc[k] for k in keys],marker='o',label=target)
            ax.set_xticks(range(len(keys)),ticklabels)
            ax.set_ylabel({'mean_rmse':'Mean-expression RMSE (lower is better)',
                           'shift_pearson':'Shift Pearson correlation (higher is better)',
                           'mmd_legacy':'Original adaptive MMD statistic (lower is better)'}[metric])
            ax.set_title(f"{cohort.upper() if cohort=='hsc' else 'Microglia'}: female 3 to 18 months | clamp={clamp}\n"
                         'Each line is one older mouse; repeated fits/seeds averaged. Training designs differ.')
            ax.legend(title='Older target donor');fig.tight_layout()
            stem=f'{cohort}__clamp_{clamp}__{metric}'
            from figures.research_geroengine_figures_lib_base import scale_fig_fonts
            scale_fig_fonts(fig)
            for suffix in ['png','svg']:
                path=output/f'{stem}.{suffix}';fig.savefig(path,dpi=160);names.append(str(path))
            plt.close(fig)
    return names
