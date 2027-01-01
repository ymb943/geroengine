"""Provenance and cohort orchestration. Scientific kernels stay in original apps.

No test-outcome-based seed/epoch/vector selection; no replacement preprocessing.
The original global QC and historical gene-selection exposure remain limitations.
"""
from __future__ import annotations
import ast
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import scipy.sparse as sp

from research_geroengine_sources import check_sources, require_matches

ARMS = ('male_only', 'young_female_inclusive', 'female_only_lopo')


# Fixed output schema shared by inference and saved-result readers.
PREDICTION_METHODS = ('vae', 'pca', 'als', 'identity')


def select_prediction_methods(frame: pd.DataFrame, context: str = 'table') -> pd.DataFrame:
    """Read the supported prediction columns/rows without changing saved files.

    Method selection depends only on these four identifiers, never on scores.
    Callers verify original artifact hashes and raw row counts before this view,
    and validate the complete source/target/method grid afterward.
    """
    if 'method' not in frame.columns:
        raise ValueError(context + ': missing method column.')
    if frame['method'].isna().any() or not frame['method'].map(lambda x: isinstance(x, str) and x != '').all():
        raise ValueError(context + ': missing or non-string method identifier.')
    selected = frame.loc[frame['method'].isin(PREDICTION_METHODS)].copy()
    if selected.empty and not frame.empty:
        raise ValueError(context + ': no supported prediction methods.')
    excluded = len(frame) - len(selected)
    selected.attrs['method_scope'] = {
        'schema': 'prediction_methods_v2', 'context': context,
        'source_rows': len(frame), 'retained_rows': len(selected),
        'unselected_rows': excluded, 'retained_methods': list(PREDICTION_METHODS),
        'source_files_modified': 'False',
    }
    if excluded:
        print(f'{context}: selected {len(selected)} of {len(frame)} saved rows by method identifier; '
              f'{excluded} rows outside the supported method schema were not evaluated.')
    return selected


def verify_extension_sources(recorded: dict, current: dict, project_root) -> list[dict]:
    """Validate a recorded checkpoint's source lineage against explicit hashes.

    A hash entry is provenance metadata, not an implementation or source backup.
    Unknown source versions, missing members, or changed release files fail closed.
    Core model/training/data kernels remain checked separately by verify_sources().
    """
    root = Path(project_root).resolve()
    versions = read_json(root/'model_train/resources/female_extension_versions.json')
    entries = versions['files']
    if set(recorded) != set(current) or set(current) != set(entries):
        raise ValueError('Checkpoint extension source-file set mismatch.')
    checked = []
    for rel, actual in current.items():
        file = (root/rel).resolve()
        if root not in file.parents:
            raise ValueError('Source-version path escapes project root: ' + rel)
        entry = entries[rel]
        if sha256(file) != actual or actual != entry['current_sha256']:
            raise ValueError('Installed extension source differs from this release: ' + rel)
        prior = recorded[rel]
        if prior != actual and prior not in entry['accepted_recorded_sha256']:
            raise ValueError('Unrecognized checkpoint extension source version: ' + rel)
        checked.append({'path': rel, 'recorded_sha256': prior,
                        'current_sha256': actual,
                        'status': 'EXACT' if prior == actual else 'VERIFIED_SOURCE_TRANSITION'})
    return checked

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(temp, path)

def read_json(path):
    return json.loads(Path(path).read_text())

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def dense(a):
    return a.toarray() if sp.issparse(a) else np.asarray(a)

def ordered_hash(values):
    return hashlib.sha256(json.dumps([str(x) for x in values], ensure_ascii=False).encode()).hexdigest()

def bool_string(value, name):
    if value not in ('True', 'False') or not isinstance(value, str):
        raise ValueError(f'{name} must be the string "True" or "False".')
    return value

def string_list(value, name):
    if not isinstance(value, str):
        raise ValueError(f'{name} must be a string list literal.')
    result = ast.literal_eval(value)
    if not isinstance(result, list) or not result or any(not isinstance(x, str) or not x for x in result):
        raise ValueError(f'{name} must be a nonempty list of nonempty strings.')
    if len(result) != len(set(result)):
        raise ValueError(f'{name}: duplicate values.')
    return result

def validate_routing(config, app):
    if config.mode_main != [app, 'female_transfer'] or config.mode != app:
        raise ValueError('Expected the existing app and female_transfer second mode.')
    if config.mode_main_joined != '__'.join(config.mode_main):
        raise ValueError('mode_main_joined must use "__".join(mode_main).')
    if not isinstance(config.mode_run, list) or any(not isinstance(x,str) for x in config.mode_run):
        raise ValueError('mode_run must be a list of strings.')
    if config.mode_run_joined != '__'.join(config.mode_run):
        raise ValueError('mode_run_joined must use "__".join(mode_run).')
    for k,v in vars(config.app).items():
        if not isinstance(v, str):
            raise ValueError(f'All app config values must be strings: {k}.')

def new_output(path, source_paths=()):
    root=Path(path).resolve()
    if not Path(path).is_absolute():
        raise ValueError('output_dir must be an absolute path.')
    for source in source_paths:
        src=Path(source).resolve()
        if root==src or root in src.parents or (src.is_dir() and src in root.parents):
            raise ValueError('Output cannot overlap source files/directories.')
    root.mkdir(parents=True,exist_ok=True)
    # The existing root base creates the directory; it must still be empty.
    if any(root.iterdir()):
        raise ValueError(f'Output must be empty. Use a new time_label: {root}')
    with open(root/'STARTED.json','x') as f:
        json.dump({'status':'STARTED','resume':'not_supported'},f)
    return root

def verify_sources():
    """Record the actual digests only after the entire public profile passes."""
    checks = check_sources("female_source")
    require_matches(checks)
    return {row["path"]: row["actual_sha256"] for row in checks}


def extension_identity():
    root=Path(__file__).resolve().parents[1]
    names=[
      'model_train/research_geroengine_model_train_female_support.py',
      'model_train/research_geroengine_model_train_female_run.py',
      'model_train/research_geroengine_model_train_config.py',
      'model_train/research_geroengine_model_train_main.py',
      'inference/research_geroengine_inference_female_run.py',
      'inference/research_geroengine_inference_config.py',
      'inference/research_geroengine_inference_main.py',
      'model_train/resources/female_source_lock.json',
    ]
    return {name:sha256(root/name) for name in names}

def package_versions():
    result={}
    for name in ['numpy','pandas','scipy','torch','anndata','scanpy','scvi-tools','scikit-learn']:
        try: result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name]='NOT_INSTALLED'
    return result

def validate_data(male, female, genes):
    for name,a in [('male',male),('female',female)]:
        if a is None or a.n_obs==0:
            raise ValueError(f'No {name} cells after ORIGINAL preprocessing.')
        if not a.obs_names.is_unique or not a.var_names.is_unique:
            raise ValueError(f'Duplicate cell/gene identifiers in {name}.')
        if list(a.var_names)!=genes or len(genes)!=len(set(genes)):
            raise ValueError('Ordered original gene panel must match exactly.')
        for col in ['mouse.id','age','sex','cell_ontology_class','tissue']:
            if col not in a.obs or a.obs[col].isna().any():
                raise ValueError(f'{name}: missing metadata {col}.')
        if set(a.obs['sex'].astype(str))!={name}:
            raise ValueError(f'Unexpected sex labels in {name}.')
        if 'counts' not in a.layers:
            raise ValueError('Original preserved counts layer is missing.')
        counts=a.layers['counts'].data if sp.issparse(a.layers['counts']) else a.layers['counts']
        if not np.isfinite(counts).all() or np.any(counts<0) or not np.allclose(counts,np.rint(counts),rtol=0,atol=1e-6):
            raise ValueError('Expected preserved raw counts, not an already normalized input.')
        vals=a.X.data if sp.issparse(a.X) else a.X
        if not np.isfinite(vals).all() or np.any(vals<0):
            raise ValueError('Expected finite nonnegative ORIGINAL normalized input.')
    if set(male.obs_names)&set(female.obs_names):
        raise ValueError('Male/female cell IDs overlap.')
    obs=pd.concat([male.obs,female.obs])
    for donor,g in obs.groupby('mouse.id',observed=True):
        if g['age'].nunique()!=1 or g['sex'].nunique()!=1:
            raise ValueError(f'Inconsistent metadata for donor {donor}.')
        if '/' in str(donor):
            raise ValueError('Pooled donor identifier remains; do not count as an independent mouse.')
    if set(male.obs.age.astype(str))!={'3m','24m'} or set(female.obs.age.astype(str))!={'3m','18m'}:
        raise ValueError('This protocol requires M3/M24 and F3/F18, with no relabeling.')

def join_cohorts(male,female):
    import anndata as ad
    a=ad.concat([male,female],join='inner',merge='same',index_unique=None)
    if list(a.var_names)!=list(male.var_names):
        raise ValueError('Concatenation changed gene order.')
    if list(a.obs_names)!=list(male.obs_names)+list(female.obs_names):
        raise ValueError('Concatenation changed cell order.')
    return a

def data_identity(a):
    x=sp.csr_matrix(a.X).copy();x.sort_indices()
    h=hashlib.sha256()
    for ar in [np.asarray(x.shape,dtype=np.int64),x.indptr.astype(np.int64),x.indices.astype(np.int64),x.data]:
        h.update(str(ar.dtype).encode());h.update(ar.tobytes())
    return {'cell_ids_sha256':ordered_hash(a.obs_names),'genes_sha256':ordered_hash(a.var_names),
            'expression_sha256':h.hexdigest(),'n_cells':a.n_obs,'n_genes':a.n_vars}

def donor_inventory(cohort):
    obs=cohort.obs.copy()
    obs['cell_id']=obs.index.astype(str)
    return obs.groupby(['sex','age','mouse.id'],observed=True,sort=False).size().rename('n_cells').reset_index()

def donor_ids(a,sex,age):
    o=a.obs
    return o.loc[(o.sex==sex)&(o.age==age),'mouse.id'].astype(str).unique().tolist()

def ids_for(a,sex,ages,exclude=()):
    o=a.obs
    mask=(o.sex==sex)&o.age.isin(ages)&~o['mouse.id'].isin(exclude)
    return o.index[mask].astype(str).tolist()

def take(a,ids):
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError('Missing or duplicated selected cells.')
    return a[ids,:].copy()

def make_plan(a, app):
    import itertools
    if app.female_protocol not in ('young_female_inclusion','female_only_lopo'):
        raise ValueError('Unknown female_protocol.')
    include_only=bool_string(app.female_include_only_arm,'female_include_only_arm')
    allow_single=bool_string(app.female_allow_single_donor,'female_allow_single_donor')
    seeds=string_list(app.female_seeds,'female_seeds')
    if any(not s.isdecimal() for s in seeds): raise ValueError('Seeds must be nonnegative integers as strings.')
    if len({int(s) for s in seeds})!=len(seeds) or any(int(s)>=2**32 for s in seeds):
        raise ValueError('Seeds must be distinct integers in [0, 2**32).')
    limit=int(app.female_pair_limit)
    if limit<0: raise ValueError('female_pair_limit must be nonnegative.')
    male_pairs=list(itertools.product(donor_ids(a,'male','24m'),donor_ids(a,'male','3m')))
    female_pairs=list(itertools.product(donor_ids(a,'female','18m'),donor_ids(a,'female','3m')))
    if len(donor_ids(a,'female','18m'))<2 or len(donor_ids(a,'female','3m'))<2:
        raise ValueError('Need at least two young and two old female donors for this requested protocol.')
    descriptors=[]
    if app.female_protocol=='young_female_inclusion':
        for i,(old,young) in enumerate(male_pairs[:limit] if limit else male_pairs):
            for arm in ARMS[:2]: descriptors.append((arm,i,old,young))
    if app.female_protocol=='female_only_lopo' or include_only=='True':
        for i,(old,young) in enumerate(female_pairs[:limit] if limit else female_pairs):
            descriptors.append(('female_only_lopo',i,old,young))
    rows=[]
    for arm,i,old,young in descriptors:
        vector_sex='female' if arm=='female_only_lopo' else 'male'
        vector_old='18m' if vector_sex=='female' else '24m'
        train=ids_for(a,vector_sex,['3m',vector_old],[old,young])
        vector_train=train.copy()
        if arm=='young_female_inclusive': train+=ids_for(a,'female',['3m'])
        validation=ids_for(a,vector_sex,['3m',vector_old],[])
        validation=[x for x in validation if str(a.obs.loc[x,'mouse.id']) in (old,young)]
        targets=ids_for(a,'female',['18m'])
        inputs=ids_for(a,'female',['3m'])
        if arm=='female_only_lopo':
            targets=[x for x in targets if str(a.obs.loc[x,'mouse.id'])==old]
            inputs=[x for x in inputs if str(a.obs.loc[x,'mouse.id'])==young]
        if set(train)&set(targets) or set(train)&set(validation):
            raise ValueError('Held-out target/donor appears in optimizer training.')
        v=take(a,vector_train)
        ny=v.obs.loc[v.obs.age=='3m','mouse.id'].nunique(); no=v.obs.loc[v.obs.age==vector_old,'mouse.id'].nunique()
        if min(ny,no)<1: raise ValueError('No training donor left for an age stratum.')
        if min(ny,no)<2 and (arm!='female_only_lopo' or allow_single!='True'):
            raise ValueError(f'{arm}: {ny} young/{no} old training donors. True female-only LOPO may be enabled ONLY with female_allow_single_donor="True"; it stays donor-limited. No old female is needed in training for the primary two-arm design.')
        if len(train)%int(app.train_batchsize)==1:
            raise ValueError('Original BatchNorm training would receive a one-cell final minibatch. Review batch size before training; no silent drop_last modification.')
        for seed in seeds:
            rows.append({'job_id':f'{arm}__pair_{i+1:03d}__seed_{seed}', 'arm':arm,'pair_index':i+1,'seed':seed,
                'test_old':old,'test_young':young,'train_cell_ids':train,'validation_cell_ids':validation,
                'vector_cell_ids':vector_train,'prediction_cell_ids':inputs,'target_cell_ids':targets,
                'vector_sex':vector_sex,'vector_young_age':'3m','vector_old_age':vector_old,'target_age':'18m',
                'age_scale':15.0/(15.0 if vector_sex=='female' else 21.0),
                'train_young_donors':int(ny),'train_old_donors':int(no),'n_train_cells':len(train),
                'optimizer_steps_per_epoch':math.ceil(len(train)/int(app.train_batchsize)),
                'evaluation_design':'heldout_female_donors' if arm=='female_only_lopo' else 'heldout_older_female_state',
                'young_female_input_seen':'True' if arm=='young_female_inclusive' else 'False',
                'single_train_donor':'True' if min(ny,no)<2 else 'False'})
    if not rows: raise ValueError('No jobs planned.')
    return rows

def lock_files(root,filename):
    root=Path(root)
    table={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!=filename and not p.name.endswith('.tmp')}
    write_json(root/filename,table)
    return table

def verify_lock(root,filename):
    root=Path(root).resolve(); locked=read_json(root/filename)
    for rel,expected in locked.items():
        p=(root/rel).resolve()
        if root not in p.parents: raise ValueError('Unsafe relative path in artifact lock.')
        if not p.is_file() or sha256(p)!=expected: raise ValueError(f'Artifact integrity failure: {p}')
    return locked

def job_config(config,job,job_dir):
    app=dataclasses.replace(config.app,seed=job['seed'],save_loss_plot='True',
          sex_info=job['vector_sex'],young_val='3m',old_val=job['vector_old_age'])
    return dataclasses.replace(config,output_dir=str(job_dir),app=app)

def observation_report(a,path):
    df=a.obs.copy();df.index.name='cell_id';df.to_csv(path,compression='gzip' if str(path).endswith('.gz') else None)

def failure(root,error):
    import traceback
    write_json(Path(root)/'FAILURE.json',{'status':'FAILED','type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()})
