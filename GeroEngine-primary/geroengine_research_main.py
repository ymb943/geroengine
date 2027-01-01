"""GeroEngine primary VAE, PCA and ALS replay. Run as an isolated script from a new working directory."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import platform
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys

CELLS = ("Microglia","HSC")
DIRECTIONS = ("forward","reverse")
METHODS = ("pca","als","vae")
TOL = 1e-6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ordered(keys):
    return digest(json.dumps(list(map(str, keys)), ensure_ascii=False).encode("utf-8"))


def dump(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def csv_out(path, rows):
    if not rows:
        raise ValueError("No rows for "+path.name)
    with path.open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def files_expected():
    names={"README.md","runtime.json","reference.json","numpy_inference.py","pca_inference.py","geroengine_research_main.py"}
    names.update(("CITATION.cff","LICENSE","model_folds.csv","requirements.txt","release_tables.py"))
    names.update("reported/"+q for q in ("README.md","manifest.json","S-Dat.csv","GeroEngine_S_Table_5.csv",
                  "GeroEngine_regulator_control_production.csv","GeroEngine_pathway_enrichment.csv","paired_contrast_rows.csv"))
    for cell in CELLS:
        names.add(f"inputs/{cell}.npz")
        for fold in range(1,13):
            for tail in ("vae.npz","als.npy","pca.npz"):
                names.add(f"models/{cell}/fold_{fold:02d}_{tail}")
    return names


def asset_names():
    return {k for k in files_expected() if k.startswith(("inputs/", "models/"))}


def verify_files(root, *, source_only=False):
    table=root/"manifest.csv"
    if table.is_symlink() or not table.is_file():
        raise ValueError("Missing manifest")
    with table.open(encoding="utf8",newline="") as f:
        records=list(csv.DictReader(f))
    index={x["file"]:x for x in records}
    if set(index)!=files_expected() or len(index)!=len(records):
        raise ValueError("Incorrect or duplicate manifest entries")
    observed=set()
    for f in root.rglob("*"):
        if f.is_symlink():
            raise ValueError("Linked paths are not permitted")
        if f.is_file():
            observed.add(f.relative_to(root).as_posix())
    expected=set(index)-asset_names() if source_only else set(index)
    if observed!=expected|{"manifest.csv"}:
        raise ValueError("Unexpected or missing candidate files")
    for key in sorted(expected):
        verified_bytes(root,index,key)
    return index


def verified_bytes(root,index,key):
    item=index[key]
    path=root/key
    if path.resolve(strict=True)!=path or path.stat().st_size!=int(item["bytes"]):
        raise ValueError("File size or location changed: "+key)
    blob=path.read_bytes()
    if digest(blob)!=item["sha256"]:
        raise ValueError("Checksum mismatch: "+key)
    return blob


def design(spec):
    if spec["schema"]!=1 or set(spec["cohorts"])!=set(CELLS) or set(spec["targets"])!=set(CELLS):
        raise ValueError("Invalid cohort reference")
    pairs={(r["cell_type"],r["fold"]):(r["old"],r["young"]) for r in spec["folds"]}
    references={(r["cell_type"],r["fold"],r["direction"]):r for r in spec["scores"]}
    if len(pairs)!=len(spec["folds"]) or len(references)!=len(spec["scores"]) or len(pairs)!=24 or len(references)!=48:
        raise ValueError("Incomplete or duplicate comparison design")
    for cell in CELLS:
        info=spec["cohorts"][cell]
        old,young=info["older"],info["younger"]
        if len(old)!=4 or len(young)!=3 or len(set(old+young))!=7:
            raise ValueError("Expected seven distinct primary donors")
        for num,pair in enumerate(itertools.product(old,young),1):
            if pairs[cell,num]!=pair:
                raise ValueError("Changed donor exclusion")
            for direction in DIRECTIONS:
                q=references[cell,num,direction]
                for metric in ("r2","r_shift"):
                    if not all(math.isfinite(q[k]) for k in ("cpu_"+metric,metric+"_vae",metric+"_pca",metric+"_als")):
                        raise ValueError("Nonfinite reference")
    return pairs,references


def cohort(blob,info):
    import numpy as np
    with np.load(io.BytesIO(blob),allow_pickle=False) as a:
        if set(a.files)!={"X","genes","cell_id","mouse_id","age","sex","eligible"}:
            raise ValueError("Invalid prepared matrix schema")
        x=a["X"]
        genes=list(map(str,a["genes"]))
        ids=a["cell_id"]
        mouse, age, sex, eligible=(a[k] for k in ("mouse_id","age","sex","eligible"))
    if (list(x.shape)!=info["shape"] or len(genes)!=x.shape[1] or len(set(genes))!=len(genes)
        or not np.isfinite(x).all() or len(set(ids))!=len(x)
        or any(v.shape!=(len(x),) for v in (ids,mouse,age,sex,eligible))
        or ordered(genes)!=info["ordered_genes_sha256"] or ordered(ids)!=info["cell_ids_sha256"]):
        raise ValueError("Invalid cell or gene order, matrix shape or values")
    if (set(mouse)!=set(info["older"]+info["younger"]) or set(sex)!={"male"}
            or eligible.dtype.kind!="b" or not eligible.all()):
        raise ValueError("Unexpected cohort labels")
    donors={}
    for donor in info["older"]+info["younger"]:
        mask=(mouse==donor)
        if int(mask.sum())!=info["counts"][donor] or set(age[mask])!={("24m" if donor in info["older"] else "3m")}:
            raise ValueError("Donor size or age changed")
        donors[donor]=(x[mask],ids[mask])
    return donors,genes


def sign(v):
    return 1 if v>0 else -1 if v<0 else 0


def evaluate(root, index, spec, engine, pca, out):
    pairs, reference=design(spec)
    scores, comparisons, ranked, folds=[],[],[],[]
    consensus, counts=[],{}
    for cell in CELLS:
        info=spec["cohorts"][cell]
        raw=verified_bytes(root,index,f"inputs/{cell}.npz")
        inputs,genes=cohort(raw, info)
        panel=pca.panel(raw,inputs)
        del raw
        voting={k:Counter() for k in DIRECTIONS}
        for fold in range(1,13):
            old,young=pairs[cell,fold]
            print(f"[primary] {cell} {fold:02}/12",flush=True)
            prefix=f"models/{cell}/fold_{fold:02d}_"
            result=engine.predict(inputs,genes,tuple(info["older"]),tuple(info["younger"]),old,young,
                                  verified_bytes(root,index,prefix+"vae.npz"),
                                  verified_bytes(root,index,prefix+"als.npy"))
            baseline,_=pca.predict(panel,info["older"],info["younger"],old,young,
                                   verified_bytes(root,index,prefix+"pca.npz"))
            result.update(baseline)
            del baseline
            if set(result)!=set(itertools.product(METHODS,DIRECTIONS)):
                raise ValueError("Incomplete predictions")
            training=[d for d in inputs if d not in (old,young)]
            folds.append(dict(cell_type=cell,fold=fold,old=old,young=young,
                              included_in_vae_vector="|".join(training)))
            for direction in DIRECTIONS:
                src, dst=(young,old) if direction=="forward" else (old,young)
                source,target=inputs[src][0],inputs[dst][0]
                ref=reference[cell,fold,direction]
                key=dict(cell_type=cell,fold=fold,direction=direction,input_donor=src,target_donor=dst)
                computed={}
                for method in METHODS:
                    pred=result[method,direction]
                    if pred.shape!=source.shape:
                        raise ValueError("Prediction dimensions differ")
                    r2,shift=engine.score(pred,source,target)
                    row=dict(key,method=method,cells=len(source),genes=len(genes),
                             dtype=pred.dtype.str,prediction_sha256=digest(pred.tobytes(order="C")),
                             comparison_basis="previous_cpu" if method=="vae" else "reported_"+method)
                    passed=True
                    for metric, value in (("r2",float(r2)),("r_shift",float(shift))):
                        if not math.isfinite(value):
                            raise ValueError("Undefined primary metric")
                        expected=ref["cpu_"+metric] if method=="vae" else ref[metric+"_"+method]
                        row[metric]=value
                        row["expected_"+metric]=expected
                        row["delta_"+metric]=value-expected
                        row["delta_vs_paper_"+metric]=value-ref[metric+"_"+method]
                        passed &= abs(value-expected)<=TOL
                        computed[method,metric]=value
                        if method=="vae":
                            for comparator in ("pca","als"):
                                fixed=ref[metric+"_"+comparator]
                                before=sign(ref[metric+"_vae"]-fixed)
                                gap=value-computed[comparator,metric]
                                after=sign(gap)
                                comparisons.append(dict(key,metric=metric,comparator=comparator,
                                    published_gap=ref[metric+"_vae"]-fixed,candidate_gap=gap,
                                    published_order=before,candidate_order=after,changed=int(before!=after)))
                    row["status"]="MATCH" if passed else "REVIEW"
                    scores.append(row)
                    if method=="vae":
                        lists=engine.top_genes(pred,source,genes,direction)
                        if set(lists)!={"up","down"} or set(lists["up"]) & set(lists["down"]):
                            raise ValueError("Invalid signed top lists")
                        for label,items in lists.items():
                            if len(items)!=100 or len(set(items))!=100 or not set(items).issubset(genes):
                                raise ValueError("Unexpected top-100 list")
                            voting[direction].update((g,label) for g in items)
                            ranked.append(dict(key,sign=label,ordered_genes="|".join(items)))
            del result
        for direction,counter in voting.items():
            found={k for k,v in counter.items() if v==12}
            wanted=set(spec["targets"][cell][direction].items())
            counts[cell+"_"+direction]=dict(replayed=len(found),reported=len(wanted),changed=len(found^wanted))
            for gene,label in sorted(found|wanted):
                consensus.append(dict(cell_type=cell,direction=direction,gene=gene,sign=label,
                        votes=counter[gene,label],reported=int((gene,label) in wanted),
                        replayed=int((gene,label) in found)))
    for filename,rows in (("primary_scores",scores),("paired_order",comparisons),("consensus",consensus),
                          ("ranked_genes",ranked),("donor_folds",folds)):
        csv_out(out/(filename+".csv"),rows)
    matched=sum(r["status"]=="MATCH" for r in scores)
    changes=sum(r["changed"] for r in comparisons)
    passed=(matched==len(scores)==144 and len(comparisons)==192 and changes==0 and
            len(ranked)==96 and all(v["changed"]==0 for v in counts.values()))
    return dict(status="MATCH" if passed else "REVIEW",score_matches_matrices=matched,
                score_matrices=len(scores),absolute_tolerance=TOL,comparisons=len(comparisons),
                changed_orders=changes,signed_targets=counts,folds=len(folds),
                order_basis="recomputed_all_three",matrix_equivalence="NOT_TESTED",training=False,publication=False)


def check_fold_map(root, index, spec):
    rows=csv.DictReader(io.StringIO(verified_bytes(root,index,"model_folds.csv").decode("utf-8-sig")))
    pairs,_=design(spec)
    seen=set()
    for row in rows:
        cell,f=row["cell_type"],int(row["fold"])
        old,young=pairs[cell,f]
        if (cell,f) in seen or row["old"]!=old or row["young"]!=young:
            raise ValueError("Fold mapping or held-out donor changed")
        seen.add((cell,f))
        cohort=spec["cohorts"][cell]
        training=[d for d in cohort["older"]+cohort["younger"] if d not in (old,young)]
        if row["included_in_vae_vector"].split("|")!=training:
            raise ValueError("Unexpected donor membership")
        for method in METHODS:
            ext="npy" if method=="als" else "npz"
            if row[method]!=f"models/{cell}/fold_{f:02d}_{method}.{ext}" or row[method] not in index:
                raise ValueError("Unexpected fold parameter file")
    if seen!=set(pairs):
        raise ValueError("Missing fold mapping")


def main():
    root=Path(__file__).resolve().parent
    out=Path.cwd().resolve()/"replay_results"
    if out.is_relative_to(root):
        raise ValueError("Run from a separate working directory outside the input tree")
    out.mkdir(mode=0o700,exist_ok=False)
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("Use python -I -B with this script")
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    source_only=not any((root/name).exists() for name in ("inputs","models"))
    index=verify_files(root,source_only=source_only)
    spec=json.loads(verified_bytes(root,index,"reference.json"))
    check_fold_map(root,index,spec)
    sys.path.insert(0,str(root))
    import release_tables
    if Path(release_tables.__file__).resolve().parent!=root:
        raise ValueError("Table check did not resolve within this package")
    tables=release_tables.verify(root/"reported",spec)
    tables.update(mode="TABLES_ONLY" if source_only else "WITH_ASSETS",
                  inference_requested=not source_only,manifest_inventory_sha256=digest((root/"manifest.csv").read_bytes()))
    dump(out/"table_summary.json",tables)
    if source_only:
        print("TABLES_ONLY | table_check=PASS | no inputs or models present, no predictions made",flush=True)
        return
    import numpy as np
    import numpy_inference as engine
    import pca_inference as pca
    if any(Path(m.__file__).resolve().parent!=root for m in (engine,pca)):
        raise ValueError("Consumer module resolved outside the candidate")
    report=evaluate(root,index,spec,engine,pca,out)
    unwanted=sorted(set(sys.modules) & {"torch","scvi","pandas","scipy","anndata","lightning","h5py"})
    if unwanted:
        raise RuntimeError("Unexpected imports in NumPy replay: "+str(unwanted))
    report.update(table_check=tables["table_check"],
                  numpy_in_venv=(sys.prefix!=sys.base_prefix and
                                 Path(np.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())),
                  isolated=bool(sys.flags.isolated),no_site=bool(sys.flags.no_site),
                  project_modules_local=True,device="cpu",threads=1,thread_control="environment limits",
                  byteorder=sys.byteorder,machine=platform.machine(),os=platform.system(),
                  python=sys.version.split()[0],modules={"numpy":np.__version__},unexpected_modules=unwanted,
                  mkl_runtime_imported="mkl" in sys.modules,
                  blas_backend=getattr(np.__config__, "CONFIG", {}).get("Build Dependencies", {}).get("blas", {}).get("name","unreported"),
                  float32_mantissa_bits=int(np.finfo(np.float32).nmant),float32_eps=float(np.finfo(np.float32).eps),
                  manifest_sha256=digest((root/"manifest.csv").read_bytes()))
    dump(out/"replay_summary.json",report)
    print("Primary comparison",report["status"],flush=True)


if __name__=="__main__":
    main()
