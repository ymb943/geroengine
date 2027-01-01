from __future__ import annotations

# ================================================================================
# research_geroengine_data.py
# Shared Tabula Muris Senis loading/preprocessing, VALIDATED against
# AgingInferenceEngine.load_and_preprocess_data() in
# aging_simulation_model_inference_base.py (checked 2026_09_05) and
# identical to the active loading section of aging_simulation_model.py:
# same QC, same platform/mouse/sex/age/celltype/tissue filters, Olfr/Vmn
# removal and counts-layer preservation before normalize_total(1e4)+log1p on
# the full filtered gene set, then a STRICT subset to gene_names_file, with
# the same ood_sex/ood_val branch producing adata_ood. The original hardcodes
# sex='male' for the main data; here it is the sex_info parameter (default
# behavior is identical when "male" is passed).
#
# Used by: hyperparameter_search, model_train (and the future simulation app).

import pandas as pd
import scanpy as sc

def load_and_preprocess_tms(
    path_input_h5ad,
    target_platform,
    sex_info,
    excluded_mouse_ids,
    young_val,
    old_val,
    cell_types_to_include,
    tissues_to_include,
    gene_names_file,
    ood_sex="",
    ood_val="",
):
    # ood_sex: "" (no OOD split, matches the original ood_sex=None) or a sex
    # string like "female"; when set, adata_ood is also produced using
    # young_val/ood_val ages, exactly as in the original inference base.
    print("Loading and preprocessing data...")
    adata_raw = sc.read(path_input_h5ad)
    print("adata_raw.shape after load", adata_raw.shape)

    # 1. Standard QC (identical to the original scripts)
    adata_raw.var['mt'] = adata_raw.var_names.str.startswith('mt-')
    sc.pp.calculate_qc_metrics(adata_raw, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)

    total_counts = adata_raw.obs['total_counts']
    total_counts_mad = (total_counts - total_counts.mean()).abs().mean()
    sc.pp.filter_cells(adata_raw, max_counts=adata_raw.obs['total_counts'].median() + 5 * total_counts_mad)
    print("adata_raw.shape after total_counts", adata_raw.shape)

    n_genes_by_counts = adata_raw.obs['n_genes_by_counts']
    n_genes_by_counts_mad = (n_genes_by_counts - n_genes_by_counts.mean()).abs().mean()
    sc.pp.filter_cells(adata_raw, max_genes=adata_raw.obs['n_genes_by_counts'].median() + 5 * n_genes_by_counts_mad)
    print("adata_raw.shape after n_genes_by_counts", adata_raw.shape)

    # 2. Filter by Platform, Mouse, Age, Sex (same masks as the original)
    adata = adata_raw[(adata_raw.obs["method"] == target_platform) &
                      (adata_raw.obs["mouse.id"] != excluded_mouse_ids[0])].copy()
    print("adata.shape after method and mouse.id filtering", adata.shape)

    # The original hardcodes 'male' here; sex_info keeps identical behavior at
    # the default while staying configurable.
    mask_main = (adata.obs['sex'] == sex_info) & (adata.obs['age'].isin([young_val, old_val]))
    if ood_sex != "":
        mask_ood = (adata.obs['sex'] == ood_sex) & (adata.obs['age'].isin([young_val, ood_val]))
        adata = adata[mask_main | mask_ood].copy()
    else:
        adata = adata[mask_main].copy()
    print("adata.shape after sex and age filtering", adata.shape)

    adata = adata[adata.obs['cell_ontology_class'].isin(cell_types_to_include) &
                  adata.obs['tissue'].isin(tissues_to_include)].copy()
    print("adata.shape after cell_ontology_class and tissue filtering", adata.shape)

    # 2.5 Remove noisy/irrelevant gene families BEFORE normalization
    genes_to_keep = [g for g in adata.var_names if not (g.startswith('Olfr') or g.startswith('Vmn'))]
    adata = adata[:, genes_to_keep].copy()
    print(f"Filtered out Olfr/Vmn genes. Remaining genes: {adata.n_vars}")

    # 3. Normalize & Log1p (counts layer preserved first, as in the original)
    if "counts" not in adata.layers: adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    print("adata.shape after normalize_total/log1p", adata.shape)

    # 4. Load the exact gene list the model was trained on (STRICT subset:
    # a missing gene raises, exactly like the original adata[:, trained_genes])
    print(f"Loading strict gene list from: {gene_names_file}")
    df_genes = pd.read_csv(gene_names_file, encoding='utf-8')
    trained_genes = df_genes['gene_names'].tolist()
    adata = adata[:, trained_genes].copy()

    gene_names = trained_genes
    adata_main = adata[adata.obs['age'].isin([young_val, old_val]) &
                       (adata.obs['sex'] == sex_info)].copy()
    adata_ood = None
    if ood_sex != "":
        adata_ood = adata[(adata.obs['age'].isin([young_val, ood_val])) &
                          (adata.obs['sex'] == ood_sex)].copy()

    print(f"Prep Complete. Main Cells: {adata_main.n_obs}. Locked Input Genes: {len(gene_names)}")
    return adata_main, adata_ood, gene_names
