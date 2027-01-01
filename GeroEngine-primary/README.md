# GeroEngine | Primary mouse expression replay

GeroEngine uses differences between groups of mice to simulate age-associated changes in gene expression. This package replays the primary male microglia and hematopoietic stem cell (HSC) analysis using frozen parameters. The observations are cross-sectional. A reverse prediction estimates a younger expression profile. It cannot establish that an intervention rejuvenates a cell or animal.

**Scope of this candidate.** Five result tables can be checked with Python alone. Adding the input and model archive enables all 144 primary predictions using NumPy on a CPU. This is a private candidate for author review. No external download, model training or submission occurs.

## Choose a check

| What you want to check | Files | Environment | Expected result |
|---|---|---|---|
| Table integrity, reported contrasts and signed targets | `GeroEngine-primary-source.zip` | Python 3.12, standard library | `TABLES_ONLY` and `table_check=PASS` |
| All of the above plus the three prediction methods | Source and `GeroEngine-primary-assets.zip` | Python 3.12 with NumPy 2.1.0 | `MATCH` in `replay_summary.json` |

Obtain the two checksums in `SHA256SUMS.txt` from a trusted source. On Linux, run `sha256sum -c SHA256SUMS.txt` in the folder containing both downloads before extracting. If using only the source, compare the first archive with its own entry. Checksums provided with a download can detect transfer errors. Verify the publisher independently.

## Run from a fresh directory

Both ZIP files contain the same top-level folder, `GeroEngine-primary/`. Extract the source first. For full replay, also extract the assets next to it so that `inputs/`, `models/` and `reported/` are siblings of `geroengine_research_main.py`. The source directory must have its original files. Keep work products and the virtual environment outside that folder.

For table checks only, use the source by itself. On Linux or macOS, from the directory that contains `GeroEngine-primary/`, run

```sh
mkdir table-check
cd table-check
python3 -I -B ../GeroEngine-primary/geroengine_research_main.py
```

For full replay, start again in the parent directory with both archives extracted. The installation step needs access to NumPy or an appropriate local wheel. Replay itself is offline.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r GeroEngine-primary/requirements.txt
mkdir primary-check
cd primary-check
../.venv/bin/python -I -B ../GeroEngine-primary/geroengine_research_main.py
```

On Windows, use the virtual environment's `Scripts/python.exe`. Results are written to `replay_results/` inside the current working directory. Choose a new working directory on each run. A partial asset tree, modified input or existing results folder is rejected. If the run says `TABLES_ONLY` when you expected predictions, check where you extracted the assets. Inspect the JSON status even when the process exits normally.

## Data and design

The originating mouse FACS data are from [GSE149590](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149590), [GSM4505405](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4505405). The raw H5AD is not needed for this replay. The normalized inputs preserve gene names, cell identifiers, donor labels, age, sex and selection flags.

| Cohort | Cells | Genes | Older / younger mice |
|---|---:|---:|---:|
| Microglia | 6,434 | 3,182 | 4 / 3 |
| HSC | 2,113 | 2,908 | 4 / 3 |

Each leave-one-pair-out fold holds out one 24-month and one 3-month male. The 12 pairings per cell type each have forward and reverse predictions. [Fold map](model_folds.csv) links each pair to the three numeric model files and identifies the remaining donors. [File inventory](manifest.csv) records every member except the inventory itself, including optional assets.

- The variational autoencoder (VAE) uses the frozen encoder mean and decoder in evaluation mode. Principal component analysis (PCA) uses the original mean and 100 unwhitened components. In each representation, the five retained mice contribute equally within age group. The shift is the older-group mean minus the younger-group mean.
- Ambient linear shift (ALS) applies the frozen expression-space vector. Each method adds the shift to held-out young cells or subtracts it from held-out older cells. Negative decoded expression is clipped to zero.
- All model files contain numeric arrays. The original training objects are excluded. The primary replay needs no PyTorch, scvi, scikit-learn, CUDA or serialized Python estimator.

## How to read the evidence

| Output under `replay_results/` | Meaning |
|---|---|
| `table_summary.json` | Integrity checks for the [five reported tables](reported/README.md), their 48 primary conditions, 288 reported metric values and four signed target sets |
| `primary_scores.csv` | 144 method-by-condition rows. R² is squared Pearson correlation of gene means. The second metric compares the shifts from the source profile. Both absolute deviations must be at most 0.000001 against their designated references. |
| `paired_order.csv` | 192 checks comparing the signs of recomputed VAE–PCA and VAE–ALS gaps with the reported order. A tie counts as its own outcome. |
| `ranked_genes.csv` and `consensus.csv` | VAE top-100 lists by sign. A consensus entry requires the same gene and sign in all 12 folds of a cell type and direction. |
| `donor_folds.csv` | Held-out mice and the five donors used to construct each shift |
| `replay_summary.json` | Overall result and runtime information. `REVIEW` means at least one numerical check needs investigation. |

VAE uses a previous CPU replay as its numerical reference. PCA and ALS use reported scores. Every method also has separate `delta_vs_paper_*` columns. A passing CPU check does not imply that historical CUDA predictions are bitwise identical. Prediction hashes cover C-order bytes and are useful when dtype and dimensions also match. Other platforms and math libraries may introduce small rounding differences.

The expected forward and reverse consensus counts are 38 and 42 for microglia and 61 and 44 for HSC. The sum of 185 counts each cell type, direction and sign separately. There are 134 distinct cell type–gene combinations.

The supplied tables also summarize analyses beyond the primary replay. Checking those tables does not rerun the underlying transfer analyses, regulator controls, enrichment, training or figure generation.

## Attribution and distribution

See [CITATION.cff](CITATION.cff) for software attribution and [LICENSE](LICENSE) for the existing code license. Do not assume that a software license grants distribution rights for datasets, reported tables or trained model parameters. Confirm their terms and the final publication record separately before redistribution.

