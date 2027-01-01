# Data and interpretation

[Quick start](../README.md) · [Fold map](../GeroEngine-primary/model_folds.csv) · [Per-prediction scores](primary_scores.csv)

## Download verification

For a repository checkout, the [table check](../README.md#check-the-results) runs without any downloads. To [replay 144 predictions](../README.md#replay-144-predictions-on-a-cpu), download [GeroEngine-primary-assets.zip](https://drive.google.com/file/d/1gY5kmxFwsQHOZpemal68TsgBth-_n5nV/view?usp=drive_link) to the repository root. Keep the original filename and leave it zipped. The launcher checks the archive and each of its 74 files.

For an independent check, compare downloads with the [two-file checksum list](../SHA256SUMS.txt) or the [four-file checksum list](../SHA256SUMS-all.txt) in this repository. Google Drive also hosts [SHA256SUMS.txt](https://drive.google.com/file/d/1iMXlcmkt8Ay8GC0IxZXc2PK0d7s-FfUX/view?usp=sharing) and [SHA256SUMS-all.txt](https://drive.google.com/file/d/1UOB9_apXz9Ndne23m18O_vYrgl-oWofn/view?usp=sharing). On Linux, run the command that matches the files in your download directory.

| Files present | Command |
| --- | --- |
| Only the CPU replay archive | `sha256sum GeroEngine-primary-assets.zip` |
| Both primary ZIPs and their checksum list | `sha256sum -c SHA256SUMS.txt` |
| All four ZIPs and the full checksum list | `sha256sum -c SHA256SUMS-all.txt` |

For one archive, compare the full output digest with the matching entry in the repository. For a list, confirm that every listed file reports `OK`. Stop if any digest differs.

### Standalone replay

Download [GeroEngine-primary-source.zip](https://drive.google.com/file/d/1MbbjKHZNukHwiW5w-ngdZBSdMvN980kK/view?usp=sharing) if you want the primary analysis without cloning the repository. The source alone supports the five table checks. For predictions, also download the primary assets above.

After verification, extract the source into a fresh directory outside the checkout. For predictions, extract the assets into that same directory. Both archives have the top-level folder `GeroEngine-primary/`. Check that `inputs/`, `models/` and `reported/` are siblings inside it. Follow [the standalone instructions](../GeroEngine-primary/README.md#run-from-a-fresh-directory) in the extracted README. This extraction step applies only to the standalone workflow.

### Original models and prepared data

- [GeroEngine-original-models.zip](https://drive.google.com/file/d/1hjzu6LdQoZ2MfF2KPjXEvQMtD-blMhN7/view?usp=drive_link) contains 24 VAE checkpoints, 24 PCA models and 24 ALS files. The [model inventory](../analysis/metadata/model_files.csv) maps the original files to the numeric models used for CPU replay.
- [GeroEngine-normalized-inputs.zip](https://drive.google.com/file/d/1IFEZ9l4EVzkWjhjLROAh_8tW0TWZz6v8/view?usp=drive_link) contains six NPZ matrices. Each cell type has primary, female and 18-month male data. The [input inventory](../analysis/metadata/normalized_inputs.csv) records dimensions, donor counts and hashes. Counts were normalized to 10,000 per cell and log-transformed.

Neither archive is needed for the repository replay. See [research workflows](../analysis/README.md#training-and-transfer) for training inputs and checkpoint layout. Only load serialized models from a trusted source.

## Data and interpretation of scores

The source is the [Tabula Muris Senis FACS collection](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4505405) in GSE149590. Each cell type has three young and four older male donors. Each of 12 folds holds out one of each age. The two cell types, two directions and three methods give 144 predictions. Reversing a cross-sectional shift cannot establish biological rejuvenation.

**What MATCH means.** Both scores must agree within 0.000001 with the designated references, the earlier CPU results for VAE and the reported results for PCA and Algebraic Linear Shift (ALS). In the recorded Linux ARM64 run, 144/144 predictions met this criterion. Direct agreement with the reported scores was 6/48 for VAE, 48/48 for PCA and 48/48 for ALS. All 192 method orderings agreed. Inspect `replay_results/replay_summary.json` for the current run.

**Provenance.** The authors report 100 epochs for the 24 VAE fits. A separate 10-epoch run does not identify those fits. Per-fold training logs are unavailable here. The original primary files retain their historical review wording and checksums.

For new training use `GSM4505405_tabula-muris-senis-facs-official-raw-obj.h5ad.gz`. The original decompressed H5AD had SHA-256 `ad5b4c5543b2e72a71d47aff79de990cbeff251f904cfe9f579974ee6b431fc0`.
