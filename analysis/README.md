# Research workflows

Run from the [repository root](../README.md). The command forwards `APP ACTION` to the original project entry point in `analysis/`. Use absolute input paths. Results go to a new folder under `geroengine_results/`.

```sh
python geroengine_research_main.py --research model_train train --help
```

| App | Example action |
|---|---|
| gene_selection | select_hvg |
| hyperparameter_search | grid_search |
| model_train | train |
| inference | base |
| gero_targets | consensus |
| gero_regulators | gene_network_construction |
| gero_networks | paths_of_aging_genes |
| figures | paired_contrasts |

### Try a data-free check

With NumPy, pandas and SciPy installed, this runs 13 software checks on synthetic data.

```sh
python geroengine_research_main.py --research gene_selection sequencing_depth_variance --gene_selection__depth_phase "self_test"
```

### Training and transfer

Training requires the uncompressed [raw FACS H5AD](../docs/data.md#data-and-interpretation-of-scores), a compatible scientific Python environment and the ordered [Microglia](panels/Microglia/gene_names.csv) or [HSC](panels/HSC/gene_names.csv) panel. The [package list](metadata/observed_packages.csv) records an observed environment. The CPU replay requires only NumPy.

| Panel | Cell type | Tissue |
|---|---|---|
| Microglia | microglial cell | Brain_Myeloid |
| HSC | hematopoietic stem cell | Marrow |

Use `--model_train__path_input_h5ad`, `--model_train__gene_names_file`, `--model_train__cell_type_name` and `--model_train__tissue_type_name` together.

### Using the archived files

[Verify the downloads](../docs/data.md#download-verification) before extracting them in a separate directory. The [repository CPU replay](../README.md#replay-144-predictions-on-a-cpu) uses its own numeric archive and requires neither of the following files.

- [GeroEngine-original-models.zip](https://drive.google.com/file/d/1hjzu6LdQoZ2MfF2KPjXEvQMtD-blMhN7/view?usp=drive_link) stores each fold under `GeroEngine-analysis/models/<panel>/fold_XX/`. For native VAE inference, copy the 12 verified `.pth` files from **one panel** into one directory, preserving filenames. Point `--inference__model_path_dir` to that directory. Use a separate directory for the other panel. See the [model inventory](metadata/model_files.csv). Only load trusted checkpoints.
- [GeroEngine-normalized-inputs.zip](https://drive.google.com/file/d/1IFEZ9l4EVzkWjhjLROAh_8tW0TWZz6v8/view?usp=drive_link) stores the six prepared matrices in `GeroEngine-analysis/inputs/`. See the [input inventory](metadata/normalized_inputs.csv) for the gene order hashes and cohort dimensions. New training still requires the raw H5AD.

Some analyses need intermediate outputs, external databases or a GPU. Check [historical source compatibility](../docs/source_compatibility.md) before reproducing transfer figures. The [primary replay](../README.md) runs independently.
