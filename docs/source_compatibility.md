# Analysis source compatibility

## Public analysis release

The `female_transfer` commands and `gerovector_cosine` check every required file
against a [pinned public profile](../analysis/research_geroengine_sources.py).
The profiles also verify the original manifest digest and file list.
They require one complete release. Mixing files from different versions fails.

| Profile | Public files matching | Changes from the historical manifest |
| --- | ---: | --- |
| `female_source` | 10/10 | Six files have comment edits. The argument parser and command base no longer include unused configuration. Two files are unchanged. |
| `gerovector_cosine` | 5/5 | Four files have comment edits. The model definition is unchanged. |

The two profiles share five files. The loader, model, training and inference
calculations in those profiles are unchanged. The transfer workflow records
the installed hashes. The cosine diagnostic records public and historical
comparisons separately. The [extension version table](../analysis/model_train/resources/female_extension_versions.json)
tracks the changed support files and retains previously accepted checkpoint
versions. Passing a source check does not establish numerical reproduction.

## Historical sources

The five original manifests remain unchanged. They contain 53 SHA-256 checks
on 31 distinct files. **15 match and 38 differ** in this checkout.
The [audit table](source_compatibility.csv) compares the exact bytes with
the historical expectations. Paths are relative to the repository root.

| Historical manifest | Exact matches | Effect on this release |
| --- | ---: | --- |
| `female_source` | 2/10 | The training and inference commands check the public profile above. |
| `gerovector_cosine` | 1/5 | The diagnostic checks the public profile above. |
| `female_completion` | 10/17 | The `female_arms_crosssex` completion check fails with `female_complete_metrics=True` or `female_examples=True`. |
| `female_existing` | 2/19 | The source checks for `female_transfer_existing` and `reviewer_evidence` fail. |
| `female_s8s9` | 0/2 | The source check fails for `female_transfer_s8s9` with `female_s8s9_examples=True`. |

The completion and existing-figure manifests require different versions of
12 shared paths. No single checkout satisfies both. The three figure checks
still require their historical files. For those figures, use a matching source
snapshot and the original inputs. Keep the expected digests intact.
The separate [primary replay](../README.md) is independent of these checks.

## Other limits

- The saved regulatory network used DoRothEA levels A/B. The current
  `gene_network_construction` default includes A/B/C and downloads live data.
  To reproduce the historical network, use the original saved edge table and
  verify its digest. Changing the confidence filter alone cannot freeze the input.
- For new training with the standard inference loader, expose one GPU before
  starting Python, for example with `CUDA_VISIBLE_DEVICES=0`. Multi-GPU
  `DataParallel` training can save keys prefixed with `module.`. The standard
  loader expects unprefixed keys. Check key compatibility before inference.
