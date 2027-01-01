<div align="center">
  <img src="docs/img/trademark.png" width="500" alt="GeroEngine" />

# GeroEngine simulates age-associated single-cell gene expression changes in microglia and hematopoietic stem cells from male mice

[![Paper](https://img.shields.io/badge/Paper-Link-blue)](https://link.springer.com/journal/11357 "GeroScience journal homepage") &nbsp; Accepted in *GeroScience* on December 30, 2026

[Youngmin Bhak](https://scholar.google.com/citations?user=H3pKrzYAAAAJ)<sup>1,2</sup>, [Sungwon Jeon](https://scholar.google.com/citations?user=9o-0nIQAAAAJ)<sup>3</sup>, [Jong Bhak](https://scholar.google.com/citations?user=ZUBVdMAAAAAJ)<sup>1,3,*</sup>

<sup>1</sup> [GenomeLab](https://genomelab.org/Main_Page), [Korean Genomics Center](https://kogic.kr/KOGIC), [Department of Biomedical Engineering](https://bme.unist.ac.kr/eng/), [College of AI](https://ax.unist.ac.kr/ib/index.do), [Ulsan National Institute of Science and Technology (UNIST)](https://www.unist.ac.kr/unist/index.do), [Ulsan](https://www.ulsan.go.kr/u/english/main.ulsan), [Republic of Korea](https://www.korea.net/)<br>
<sup>2</sup> [Spidercore Inc](https://www.spidercore.io/), [Daejeon](https://www.daejeon.go.kr/english/index.do), Republic of Korea<br>
<sup>3</sup> [AgingLab](https://aginglab.com/), Ulsan National Institute of Science and Technology (UNIST), Ulsan, Republic of Korea

<sup>*</sup> Corresponding author: [jongbhak@unist.ac.kr](mailto:jongbhak@unist.ac.kr)

</div>

## Manuscript reproducibility

Use commit [`08577df07d5d2ae57387cf68599caea93b8777e7`](https://github.com/ymb943/geroengine/tree/08577df07d5d2ae57387cf68599caea93b8777e7) for the table checks and primary prediction replay, even if `main` changes.

You can [check five reported tables](#check-the-results) without additional downloads. To [replay the 144 primary predictions](#replay-144-predictions-on-a-cpu), also download `GeroEngine-primary-assets.zip` from [Google Drive downloads](#google-drive-downloads).

## Graphical abstract

<p align="center">
  <a href="docs/img/square_1200x1200_300dpi.png"><img src="docs/img/square_1200x1200_300dpi.png" width="720" alt="Male mouse microglia and hematopoietic stem cells at 3 and 24 months were used for forward and reverse simulations. The simulations shared 22 microglial and 29 hematopoietic stem cell targets. Transfer to females varied by cell type." /></a>
</p>

<details>
<summary>Graphical abstract in words</summary>

GeroEngine uses single-cell RNA-seq snapshots from 3- and 24-month-old male mice. Forward and reverse VAE simulations are evaluated on held-out mice. Circles denote targets shared by both simulations, triangles denote candidate regulators, and arrows indicate higher (↑) or lower (↓) expression with age.

- **Microglia** — Four of 22 shared targets are shown: Cd9 ↑, Jun ↓, Junb ↓ and Lifr ↓. No candidate regulator passed the within-list degree-matched test.
- **HSCs** — Five of 29 shared targets are shown: Mcm2 ↓, Mcm3 ↓, Mcm5 ↓, Mcm6 ↓ and Serp1 ↓. Only Mycn and E2f3 passed the within-list degree-matched test.

The cosine similarity between male and female aging directions was +0.55 in microglia and −0.23 in HSCs. Limited male-to-female transfer in HSCs motivated tests of sex-specific models.

</details>

GeroEngine estimates age-associated expression changes in mouse microglia and hematopoietic stem cells. The primary analysis compares 3- and 24-month-old males across 24 held-out donor pairs.

## Check the results

Run from the repository root with Python 3.12. This checks five reported tables using the standard library. No Google Drive files are needed.

```sh
python geroengine_research_main.py
```

Expect `TABLES_ONLY` and `table_check=PASS`. Results go to a new folder under `geroengine_results/`.

## Replay 144 predictions on a CPU

Download only [GeroEngine-primary-assets.zip](https://drive.google.com/file/d/1gY5kmxFwsQHOZpemal68TsgBth-_n5nV/view?usp=drive_link) from Google Drive. Save it alongside `geroengine_research_main.py` in the repository root. **Leave the archive zipped.** The launcher verifies its size and SHA-256 before running the models.

In a fresh Python 3.12 environment, run

```sh
python -m pip install -r GeroEngine-primary/requirements.txt
python geroengine_research_main.py --assets GeroEngine-primary-assets.zip
```

The program checks the archive and runs the frozen VAE, PCA and ALS models. Look for `WITH_ASSETS` and `MATCH`. See [how to interpret the scores](docs/data.md) and [how to run the research code](analysis/README.md).

## Google Drive downloads

| File | When to use it |
| --- | --- |
| [GeroEngine-primary-assets.zip](https://drive.google.com/file/d/1gY5kmxFwsQHOZpemal68TsgBth-_n5nV/view?usp=drive_link) | **CPU replay** · 579.6 MiB. Two input matrices and 72 numeric models. |
| [GeroEngine-primary-source.zip](https://drive.google.com/file/d/1MbbjKHZNukHwiW5w-ngdZBSdMvN980kK/view?usp=sharing) | **Standalone source** · 343.4 KiB. Use this if you do not have the repository. |
| [GeroEngine-original-models.zip](https://drive.google.com/file/d/1hjzu6LdQoZ2MfF2KPjXEvQMtD-blMhN7/view?usp=drive_link) | **Original models** · 574.4 MiB. Inspect the 72 original model files by fold. |
| [GeroEngine-normalized-inputs.zip](https://drive.google.com/file/d/1IFEZ9l4EVzkWjhjLROAh_8tW0TWZz6v8/view?usp=drive_link) | **Normalized inputs** · 23.7 MiB. Six matrices for the primary, female and 18-month male analyses. |
| [SHA256SUMS.txt](https://drive.google.com/file/d/1iMXlcmkt8Ay8GC0IxZXc2PK0d7s-FfUX/view?usp=sharing) | SHA-256 checksums for the standalone source and CPU replay assets. |
| [SHA256SUMS-all.txt](https://drive.google.com/file/d/1UOB9_apXz9Ndne23m18O_vYrgl-oWofn/view?usp=sharing) | SHA-256 checksums for all four ZIP files. |

See [download verification and standalone instructions](docs/data.md#download-verification) before extracting any files.

[Reported tables](GeroEngine-primary/reported/README.md) · [Citation](#citation) · [License](LICENSE)

## Citation

Bhak, Y., Jeon, S., & Bhak, J. (in press). GeroEngine simulates age-associated single-cell gene expression changes in microglia and hematopoietic stem cells from male mice. *GeroScience*.

```bibtex
@article{BhakGeroEngine,
  author  = {Bhak, Youngmin and Jeon, Sungwon and Bhak, Jong},
  title   = {{GeroEngine} simulates age-associated single-cell gene expression
             changes in microglia and hematopoietic stem cells from male mice},
  journal = {GeroScience},
  year    = {in press}
}
```

Please report the commit hash you used. [Citation metadata](CITATION.cff)
