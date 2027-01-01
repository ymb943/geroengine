# Historical ReportLab build for the Figure 6 vector writer

> This record describes the original figure environment. This repository omits the private import archive and the font binaries. See the [research environment guide](../../../README.md) for local setup.

`reportlab-4.4.9-figure6.pyz` is a private Python import archive prepared from the installed ReportLab 4.4.9 distribution used for the December 1 Figure 6 proof. It contains the 48 Python source files used to draw the figure and embed its TrueType text, plus the original ReportLab BSD three-clause license. The bundled Liberation Sans fonts remain in the renderer’s separate fonts directory.

Each source was checked for size and SHA-256 against its installed wheel `RECORD`. Forty-seven modules are byte-identical to those records. In `reportlab/lib/utils.py`, the original module-level `from PIL import Image` was replaced with the block below. It permits this vector writer to run without Pillow. A missing dependency inside an installed Pillow still raises its original exception.

```python
try:
    from PIL import Image
except ModuleNotFoundError as exc:
    if exc.name != 'PIL':
        raise
    Image = None
```

The source files retain their original headers, including the credits to Zope AccessControl, RestrictedPython and simpleeval in `reportlab/lib/rl_safe_eval.py`. The full upstream distribution lists Pillow and charset-normalizer as dependencies. This source subset serves Figure 6’s paths, shapes and TrueType text. In isolated Python 3.12.14 with site packages disabled, the archived figure and two edited SVGs rendered to PDFs byte-identical to those made with the installed ReportLab 4.4.9. Those cases cover the default drawing, relocated nodes, restyled links and hidden target symbols.

| File | SHA-256 |
|---|---|
| Shipped `reportlab-4.4.9-figure6.pyz` | `1340afcd4b0514474d516f35c4140bf8f5f4c2b2577c88b461e400a1934aaef0` |
| `ReportLab-LICENSE.txt` and its unchanged archive copy | `ef831761646313921375fc2cb888e8eeaf7da213d0b92852c10c42f3a0b4d138` |
| Original `reportlab/lib/utils.py` | `ba4e4fda7ebf99ba8914e93fc984a4ebb372df07c382cd55c5352cfa6056263c` |
| Bundled `reportlab/lib/utils.py` | `c3f89fbfc07fd7201a39e89a13d1f692ea02d8599967a6b5abd4f9b1ff4229e6` |
| Upstream `reportlab-4.4.9-py3-none-any.whl` (published checksum for the complete wheel) | `68e2d103ae8041a37714e8896ec9b79a1c1e911d68c3bd2ea17546568cf17bfd` |

Upstream distribution, release metadata and wheel checksums. [ReportLab 4.4.9 on PyPI](https://pypi.org/project/reportlab/4.4.9/#files)
