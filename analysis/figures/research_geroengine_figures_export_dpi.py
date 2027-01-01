"""Make high-density PNGs from the approved assembly inputs in a single run."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from research_geroengine_base import ResearchGeroengineBaseCommand
from figures.research_geroengine_figures_assembly import (
    ASSETS, checked_spec, digest, save, verify_inputs, verify_plate,
)

LABEL = "2026_12_18_18_34_12"
PANELS = "2026_12_18_01_25_33"
WIDTH_MM = 159.2
CACHE = Path(__file__).resolve().parent / "dpi_assets"
CACHE_HASH = "6d15bd8775cc613d4590544b8cbb7b49284220f5b895a339f7705ac5c8e19f01"
# The input run is immutable. The CSV pins all twenty manuscript originals.
SOURCE_HASHES = {
    "figures.csv": "03a61eca8b8ccdf7489aa1396c401021baa24a959b279138fa91c7af37844e0f",
    "inputs.json": "ea35a040c5bdb49b0e505820a207b88a914e75777b491e06ec1e14d33c3ac89e",
    "layout.json": "aa5b1d42d7e72bd39baccf4925a14e6ccb8ff8d1f4afb837c2abc2cb4d809fb1",
    "settings.json": "853cb6bdf57a773c5c325b2ec73eb67dba7267484f94229f61c5ad6aa73f4275",
    "summary.json": "0e4663dd5b8ea36ae05789a244a36dba564172b27e34693fe23b31e82a17649b"
}
PDF_IDS = {"F1", "F6", "F7", "S2", "S7", "S12"}
PNG_IDS = {"S3", "S4", "S5"}


def read_text(path):
    return path.read_text(encoding="utf-8-sig")


def densities(value):
    parts = [s.strip() for s in value.split(",")]
    if (not parts or len(set(parts)) != len(parts)
            or any(d not in {"700", "800", "900"} for d in parts)):
        raise ValueError("Select unique densities from 700,800,900.")
    return [int(d) for d in parts]


def validate_export(config):
    if (config.mode_main != ["figures", "export_dpi"] or config.mode != "figures"
            or config.mode_main_joined != "figures__export_dpi" or config.mode_run != [""]
            or config.mode_run_joined or config.app.code_name != "figures"):
        raise ValueError("Expected figures__export_dpi with empty mode_run")
    if config.app.dpi_source_label != LABEL or config.app.dpi_panel_label != PANELS:
        raise ValueError("Use the verified assembly and its original panel run.")
    if not re.fullmatch(r"\d{4}(?:_\d{2}){5}", config.time_label):
        raise ValueError("Expected the timestamp format YYYY_MM_DD_HH_MM_SS.")
    root = Path(config.app.dpi_root)
    out = Path(config.output_dir)
    if (not root.is_absolute() or not root.is_dir() or not out.is_absolute()
            or out.resolve() != root.resolve() / "figures__export_dpi" / config.time_label):
        raise ValueError("Expected an isolated new figures__export_dpi output directory.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Refusing to overwrite existing output: " + str(out))
    densities(config.app.dpi_values)
    if config.app.dpi_backend not in ("auto", "pdfium", "offline"):
        raise ValueError("Choose auto, pdfium or offline.")


def require_hash(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or modified input: {path}")


def validated_assembly(source, spec):
    audit = source / "identifiable_data"
    for name, signature in SOURCE_HASHES.items():
        require_hash(audit / name, signature)
    summary = json.loads(read_text(audit / "summary.json"))
    settings = json.loads(read_text(audit / "settings.json"))
    layout = json.loads(read_text(audit / "layout.json"))
    keys = list(spec["artwork"])
    if (summary["status"] != "PASS" or summary["time_label"] != LABEL
            or summary["source_label"] != PANELS or summary["verified_inputs"] != 147
            or summary["completed"] != keys or settings["style"]["width_mm"] != WIDTH_MM
            or settings["style"]["dpi"] != 600 or len(keys) != 20
            or set(layout) != set(keys) - PDF_IDS - PNG_IDS):
        raise ValueError("Assembly is incomplete or not the verified 600 DPI run.")
    originals = {}
    with (audit / "figures.csv").open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            code = row["figure"]
            if row["manuscript_file"] != spec["artwork"][code] or code in originals:
                raise ValueError("Figure filename conflict: " + code)
            path = source / "assembled" / "manuscript" / "figures" / spec["artwork"][code]
            require_hash(path, row["sha256"])
            originals[code] = path
    if list(originals) != keys:
        raise ValueError("Incorrect manuscript file inventory.")
    return originals, settings["style"], layout


def select_pdf_engine(preference):
    if preference == "offline":
        return None
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw
        if not hasattr(pdfium.PdfBitmap, "new_native"):
            raise ImportError("Incompatible PDFium API")
        return pdfium
    except (ImportError, OSError):
        if preference == "pdfium":
            raise
        return None


def checked_masters(originals, engine):
    path = CACHE / "masters.json"
    require_hash(path, CACHE_HASH)
    masters = json.loads(read_text(path))
    if set(masters) != PDF_IDS:
        raise ValueError("Invalid PDF master inventory.")
    for code, info in masters.items():
        require_hash(originals[code], info["source_sha256"])
        if engine is None:
            require_hash(CACHE / (code + ".png"), info["master_sha256"])
    return masters

def render_pdf(source, size, pdfium):
    """Rasterize a complete verified single page into an exact pixel rectangle."""
    from contextlib import closing
    from pypdfium2 import raw
    with closing(pdfium.PdfDocument(str(source))) as doc:
        if len(doc) != 1:
            raise ValueError(f"Expected a single page: {source.name}")
        with closing(doc[0]) as page:
            w, h = size
            if page.get_rotation() or abs(w * page.get_height() / page.get_width() - h) > 1.5:
                raise ValueError(f"PDF shape mismatch: {source.name}")
            with closing(pdfium.PdfBitmap.new_native(w, h, raw.FPDFBitmap_BGR)) as bitmap:
                raw.FPDFBitmap_FillRect(bitmap, 0, 0, w, h, 0xFFFFFFFF)
                raw.FPDF_RenderPageBitmap(bitmap, page, 0, 0, w, h, 0, 0)
                with bitmap.to_pil() as image:
                    return image.convert("RGB")


def export_static(code, src, dest, dpi, masters, engine):
    from PIL import Image
    width = WIDTH_MM * dpi / 25.4
    if code in PDF_IDS:
        size = (round(width), round(width * masters[code]["ratio"]))
        if engine is not None:
            with render_pdf(src, size, engine) as image:
                image.save(dest, format="PNG", dpi=(dpi, dpi), compress_level=5)
            return size, "pdfium"
        # These six 900 DPI masters are independently rendered from the exact PDFs
        # above. They are used only on hosts without a compatible PDF renderer.
        src = CACHE / (code + ".png")
        method = "verified_900dpi_master"
    else:
        method = "original_high_resolution_png"
    with Image.open(src) as image:
        if code in PNG_IDS:
            size = (round(width), round(width * image.height / image.width))
        if any(a > b for a, b in zip(size, image.size)):
            raise ValueError(f"Refusing to enlarge the source for {code}")
        if image.mode != "RGB":
            raise ValueError("Expected verified RGB original.")
        with image.resize(size, Image.Resampling.LANCZOS) as out:
            out.save(dest, format="PNG", dpi=(dpi, dpi), compress_level=5)
    return size, method


def redraw(code, spec, panels, reference, style, scratch, dest):
    from figures.research_geroengine_figures_layout import (
        PERFORMANCE, render_performance, render_other,
    )
    stem = scratch / code
    entry = spec["inputs"][code]
    if code in PERFORMANCE:
        inputs = {key: panels / name for key, name in entry.items()}
        drawing = render_performance(code, inputs, ASSETS / "fixed", spec, style, stem)
    else:
        inputs = [panels / name for name in entry]
        drawing = render_other(code, inputs, ASSETS / "fixed", style, stem)
    verify_plate(stem, code, drawing, style)
    # Check normalized geometry, labels, ticks, and original raster placements.
    normalized = json.loads(json.dumps(drawing, allow_nan=False))
    normalized["size_px"] = reference["size_px"]
    if normalized != reference:
        raise ValueError("Layout drift from the checked paper figure: " + code)
    w, h = reference["viewbox"]
    pixels = WIDTH_MM / 25.4 * style["dpi"]
    size = round(pixels), round(pixels * h / w)
    stem.with_suffix(".png").replace(dest)
    return size, "original_panel_redraw"


def check_png(path, dpi, expected):
    from PIL import Image
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode != "RGB" or im.size != expected:
            raise ValueError(f"Unexpected PNG geometry: {path}")
        density = im.info.get("dpi", ())
        if len(density) != 2 or max(abs(value - dpi) for value in density) > 0.013:
            raise ValueError(f"Incorrect PNG density: {path}")
        im.verify()
    with Image.open(path) as im:
        with im.convert("L") as gray:
            low, high = gray.getextrema()
            if high - low < 50:
                raise ValueError(f"Empty or low-contrast image: {path}")
    return tuple(round(value, 5) for value in density)


class DpiExportCommand(ResearchGeroengineBaseCommand):
    def execute(self):
        self.started = time.monotonic()
        self.dpis = densities(self.config.app.dpi_values)
        self.root = Path(self.config.app.dpi_root)
        self.source = self.root / "figures__assemble" / self.config.app.dpi_source_label
        self.panels = self.root / "figures__revision_labels" / self.config.app.dpi_panel_label
        self.output = Path(self.config.output_dir)
        self.audit = self.output / "identifiable_data"
        self.audit.mkdir()
        self.stage = self.output / "_in_progress"
        self.stage.mkdir()
        self.rows, self.active = [], ""
        self.checkpoint("RUNNING")
        try:
            self.spec = checked_spec()
            self.originals, self.style, self.layout = validated_assembly(self.source, self.spec)
            self.inputs = verify_inputs(self.spec, self.panels)
            if self.inputs != json.loads(read_text(self.source / "identifiable_data" / "inputs.json")):
                raise ValueError("The inputs have changed since assembly.")
            self.engine = select_pdf_engine(self.config.app.dpi_backend)
            self.masters = checked_masters(self.originals, self.engine)
            save(self.audit / "inputs.json", {
                "source_run": LABEL, "panel_run": PANELS, "source_records_sha256": SOURCE_HASHES,
                "verified_panel_inputs": len(self.inputs), "masters_sha256": CACHE_HASH,
                "manuscript_sha256": {k: digest(p) for k, p in self.originals.items()},
            })
            save(self.audit / "settings.json", {
                "width_mm": WIDTH_MM, "dpi_values": self.dpis, "style_at_source": self.style,
                "pdf_backend": "pdfium" if self.engine is not None else "offline",
                "code_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob(
                    "research_geroengine_figures_*.py") if p.stem.rsplit("_", 1)[-1] in {
                        "main", "config", "dpi", "sheet", "assembly", "layout", "svgplots"}},
            })
            for dpi in self.dpis:
                self.current_style = dict(self.style, dpi=dpi)
                self.dpi_dir = self.stage / f"dpi_{dpi}"
                self.dpi_dir.mkdir()
                for code, source in self.originals.items():
                    self.active = f"dpi_{dpi}/{code}.png"
                    target = self.stage / self.active
                    if code in self.layout:
                        with TemporaryDirectory(dir=self.output, prefix="_drawing_") as tmp:
                            size, method = redraw(code, self.spec, self.panels, self.layout[code],
                                                  self.current_style, Path(tmp), target)
                    else:
                        size, method = export_static(code, source, target, dpi, self.masters, self.engine)
                    dx, dy = check_png(target, dpi, size)
                    self.rows.append({
                        "figure": code, "dpi": dpi, "width_px": size[0], "height_px": size[1],
                        "dpi_x": dx, "dpi_y": dy, "method": method, "file": "png/" + self.active,
                        "bytes": target.stat().st_size, "sha256": digest(target),
                    })
                    self.checkpoint("RUNNING")
                    print(f"{self.active} | {size[0]} x {size[1]} | {method}", flush=True)
            if ({p.relative_to(self.stage).as_posix() for p in self.stage.rglob("*.png")}
                    != {f"dpi_{d}/{k}.png" for d in self.dpis for k in self.originals}):
                raise ValueError("Incomplete set of exported PNGs.")
            with (self.audit / "images.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            self.bundle = self.output / "png"
            self.stage.rename(self.bundle)
            self.active = ""
            self.checkpoint("PASS")
            return {"status": "PASS", "images": len(self.rows), "directory": str(self.bundle)}
        except Exception as exc:
            self.checkpoint("FAIL", str(exc))
            raise

    def checkpoint(self, status, error=""):
        self.summary = dict(status=status, time_label=self.config.time_label, source_label=LABEL,
                            panel_label=PANELS, dpi_values=self.dpis, width_mm=WIDTH_MM,
                            exported=len(self.rows), expected=20 * len(self.dpis),
                            active=self.active, error=error, training="False", new_predictions="False",
                            elapsed_seconds=round(time.monotonic() - self.started, 3))
        save(self.audit / "summary.json", self.summary)

