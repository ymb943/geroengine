"""Run the manuscript Figure 6 renderer from the gero_regulators application."""
from __future__ import annotations

from contextlib import contextmanager
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


ASSETS = Path(__file__).resolve().parent
SOURCE_RUN = "2026_11_30_20_39_47"
PUBLICATION_INPUT_SHA256 = {
    "nodes": "20b0b30b095aaa692a8657370b491440d90320b013ac1cf3c8dd3c962d24714f",
    "links": "3d97093a5bce7c2c53687598a70a4b8a4169cbe6b886b1fea765edc3396c7630",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_style_overrides(encoded):
    """Decode the launcher's single CLI string. Existing file-only runs pass an empty value."""
    if not encoded:
        return False, {}
    full_style = encoded.startswith("full.")
    payload = encoded[5:] if full_style else encoded
    try:
        raw = base64.b64decode(payload, altchars=b"-_", validate=True)
        options = json.loads(raw.decode("utf-8"))
        # The JSON reader otherwise accepts NaN and infinities outside the JSON standard.
        json.dumps(options, allow_nan=False)
    except ValueError as exc:
        raise ValueError("figure6_style_overrides must be URL-safe Base64 containing valid UTF-8 JSON") from exc
    if not isinstance(options, dict):
        raise ValueError("figure6_style_overrides must encode a JSON object")
    if full_style and not options:
        raise ValueError("The launcher's full figure style cannot be empty")
    return full_style, options


def resolve_inputs(app_config):
    inputs = {
        "nodes": Path(app_config.figure6_nodes_csv or ASSETS / "geronetwork_fig6_nodes_final.csv"),
        "links": Path(app_config.figure6_links_csv or ASSETS / "geronetwork_fig6_links_final.csv"),
        "style": Path(app_config.figure6_style_json or ASSETS / "figure6_style.json"),
    }
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {key: path.resolve() for key, path in inputs.items()}


@contextmanager
def publication_lock(receipt_dir):
    # The OS releases the lock even if the publishing process exits early.
    if os.name == "nt":
        import msvcrt
        with (receipt_dir / ".publish.lock").open("a+b") as handle:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fd = os.open(receipt_dir, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def output_path(output_dir):
    if not output_dir:
        raise ValueError("Figure rendering requires --output_dir.")
    output = Path(output_dir).resolve()
    if output == ASSETS or ASSETS in output.parents or any(
        part.name == SOURCE_RUN and part.parent.name == "gero_regulators__gene_symbol_control"
        for part in (output, *output.parents)
    ):
        raise ValueError(f"Choose a new run output directory outside the source assets and production run: {output}")
    return output


@contextmanager
def stage_render(inputs, output_dir, *, style_overrides=None, full_style=False):
    from .geronetwork_renderer import _render_with_config, load_config

    output = output_path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".figure6-", dir=output) as temporary:
        staging = Path(temporary)
        before = {key: sha256(path) for key, path in inputs.items()}
        effective = load_config(inputs["style"], style_overrides, full_style=full_style)
        if style_overrides:
            # Save the validated settings before the renderer adds derived font state.
            (staging / "effective_style.json").write_text(
                json.dumps(effective, ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8"
            )
        _render_with_config(inputs["nodes"], inputs["links"], staging, effective)
        files = {ext: staging / f"GeroNetwork_final.{ext}" for ext in ("svg", "pdf", "png")}
        for path in files.values():
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Renderer did not produce {path.name}")
        yield files, before


def publish_results(inputs, rendered, input_hashes, output_dir, time_label, *, style_overrides=None, full_style=False):
    output = Path(output_dir).resolve()
    receipt_dir = output / "identifiable_data"
    records = {}
    for key, path in inputs.items():
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != input_hashes[key]:
            raise ValueError(f"Input changed during rendering: {path}")
        records[key] = {"path": str(path), "sha256": digest}
        if key in PUBLICATION_INPUT_SHA256:
            with io.StringIO(content.decode("utf-8-sig"), newline="") as stream:
                rows = csv.DictReader(stream)
                counts = {}
                for row in rows:
                    cell_type = row["cell_type"]
                    counts[cell_type] = counts.get(cell_type, 0) + 1
            records[key].update({"rows_by_cell_type": counts, "matches_publication_table": digest == PUBLICATION_INPUT_SHA256[key]})
    receipt = {
        "status": "COMPLETED",
        "mode": "gero_regulators__render_geronetworks",
        "time_label": time_label,
        "reference_production_run_time_label": SOURCE_RUN,
        "inputs": records,
        "outputs": {key: {"path": str(output / path.name), "bytes": path.stat().st_size, "sha256": sha256(path)}
                    for key, path in rendered.items()},
    }
    from .geronetwork_png import read_png_metadata
    png = receipt["outputs"]["png"]
    png.update(read_png_metadata(rendered["png"]))
    source_format = "svg" if png["backend"] == "Matplotlib Agg" else "pdf"
    png["raster_source_format"] = source_format
    png["raster_source_sha256"] = receipt["outputs"][source_format]["sha256"]
    if style_overrides:
        effective_file = rendered["svg"].parent / "effective_style.json"
        effective = json.loads(effective_file.read_text(encoding="utf-8"))
        # A full request already supplies the entire style. Store it once when
        # the renderer's numeric normalization leaves those settings equivalent.
        settings = {"mode": "full" if full_style else "merge", "effective": effective}
        if not full_style or style_overrides != effective:
            settings["overrides"] = style_overrides
        canonical = json.dumps(settings, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        receipt["launcher_style"] = json.loads(canonical)
        receipt["launcher_style"]["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    staged_receipt = rendered["svg"].parent / "identifiable_data.json"
    staged_receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files = [(path, output / path.name) for path in rendered.values()]
    files.append((staged_receipt, receipt_dir / staged_receipt.name))
    # Check before creating any metadata in an existing, unrelated run.
    def verify_existing():
        for source, target in files:
            if target.exists() and sha256(source) != sha256(target):
                raise FileExistsError(f"Output already exists with different content: {target}")
    verify_existing()
    receipt_dir.mkdir(exist_ok=True)
    with publication_lock(receipt_dir):
        # Validate every existing member before installing anything. A replay can
        # complete an interrupted publication. The complete receipt is installed last.
        verify_existing()
        for source, target in files:
            if not target.exists():
                os.replace(source, target)
    print("Rendered " + ", ".join(item["path"] for item in receipt["outputs"].values()))
    print(f"Run receipt: {files[-1][1]}")
    return receipt
