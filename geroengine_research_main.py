"""Check the reported tables, or replay 144 primary predictions with the numeric asset ZIP."""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

PRIMARY = Path(__file__).resolve().parent / "GeroEngine-primary"
MANIFEST_SHA256 = "ede3d87f5cd8f38242c720e1d680e13f76a367a0a695f16b93a04258cf47a28e"
ASSET_SHA256 = "ea282bcc21c19b42af5124ee16ecdebb325af65ed210795345dbd2c91cd4ecbe"
ASSET_BYTES = 607783148


def stage_source(stage):
    """Copy only the 19 frozen source files and return the 74 expected numeric members."""
    manifest = (PRIMARY / "manifest.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Wrong primary source manifest. Use a clean copy of this revision.")
    (stage / "manifest.csv").write_bytes(manifest)
    assets = {}
    for row in csv.DictReader(io.StringIO(manifest.decode("utf-8"))):
        name = row["file"]
        if name.startswith(("inputs/", "models/")):
            assets["GeroEngine-primary/" + name] = row
            continue
        src = PRIMARY / name
        if src.resolve(strict=True) != src or src.stat().st_size != int(row["bytes"]):
            raise ValueError("Changed source file: " + name)
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Source checksum failed: " + name)
        dest = stage / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return assets


def stage_assets(path, stage, expected):
    """Only the pinned manifest supplies destination names. Read from one verified archive."""
    if not path.is_file() or path.stat().st_size != ASSET_BYTES:
        raise ValueError("Expected GeroEngine-primary-assets.zip (607,783,148 bytes).")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ASSET_SHA256:
            raise ValueError("Wrong asset checksum. Check the download and repository revision.")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            if len(archive.infolist()) != 74 or set(archive.namelist()) != set(expected):
                raise ValueError("Missing, duplicate or unexpected ZIP members.")
            for name, row in expected.items():
                member = archive.getinfo(name)
                if (member.file_size != int(row["bytes"]) or member.external_attr >> 16 != 0o100644
                        or member.flag_bits & 1 or member.compress_type != zipfile.ZIP_DEFLATED):
                    raise ValueError("Unexpected ZIP member: " + name)
                dest = stage / row["file"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(member) as src, dest.open("xb") as dst:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        digest.update(chunk)
                        dst.write(chunk)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError("Asset checksum failed: " + name)


class PrimaryRun:
    def __init__(self, output, assets):
        self.output = output
        self.assets = assets

    def execute(self):
        # The reader discovers its mode from the staged files. Keep the checkout unchanged.
        with tempfile.TemporaryDirectory(prefix="inputs_", dir=self.output) as tmp:
            stage = Path(tmp)
            expected = stage_source(stage)
            cmd = [sys.executable, "-I", "-B"]
            if self.assets is None:
                cmd.append("-S")
            else:
                stage_assets(self.assets, stage, expected)
            run = subprocess.run(cmd + [str(stage / "geroengine_research_main.py")],
                                 cwd=self.output, stdin=subprocess.DEVNULL, capture_output=True)
            if run.returncode:
                message = run.stderr.decode("utf-8", "replace").strip()
                if "No module named 'numpy'" in message:
                    raise ValueError("NumPy is missing. In the repository on Linux run:\n"
                                     "python3.12 -m venv .venv && . .venv/bin/activate\n"
                                     "python -m pip install -r GeroEngine-primary/requirements.txt\n"
                                     "Then rerun with python and a new output directory.")
                raise ValueError("Primary reader failed. " + message[-450:])

        results = self.output / "replay_results"
        tables = json.loads((results / "table_summary.json").read_bytes())
        mode = "TABLES_ONLY" if self.assets is None else "WITH_ASSETS"
        if tables["mode"] != mode or tables["table_check"] != "PASS":
            raise ValueError("Unexpected table result or execution mode.")
        summary = dict(tables, status="PASS", predictions=0, training=False, full_reproduction="NOT_EVALUATED")
        if self.assets is not None:
            replay = json.loads((results / "replay_summary.json").read_bytes())
            if replay["score_matrices"] != 144 or replay["status"] not in ("MATCH", "REVIEW"):
                raise ValueError("Incomplete primary replay.")
            summary.update(status=replay["status"], predictions=144, assets_sha256=ASSET_SHA256,
                           score_matches=replay["score_matches_matrices"], changed_orders=replay["changed_orders"])
        return summary


ANALYSIS = PRIMARY.parent / "analysis"
APPS = ("gene_selection", "hyperparameter_search", "model_train", "inference",
        "gero_targets", "gero_regulators", "gero_networks", "figures")


def research(args):
    """Forward the native application and action to the analysis entry point."""
    if len(args) < 2 or args[0] not in APPS or not args[1].isidentifier():
        sys.exit("Use --research APP ACTION [options]. Apps: " + ", ".join(APPS))
    app, action = args[:2]
    flags = args[2:]
    if any(s.split("=", 1)[0] in ("--mode", "--mode_main", "--mode_main_joined", "--time_label", "--assets")
           for s in flags):
        sys.exit("Pass just the application options after APP ACTION.")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output_dir", type=Path)
    opts, rest = parser.parse_known_args(flags)
    label = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    output = (opts.output_dir or Path("geroengine_results") / (app + "_" + action + "_" + label)).resolve()
    if not any(s in rest for s in ("--help", "-h")):
        if output.exists() or output.is_relative_to(PRIMARY) or output.is_relative_to(ANALYSIS):
            sys.exit("Choose a new output folder outside analysis/ and GeroEngine-primary/.")
        print("Results:", output, flush=True)
    command = [sys.executable, "-B", "research_geroengine_main.py",
               "--mode_main", repr([app, action]), "--mode", app, "--mode_main_joined", app + "__" + action,
               "--time_label", label, "--output_dir", str(output), *rest]
    return subprocess.run(command, cwd=ANALYSIS).returncode



def main():
    if sys.argv[1:2] == ["--research"]:
        return research(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Research apps: --research APP ACTION [--help]. See analysis/README.md.")
    parser.add_argument("--assets", type=Path, help="GeroEngine-primary-assets.zip for CPU replay")
    parser.add_argument("--output_dir", type=Path, help="New directory, default geroengine_results/<timestamp>")
    args = parser.parse_args()
    output = (args.output_dir or Path("geroengine_results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if output.is_relative_to(PRIMARY.resolve()) or output.exists():
        parser.error("Choose a new output directory outside GeroEngine-primary.")
    try:
        output.mkdir(mode=0o700, parents=True)
        info = output / "identifiable_data"
        info.mkdir()
        print("Results:", output, flush=True)
        try:
            summary = PrimaryRun(output, args.assets).execute()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            summary = dict(status="FAIL", error=str(error))
        with (info / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except OSError as error:
        parser.error(str(error))
    if summary["status"] == "FAIL":
        print(summary["error"], file=sys.stderr)
        return 1
    print(summary["mode"], "| table_check=PASS | predictions =", summary["predictions"], "|", summary["status"])
    return 1 if summary["status"] == "REVIEW" else 0


if __name__ == "__main__":
    sys.exit(main())
