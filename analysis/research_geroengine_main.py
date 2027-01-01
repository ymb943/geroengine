from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import sys
import traceback
from pathlib import Path
from typing import Any

# The project root must be importable regardless of the current working
# directory (running from a parent folder, an IDE, a debugger, ...).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_geroengine_base import ResearchGeroengineConfig

# ================================================================================
# App discovery by naming convention.
#
# Adding a NEW APP requires NO edits in this file. Create by convention:
#   {app_name}/research_geroengine_{app_name}_config.py -> class ResearchGeroengine{CamelApp}Config
#   {app_name}/research_geroengine_{app_name}_main.py   -> class ResearchGeroengine{CamelApp}Main
#
# Adding a NEW ARGUMENT to an app requires ONE edit: add one string field to
# the app's config dataclass. The CLI flag --{app_name}__{field_name} is
# auto-generated from the dataclass fields below.

def to_camel(app_name: str) -> str:
    return "".join(part.capitalize() for part in app_name.split("_"))

def load_app_config_class(app_name: str) -> Any:
    module_name = f"{app_name}.research_geroengine_{app_name}_config"
    class_name = f"ResearchGeroengine{to_camel(app_name)}Config"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        print(f"WARNING: {module_name} not found. Running without app-specific arguments.")
        return None
    return getattr(module, class_name)

def load_app_main_class(app_name: str) -> Any:
    module_name = f"{app_name}.research_geroengine_{app_name}_main"
    class_name = f"ResearchGeroengine{to_camel(app_name)}Main"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise ValueError(
            f"Unknown mode_main[0]={app_name!r}: could not import {module_name} ({error}). "
            "Create the app folder following the naming convention."
        ) from error
    return getattr(module, class_name)

# ================================================================================
# Argument parsing (all CLI values are strings; lists are string literals)

def parse_mode_main(argv: list[str] | None) -> list[str]:
    # allow_abbrev=False: without it, argparse would treat "--mode" as an
    # abbreviation of "--mode_main" during parse_known_args.
    pre_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre_parser.add_argument("--mode_main", required=True)   # e.g. "['gene_selection', 'select_hvg']"
    pre_args, _ = pre_parser.parse_known_args(argv)
    return ast.literal_eval(pre_args.mode_main)

def build_parser(app_name: str, app_config_class: Any) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)

    # Common arguments. Defaults come from the root config dataclass so the
    # dataclass stays the single source of truth for default values.
    defaults = ResearchGeroengineConfig()
    parser.add_argument("--mode_main", required=True)   # e.g. "['gene_selection', 'select_hvg']"
    parser.add_argument("--mode", default=defaults.mode)
    parser.add_argument("--mode_main_joined", default=defaults.mode_main_joined)
    parser.add_argument("--mode_run", default="['']")
    parser.add_argument("--mode_run_joined", default=defaults.mode_run_joined)
    parser.add_argument("--output_dir", default=defaults.output_dir)
    parser.add_argument("--time_label", default=defaults.time_label)

    # App arguments auto-generated from the app config dataclass:
    # field "variance_cutoff" of app "gene_selection" -> --gene_selection__variance_cutoff
    if app_config_class is not None:
        for field_info in dataclasses.fields(app_config_class):
            parser.add_argument(
                f"--{app_name}__{field_info.name}",
                dest=f"app__{field_info.name}",
                default=field_info.default,
            )

    return parser

def build_config(args: argparse.Namespace, app_name: str, app_config_class: Any) -> ResearchGeroengineConfig:

    config = ResearchGeroengineConfig(
        mode_main=ast.literal_eval(args.mode_main),
        mode=args.mode,
        mode_main_joined=args.mode_main_joined,
        mode_run=ast.literal_eval(args.mode_run),
        mode_run_joined=args.mode_run_joined,
        output_dir=args.output_dir,
        time_label=args.time_label,
        app_name=app_name,
    )

    # Attach the per-app sub config dataclass. Values stay strings here;
    # numbers are converted with int()/float() inside each app's base code,
    # and "True"/"False" are compared as strings.
    if app_config_class is not None:
        app_kwargs = {
            field_info.name: getattr(args, f"app__{field_info.name}")
            for field_info in dataclasses.fields(app_config_class)
        }
        config.app = app_config_class(**app_kwargs)

    return config

# ================================================================================

def print_results(result: Any) -> None:
    if not isinstance(result, dict) or not result:
        return

    print("\n--- Results ---")
    for key, value in result.items():
        print(f"{key}: {value}")


def main(argv: list[str] | None = None) -> int:
    mode_main = parse_mode_main(argv)
    app_name = mode_main[0]

    app_config_class = load_app_config_class(app_name)
    parser = build_parser(app_name, app_config_class)

    if app_config_class is None:
        args, unknown_args = parser.parse_known_args(argv)
        if unknown_args:
            print(f"WARNING: ignored unknown arguments: {unknown_args}")
    else:
        args = parser.parse_args(argv)

    config = build_config(args, app_name, app_config_class)

    print("\n--- Starting Task ---")
    print(f"mode_main       : {config.mode_main}")
    print(f"Output dir : {config.output_dir or '(automatic)'}")
    print("=" * 31)

    try:
        result = load_app_main_class(app_name)(config).execute()
    except (OSError, KeyError, ValueError):
        traceback.print_exc()
        return 1

    print_results(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
