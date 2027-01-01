from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import research_geroengine_io

@dataclass
class ResearchGeroengineConfig:
    # Root routing: [application, optional action]
    mode_main: list[str] = field(default_factory=list)
    mode: str = ""
    mode_main_joined: str = ""
    mode_run: list[str] = field(default_factory=list)
    mode_run_joined: str = ""
    output_dir: str = ""
    time_label: str = ""

    # Per-app sub config: app_name = mode_main[0], app = the app's own config
    # dataclass (e.g. ResearchGeroengineGeneSelectionConfig). App arguments are
    # NOT flat fields here anymore; each app owns its config dataclass in
    # {app_name}/research_geroengine_{app_name}_config.py.
    app_name: str = ""
    app: Any = None

    def __getattr__(self, name: str):
        # Legacy bridge for old flat-style access:
        # config.gene_selection__variance_cutoff -> config.app.variance_cutoff
        # (__getattr__ is only called when normal attribute lookup fails.)
        app_name = self.__dict__.get("app_name", "")
        app_config = self.__dict__.get("app", None)
        prefix = f"{app_name}__"
        if app_config is not None and app_name and name.startswith(prefix):
            return getattr(app_config, name[len(prefix):])
        raise AttributeError(name)

class ResearchGeroengineBaseCommand(ABC):

    def __init__(self, config: ResearchGeroengineConfig):
        self.config = config

        # os.makedirs("") raises FileNotFoundError -> only create when set
        if self.config.output_dir and not os.path.exists(self.config.output_dir):
            os.makedirs(self.config.output_dir)

    # Shared file readers.
    def load_txt(self, path_txt):
        return research_geroengine_io.load_txt(path_txt)

    def load_json(self, path_json):
        return research_geroengine_io.load_json(path_json)

    def load_csv_by_pandas(self, path_csv):
        return research_geroengine_io.load_csv_by_pandas(path_csv)

    @abstractmethod
    def execute(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError
