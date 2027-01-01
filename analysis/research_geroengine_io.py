from __future__ import annotations

# ================================================================================
# research_geroengine_io.py
# File IO utilities shared by all apps. Free functions on purpose: importable
# from anywhere (commands, scripts, notebooks) without needing a Command
# instance. ResearchGeroengineBaseCommand exposes thin method delegations for
# backward compatibility.

import json


def load_txt(path_txt):
    txt_file = open(path_txt, 'r')
    read_lines = txt_file.readlines()
    txt_file.close()
    return "".join(read_lines)

def load_json(path_json):
    with open(path_json, encoding='utf-8', errors='ignore') as data_json:
        loaded_json = json.load(data_json, strict=False)
    return loaded_json

def load_csv_by_pandas(path_csv):
    import pandas as pd
    return pd.read_csv(path_csv, encoding='utf-8')
