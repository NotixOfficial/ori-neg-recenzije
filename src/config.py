"""
ucitavanje glavnog config-a (config.yaml) i par globalnih konstanti.

sve skripte zovu load_config() da bi se sve podesavalo sa jednog mesta -
tako je lakse da run bude reproducibilan.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# koren projekta je roditelj foldera src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """ucitava config.yaml i relativne putanje pretvara u apsolutne (od korena projekta)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # sve sto je pod 'paths' prebacujem u apsolutne putanje
    cfg["paths"] = {k: str((PROJECT_ROOT / v)) for k, v in cfg["paths"].items()}
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def load_config_cli(argv=None) -> dict[str, Any]:
    """isto kao load_config, ali pokupi --config <putanja> sa komandne linije.
    ostale argumente skripte (npr. --provider) ignorise, pa moze da se kombinuje."""
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config", default=None)
    args, _ = ap.parse_known_args(argv)
    return load_config(args.config)


def set_global_seed(seed: int) -> None:
    """fiksira sve izvore slucajnosti da bi run bio ponovljiv."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """pravi izlazne foldere ako ih nema."""
    for key in ("processed_dir", "results_dir", "models_dir", "figures_dir",
                "tables_dir", "llm_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
