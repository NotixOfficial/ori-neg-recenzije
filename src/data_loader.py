"""
učitavanje i priprema podataka.

primarni skup je SerbMR-3C (recenzije filmova na srpskom).
preuzima se sa: https://vukbatanovic.github.io/SerbMR/

oko veličine skupa: balansirana 3C verzija koju skidam sa repo-a ima 2523
recenzije (841 po klasi: POSITIVE / NEUTRAL / NEGATIVE). negde se pominje i
veći broj (~3490) ali to je nebalansiran sirovi skup, ja koristim ovaj
balansirani i taj broj svuda navodim.

binarizacija (ono sto nas zanima):
  NEGATIVE              -> 1  (negativna)
  POSITIVE / NEUTRAL    -> 0  (ne-negativna)
posle ovoga ispadne 841 negativnih (33.3%) i 1682 ne-negativnih (66.7%),
dakle otprilike trećina negativnih.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# linkovi na zvanicni SerbMR release
_SERBMR_URLS = {
    "raw_3c": "https://github.com/vukbatanovic/SerbMR/releases/download/v1.0/SerbMR-3C.csv",
    "raw_2c": "https://github.com/vukbatanovic/SerbMR/releases/download/v1.0/SerbMR-2C.csv",
}


def download_serbmr(cfg: dict) -> None:
    """skida SerbMR-3C/2C ako ih nemam lokalno (sirovi podaci su u .gitignore)."""
    for key, url in _SERBMR_URLS.items():
        dest = Path(cfg["paths"][key])
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  Preuzimam {dest.name} sa repo...")
        urllib.request.urlretrieve(url, dest)


def load_serbmr_binary(csv_path: str, text_col: str, label_col: str,
                       negative_value: str = "NEGATIVE") -> pd.DataFrame:
    """ucitava SerbMR CSV i pretvara labelu u binarnu (1 = negativna, 0 = ostalo).

    vraca DataFrame sa kolonama: text, label, orig_label.
    """
    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Očekivane kolone '{text_col}' i '{label_col}', nađene: {list(df.columns)}"
        )
    out = pd.DataFrame({
        "text": df[text_col].astype(str),
        "orig_label": df[label_col].astype(str).str.strip().str.upper(),
    })
    out["label"] = (out["orig_label"] == negative_value.upper()).astype(int)
    out = out.dropna(subset=["text"]).reset_index(drop=True)
    return out


def make_split(df: pd.DataFrame, test_size: float, seed: int):
    """stratifikovani 80/20 split po binarnoj labeli, vraca (train_df, test_df)."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_or_make_split(cfg: dict, force: bool = False):
    """vraca kesirani (train, test) split, ako ga nema napravi ga i sacuva.

    bitno mi je da je test skup isti kroz sve faze - tako ne mogu slucajno da
    'stimujem' model na test skupu.
    """
    processed = Path(cfg["paths"]["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)
    train_p = processed / "train.csv"
    test_p = processed / "test.csv"

    if train_p.exists() and test_p.exists() and not force:
        return pd.read_csv(train_p), pd.read_csv(test_p)

    df = load_serbmr_binary(
        cfg["paths"]["raw_3c"], cfg["data"]["text_col"],
        cfg["data"]["label_col"], cfg["data"]["negative_value"],
    )
    train_df, test_df = make_split(df, cfg["data"]["test_size"], cfg["seed"])
    train_df.to_csv(train_p, index=False)
    test_df.to_csv(test_p, index=False)
    return train_df, test_df


def load_secondary(csv_path: str) -> pd.DataFrame | None:
    """ucitava sekundarni skup (recenzije proizvoda), kolone: text,label[,...].

    vraca None ako fajl ne postoji (da run ne pukne ako skupa nema).
    """
    p = Path(csv_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Sekundarni skup mora imati kolone 'text' i 'label'; nađeno: {list(df.columns)}")
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df
