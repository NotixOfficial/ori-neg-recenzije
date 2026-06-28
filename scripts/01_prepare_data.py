"""
korak 1 - priprema podataka.

  - ucitam SerbMR-3C i svedem na dve klase (negativno=1, sve ostalo=0).
  - stratifikovani 80/20 split, kesiram ga u data/processed/ da ne radim svaki put.
  - dodam vec pretprocesirane kolone: clean (bez stema) i clean_stem (sa stemom).
    cuvam ih unapred i zbog A/B poredjenja i zbog brzine - ovako se tekst ne
    procesira ponovo u svakom CV foldu.

pokretanje:  python scripts/01_prepare_data.py
"""
import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd

from src.config import load_config_cli, set_global_seed, ensure_dirs
from src.data_loader import get_or_make_split, download_serbmr
from src.preprocessing import preprocess


def _add_clean(df: pd.DataFrame, opts: dict) -> pd.DataFrame:
    base = {k: opts[k] for k in ("transliterate", "lowercase",
                                 "strip_punctuation", "remove_stopwords")}
    df = df.copy()
    # za rec-n-grame izbacujem stopwords
    df["clean"] = df["text"].map(lambda t: preprocess(t, stem=False, **base))
    df["clean_stem"] = df["text"].map(lambda t: preprocess(t, stem=True, **base))
    # za char-n-grame pravim laksu verziju: transliteracija + lowercase + bez
    # interpunkcije, ali stopwords ostaju (char_wb tako uhvati morfologiju iz cele reci).
    df["text_light"] = df["text"].map(lambda t: preprocess(
        t, transliterate=opts["transliterate"], lowercase=opts["lowercase"],
        strip_punctuation=opts["strip_punctuation"],
        remove_stopwords=False, stem=False))
    return df


def main():
    cfg = load_config_cli()
    set_global_seed(cfg["seed"])
    ensure_dirs(cfg)

    download_serbmr(cfg)  # skine SerbMR ako ga jos nema
    train_df, test_df = get_or_make_split(cfg, force=True)
    opts = cfg["preprocessing"]
    train_df = _add_clean(train_df, opts)
    test_df = _add_clean(test_df, opts)

    processed = Path(cfg["paths"]["processed_dir"])
    train_df.to_csv(processed / "train.csv", index=False)
    test_df.to_csv(processed / "test.csv", index=False)

    print(f"Trening: {len(train_df)}  | Test: {len(test_df)}")
    print("Raspodela (trening):")
    print(train_df["label"].value_counts().rename({0: "ne-neg (0)", 1: "neg (1)"}))
    print("Raspodela (test):")
    print(test_df["label"].value_counts().rename({0: "ne-neg (0)", 1: "neg (1)"}))
    neg_share = train_df["label"].mean()
    print(f"Udeo negativnih (trening): {neg_share:.3f}")
    print("Primer clean:", train_df["clean"].iloc[0][:120])
    print("Sačuvano u", processed)


if __name__ == "__main__":
    main()
