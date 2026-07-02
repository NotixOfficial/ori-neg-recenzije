"""
korak 8 - kontrolni eksperiment na SerbMR-2C (samo pozitivno vs negativno).

ovde proveravam koliko isti pipeline radi kad nema neutralne klase. 2C skup
ima samo POSITIVE/NEGATIVE (841/841), pa je problem cisto pos-vs-neg. ako
ovde dobijem osetno vise nego na binarizovanom 3C skupu, to potvrdjuje da je
neutralna klasa (koju u 3C guram u "ne-negativna") glavni izvor tezine.

koristim isti najbolji model kao na 3C (svm, char n-grami 2-6, balanced) i isti
nacin merenja: 5-fold stratified CV, macro F1 / f1_neg / recall_neg.

pokretanje:  python scripts/08_serbmr_2c.py
"""
import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import load_config_cli, set_global_seed, ensure_dirs
from src.data_loader import load_serbmr_binary
from src.preprocessing import preprocess
from src.models import make_pipeline

SCORERS = {
    "f1_macro": "f1_macro",
    "f1_neg": make_scorer(f1_score, pos_label=1, zero_division=0),
    "recall_neg": make_scorer(recall_score, pos_label=1, zero_division=0),
}


def main():
    cfg = load_config_cli()
    set_global_seed(cfg["seed"])
    ensure_dirs(cfg)
    tables = Path(cfg["paths"]["tables_dir"])

    # 2C: NEGATIVE -> 1, POSITIVE -> 0 (nema neutralne klase)
    df = load_serbmr_binary(cfg["paths"]["raw_2c"], cfg["data"]["text_col"],
                            cfg["data"]["label_col"], cfg["data"]["negative_value"])
    # isti "light" tekst kao za char model: bez stopwords-uklanjanja i stema
    opt = cfg["preprocessing"]
    texts = df["text"].map(lambda t: preprocess(
        t, transliterate=opt["transliterate"], lowercase=opt["lowercase"],
        strip_punctuation=opt["strip_punctuation"], remove_stopwords=False, stem=False)).tolist()
    y = df["label"].to_numpy()

    # isti najbolji model kao na 3C
    pipe = make_pipeline("svm", analyzer="char", vec_kind="tfidf", ngram_range=(2, 6),
                         min_df=3, C=0.3, class_weight="balanced", seed=cfg["seed"])
    cv = StratifiedKFold(n_splits=cfg["data"]["cv_folds"], shuffle=True, random_state=cfg["seed"])
    res = cross_validate(pipe, texts, y, cv=cv, scoring=SCORERS, n_jobs=-1)
    f1m = res["test_f1_macro"].mean()
    f1n = res["test_f1_neg"].mean()
    rec = res["test_recall_neg"].mean()

    print(f"SerbMR-2C (pos vs neg, n={len(y)}, 841/841)")
    print(f"  svm char(2-6) balanced -> macro F1={f1m:.4f}  f1_neg={f1n:.4f}  recall_neg={rec:.4f}")

    with open(tables / "serbmr_2c.md", "w", encoding="utf-8") as f:
        f.write("# Kontrolni eksperiment: SerbMR-2C (pos vs neg)\n\n")
        f.write(f"Isti model (svm, char 2-6, balanced) i ista mera (5-fold CV) kao na 3C, "
                f"ali bez neutralne klase. n={len(y)} (841 po klasi).\n\n")
        f.write("| skup | macro F1 | f1_neg | recall_neg |\n|---|---|---|---|\n")
        f.write(f"| SerbMR-2C (pos-vs-neg) | {f1m:.4f} | {f1n:.4f} | {rec:.4f} |\n\n")
        f.write("Poredjenje sa binarizovanim 3C (neg vs pos+neutral, macro F1 ~0.74) pokazuje "
                "koliko neutralna klasa otezava zadatak.\n")
    print(f"Sacuvano: {tables/'serbmr_2c.md'}")


if __name__ == "__main__":
    main()
