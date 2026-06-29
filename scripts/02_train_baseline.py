"""
korak 2 - baseline matrica.

prolazim kroz sve kombinacije: modeli {nb, logreg, svm} x vektorizer {bow, tfidf}
x n-gram {(1,1),(1,2)} x stemming {off, on}, to je 24 konfiguracije.
za svaku radim 5-fold stratifikovani CV na trening skupu (macro F1, F1 neg,
recall neg). dodajem i naivne baseline (random, majority, TextBlob) da imam s
cim da poredim.

izlaz ide u results/tables/baseline.csv i baseline_summary.md (sortirano po macro F1).
test skup ovde ne diram - cuvam ga za kasnije.

pokretanje:  python scripts/02_train_baseline.py
"""
import _bootstrap  # noqa: F401
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import load_config_cli, set_global_seed, ensure_dirs
from src.models import make_pipeline
from src.baselines import make_dummy, textblob_predict, textblob_available

SCORERS = {
    "f1_macro": "f1_macro",
    "f1_neg": make_scorer(f1_score, pos_label=1, zero_division=0),
    "recall_neg": make_scorer(recall_score, pos_label=1, zero_division=0),
}


def cv_eval(pipeline, X, y, cv):
    res = cross_validate(pipeline, X, y, cv=cv, scoring=SCORERS, n_jobs=-1)
    return {m: (res[f"test_{m}"].mean(), res[f"test_{m}"].std()) for m in SCORERS}


def main():
    cfg = load_config_cli()
    set_global_seed(cfg["seed"])
    ensure_dirs(cfg)

    train = pd.read_csv(cfg["paths"]["processed_dir"] + "/train.csv")
    # pandas 3.0 vrati PyArrow stringove, a sklearn-u treba obicna lista/objekat
    for col in ("clean", "clean_stem", "text", "text_light"):
        train[col] = train[col].fillna("").astype(str)
    y = train["label"].to_numpy()
    clean_list = train["clean"].tolist()
    clean_stem_list = train["clean_stem"].tolist()
    text_list = train["text"].tolist()
    light_list = train["text_light"].tolist()
    cv = StratifiedKFold(n_splits=cfg["data"]["cv_folds"], shuffle=True,
                         random_state=cfg["seed"])

    rows = []

    # --- naivni baseline (donja granica za poredjenje) ---
    for strat, name in [("uniform", "random"), ("most_frequent", "majority")]:
        r = cv_eval(make_dummy(strat, cfg["seed"]), clean_list, y, cv)
        rows.append(dict(model=f"dummy_{name}", vec="-", ngram="-", stem="-",
                         **{k: v[0] for k, v in r.items()}))
        print(f"[baseline] dummy_{name:9s} macroF1={r['f1_macro'][0]:.4f} recall_neg={r['recall_neg'][0]:.4f}")

    # TextBlob baseline; to je alat za engleski pa na srpskom ocekujem da bude slab
    if textblob_available():
        pred = textblob_predict(text_list)
        if pred is not None:
            rows.append(dict(model="textblob", vec="-", ngram="-", stem="-",
                             f1_macro=f1_score(y, pred, average="macro", zero_division=0),
                             f1_neg=f1_score(y, pred, pos_label=1, zero_division=0),
                             recall_neg=recall_score(y, pred, pos_label=1, zero_division=0)))
            print(f"[baseline] textblob       macroF1={rows[-1]['f1_macro']:.4f}")
    else:
        print("[baseline] textblob nije instaliran - preskoceno (opciono)")

    # --- 24 klasicne konfiguracije ---
    models = ["nb", "logreg", "svm"]
    vecs = ["bow", "tfidf"]
    ngrams = [(1, 1), (1, 2)]
    stems = [False, True]

    for model, vec, ngram, stem in itertools.product(models, vecs, ngrams, stems):
        X = clean_stem_list if stem else clean_list
        pipe = make_pipeline(model, vec_kind=vec, ngram_range=ngram, seed=cfg["seed"])
        r = cv_eval(pipe, X, y, cv)
        rows.append(dict(model=model, vec=vec, ngram=f"{ngram[0]}-{ngram[1]}",
                         stem="on" if stem else "off",
                         **{k: v[0] for k, v in r.items()},
                         f1_macro_std=r["f1_macro"][1]))
        print(f"[cfg] {model:6s} {vec:5s} ng={ngram[0]}-{ngram[1]} stem={'on ' if stem else 'off'} "
              f"-> macroF1={r['f1_macro'][0]:.4f}±{r['f1_macro'][1]:.3f}  "
              f"F1neg={r['f1_neg'][0]:.4f}  recallNeg={r['recall_neg'][0]:.4f}")

    # --- reprezentacije preko karaktera ---
    # char n-grami sami pohvataju bogatu morfologiju srpskog. rade na text_light
    # (stopwords zadrzane). class_weight='balanced' da bih digao recall na neg klasi.
    char_cfgs = [
        ("svm", dict(analyzer="char", vec_kind="tfidf", ngram_range=(2, 6), min_df=3, C=0.5, class_weight="balanced")),
        ("logreg", dict(analyzer="char", vec_kind="tfidf", ngram_range=(2, 6), min_df=3, C=2.0, class_weight="balanced")),
        ("svm", dict(union=True, C=0.3, class_weight="balanced")),
    ]
    for model, kw in char_cfgs:
        rep = "char(2-6)" if kw.get("analyzer") == "char" else "word+char"
        pipe = make_pipeline(model, seed=cfg["seed"], **kw)
        r = cv_eval(pipe, light_list, y, cv)
        rows.append(dict(model=model, vec=rep, ngram="char/union", stem="off",
                         **{k: v[0] for k, v in r.items()}, f1_macro_std=r["f1_macro"][1]))
        flag = " <== >=0.75" if r["f1_macro"][0] >= 0.75 else ""
        print(f"[rep] {model:6s} {rep:10s} bal -> macroF1={r['f1_macro'][0]:.4f}±{r['f1_macro'][1]:.3f}  "
              f"F1neg={r['f1_neg'][0]:.4f}  recallNeg={r['recall_neg'][0]:.4f}{flag}")

    # --- rucno pravljene osobine (opciono): broj reci + prosecna duzina ---
    for add in (False, True):
        pipe = make_pipeline("logreg", vec_kind="tfidf", ngram_range=(1, 2),
                             add_handcrafted=add, class_weight="balanced", seed=cfg["seed"])
        r = cv_eval(pipe, clean_list, y, cv)
        rows.append(dict(model="logreg", vec="tfidf+hand" if add else "tfidf",
                         ngram="1-2", stem="off (handcrafted)" if add else "off",
                         **{k: v[0] for k, v in r.items()}, f1_macro_std=r["f1_macro"][1]))
        print(f"[hand] logreg tfidf 1-2 handcrafted={'on ' if add else 'off'} "
              f"-> macroF1={r['f1_macro'][0]:.4f}  F1neg={r['f1_neg'][0]:.4f}")

    df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    tables = Path(cfg["paths"]["tables_dir"])
    df.to_csv(tables / "baseline.csv", index=False)

    with open(tables / "baseline_summary.md", "w", encoding="utf-8") as f:
        f.write("# Baseline rezultati (5-fold CV na trening skupu)\n\n")
        f.write("Negativna klasa = 1. Sortirano po macro F1.\n\n")
        f.write(df.round(4).to_markdown(index=False))
        f.write("\n\n**Cilj:** macro F1 >= 0.75. ")
        # izbacim dummy/textblob da naivni baseline ne bude prijavljen kao najbolji
        best = df[df["model"].isin(models)].iloc[0]
        f.write(f"Najbolja konfiguracija: **{best['model']} / {best['vec']} / "
                f"ng={best['ngram']} / stem={best['stem']}** -> macro F1 = {best['f1_macro']:.4f}.\n")

    print("\nNajbolje 3 konfiguracije:")
    print(df.head(3).to_string(index=False))
    print(f"\nSačuvano: {tables/'baseline.csv'}, baseline_summary.md")


if __name__ == "__main__":
    main()
