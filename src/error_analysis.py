"""
gledamo sta je model naucio i gde gresi.

  - top_coefficients:        reci/n-grami sa najvecom tezinom po klasi (LogReg/SVM).
  - most_confident_errors:   30 najsigurnijih pogresnih predikcija.
  - error_quadrants:         primere delim na 4 kvadranta, klasican vs LLM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def top_coefficients(pipeline, n: int = 20) -> pd.DataFrame:
    """vraca n najjacih koeficijenata na obe strane (ka neg klasi i ka ne-neg).

    radi samo za linearne modele (LogReg/LinearSVC) sa jednim vektorizatorom.
    """
    vec = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame()
    try:
        names = np.asarray(vec.get_feature_names_out())
    except Exception:
        return pd.DataFrame()  # kod FeatureUnion/char imena znaju da zezaju
    coefs = clf.coef_.ravel()
    if len(coefs) != len(names):
        return pd.DataFrame()
    order = np.argsort(coefs)
    neg_top = [(names[i], float(coefs[i])) for i in order[-n:][::-1]]   # vuku ka klasi 1 (neg)
    pos_top = [(names[i], float(coefs[i])) for i in order[:n]]          # vuku ka klasi 0 (ne-neg)
    m = max(len(neg_top), len(pos_top))
    rows = []
    for k in range(m):
        nw, nc = neg_top[k] if k < len(neg_top) else ("", np.nan)
        pw, pc = pos_top[k] if k < len(pos_top) else ("", np.nan)
        rows.append({"rang": k + 1, "negativna_rec": nw, "neg_koef": nc,
                     "nenegativna_rec": pw, "nenneg_koef": pc})
    return pd.DataFrame(rows)


def most_confident_errors(texts, y_true, y_pred, y_score, n: int = 30) -> pd.DataFrame:
    """30 najsigurnijih gresaka: promasaji poredjani po |skoru|, tj. po tome koliko je model bio siguran."""
    texts = list(texts)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score = np.asarray(y_score, dtype=float)
    wrong = np.where(y_true != y_pred)[0]
    # koliko je siguran merim kao udaljenost skora od neutralne tacke
    pivot = 0.5 if (y_score.min() >= 0 and y_score.max() <= 1) else 0.0
    conf = np.abs(y_score - pivot)
    wrong_sorted = wrong[np.argsort(conf[wrong])[::-1]][:n]
    rows = []
    for i in wrong_sorted:
        rows.append({
            "stvarno": int(y_true[i]), "predvideno": int(y_pred[i]),
            "skor": float(y_score[i]),
            "tip_greske": "lazni_alarm(FP)" if y_pred[i] == 1 else "propusteno(FN)",
            "tekst": str(texts[i])[:300],
        })
    return pd.DataFrame(rows)


def error_quadrants(texts, y_true, pred_classic, pred_llm, n_per: int = 20) -> dict:
    """po n primera iz svaka 4 kvadranta poredjenja klasican vs LLM."""
    texts = list(texts)
    y_true = np.asarray(y_true)
    c_ok = np.asarray(pred_classic) == y_true
    l_ok = np.asarray(pred_llm) == y_true
    masks = {
        "klasican_tacan_LLM_ne": c_ok & ~l_ok,
        "LLM_tacan_klasican_ne": ~c_ok & l_ok,
        "oba_tacna": c_ok & l_ok,
        "oba_pogresna": ~c_ok & ~l_ok,
    }
    out = {}
    for name, mask in masks.items():
        idx = np.where(mask)[0][:n_per]
        out[name] = pd.DataFrame({
            "stvarno": y_true[idx],
            "klasican": np.asarray(pred_classic)[idx],
            "llm": np.asarray(pred_llm)[idx],
            "tekst": [str(texts[i])[:200] for i in idx],
        })
    return out
