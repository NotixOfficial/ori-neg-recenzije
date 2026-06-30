"""
korak 3 - tuning, finalna evaluacija i interpretacija.

ukratko sta ovde radim:
  1. GridSearchCV (5-fold, f1_macro) za:
       - rec-modele {nb, logreg, svm}, ulaz je clean_stem
       - char-modele {svm, logreg}, ulaz je text_light (hvata morfologiju)
     vrtim alpha (NB), C (LogReg/SVM), min_df/max_df/ngram za vektorizer,
     i class_weight da podignem recall negativne klase.
  2. svaki najbolji se jednom evaluira na hold-out test skupu.
  3. biram najbolji ukupno, prag biram na CV a ne na testu, pa serijalizujem
     model (sa ugradjenim pretprocesiranjem) za demo i domain-transfer.
  4. interpretacija: top koeficijenti rec-modela i 30 najsigurnijih gresaka.
  5. paired t-test izmedju dva najbolja klasicna modela.

izlaz: results/tables/{gridsearch_*,final_test_metrics,worst_errors,top_words}.* ,
       results/figures/{confusion,roc,pr}_best.png, results/models/best_model.joblib

pokretanje:  python scripts/03_tune.py
"""
import _bootstrap  # noqa: F401
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, make_scorer, recall_score

from src.config import load_config_cli, set_global_seed, ensure_dirs
from src.models import make_pipeline
from src.preprocessing import TextPreprocessor
from src.evaluation import (evaluate, get_scores, format_metrics, plot_confusion,
                            plot_roc, plot_pr, best_threshold_for_recall)
from src.error_analysis import top_coefficients, most_confident_errors
from src.stats_tests import paired_ttest_cv, bootstrap_ci

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore")

SCORING = {"f1_macro": "f1_macro",
           "recall_neg": make_scorer(recall_score, pos_label=1, zero_division=0)}


def _plot_top_words(tc, out_path, model_name):
    """bar chart najjacih reci po klasi, crta se preko seaborn-a."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    neg = tc[["negativna_rec", "neg_koef"]].rename(
        columns={"negativna_rec": "rec", "neg_koef": "koef"}).assign(klasa="negativna (1)")
    pos = tc[["nenegativna_rec", "nenneg_koef"]].rename(
        columns={"nenegativna_rec": "rec", "nenneg_koef": "koef"}).assign(klasa="ne-negativna (0)")
    data = pd.concat([neg, pos]).dropna(subset=["rec"])
    data = data[data["rec"].astype(str).str.len() > 0]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    boje = {"negativna (1)": "#c0392b", "ne-negativna (0)": "#27ae60"}  # crveno = negativno
    for ax, (klasa, sub) in zip(axes, data.groupby("klasa")):
        color = boje.get(klasa, "#555555")
        sub = sub.reindex(sub["koef"].abs().sort_values(ascending=False).index).head(15)
        sns.barplot(data=sub, y="rec", x="koef", ax=ax, color=color)
        ax.set_title(klasa)
        ax.set_xlabel("koeficijent")
        ax.set_ylabel("")
    fig.suptitle(f"Najjače reči po klasi - {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_grid(base, grid, X, y, cv):
    gs = GridSearchCV(base, grid, scoring=SCORING, refit="f1_macro",
                      cv=cv, n_jobs=-1, return_train_score=False)
    gs.fit(X, y)
    return gs


def fold_scores(gs):
    """f1_macro po foldu za najbolji param set, treba mi za paired t-test."""
    bi = gs.best_index_
    return np.array([gs.cv_results_[f"split{k}_test_f1_macro"][bi]
                     for k in range(gs.cv.get_n_splits())])


def main():
    cfg = load_config_cli()
    set_global_seed(cfg["seed"])
    ensure_dirs(cfg)
    seed = cfg["seed"]
    tables = Path(cfg["paths"]["tables_dir"])
    figs = Path(cfg["paths"]["figures_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])

    train = pd.read_csv(cfg["paths"]["processed_dir"] + "/train.csv")
    test = pd.read_csv(cfg["paths"]["processed_dir"] + "/test.csv")
    for col in ("clean", "clean_stem", "text", "text_light"):
        train[col] = train[col].fillna("").astype(str)
        test[col] = test[col].fillna("").astype(str)
    y_tr = train["label"].to_numpy()
    y_te = test["label"].to_numpy()
    cv = StratifiedKFold(n_splits=cfg["data"]["cv_folds"], shuffle=True, random_state=seed)

    # ---- grid-ovi: model -> (X kolona, base pipeline, param grid) ----
    Xw_tr, Xw_te = train["clean_stem"].tolist(), test["clean_stem"].tolist()
    Xc_tr, Xc_te = train["text_light"].tolist(), test["text_light"].tolist()

    experiments = {
        "nb_word": ("clean_stem", Xw_tr, Xw_te,
                    make_pipeline("nb", vec_kind="bow", analyzer="word"),
                    {"features__ngram_range": [(1, 1), (1, 2)],
                     "features__min_df": [1, 2, 5],
                     "clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "logreg_word": ("clean_stem", Xw_tr, Xw_te,
                        make_pipeline("logreg", vec_kind="tfidf", analyzer="word"),
                        {"features__ngram_range": [(1, 1), (1, 2)],
                         "features__min_df": [2, 5],
                         "features__max_df": [0.9, 1.0],
                         "clf__C": [0.01, 0.1, 1, 10],            # stavio i 0.01 da probam jaku regularizaciju
                         "clf__class_weight": [None, "balanced", {0: 1, 1: 2}]}),  # rucne tezine kao treca opcija
        "svm_word": ("clean_stem", Xw_tr, Xw_te,
                     make_pipeline("svm", vec_kind="tfidf", analyzer="word"),
                     {"features__ngram_range": [(1, 1), (1, 2)],
                      "features__min_df": [2, 5],
                      "features__max_df": [0.9, 1.0],
                      "clf__C": [0.01, 0.1, 1, 10],
                      "clf__class_weight": [None, "balanced", {0: 1, 1: 2}]}),
        "svm_char": ("text_light", Xc_tr, Xc_te,
                     make_pipeline("svm", vec_kind="tfidf", analyzer="char"),
                     {"features__ngram_range": [(2, 5), (2, 6)],
                      "features__min_df": [2, 3],
                      "clf__C": [0.3, 0.5, 1.0],
                      "clf__class_weight": ["balanced"]}),
        "logreg_char": ("text_light", Xc_tr, Xc_te,
                        make_pipeline("logreg", vec_kind="tfidf", analyzer="char"),
                        {"features__ngram_range": [(2, 6)],
                         "features__min_df": [2, 3],
                         "clf__C": [1.0, 2.0, 3.0],
                         "clf__class_weight": ["balanced"]}),
    }

    results = {}
    summary_rows = []
    for name, (col, Xtr, Xte, base, grid) in experiments.items():
        print(f"\n=== GridSearch: {name} (ulaz={col}) ===")
        gs = run_grid(base, grid, Xtr, y_tr, cv)
        best = gs.best_estimator_
        y_pred = best.predict(Xte)
        y_score = get_scores(best, Xte)
        m = evaluate(y_te, y_pred, y_score)
        results[name] = dict(gs=gs, col=col, Xte=Xte, y_pred=y_pred,
                             y_score=y_score, metrics=m, fold=fold_scores(gs))
        print(f"  best params: {gs.best_params_}")
        print(f"  CV f1_macro={gs.best_score_:.4f} | TEST: {format_metrics(m)}")
        summary_rows.append(dict(model=name, cv_f1_macro=round(gs.best_score_, 4),
                                 **{k: round(v, 4) for k, v in m.items()},
                                 best_params=json.dumps(gs.best_params_, ensure_ascii=False)))
        # snimim celu cv_results_ tabelu za svaki slucaj
        pd.DataFrame(gs.cv_results_).to_csv(tables / f"gridsearch_{name}.csv", index=False)

    # ---- tabela finalnih metrika, sortirana po test f1_macro samo da se lakse cita ----
    sdf = pd.DataFrame(summary_rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    sdf.to_csv(tables / "final_test_metrics.csv", index=False)

    # ---- najbolji model biram po CV skoru, ne po testu ----
    # ako bih birao po testu to bi bilo curenje informacije (test tuning), pa zato
    # biram po 5-fold CV f1_macro (gs.best_score_) i tek onda gledam test metrike
    best_name = max(results, key=lambda k: results[k]["gs"].best_score_)
    R = results[best_name]

    with open(tables / "final_test_metrics.md", "w", encoding="utf-8") as f:
        f.write("# Finalne metrike na HOLD-OUT test skupu (n=%d)\n\n" % len(y_te))
        f.write("Negativna klasa = 1. **Izbor najboljeg modela je po CV f1_macro** "
                "(ne po test skoru - izbegnut test-set tuning).\n")
        f.write("TEST kolone = jednokratna evaluacija na hold-out skupu.\n\n")
        cols = ["model", "cv_f1_macro", "f1_macro", "f1_neg", "recall_neg",
                "precision_neg", "roc_auc", "avg_precision", "accuracy"]
        f.write(sdf[cols].to_markdown(index=False))
        target = R["metrics"]["f1_macro"]
        f.write(f"\n\n**Izabran (po CV): {best_name}** - test macro F1 = {target:.4f} "
                f"({'>=' if target >= 0.75 else '<'} cilj 0.75); "
                f"CV f1_macro = {R['gs'].best_score_:.4f}.\n")

    print(f"\n### Najbolji model (po CV): {best_name} "
          f"(CV f1_macro={R['gs'].best_score_:.4f}, test f1_macro={R['metrics']['f1_macro']:.4f})")

    # prag biram na CV (out-of-fold) na trening skupu, nikako na testu
    best_est = R["gs"].best_estimator_
    Xtr_best = experiments[best_name][1]
    thr_info = {}
    if hasattr(best_est, "predict_proba") or hasattr(best_est, "decision_function"):
        method = "predict_proba" if hasattr(best_est, "predict_proba") else "decision_function"
        oof = cross_val_predict(best_est, Xtr_best, y_tr, cv=cv, method=method, n_jobs=-1)
        oof_score = oof[:, list(best_est.classes_).index(1)] if method == "predict_proba" else oof
        thr = best_threshold_for_recall(y_tr, oof_score, min_precision=0.5)
        # isti prag onda primenim na test skorove
        te_score = R["y_score"]
        y_pred_thr = (te_score >= thr).astype(int)
        m_thr = evaluate(y_te, y_pred_thr, te_score)
        thr_info = {"threshold": float(thr), "metrics_at_threshold": {k: round(v, 4) for k, v in m_thr.items()}}
        print(f"  Prag (CV-izabran)={thr:.3f} -> TEST @prag: {format_metrics(m_thr)}")

    # bootstrap CI za macro F1 najboljeg
    ci = bootstrap_ci(y_te, R["y_pred"],
                      lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
                      seed=seed)

    # ---- figure za najbolji model ----
    plot_confusion(y_te, R["y_pred"], str(figs / "confusion_best.png"),
                   f"Matrica konfuzije - {best_name}")
    if R["y_score"] is not None:
        plot_roc(y_te, R["y_score"], str(figs / "roc_best.png"), f"ROC - {best_name}")
        plot_pr(y_te, R["y_score"], str(figs / "pr_best.png"), f"PR - {best_name}")

    # ---- interpretacija: top koeficijenti najboljeg rec-modela ----
    word_models = [n for n in sdf["model"] if n.endswith("_word") and n != "nb_word"]
    if word_models:
        wm = word_models[0]
        tc = top_coefficients(results[wm]["gs"].best_estimator_, n=20)
        if not tc.empty:
            tc.to_csv(tables / "top_words.csv", index=False)
            with open(tables / "top_words.md", "w", encoding="utf-8") as f:
                f.write(f"# Najjače reči po klasi - {wm}\n\n")
                f.write("Negativna klasa = 1 (leve kolone), ne-negativna = 0 (desne).\n\n")
                f.write(tc.round(3).to_markdown(index=False))
            _plot_top_words(tc, str(figs / "top_words.png"), wm)
            print(f"  Top reči sačuvane ({wm}) + figura top_words.png.")

    # ---- 30 najsigurnijih gresaka najboljeg modela ----
    if R["y_score"] is not None:
        we = most_confident_errors(test["text"].tolist(), y_te, R["y_pred"], R["y_score"], n=30)
        we.to_csv(tables / "worst_errors.csv", index=False)
        with open(tables / "worst_errors.md", "w", encoding="utf-8") as f:
            f.write(f"# 30 najsigurnijih grešaka - {best_name}\n\n")
            f.write("FP = lažni alarm (predvideo neg, nije); FN = propuštena žalba.\n\n")
            f.write(we.round(3).to_markdown(index=False))

    # ---- paired t-test izmedju dva najbolja klasicna modela po CV (isto merilo kojim sam birao model) ----
    top2 = sorted(results, key=lambda k: results[k]["gs"].best_score_, reverse=True)[:2]
    tt = paired_ttest_cv(results[top2[0]]["fold"], results[top2[1]]["fold"])
    with open(tables / "significance_tests.md", "w", encoding="utf-8") as f:
        f.write("# Statistički testovi\n\n")
        f.write(f"## Paired t-test (CV fold f1_macro): {top2[0]} vs {top2[1]}\n\n")
        f.write(f"- mean({top2[0]})={tt['mean_a']:.4f}, mean({top2[1]})={tt['mean_b']:.4f}\n")
        f.write(f"- t={tt['t_stat']:.3f}, p={tt['p_value']:.4f}, "
                f"značajno(0.05)={tt['significant_0.05']}\n\n")
        f.write(f"## Bootstrap 95% CI za macro F1 ({best_name})\n\n")
        f.write(f"- macro F1 = {ci['mean']:.4f}  [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]\n")

    # ---- serijalizacija najboljeg modela zajedno sa pretprocesiranjem ----
    # ovde sklapam finalni pipeline: TextPreprocessor (prema koloni) + najbolji
    # features i clf, pa refit na sirov trening tekst da model u demou moze da
    # primi neobradjen tekst direktno.
    from sklearn.pipeline import Pipeline as SkPipeline
    col = R["col"]
    if col == "text_light":
        pre = TextPreprocessor(remove_stopwords=False, stem=False)
    elif col == "clean_stem":
        pre = TextPreprocessor(remove_stopwords=True, stem=True)
    else:
        pre = TextPreprocessor(remove_stopwords=True, stem=False)
    final = SkPipeline([("pre", pre)] + list(best_est.steps))
    final.fit(train["text"].tolist(), y_tr)
    joblib.dump(final, models_dir / "best_model.joblib")
    meta = {
        "model_name": best_name,
        "input_column": col,
        "best_params": R["gs"].best_params_,
        "test_metrics": {k: round(v, 4) for k, v in R["metrics"].items()},
        "bootstrap_ci_f1_macro": ci,
        "threshold": thr_info,
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "note": "Model prima SIROV tekst (pretprocesiranje je ugrađeno).",
    }
    with open(models_dir / "best_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\nSačuvano: final_test_metrics.md, gridsearch_*.csv, worst_errors.md, "
          "top_words.md, significance_tests.md, best_model.joblib")
    print("\nFINALNA TABELA:")
    print(sdf[["model", "cv_f1_macro", "f1_macro", "f1_neg", "recall_neg"]].to_string(index=False))


if __name__ == "__main__":
    main()
