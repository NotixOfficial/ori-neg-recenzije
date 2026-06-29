"""
klasicni modeli, sva tri sa kursa:
  - multinomial naive bayes   -> MultinomialNB
  - logisticka regresija (L2)  -> LogisticRegression
  - linearni svm               -> LinearSVC

linearni svm nema predict_proba, pa za verovatnoce u demou koristim sigmoidu
nad decision_function, a za roc/pr krive direktno decision_function
(vidi src/evaluation.py).
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .features import make_features, make_word_char_union

MODEL_NAMES = ("nb", "logreg", "svm")


def make_model(name: str, *, C: float = 1.0, alpha: float = 1.0,
               class_weight=None, seed: int = 42):
    """vraca klasifikator po imenu."""
    if name == "nb":
        # MultinomialNB nema class_weight (balansiranje bi islo preko uzorka)
        return MultinomialNB(alpha=alpha)
    if name == "logreg":
        # L2 je podrazumevana regularizacija u sklearn-u
        return LogisticRegression(
            C=C, solver="liblinear", max_iter=2000,
            class_weight=class_weight, random_state=seed,
        )
    if name == "svm":
        return LinearSVC(C=C, class_weight=class_weight, random_state=seed)
    raise ValueError(f"nepoznat model: {name!r} (ocekivano {MODEL_NAMES})")


def make_pipeline(model_name: str, *, vec_kind="tfidf", ngram_range=(1, 1),
                  min_df=1, max_df=1.0, max_features=None, analyzer="word",
                  add_handcrafted=False, union=False,
                  C=1.0, alpha=1.0, class_weight=None, seed=42) -> Pipeline:
    """sklapa ceo pipeline: [vektorizacija] -> [klasifikator].

    ulaz je vec pretprocesiran tekst. analyzer je 'word' ili 'char';
    union=True spaja rec- i char-n-grame (FeatureUnion).
    """
    if union:
        features = make_word_char_union()
    else:
        features = make_features(
            kind=vec_kind, ngram_range=ngram_range, min_df=min_df, max_df=max_df,
            max_features=max_features, analyzer=analyzer,
            add_handcrafted=add_handcrafted,
        )
    clf = make_model(model_name, C=C, alpha=alpha, class_weight=class_weight, seed=seed)
    return Pipeline([("features", features), ("clf", clf)])
