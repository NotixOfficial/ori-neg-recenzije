"""testovi za modele, vektorizaciju i racunanje metrika"""
import numpy as np
import pytest

from src.features import make_vectorizer, make_features, HandcraftedFeatures
from src.models import make_pipeline, make_model
from src.evaluation import evaluate, get_scores

TEXTS = ["odličan proizvod preporuka", "katastrofa ne radi vraćam",
         "super brza isporuka", "užasno polomljeno bačen novac",
         "nije loše solidno", "grozno razočaran reklamacija"] * 6
Y = np.array([0, 1, 0, 1, 0, 1] * 6)


def test_vectorizer_word_and_char():
    vw = make_vectorizer("tfidf", (1, 2), analyzer="word").fit(TEXTS)
    vc = make_vectorizer("tfidf", (2, 4), analyzer="char").fit(TEXTS)
    assert len(vw.get_feature_names_out()) > 0
    assert len(vc.get_feature_names_out()) > 0


def test_handcrafted_shape():
    H = HandcraftedFeatures().fit_transform(["a bb ccc", "x"])
    assert H.shape == (2, 2)
    assert H[0, 0] == 3  # prva kolona je broj reci, "a bb ccc" ima tri


@pytest.mark.parametrize("name", ["nb", "logreg", "svm"])
def test_pipeline_fits_and_predicts(name):
    kw = dict(vec_kind="bow") if name == "nb" else dict(vec_kind="tfidf", class_weight="balanced")
    pipe = make_pipeline(name, ngram_range=(1, 1), **kw)
    pipe.fit(TEXTS, Y)
    preds = pipe.predict(TEXTS)
    assert set(np.unique(preds)).issubset({0, 1})


def test_get_scores_proba_and_decision():
    lr = make_pipeline("logreg", vec_kind="tfidf").fit(TEXTS, Y)
    svm = make_pipeline("svm", vec_kind="tfidf").fit(TEXTS, Y)
    assert get_scores(lr, TEXTS) is not None
    assert get_scores(svm, TEXTS) is not None     # svm nema proba pa ide preko decision_function


def test_evaluate_known_values():
    yt = np.array([1, 1, 0, 0])
    yp = np.array([1, 0, 0, 0])
    m = evaluate(yt, yp)
    assert m["recall_neg"] == 0.5           # od dve negativne pogodili samo jednu
    assert m["accuracy"] == 0.75
    assert 0 <= m["f1_macro"] <= 1


def test_evaluate_all_correct():
    yt = np.array([1, 0, 1, 0])
    m = evaluate(yt, yt)
    assert m["f1_macro"] == 1.0 and m["recall_neg"] == 1.0
