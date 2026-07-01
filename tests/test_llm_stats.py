"""testovi za citanje llm odgovora i statisticke provere"""
import numpy as np

from src.llm_classifier import parse_label, LLMClassifier
from src.stats_tests import mcnemar_test, cohen_kappa, paired_ttest_cv
from src.prompts import PROMPTS


def test_parse_label_regex():
    assert parse_label("NEGATIVNA")[0] == 1
    assert parse_label("NIJE_NEGATIVNA")[0] == 0
    assert parse_label("nije negativna")[0] == 0
    assert parse_label("Odgovor: NEGATIVNA.")[0] == 1


def test_parse_label_fallback():
    lab, method = parse_label("ovo je potpuna katastrofa, ne radi")
    assert lab == 1 and method.startswith("fallback")
    lab2, _ = parse_label("odlično, preporučujem, zadovoljan")
    assert lab2 == 0


def test_parse_label_empty():
    assert parse_label(None)[0] == 0


def test_prompts_contain_review_and_labels():
    for fn in PROMPTS.values():
        p = fn("test recenzija")
        assert "test recenzija" in p
        assert "NEGATIVNA" in p


def test_mock_provider_deterministic():
    clf = LLMClassifier(provider="mock")
    r1 = clf.classify_batch(["ne radi katastrofa", "odlično preporuka"], "basic")
    r2 = clf.classify_batch(["ne radi katastrofa", "odlično preporuka"], "basic")
    assert [x["label"] for x in r1] == [x["label"] for x in r2]   # isti ulaz mora da da isti rezultat svaki put
    assert r1[0]["label"] == 1 and r1[1]["label"] == 0


def test_mcnemar_and_kappa():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    a = np.array([1, 0, 1, 0, 1, 0, 0, 1])   # model a omasi dva puta
    b = np.array([1, 0, 1, 0, 1, 0, 1, 0])   # model b pogodi sve
    mc = mcnemar_test(y, a, b)
    assert "p_value" in mc and 0 <= mc["p_value"] <= 1
    assert cohen_kappa(a, a) == 1.0


def test_paired_ttest():
    res = paired_ttest_cv([0.70, 0.72, 0.71], [0.68, 0.69, 0.70])
    assert "p_value" in res and res["mean_a"] > res["mean_b"]
