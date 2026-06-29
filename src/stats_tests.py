"""
statisticki testovi za poredjenje klasifikatora.

  - paired_ttest_cv:  paired t-test nad CV fold rezultatima (dva klasicna modela).
  - mcnemar_test:     McNemar test na istom test skupu (klasican vs LLM).
  - cohen_kappa:      koliko se predikcije dva klasifikatora slazu.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar


def paired_ttest_cv(scores_a, scores_b) -> dict:
    """paired t-test nad accuracy/F1 vrednostima iz CV fold-ova."""
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    t, p = stats.ttest_rel(a, b)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "t_stat": float(t), "p_value": float(p),
            "significant_0.05": bool(p < 0.05)}


def mcnemar_test(y_true, pred_a, pred_b, exact: bool = True) -> dict:
    """McNemar test: razlika dva klasifikatora na istom test skupu.

    tabela kontingencije broji slucajeve gde se modeli ne slazu:
      b = A tacan & B netacan; c = A netacan & B tacan.
    """
    y_true = np.asarray(y_true)
    a_correct = np.asarray(pred_a) == y_true
    b_correct = np.asarray(pred_b) == y_true
    n00 = int(np.sum(~a_correct & ~b_correct))
    n01 = int(np.sum(~a_correct & b_correct))
    n10 = int(np.sum(a_correct & ~b_correct))
    n11 = int(np.sum(a_correct & b_correct))
    table = [[n11, n10], [n01, n00]]
    # za mali b+c idem na exact binomni test, inace chi2 sa korekcijom
    use_exact = exact and (n10 + n01) < 25
    res = mcnemar(table, exact=use_exact, correction=True)
    return {"table": table, "b_only_A_correct": n10, "c_only_B_correct": n01,
            "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "exact": use_exact, "significant_0.05": bool(res.pvalue < 0.05)}


def cohen_kappa(pred_a, pred_b) -> float:
    """Cohen kappa: koliko se predikcije dva modela slazu."""
    return float(cohen_kappa_score(pred_a, pred_b))


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, seed=42, alpha=0.05):
    """95% bootstrap interval poverenja za zadatu metriku na test skupu."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return {"mean": float(np.mean(vals)), "ci_low": lo, "ci_high": hi}
