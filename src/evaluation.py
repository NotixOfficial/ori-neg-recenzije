"""
evaluacija modela. negativna klasa nam je klasa od interesa (oznaka 1).

glavne metrike koje gledam: F1(neg), recall(neg), macro F1.
uz to jos i precision(neg), ROC AUC, average precision (PR), accuracy.
od grafika: matrica konfuzije, ROC kriva, PR kriva.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # bez GUI-ja, samo cuvamo grafike u fajlove (u notebooku ostaje inline)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

NEG = 1  # oznaka negativne klase


def get_scores(estimator, X):
    """vraca neprekidan skor za negativnu klasu (P(neg) ili decision_function).

    treba mi za ROC/PR krive i za biranje praga.
    """
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        # kolona koja odgovara klasi NEG
        classes = list(estimator.classes_)
        idx = classes.index(NEG)
        return proba[:, idx]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return None


def evaluate(y_true, y_pred, y_score=None) -> dict:
    """racuna sve metrike i vraca dict, zgodno za tabele."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    res = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_neg": f1_score(y_true, y_pred, pos_label=NEG, zero_division=0),
        "recall_neg": recall_score(y_true, y_pred, pos_label=NEG, zero_division=0),
        "precision_neg": precision_score(y_true, y_pred, pos_label=NEG, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        try:
            res["roc_auc"] = roc_auc_score(y_true, y_score)
            res["avg_precision"] = average_precision_score(y_true, y_score)
        except Exception:
            res["roc_auc"] = float("nan")
            res["avg_precision"] = float("nan")
    return res


def format_metrics(res: dict) -> str:
    """sredjen ispis metrika, za logove i .md tabele."""
    order = ["f1_macro", "f1_neg", "recall_neg", "precision_neg",
             "roc_auc", "avg_precision", "accuracy"]
    return " | ".join(f"{k}={res[k]:.4f}" for k in order if k in res)


# ------------------------------------------------------------- grafici ----

def plot_confusion(y_true, y_pred, out_path: str, title: str = "") -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, NEG])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["ne-neg (0)", "neg (1)"])
    ax.set_yticks([0, 1], ["ne-neg (0)", "neg (1)"])
    ax.set_xlabel("Predviđeno")
    ax.set_ylabel("Stvarno")
    ax.set_title(title or "Matrica konfuzije")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_roc(y_true, y_score, out_path: str, title: str = "") -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot(fpr, tpr, label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR (recall neg)")
    ax.set_title(title or "ROC kriva")
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return float(auc)


def plot_pr(y_true, y_score, out_path: str, title: str = "") -> float:
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot(rec, prec, label=f"PR (AP={ap:.3f})")
    ax.set_xlabel("Recall (neg)")
    ax.set_ylabel("Precision (neg)")
    ax.set_title(title or "Precision-Recall kriva")
    ax.legend(loc="lower left")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return float(ap)


def best_threshold_for_recall(y_true, y_score, min_precision: float = 0.5) -> float:
    """bira prag koji daje najveci recall negativne klase, ali tako da precision ostane >= min_precision.
    prag racunam na CV/trening skorovima, ne na test skupu.

    ako nijedna tacka ne prodje min_precision, vracam neutralan prag prema tome
    kako skor izgleda: 0.0 ako ide u negativno (svm, decision_function) ili 0.5
    ako su verovatnoce u [0,1]. ovako svm ne dobije besmislen prag 0.5."""
    y_score = np.asarray(y_score, dtype=float)
    neutral = 0.0 if y_score.min() < 0 else 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    # prec/rec su za jedan duzi od thr, pa ih poravnavam
    best_t, best_r = None, -1.0
    for p, r, t in zip(prec[:-1], rec[:-1], thr):
        if p >= min_precision and r > best_r:
            best_r, best_t = r, float(t)
    return best_t if best_t is not None else neutral
