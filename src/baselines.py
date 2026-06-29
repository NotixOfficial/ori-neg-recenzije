"""
naivni baseline-i, sluze kao donja granica sa kojom poredim prave modele.

  - Random / Majority (sklearn DummyClassifier): random pogadja oko 50%,
    majority uvek vraca cescu (ne-negativnu) klasu.
  - TextBlob (sentiment alat za engleski): namerno naivan baseline. TextBlob
    je za engleski pa na srpskom radi lose, i bas to je poenta - pokazuje
    zasto nam treba model koji 'razume' srpski.
    ako textblob nije instaliran, ovaj deo se preskoci bez pucanja.
"""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier


def make_dummy(strategy: str = "most_frequent", seed: int = 42) -> DummyClassifier:
    """majority ('most_frequent') ili 'uniform' (random) baseline."""
    return DummyClassifier(strategy=strategy, random_state=seed)


def textblob_available() -> bool:
    try:
        import textblob  # noqa: F401
        return True
    except Exception:
        return False


def textblob_predict(texts, *, threshold: float = 0.0) -> np.ndarray | None:
    """naivni TextBlob baseline: ako je polarity < threshold -> negativna (1).

    vraca niz 0/1, ili None ako TextBlob nije dostupan. radi na sirovom tekstu.
    """
    try:
        from textblob import TextBlob
    except Exception:
        return None
    preds = []
    for t in texts:
        try:
            pol = TextBlob(str(t)).sentiment.polarity
        except Exception:
            pol = 0.0
        preds.append(1 if pol < threshold else 0)
    return np.asarray(preds, dtype=int)
