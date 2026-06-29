"""
vektorizacija teksta i, opciono, par rucno izvedenih karakteristika.

reprezentacije:
  - Bag of Words  -> sklearn CountVectorizer
  - TF-IDF        -> sklearn TfidfVectorizer
  oba sa n-gram opsegom (1,1) ili (1,2).

rucne karakteristike (opciono): broj reči i prosecna duzina reči. spojene kroz
FeatureUnion da bih stvarno izmerio koliko doprinose.

pretprocesiranje (transliteracija/stopwords/stemming) radim unapred nad kolonom
teksta. posto tu nema nista sto se fituje, nema ni curenja podataka, pa
vektorizer dobija vec ocisten tekst i ide sa lowercase=False.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

# token je niz slovnih znakova (i srpske dijakritike), bar jedan znak.
# tekst je vec ociscen i sveden na mala slova u pretprocesiranju.
_TOKEN_PATTERN = r"(?u)\b\w+\b"


def make_vectorizer(kind: str = "tfidf", ngram_range=(1, 1), min_df=1,
                    max_df=1.0, max_features=None, analyzer: str = "word"):
    """pravi vektorizer.

    kind je 'tfidf' ili 'bow', analyzer je 'word' ili 'char'.

    za analyzer='char' koristim 'char_wb' (karakter n-grami unutar granica reči).
    char n-grami lepo pokrivaju bogatu morfologiju srpskog (mnogo oblika iste
    reči), a kod mene su se i pokazali bolji od reč-n-grama, pa ih koristim kao
    reprezentaciju koja vodi racuna o morfologiji.
    """
    if analyzer == "char":
        common = dict(analyzer="char_wb", ngram_range=tuple(ngram_range),
                      min_df=min_df, max_df=max_df, max_features=max_features,
                      lowercase=False)
    elif analyzer == "word":
        common = dict(analyzer="word", ngram_range=tuple(ngram_range),
                      min_df=min_df, max_df=max_df, max_features=max_features,
                      lowercase=False, token_pattern=_TOKEN_PATTERN)
    else:
        raise ValueError(f"Nepoznat analyzer: {analyzer!r} (očekivano 'word'/'char')")

    if kind == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **common)
    if kind == "bow":
        return CountVectorizer(**common)
    raise ValueError(f"Nepoznata vektorizacija: {kind!r} (očekivano 'tfidf'/'bow')")


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """rucne karakteristike iz vec ociscenog teksta.

    vraca dve kolone: [broj_reči, prosecna_duzina_reči]. obe su nenegativne, pa
    rade i sa MultinomialNB posle MaxAbsScaler-a.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for doc in X:
            toks = str(doc).split()
            n = len(toks)
            avg_len = (sum(len(t) for t in toks) / n) if n else 0.0
            rows.append((float(n), float(avg_len)))
        return np.asarray(rows, dtype=float)


def make_features(kind="tfidf", ngram_range=(1, 1), min_df=1, max_df=1.0,
                  max_features=None, analyzer="word", add_handcrafted=False):
    """vrati transformer (sam vektorizer, ili FeatureUnion vektorizer+rucne karakteristike)."""
    vec = make_vectorizer(kind, ngram_range, min_df, max_df, max_features, analyzer)
    if not add_handcrafted:
        return vec
    hand = Pipeline([("feat", HandcraftedFeatures()), ("scale", MaxAbsScaler())])
    return FeatureUnion([("text", vec), ("hand", hand)])


def make_word_char_union(word_ngram=(1, 2), char_ngram=(2, 6), word_min_df=2,
                         char_min_df=3, max_df=1.0):
    """FeatureUnion od reč-n-grama i char-n-grama (oba TF-IDF), oba dobijaju isti tekst."""
    return FeatureUnion([
        ("word", make_vectorizer("tfidf", word_ngram, word_min_df, max_df, None, "word")),
        ("char", make_vectorizer("tfidf", char_ngram, char_min_df, max_df, None, "char")),
    ])
