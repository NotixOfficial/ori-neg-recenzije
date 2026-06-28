"""
pretprocesiranje teksta recenzija.

koraci, svaki može da se uključi/isključi pa mogu da poredim varijante:
  1. ćirilica -> latinica (cyrtranslit)
  2. lowercase
  3. izbacivanje interpunkcije i specijalnih znakova
  4. tokenizacija po razmaku
  5. izbacivanje srpskih stop reči (pazi na sentiment, vidi serbian_stopwords.py)
  6. opciono stemming (vidi serbian_stemmer.py)
"""
from __future__ import annotations

import re

import cyrtranslit

from .serbian_stemmer import stem_word
from .serbian_stopwords import get_stopwords

_STOPWORDS = get_stopwords()

# koristim NLTK tokenizer, ali on nema srpski model pa ide univerzalni
# word_tokenize (Punkt). posto smo interpunkciju vec izbacili, ovo u praksi
# samo deli po razmaku, samo sto prolazi kroz NLTK.
try:
    from nltk.tokenize import word_tokenize as _nltk_tokenize

    def _tokenize(text: str) -> list[str]:
        try:
            return _nltk_tokenize(text)
        except LookupError:  # 'punkt' nije skinut
            return text.split()
except Exception:  # ako NLTK uopste nije tu
    def _tokenize(text: str) -> list[str]:
        return text.split()

# pusti slova (i srpske dijakritike) i razmake, sve ostalo izbaci.
# cuvam izricito č ć ž š đ
_PUNCT_RE = re.compile(r"[^a-zčćžšđ\s]", flags=re.UNICODE)
_MULTISPACE_RE = re.compile(r"\s+")


def preprocess(
    text: str,
    *,
    transliterate: bool = True,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    remove_stopwords: bool = True,
    stem: bool = False,
) -> str:
    """ocisti sirov tekst recenzije i vrati string (tokeni razdvojeni razmakom).

    vracam string a ne listu da moze direktno u sklearn vektorizere
    (CountVectorizer/TfidfVectorizer).
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    if transliterate:
        # "sr" prebacuje ćirilicu u latinicu, a ako je vec latinica ne menja nista
        text = cyrtranslit.to_latin(text, "sr")

    if lowercase:
        text = text.lower()

    if strip_punctuation:
        text = _PUNCT_RE.sub(" ", text)

    text = _MULTISPACE_RE.sub(" ", text).strip()

    tokens = _tokenize(text) if text else []

    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]

    if stem:
        tokens = [stem_word(t) for t in tokens]
        # stemovanje ume da vrati prazan token, pa te izbacujem
        tokens = [t for t in tokens if t]

    return " ".join(tokens)


from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """sklearn transformer koji pusti preprocess preko liste tekstova, i moze da se pikluje.

    stavljam ga na pocetak finalnog Pipeline-a da sacuvani model prima sirov
    tekst (vazno za demo i kad menjam domen). pisao sam ga kao klasu (a ne
    closure) da bi mogao da se pikluje zajedno sa modelom.
    """

    def __init__(self, transliterate=True, lowercase=True, strip_punctuation=True,
                 remove_stopwords=True, stem=False):
        self.transliterate = transliterate
        self.lowercase = lowercase
        self.strip_punctuation = strip_punctuation
        self.remove_stopwords = remove_stopwords
        self.stem = stem

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [preprocess(
            t, transliterate=self.transliterate, lowercase=self.lowercase,
            strip_punctuation=self.strip_punctuation,
            remove_stopwords=self.remove_stopwords, stem=self.stem) for t in X]
