"""
jednostavan rule-based stemmer za srpski (skidanje nastavaka).

snowball/nltk nema srpski, pa sam napisao svoj jednostavan stemmer. ideja je
standardna za srpski/hrvatski: skini najduzi poznati nastavak, ali ostavi koren
bar 3 slova i sa bar jednim samoglasnikom. (reference su u readme.)

nije savrsen morfoloski stemmer - cilj je samo da grupise flektivne oblike iste
reci, da bih mogao posteno da izmerim da li stemovanje uopste pomaze (A/B iz
faze 1). zato zakljucak o koristi stemminga treba uzeti uz rezervu - zavisi i od
kvaliteta ovog stemmera.
"""
from __future__ import annotations

# samoglasnici. 'r' moze biti slogotvorno (npr. "prst"), pa ga tretiram kao
# samoglasnik kad je izmedju suglasnika.
_VOWELS = set("aeiou")

# nastavci, otprilike poredjani po duzini (duzi se skida prvi). pokrivaju
# najcesce padeze/mnozinu, rod/poredjenje prideva i glagolske oblike.
_SUFFIXES: tuple[str, ...] = (
    # 6+ slova
    "ujući", "ajući", "irajući", "ivati", "ovati", "avati",
    "ostima", "ostih", "ostju", "ošću",
    # 5 slova
    "ijima", "ijega", "ijemu", "skoga", "skome",
    "anja", "enja", "ići", "aćih", "aćim",
    # 4 slova
    "ijih", "ijim", "ijem", "iji", "ija", "ije", "oga", "ome", "omu",
    "ama", "ima", "ega", "emu", "ski", "ska", "sko", "ske", "skih", "skim",
    "ahu", "aše", "ste", "ući",
    "nje", "nja", "lja", "lji",
    # 3 slova
    "ost", "oga", "ome",
    "ova", "eva", "ovi", "evi", "ana", "ene",
    "iti", "eti", "ati", "nuo", "nut", "vši",
    "ula", "ila", "ela", "ale", "ali", "ći",
    # 2 slova
    "om", "im", "em", "ih", "og", "oj", "am",
    "an", "en", "in", "on", "un", "ao", "io", "uo",
    "la", "lo", "li", "le", "ti", "ći", "na", "no", "ni", "ne",
    "ka", "ko", "ku", "ja", "je", "ju", "se",
    # 1 slovo (najopreznije, samo vokali na kraju)
    "a", "e", "i", "o", "u",
)
# uvek skidam najduzi nastavak; sortiram po duzini opadajuce, pa po slovu da
# poredak bude deterministican bez obzira na hash seed (set izbaci duple)
_SUFFIXES_SORTED = tuple(sorted(set(_SUFFIXES), key=lambda s: (-len(s), s)))

_MIN_STEM_LEN = 3  # ne skracuj koren ispod ovoga


def _has_vowel(word: str) -> bool:
    """ima li rec samoglasnik (uklj. slogotvorno 'r' izmedju suglasnika)."""
    for i, ch in enumerate(word):
        if ch in _VOWELS:
            return True
        if ch == "r" and 0 < i < len(word) - 1 and word[i - 1] not in _VOWELS:
            return True
    return False


def stem_word(word: str) -> str:
    """skida najduzi validan nastavak sa jedne reci.

    dva pravila: koren mora ostati bar _MIN_STEM_LEN dug i mora imati samoglasnik.
    """
    w = word.lower()
    if len(w) <= _MIN_STEM_LEN:
        return w
    for suf in _SUFFIXES_SORTED:
        if len(suf) >= len(w):
            continue
        if w.endswith(suf):
            stem = w[: len(w) - len(suf)]
            if len(stem) >= _MIN_STEM_LEN and _has_vowel(stem):
                return stem
    return w
