"""testovi za ciscenje i pripremu teksta"""
from src.preprocessing import preprocess, TextPreprocessor
from src.serbian_stemmer import stem_word, _has_vowel
from src.serbian_stopwords import get_stopwords


def test_transliteration_cyrillic_to_latin():
    out = preprocess("Овај производ", remove_stopwords=False)
    assert "proizvod" in out
    assert all(ord(c) < 0x400 for c in out)  # posle ovoga ne sme da ostane nista cirilicno


def test_punctuation_removed_diacritics_kept():
    out = preprocess("Odličan!!! Baš, super...", remove_stopwords=False)
    assert "!" not in out and "," not in out
    assert "odličan" in out  # interpunkciju brisemo ali kvacice ostaju


def test_stopwords_removed_but_negation_kept():
    out = preprocess("i ja mislim da nije dobro").split()
    assert "i" not in out and "ja" not in out      # obicne stop-reci treba da nestanu
    assert "nije" in out                            # ali negaciju cuvamo, bitna je za sentiment
    assert "dobro" in out


def test_radi_not_stopword():
    # kod "ne radi" je bas "radi" ono sto nosi znacenje, ne smemo da ga bacimo
    out = preprocess("uređaj ne radi", remove_stopwords=True).split()
    assert "radi" in out and "ne" in out


def test_stemmer_groups_inflections():
    forms = ["radi", "radio", "radila", "raditi"]
    stems = {stem_word(f) for f in forms}
    assert len(stems) == 1  # sve ove oblike treba da svede na jedan koren


def test_stemmer_min_length():
    assert stem_word("ko") == "ko"          # premale reci ostavlja na miru
    assert len(stem_word("auto")) >= 3


def test_has_vowel():
    assert _has_vowel("kuca")
    assert _has_vowel("prst")               # ovde r ide kao samoglasnik
    assert not _has_vowel("bcd")


def test_stopwords_exclude_sentiment():
    sw = get_stopwords()
    for word in ["ne", "nije", "bez", "vrlo", "nikad", "radi"]:
        assert word not in sw


def test_text_preprocessor_picklable_transform():
    import pickle
    tp = TextPreprocessor(remove_stopwords=True, stem=True)
    tp2 = pickle.loads(pickle.dumps(tp))   # mora da prezivi pickle pa unpickle
    out = tp2.transform(["Овај телефон ne radi!"])
    assert isinstance(out, list) and isinstance(out[0], str)
