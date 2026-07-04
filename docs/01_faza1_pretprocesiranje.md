# Pretprocesiranje teksta

> Ovde sredjujem sirov tekst pre nego sto ga dam modelima.

## Cilj
Od sirove recenzije hocu da dobijem numericku reprezentaciju koja radi sa klasicnim ML modelima. Usput moram da vodim racuna o nekim stvarima specificnim za srpski (cirilica/latinica, morfologija, negacija).

## Koraci pretprocesiranja (`src/preprocessing.py`)

Pipeline sam napravio tako da je konfigurabilan - svaki korak mogu da ukljucim ili iskljucim, pa da poredim varijante:

1. **Transliteracija cirilica -> latinica** (`cyrtranslit.to_latin(text, "sr")`)
   - Razlog: hocu konzistentan ulaz. SerbMR je ceo na latinici (proverio sam: 0/2523 cirilicnih), ali sekundarni skup (recenzije proizvoda) cesto mesa pisma.
2. **Lowercase** (`str.lower()`).
3. **Uklanjanje interpunkcije i specijalnih karaktera** (regex `[^\wčćžšđ\s]`, zadrzavam srpske dijakritike posle transliteracije - treba paziti da `\w` sa `re.UNICODE` pokriva latinicna slova).
4. **Tokenizacija** na reci (whitespace, plus NLTK po potrebi).
5. **Uklanjanje stop reci** - srpska lista (~200 reci, `src/serbian_stopwords.py`). NLTK nema srpski, pa pravim sopstvenu listu (vidi dole).
6. **Stemming (opciono)** - `src/serbian_stemmer.py` (vidi dole). Treniram jednom sa, jednom bez, pa poredim.

> **Negacija:** stvar je u tome da "nije lose" zapravo znaci pozitivno. Zato negaciju **ne** resavam brisanjem `ne`/`nije` (to bi samo pogorsalo stvar); umesto toga je hvatam kroz **bigrame** (`ne_radi`, `nije_lose`) u vektorizaciji. Zbog toga sam `ne` izostavio iz stopword liste - to je namerno (ima i napomena u kodu). Kod rec-modela to radi preko bigrama; izabrani char-model ionako radi na tekstu sa zadrzanim stopword-ima, pa negaciju i morfologiju hvata implicitno iz char n-grama.

## Srpske stop reci (`src/serbian_stopwords.py`)
- Kurirana lista ~200 najcescih funkcijskih reci (veznici, predlozi, zamenice, pomocni glagoli).
- Krenuo sam od `stopwords-iso` (MIT) pa rucno prosao kroz listu. Negacije i pojacivace (`ne`, `nije`, `bez`, `nikad`, `vrlo`, `previse`) ostavljam jer nose sentiment.
- Citirano u kodu i README.

## Srpski stemmer (`src/serbian_stemmer.py`)
- **Problem:** NLTK `SnowballStemmer` ne podrzava srpski (proverio sam). Milosevicev stemmer nema licencu, pa ga ne vendorujem.
- **Resenje:** napisao sam sopstveni jednostavan rule-based suffix stemmer za srpski, oslanjam se na objavljene algoritme (reference su u README).
- Ideja: ukloni najduzi poznati sufiks (padezni nastavci, mnozina, pridevski/glagolski nastavci) uz pravilo o samoglasniku, da ne skratim ispod minimalne duzine korena.
- Nije mi cilj savrsen stemmer nego posteno poredjenje da li skracivanje uopste pomaze na ovom datasetu - to je i onako otvoreno pitanje.

## Vektorizacija (`src/features.py`)
Probam vise reprezentacija - rec-n-grame (unigram i unigram+bigram) i, kao morfoloski motivisanu varijantu, char n-grame:

| Reprezentacija | sklearn | n-gram opseg |
|---|---|---|
| Bag of Words (rec) | `CountVectorizer` | (1,1) i (1,2) |
| TF-IDF (rec) | `TfidfVectorizer` | (1,1) i (1,2) |
| TF-IDF (char) | `TfidfVectorizer(analyzer="char_wb")` | (2,6) |

Char n-grame radim na koloni `text_light` (stopwords zadrzane), jer `char_wb` hvata koren/morfologiju iz cele reci. Ispostavice se (faza 2/3) da char n-grami daju najbolji CV rezultat. Postoji i `word+char` union (`FeatureUnion`).

- Dodatne hiperparametre (`min_df`, `max_df`, `max_features`) tuningujem kasnije.
- **Opcione rucne karakteristike** (broj reci, prosecna duzina reci) preko `FeatureUnion` ako se pokaze da donose korist. Podrazumevano ih drzim iskljucene da baseline ostane jednostavan.

## Izlaz
- `src/preprocessing.py`: `preprocess(text, *, transliterate, lowercase, strip_punct, remove_stopwords, stem) -> str`
- `make_vectorizer(kind, ngram, ...)` fabrika u `features.py`.
- Sve sam uklopio u sklearn `Pipeline` (vectorizer -> classifier) da pretprocesiranje bude deo modela, tako da nema curenja izmedju train/test.

## Testovi (`tests/test_preprocessing.py`)
- Cirilica -> latinica tacna.
- Interpunkcija uklonjena, dijakritici zadrzani.
- Stopword `i`/`je` uklonjeni, ali `ne`/`nije` zadrzani.
- Stemmer: `katastrofalan/katastrofalna/katastrofe` daju zajednicki koren; ne skracuje prekratko.
- Bigram `nije lose` opstaje kroz vektorizaciju.
