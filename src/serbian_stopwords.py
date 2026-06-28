"""
lista srpskih stop reči (oko 150) za sentiment klasifikaciju.

NLTK nema srpski u stopwords korpusu (proverio sam,
"serbian" not in nltk.corpus.stopwords.fileids()), pa sam sklopio svoju listu
najcescih funkcijskih reči (veznici, predlozi, zamenice, pomocni glagoli, cestice).

bitno: namerno sam izbacio iz liste reči koje nose sentiment ili negaciju, jer
bi njihovo brisanje pokvarilo prepoznavanje negativnih recenzija:
  - negacije: ne, nije, ni, niti, nikad, nikako, nemoj, bez, ništa, niko, nema
  - pojacivaci: vrlo, veoma, jako, previše, baš, sasvim, potpuno
nesto kao „nije loše" (znaci pozitivno) hvatam preko bigrama u vektorizaciji
(vidi src/features.py), a ne brisanjem reči „ne".

listu sam pravio od poznatih srpskih funkcijskih reči i stilski je naslonio na
stopwords-iso (MIT licenca, https://github.com/stopwords-iso), pa rucno
prosao i prilagodio domenu recenzija.
"""
from __future__ import annotations

# lista je na latinici (pretprocesiranje pre filtriranja prebaci ćirilicu u latinicu)
SERBIAN_STOPWORDS: frozenset[str] = frozenset({
    # veznici
    "i", "pa", "te", "a", "ali", "ili", "no", "nego", "već", "jer", "da",
    "što", "kako", "dok", "ako", "iako", "mada", "pošto", "kada", "kad",
    "ipak", "dakle", "odnosno", "tj",
    # predlozi
    "u", "na", "za", "sa", "s", "od", "do", "po", "o", "iz", "kod", "pre",
    "posle", "kroz", "među", "nad", "pod", "pred", "preko", "oko", "uz",
    "niz", "prema", "zbog", "protiv", "osim", "iznad", "ispod",
    "ispred", "iza", "između", "ka",
    # predlog "radi" (kao zarad) sam namerno preskocio jer se poklapa
    # sa glagolom "radi" (kao funkcionise), a "ne radi" je jak negativni signal.
    # licne / pokazne / odnosne zamenice
    "ja", "ti", "on", "ona", "ono", "mi", "vi", "oni", "one", "me", "te",
    "ga", "joj", "mu", "nje", "njega", "njoj", "njemu", "njih", "njima",
    "nas", "vas", "nam", "vam", "sebe", "se", "si", "svoj", "svoja", "svoje",
    "svojih", "svojim", "moj", "moja", "moje", "tvoj", "tvoja", "naš", "naša",
    "naše", "vaš", "njihov", "njegov", "njen", "ovaj", "ova", "ovo", "ovi",
    "ove", "taj", "ta", "to", "ti", "te", "onaj", "ona", "ono", "koji",
    "koja", "koje", "kojih", "kojim", "kojeg", "čiji", "kakav", "kakva",
    "sav", "sve", "sva", "svi", "svih", "svim", "svaki", "svakog",
    # pomocni glagoli i oblici "biti" / "hteti"
    "biti", "je", "su", "sam", "smo", "ste", "bio", "bila", "bilo", "bili",
    "bile", "budem", "bude", "biće", "ću", "ćeš", "će", "ćemo", "ćete",
    "jesam", "jeste", "jesu", "bih", "bi", "bismo", "biste",
    "imati", "ima", "imam", "imaju", "imao", "imala",
    # cestice / prilozi (neutralni)
    "li", "samo", "još", "tako", "ovako", "onako", "tu", "ovde", "tamo",
    "sad", "sada", "tada", "onda", "gde", "kuda", "zatim", "takođe", "čak",
    "eto", "evo", "znači", "ma", "neki", "neka", "neko", "nekih", "nekim",
    "nešto", "ovde", "gore", "dole", "napred", "nazad", "više", "manje",
    "opet", "ponovo", "uglavnom", "obično", "skoro", "gotovo",
})


def get_stopwords() -> frozenset[str]:
    """vrati skup srpskih stop reči (filtriran tako da cuva sentiment)."""
    return SERBIAN_STOPWORDS
