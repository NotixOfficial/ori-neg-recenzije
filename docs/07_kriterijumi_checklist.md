# Kriterijumi ocenjivanja i checklist isporučivih artefakata

> Izvor: uputstvo i prijava predmetnog projekta.

## Šta se ocenjuje / šta projekat mora da isporuči
Predmetni projekat (do **35 bodova**) mora da rezultuje:
1. **Izvorni kod** (javni GitHub repo).
2. **Dokumentacija** - kako se koristi rešenje i šta je sve potrebno od softvera.
3. **Poster** - slikovit prikaz (problem -> postupak -> rezultati).

Dva pravila iz specifikacije koja mi direktno diktiraju kako pišem kod:
- **Pravilo 1 (kritično):** svako korišćenje postojećih rešenja/delova/resursa mora biti citirano (u kodu i README). Ako se ne ispoštuje, gube se bodovi i sledi zabrana polaganja, pa zato svaki eksterni resurs (dataset, biblioteka, algoritam, stopword lista) navodim eksplicitno.
- Dokumentacija mora biti jasna nekome ko prvi put vidi projekat: šta je problem, kako se rešava, kako se validira, koji skup podataka.

## Checklist

### Funkcionalni zahtevi
- [ ] **Pretprocesiranje:** cyrtranslit, lowercase, interpunkcija, srpske stopwords, tokenizacija, stemmer (A/B), BoW + TF-IDF (reč, unigram + bigram) i char n-grami (char_wb 2-6).
- [ ] **Klasični modeli:** MultinomialNB, LogisticRegression (L2, C grid), LinearSVC - sva tri.
- [ ] **Tuning i analiza:** GridSearchCV (alpha, C, min_df, max_df), class_weight eksperiment, top koeficijenti, 30 najsigurnijih grešaka, **domain transfer** na sekundarni skup.
- [ ] **LLM deo:** zero-shot (Llama 3.3 70B preko Groq-a; predlog je navodio 3.1-70b, koji je deprekovan), 3 prompt varijante, batch + rate-limit, regex parse + fallback, raw JSON; McNemar, Cohen's kappa, kvadranti, vreme/cena.

### Metrike i evaluacija
- [ ] F1 neg, recall neg, precision neg, macro F1, ROC AUC, PR kriva, confusion matrix.
- [ ] 80/20 stratified split, 5-fold CV za hiperparametre, jednom hold-out evaluacija.
- [ ] paired t-test (klasičan vs klasičan), McNemar + kappa (klasičan vs LLM).
- [ ] **Cilj: macro F1 >= 75%** na SerbMR test skupu (ili pošteno objašnjenje ako ne stignem dotle).

### Tehnologije
- [ ] Python 3.10+, scikit-learn, NLTK, srpski stemmer, cyrtranslit, pandas, numpy, matplotlib, seaborn, scipy/statsmodels, Groq SDK, Streamlit, Git.

### Isporučivi artefakti
- [ ] **README.md** - opis problema, instalacija, upotreba (komande), struktura, rezultati, sve reference.
- [ ] **Streamlit demo** - nalepiš recenziju, dobiješ klasifikaciju + verovatnoću.
- [ ] **Poster** - problem, metod, rezultati, ključne figure.
- [ ] **Reproduktibilan pipeline** - `scripts/run_all.sh` / `make all`.
- [ ] **Testovi** - `pytest` prolazi.
- [ ] **Git** sa smislenom istorijom; `.gitignore` (venv, data velika, .env).

## Reference koje moraju biti citirane (pravilo 1)
- **Dataset:** SerbMR; https://vukbatanovic.github.io/SerbMR/
- **Biblioteke:** scikit-learn, NLTK, cyrtranslit, pandas, numpy, matplotlib, seaborn, statsmodels, Groq SDK, Streamlit, joblib.
- **Stopwords:** sopstvena metodologija + `stopwords-iso` (MIT) kao inspiracija.
- **Stemmer:** algoritamska osnova implementacije (vidi README za pune citate).
- **LLM:** Llama 3 + Groq; zero-shot/few-shot pristup.
- **Materijal kursa:** materijali sa predmeta (FTN NS 2025/2026).

Sve reference idu u README sekciju „Reference" i kao komentari u relevantnim fajlovima.
