# Detekcija negativnih recenzija proizvoda na srpskim e-commerce platformama

**Klasični ML algoritmi (Naivni Bajes, logistička regresija, SVM) uz poređenje sa zero-shot LLM-om**

Predmetni projekat - *Osnovi računarske inteligencije* - FTN Novi Sad, 2025/2026
Autor: **Dragan Gavrić**, broj indeksa **SV 84/2024**

---

## 1. Problem i motivacija

E-commerce u Srbiji raste, a negativne recenzije su rani indikator problema sa proizvodom, isporukom ili podrškom. Mali i srednji prodavci nemaju alat koji automatski prati negativne recenzije **na srpskom** - postojeći komercijalni alati ili ne podržavaju srpski ili gube tačnost zbog specifičnosti jezika (bogata morfologija, mešanje latinice/ćirilice, negacija „nije loše" = pozitivno).

Cilj: **binarni klasifikator** koji prepoznaje da li je recenzija **negativna** ili **ne-negativna**, sa naglaskom na **visok recall negativne klase** (use case = alert sistem za prodavca: bolje lažan alarm nego propuštena žalba).

Dva istraživačka pitanja:
1. **Domain transfer** - koliko model treniran na srpskim *filmskim* recenzijama radi na recenzijama *proizvoda*?
2. **Klasični ML vs LLM** - koliko klasičan model (par hiljada primera) može da se približi/nadmaši zero-shot Llama 3.x?

## 2. Rezultati (sažetak)

Finalna evaluacija na **hold-out** SerbMR test skupu (n=505), negativna klasa = 1:

Model se bira po **CV f1_macro** (5-fold na trening skupu), pa se njegove metrike izveštavaju jednom na hold-out skupu (test se ne koristi za izbor - izbegnut test-set tuning).

| Model | CV f1_macro | test macro F1 | F1 (neg) | recall (neg) | ROC AUC |
|---|---|---|---|---|---|
| **SVM (char 2-6 n-grami)** (izabran) | **0.739** | 0.745 | 0.654 | 0.637 | 0.829 |
| LogReg (char n-grami) | 0.738 | 0.748 | 0.659 | 0.637 | 0.829 |
| SVM (reč unigrami) | 0.721 | 0.748 | 0.663 | 0.661 | 0.828 |
| LogReg (reč unigrami) | 0.721 | 0.746 | 0.654 | 0.631 | 0.830 |
| Naivni Bajes (reč) | 0.681 | 0.681 | 0.557 | 0.512 | 0.783 |
| TextBlob (engleski, naivno) | - | 0.523 (5-fold CV, trening) | - | - | - |
| *random / majority baseline* | - | *0.40-0.50 (5-fold CV, trening)* | - | - | - |

- **Izabran model (po CV): SVM char n-grami** -> test macro F1 = **0.745**; 95% bootstrap CI = **[0.702, 0.785]** (cilj 0.75 unutar intervala).
- Sa pragom optimizovanim za recall (biran na CV, ne na test): **recall negativne klase = 0.881** - poželjno za alert use case.
- Razlike između najjačih (char) modela su male (~0.745-0.748); paired t-test dva najbolja po CV (svm_char vs logreg_char) ne pokazuje značajnu razliku (p=0.78). NB i naivni baseline-i su znatno slabiji. Char pobeđuje na CV-u (morfologija, vidi sekciju 6).

> Predlog eksplicitno ne garantuje 0.75 („Ne garantujem unapred da ću dostići taj broj"); cilj je približen (0.745, unutar CI) i pošteno izvešten sa punom analizom.

**Faza 4 - realno poređenje sa LLM-om (Llama 3.3 70B, Groq, zero-shot):** na podskupu od n=120 hold-out primera (SerbMR, filmovi):

| sistem | macro F1 | recall (neg) | accuracy |
|---|---|---|---|
| **LLM Llama 3.3 70B** (prompt „basic") | **0.796** | 0.730 | 0.825 |
| klasičan SVM char (isti n=120) | 0.699 | 0.595 | 0.742 |

- LLM (zero-shot) je **numerički bolji** od klasičnog modela, ali razlika **nije statistički značajna**: **McNemar p = 0.11** (> 0.05); Cohen's kappa = 0.38. Ovo je upravo „validan, manje uzbudljiv" ishod koji predlog pominje.
- Duži promptovi (`defined`, `oneshot`) su udarili na **Groq free-tier dnevni token limit** (<30 validnih, izostavljeni); `basic` (najkraći) prošao u celosti (n=120, 0 grešaka). Sam fakt da duži promptovi udaraju na limit je praktičan nalaz o **propusnosti/ceni** LLM API-ja. Svi raw odgovori u `results/llm/`.
- Praktičan zaključak (predlog): klasičan model je ~1 ms/rec i $0; LLM je tačniji ali sporiji, plaćen i ograničen propusnošću API-ja - za firme realan trade-off.

## 3. Instalacija

```bash
# 1) Virtuelno okruženje (Python 3.10+; testirano na 3.14)
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2) Zavisnosti
pip install -r requirements.txt

# 3) NLTK podaci (stopwords/tokenizer)
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

Podaci (SerbMR) se **automatski preuzimaju** pri prvom pokretanju `scripts/01_prepare_data.py`.

## 4. Pokretanje

```bash
# Ceo pipeline (sve faze) jednom komandom:
bash scripts/run_all.sh          # ili: make all   (make tune / make test / make clean ...)

# ili korak po korak:
python scripts/00_make_secondary_template.py   # sekundarni skup (šablon + uzorak)
python scripts/01_prepare_data.py              # SerbMR -> binarno, 80/20 split
python scripts/02_train_baseline.py            # Faza 2: 24 reč + char/union, 5-fold CV
python scripts/03_tune.py                      # Faza 3: GridSearch, finalna eval, interpretacija
python scripts/04_domain_transfer.py           # Faza 3: filmovi -> proizvodi
python scripts/05_llm_classify.py              # Faza 4: LLM zero-shot (mock bez ključa)
python scripts/06_compare_classic_vs_llm.py    # Faza 4: McNemar, kappa, kvadranti, cena
python scripts/07_relabel_stability.py         # test-retest stabilnost oznaka
python scripts/08_serbmr_2c.py                 # kontrola: pos-vs-neg (SerbMR-2C)

# Demo aplikacija:
streamlit run app/streamlit_app.py

# Pregledni notebook (opciono: pip install notebook):
jupyter notebook notebooks/projekat_pregled.ipynb

# Testovi:
pytest -q

# Sve skripte primaju i --config <putanja> (podrazumevano config.yaml):
python scripts/03_tune.py --config config.yaml
```

**Realan LLM run (Faza 4):** kopiraj `.env.example` u `.env`, upiši `GROQ_API_KEY`, pa:
```bash
python scripts/05_llm_classify.py --provider groq
python scripts/06_compare_classic_vs_llm.py --provider groq
```
Bez ključa koristi se **mock** provajder (offline) - rezultati su jasno označeni kao demonstracija pipeline-a, ne realan LLM nalaz.

## 5. Struktura projekta

```
src/        biblioteka: preprocessing, serbian_stemmer, features, models,
            evaluation, stats_tests, error_analysis, llm_classifier, prompts
scripts/    izvršne skripte (00-08) + run_all.sh
app/        Streamlit demo
data/       raw (SerbMR, preuzima se), processed (split), secondary (proizvodi)
results/    tables (metrike), figures (ROC/PR/confusion/...), models, llm (raw JSON)
docs/       plan po fazama (00-08) i validacija plana
tests/      pytest (24 testa)
notebooks/  projekat_pregled.ipynb - koncizan pregled celog projekta (poziva src/, čita results/)
prezentacija/  slajdovi za odbranu (HTML izvor + generisan PDF)
poster/     poster projekta
```

## 6. Metodologija i ključni nalazi

**Faza 1 - pretprocesiranje:** cyrtranslit (ćirilica u latinicu), lowercase, uklanjanje interpunkcije, srpske stop reči (~200, sentiment-svesno: negacije i „radi" zadržani), tokenizacija, opcioni srpski stemmer (A/B). Vektorizacija: BoW i TF-IDF (reč, unigram i unigram+bigram) i, kao morfološki motivisana varijanta, char n-grami (char_wb 2-6).

**Faza 2 - klasični modeli:** MultinomialNB (modul 08), LogReg L2 (modul 10), LinearSVM (modul 10). Baseline: 24 reč-konfiguracije x 5-fold CV + naivni baseline-i.

**Faza 3 - tuning + domain transfer:** `GridSearchCV` (alpha, C, min_df, max_df, ngram, class_weight), interpretacija (top koeficijenti, 30 najsigurnijih grešaka), domain transfer filmovi->proizvodi.

**Faza 4 - LLM poređenje:** Llama 3.x (Groq) zero-shot, 3 prompt varijante (bazičan/definicija/one-shot), batch + rate-limit + checkpoint, regex parse + fallback, raw JSON. Metrike: McNemar, Cohen's kappa, analiza po 4 kvadranta, vreme/cena.

**Ključni nalazi:**
- **Morfologija:** reč-n-grami pate jer je svaki flektivni oblik posebna karakteristika; **char n-grami (2-6)** implicitno hvataju morfologiju i daju najbolji CV rezultat (i sam Batanović 2016 ih koristi za srpski sentiment). Stemming (A/B iz Faze 1) je slabija varijanta istog efekta.
- **NEUTRALNA klasa** je glavni izvor težine: na čistom pos-vs-neg skupu (SerbMR-2C) isti model daje macro F1 = 0.83 (`scripts/08_serbmr_2c.py` -> `results/tables/serbmr_2c.md`); binarizacija neg-vs-(pos+neutral) je suštinski teža.
- **Negacija** („nije loše") ostaje teška - model je ponekad pogrešno klasifikuje kao negativnu (potvrđeno u analizi grešaka, kao što predlog očekuje po Batanoviću).

## 7. Poštene napomene (transparentnost)

- **Veličina skupa:** predlog navodi 3490 recenzija; zvanični balansirani **SerbMR-3C ima 2523** (841 po klasi). Koristi se zvanični skup; binarizacija daje 841 neg (33%) / 1682 ne-neg.
- **Stemmer:** Snowball **ne podržava srpski**; koristi se sopstvena implementacija (Kešelj & Šipka 2008, Ljubešić 2007). A/B zaključak se iznosi oprezno.
- **Sekundarni skup:** repo sadrži **ilustrativni, sintetički** uzorak recenzija proizvoda (jasno označen) da pipeline radi odmah; realan ručno prikupljen, anonimizovan skup ubacuje se kao `data/secondary/product_reviews.csv` (ista šema) bez izmene koda.
- **LLM:** Faza 4 je pokrenuta **realno** (Groq, Llama 3.3 70B) - **samo `basic` prompt je kompletan (n=120, 0 grešaka)**; `defined` (10 validnih) i `oneshot` (12 validnih) su oboreni Groq free-tier **dnevnim token limitom** i izostavljeni iz zaključaka. Zato se prompt-eksperiment (3 varijante) **ne može zaključiti** - to traži plaćeni tier ili drugi dan. Svi raw odgovori u `results/llm/`. Bez ključa kod radi u **mock** režimu (offline, `[MOCK]`).
- **LLM latencija/cena:** nije čisto izmerena - `basic` timing je bio cache-hit (resume), a `defined/oneshot` su naduvani backoff-om zbog rate-limita. Iz pojedinačnog poziva latencija je ~0.16 s/rec; čist $/1000 zahteva plaćeni run. Tretirati cost_latency kao indikativan, ne kao merodavan.

## 8. Reference (pravilo 1 - sve eksterne komponente citirane)

**Skup podataka**
- Batanović, V., Nikolić, B., Milosavljević, M. (2016). *Reliable Baselines for Sentiment Analysis in Resource-Limited Languages: The Serbian Movie Review Dataset.* LREC 2016. https://vukbatanovic.github.io/SerbMR/

**Metode i literatura**
- Pang, B., Lee, L., Vaithyanathan, S. (2002). *Thumbs up? Sentiment Classification using ML Techniques.* EMNLP.
- McCallum, A., Nigam, K. (1998). *A Comparison of Event Models for Naive Bayes Text Classification.* AAAI.
- Joachims, T. (1998). *Text Categorization with Support Vector Machines.* ECML.
- Hu, M., Liu, B. (2004). *Mining and Summarizing Customer Reviews.* KDD.
- Kešelj, V., Šipka, D. (2008). *A Suffix Subsumption-based Approach to Building Stemmers...* Infotheca. *(osnova srpskog stemmera)*
- Ljubešić, N., Boras, D., Kubelka, O. (2007). *Retrieving Information in Croatian: ... Rule-Based Stemmer.* INFuture. *(osnova srpskog stemmera)*
- Brown, T. B. et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS.
- Zhang, W. et al. (2023). *Sentiment Analysis in the Era of LLMs: A Reality Check.* arXiv:2305.15005.
- Dubey, A. et al. (2024). *The Llama 3 Herd of Models.* arXiv:2407.21783.
- McNemar, Q. (1947); Dietterich, T. (1998) *Approximate Statistical Tests...* Neural Computation.

**Biblioteke / alati**
- scikit-learn (Pedregosa et al. 2011), NumPy, pandas, SciPy; **statsmodels** (McNemar test); matplotlib i **seaborn** (figura top_words)
- NLTK (Bird, Klein, Loper 2009): `word_tokenize` (tokenizacija); srpske stopwords su sopstvena lista (NLTK ih nema)
- cyrtranslit: transliteracija (https://github.com/opendatakosovo/cyrillic-transliteration)
- **PyYAML**: čitanje `config.yaml`; **tabulate**: `pandas.to_markdown` (markdown tabele rezultata)
- Groq Python SDK: Llama inferencija (https://groq.com/); opciono Anthropic SDK (Claude)
- Streamlit (demo), joblib (serijalizacija modela), pytest (testovi)
- `stopwords-iso` (MIT): inspiracija za listu srpskih stop reči (https://github.com/stopwords-iso)
- TextBlob (Loria 2018): naivni baseline (sekcija 7 predloga)

**Materijal kursa:** Osnovi računarske inteligencije (FTN NS 2025/2026), moduli 06 (Uvod u ML), 08 (Naivni Bajes), 10 (Linearni klasifikatori).

## 9. Licenca i autorstvo
Akademski projekat (FTN Novi Sad). Kod: vidi `LICENSE` (MIT). Sav eksterni materijal citiran u skladu sa pravilom 1 specifikacije predmeta.
