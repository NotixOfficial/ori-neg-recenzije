# Plan implementacije

**Projekat:** Detekcija negativnih recenzija proizvoda na srpskim e-commerce platformama primenom klasičnih ML algoritama uz poređenje sa LLM-ovima
**Predmet:** Osnovi računarske inteligencije (FTN Novi Sad, 2025/2026)
**Student:** Dragan Gavrić, SV 84/2024
**Status:** Predlog odobren -> faza implementacije

---

## 1. Cilj projekta (iz predloga)

Napraviti **binarni klasifikator** koji prepoznaje da li je recenzija proizvoda **negativna** ili **ne-negativna**, sa naglaskom na **visok recall negativne klase** (use case = alert sistem za prodavca, gde je lažni alarm prihvatljiviji od propuštene žalbe).

Dva istraživačka pitanja:
1. **Domain transfer:** koliko model treniran na srpskim *filmskim* recenzijama (SerbMR) radi na *recenzijama proizvoda* bez retreninga?
2. **Klasični ML vs LLM:** koliko klasičan model treniran na par hiljada srpskih primera može da se približi / nadmaši zero-shot LLM (Llama 3.3 70B na Groq-u; predlog je navodio 3.1-70b koji je u međuvremenu deprekovan)?

**Glavni merljivi cilj:** macro F1 >= **75%** na SerbMR hold-out test skupu sa bar jednim klasičnim modelom.

---

## 2. Mapiranje faza predloga -> implementacioni artefakti

| Faza (predlog) | Implementacija | Dokument |
|---|---|---|
| Faza 1 - Pretprocesiranje | `src/preprocessing.py`, `src/features.py` | [01_faza1_pretprocesiranje.md](01_faza1_pretprocesiranje.md) |
| Faza 2 - Klasični ML modeli | `src/models.py`, `scripts/02_train_baseline.py` | [02_faza2_modeli.md](02_faza2_modeli.md) |
| Faza 3 - Tuning + domain transfer | `scripts/03_tune.py`, `scripts/04_domain_transfer.py`, `src/error_analysis.py` | [03_faza3_tuning_domain_transfer.md](03_faza3_tuning_domain_transfer.md) |
| Faza 4 - Poređenje sa LLM | `src/llm_classifier.py`, `scripts/05_llm_classify.py`, `scripts/06_compare_classic_vs_llm.py` | [04_faza4_llm_poredjenje.md](04_faza4_llm_poredjenje.md) |
| Evaluacija + validacija (sve faze) | `src/evaluation.py`, `src/stats_tests.py` | [05_evaluacija_validacija.md](05_evaluacija_validacija.md) |
| Sekundarni skup (protokol) | `data/secondary/`, `scripts/00_make_secondary_template.py` | [06_sekundarni_skup.md](06_sekundarni_skup.md) |

Kriterijumi ocenjivanja i checklist isporučivih artefakata: [07_kriterijumi_checklist.md](07_kriterijumi_checklist.md).

---

## 3. Arhitektura repozitorijuma

```
projekat/
├── README.md                  # dokumentacija: instalacija, upotreba, reference (pravilo 1!)
├── requirements.txt           # sve zavisnosti, sa komentarima i referencama
├── .gitignore
├── LICENSE
├── config.yaml                # centralna konfiguracija (putanje, hiperparametri, seed)
├── Makefile                   # make all / test / clean (omotač oko skripti)
├── data/
│   ├── raw/                   # SerbMR-3C.csv, SerbMR-2C.csv (preuzeto sa Batanović repo)
│   ├── processed/             # train/test split (kreira pipeline)
│   └── secondary/             # ručno prikupljene recenzije proizvoda (+ šablon)
├── src/
│   ├── config.py              # učitavanje config.yaml, konstante, seed
│   ├── data_loader.py         # učitavanje SerbMR, binarizacija, split
│   ├── preprocessing.py       # cyrtranslit, lowercase, interpunkcija, stopwords, stemmer
│   ├── serbian_stemmer.py     # citiran srpski stemmer (A/B eksperiment)
│   ├── features.py            # BoW / TF-IDF vektorizacija (unigram/bigram)
│   ├── models.py              # NB, LogReg, LinearSVM fabrike + pipeline-ovi
│   ├── evaluation.py          # metrike, confusion matrix, ROC/PR krive
│   ├── stats_tests.py         # McNemar, Cohen's kappa, paired t-test
│   ├── error_analysis.py      # top koeficijenti, najsigurnije greške, kvadranti
│   └── llm_classifier.py      # Groq/Anthropic zero-shot + offline mock provider
├── scripts/                   # izvršne skripte (svaka faza = 1+ skripta)
│   ├── 00_make_secondary_template.py
│   ├── 01_prepare_data.py
│   ├── 02_train_baseline.py
│   ├── 03_tune.py
│   ├── 04_domain_transfer.py
│   ├── 05_llm_classify.py
│   ├── 06_compare_classic_vs_llm.py
│   ├── 07_relabel_stability.py
│   ├── 08_serbmr_2c.py
│   └── run_all.sh
├── app/
│   └── streamlit_app.py       # demo: paste recenzija -> klasifikacija + verovatnoća
├── results/
│   ├── figures/               # ROC, PR, confusion matrix, top-words, kvadranti
│   ├── tables/                # metrike (CSV/MD), GridSearch rezultati
│   └── models/                # serijalizovani najbolji modeli (joblib)
├── tests/                     # pytest: pravilnost pretprocesiranja, metrika, parsiranja
├── docs/                      # ovaj plan + faze
└── poster/                    # poster (A1) + izvor
```

**Princip:** `src/` = biblioteka (čiste funkcije/klase, bez sporednih efekata pri importu), `scripts/` = orkestracija (čitaju config, pozivaju `src/`, pišu u `results/`). Tako su delovi nezavisno testabilni i ponovljivi.

---

## 4. Reproduktibilnost (zahtev iz sekcije 5.3 predloga)

- **Jedan globalni `RANDOM_SEED = 42`** koristi se svuda (split, CV, SVM, LogReg).
- **80/20 stratifikovani split** se kešira u `data/processed/` i nikad se ne re-randomizuje između faza -> finalna evaluacija uvek na *istom* hold-out skupu.
- **Test skup se NE koristi** za izbor hiperparametara (samo 5-fold CV na trening delu) -> izbegnut „test set tuning".
- Sve skripte prihvataju `--config <putanja>` (podrazumevano `config.yaml`); rezultati idu u verzionisane fajlove u `results/`.
- `config.yaml` fiksira sve hiperparametre koji su izabrani, da se ceo pipeline reprodukuje jednom komandom: `make all` / `scripts/run_all.sh`.

---

## 5. Redosled izvršavanja (pipeline)

```
01_prepare_data.py        # SerbMR-3C -> binarno, stratified 80/20 split (keširan)
02_train_baseline.py      # 3 modela x {BoW,TF-IDF} x {unigram,uni+bi} x {stem,no-stem} -> baseline tabela
03_tune.py                # GridSearchCV na trening skupu (5-fold), izbor finalnih modela
                          # -> top koeficijenti, najsigurnije greške
04_domain_transfer.py     # najbolji model -> sekundarni skup (out-of-domain test)
05_llm_classify.py        # LLM zero-shot (3 prompt varijante) na istom test skupu -> raw JSON
06_compare_classic_vs_llm.py  # McNemar, Cohen's kappa, kvadranti, vreme/cena
07_relabel_stability.py   # test-retest stabilnost mojih oznaka
08_serbmr_2c.py           # kontrola: pos-vs-neg (bez neutralne klase)
```

Svaki korak je idempotentan i čita izlaz prethodnog iz `results/`. Figure se prave unutar koraka 03/04/06 (nema posebne skripte za figure).

---

## 6. Rizici i mitigacije

| Rizik | Mitigacija |
|---|---|
| NLTK Snowball **ne podržava srpski** | Koristi se zaseban **citiran** srpski stemmer (`serbian_stemmer.py`, baziran na Kešelj & Šipka 2008, Ljubešić 2007); A/B eksperiment ostaje validan. |
| Sekundarni skup zahteva ručno prikupljanje (student, kasnije) | Pipeline radi na **šablonu + transparentno označenom uzorku**; README jasno označava da student ubacuje realne podatke. Vidi [06_sekundarni_skup.md](06_sekundarni_skup.md). |
| LLM (Faza 4) traži `GROQ_API_KEY` | `llm_classifier.py` ima **offline mock provider** za testiranje celog pipeline-a; realan run kad se doda ključ. Sve raw odgovore keširamo u JSON. |
| Python 3.14 wheel kompatibilnost | `requirements.txt` koristi `>=` pinove; verifikovano pri instalaciji. |
| Cilj F1>=75% nije dostignut | GridSearch nad vektorizacijom + bigramima + class_weight; ako i dalje nedostaje, dokumentuje se realan rezultat (predlog eksplicitno ne garantuje broj). |

---

## 7. Šta znači da je „gotovo"

- [ ] Sve 4 faze izvršne jednom komandom, reproduktivno.
- [ ] macro F1 izmeren na hold-out; cilj >=75% dostignut ili pošteno objašnjen.
- [ ] Sve metrike iz sekcije 5 predloga generisane (F1/recall/precision neg, ROC AUC, PR, confusion matrix, McNemar, kappa).
- [ ] Domain-transfer i LLM poređenje urađeni i tabelirani.
- [ ] Streamlit demo radi.
- [ ] README sa instalacijom, upotrebom i **svim referencama** (pravilo 1).
- [ ] Poster (problem -> metod -> rezultati).
- [ ] `pytest` testovi prolaze.
- [ ] Git istorija sa smislenim commit-ovima.
