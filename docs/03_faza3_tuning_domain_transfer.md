# Analiza, tuning i domain transfer

> Najzanimljiviji deo mi je domain transfer (filmovi -> proizvodi).

## Hyperparameter tuning (`scripts/03_tune.py`)
`GridSearchCV` (5-fold stratified, scoring = `f1_macro`, uz sekundarno pracenje `recall` negativne klase) nad kljucnim hiperparametrima:

| Komponenta | Hiperparametar | Mreza |
|---|---|---|
| Vektorizer | `min_df` | {1, 2, 3, 5} |
| Vektorizer | `max_df` | {0.7, 0.85, 1.0} |
| Vektorizer | `ngram_range` | {(1,1), (1,2)} |
| MultinomialNB | `alpha` | {0.01, 0.1, 0.5, 1.0} |
| LogReg | `C` | {0.01, 0.1, 1, 10} |
| LinearSVC | `C` | {0.01, 0.1, 1, 10} |
| LogReg / SVC | `class_weight` | {None, 'balanced'} (+ custom za recall_neg) |

Pored rec-modela tuningujem i **char-modele** (`svm_char`, `logreg_char`): `analyzer='char_wb'`, `ngram_range` {(2,5),(2,6)}, na koloni `text_light`. Izabrani model je **svm_char** (char 2-6, balanced) jer ima najbolji CV f1_macro.

- **Neuravnotezenost klasa** (negativna = 33%): probam `class_weight='balanced'` i custom tezine da popravim **recall negativne klase** - to mi je primarni cilj use case-a.
- Finalne modele (po jedan najbolji po algoritmu) refitujem na celom trening skupu i serijalizujem u `results/models/`.
- Finalnu evaluaciju radim **jednom**, na hold-out test skupu, rezultat ide u `results/tables/final_test_metrics.md`.

## Threshold analiza
LogReg daje verovatnoce, a za SVM koristim `decision_function`. Biram prag koji maksimizuje recall negativne klase uz prihvatljiv precision (prodavac toleriše lazne alarme) i prikazujem ga na PR krivoj. Prag biram na CV-u (out-of-fold), ne na testu; za izabrani svm ispadne oko -0.21 na decision_function skali.

## Interpretacija modela (`src/error_analysis.py`)
- **Top koeficijenti po klasi:** za LogReg/SVM izvlacim reci sa najvecom tezinom (pozitivni koeficijenti vuku ka negativnoj, negativni ka ne-negativnoj klasi). Ocekujem da "razocaranje", "katastrofa", "ne radi" iskoce kao jaki negativni signali. Izlaz ide u `results/tables/top_words.{md,csv}` i `results/figures/top_words.png` (seaborn bar chart).
- **30 najsigurnijih gresaka:** sortiram pogresne predikcije po pouzdanosti modela, izvozim top 30 u `results/tables/worst_errors.md` i rucno komentarisem tip greske (negacija / sarkazam / dvosmislenost).

## Domain transfer (zavrsni korak)
Uzmem **najbolji klasican model** (treniran samo na SerbMR filmovima) i propustim ga kroz **sekundarni skup recenzija proizvoda** bez ikakvog retreninga (`scripts/04_domain_transfer.py`).
- Merim razliku performansi (macro F1, recall_neg) film-domen vs proizvod-domen (na sintetickom uzorku razlika ume da bude i negativna - vidi napomenu u `domain_transfer.md`).
- Confusion matrix i par primera gresaka specificnih za domen.
- Zakljucak (tek na realnom skupu): da li model i posle pada ostaje koristan kao "filter prve linije".

## Izlaz
- `results/models/best_<model>.joblib` (+ metapodaci o konfiguraciji).
- `results/tables/gridsearch_<model>.csv`, `final_test_metrics.md`.
- `results/figures/top_words.png`, `confusion_best.png`, `pr_best.png`, `roc_best.png`.
- `results/tables/worst_errors.md`, `domain_transfer.md`.

## Testovi
- GridSearch vraca validan `best_estimator_`; serijalizovan model se ucita i predvidja identicno.
- Domain-transfer skripta radi i kad je sekundarni skup mali.
