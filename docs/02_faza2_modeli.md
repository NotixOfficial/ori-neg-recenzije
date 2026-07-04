# Klasicni ML modeli

> Ovde gradim baseline modele i poredim ih.

## Modeli (`src/models.py`)

Sva tri su standardni izbor za ovakav problem:

| Model | sklearn | Napomena |
|---|---|---|
| Multinomial Naive Bayes | `MultinomialNB` | Brz baseline, dobro radi sa BoW. |
| Logisticka regresija | `LogisticRegression` | Daje **verovatnoce**, pa mogu da podesavam threshold za recall. L2, `C` iz {0.01, 0.1, 1, 10}. |
| Linearni SVM | `LinearSVC` | Istorijski najbolji za klasifikaciju teksta. Nema `predict_proba`, pa u demou verovatnocu dobijam sigmoidom nad `decision_function`. |

> `LinearSVC` nema `predict_proba`. Za PR/ROC krive koristim `decision_function`, a za demo priblizne verovatnoce primenim sigmoidu nad tim skorom (nije fitovana kalibracija, samo aproksimacija).

## Pipeline
Svaki model je sklearn `Pipeline([("vec", vectorizer), ("clf", classifier)])`.
Prednost: vektorizacija je deo modela, pa nema curenja podataka, lako se serijalizuje (joblib) i demo je cist.

## Baseline matrica eksperimenata (`scripts/02_train_baseline.py`)
Pre tuninga prolazim kroz kombinacije da vidim grube trendove:

```
modeli      = {NB, LogReg, LinearSVM}
vektorizer  = {BoW, TF-IDF}
ngram       = {(1,1), (1,2)}
stemming    = {off, on}          # A/B varijanta iz pretprocesiranja
```
= 3x2x2x2 = **24 rec-konfiguracije**. Pored njih probam i **char n-grame** (`char_wb` 2-6) i **word+char union** na koloni `text_light` (stopwords zadrzane) - te char varijante na kraju pobedjuju na CV-u jer implicitno hvataju morfologiju. Za svaku radim 5-fold stratified CV na **trening** skupu (macro F1 + recall_neg). Rezultati idu u `results/tables/baseline.csv` i `.md` (sortirano po macro F1).

Cilj je da izdvojim 1-2 najperspektivnije konfiguracije za detaljan GridSearch kasnije, i da potvrdim da makar jedna prelazi ~70% (NB baseline iz literature).

## Validacija
- Trening/test je **80/20 stratifikovano**, fiksiran seed, kesiran (`data/processed/`).
- Konfiguraciju i hiperparametre biram **iskljucivo preko 5-fold CV na trening skupu**.
- Test skup ne diram do finalne evaluacije.

## Izlaz
- `make_model(name, **params)` i `make_pipeline(model_name, vec_kind, ngram, stem)` fabrike.
- `results/tables/baseline.csv` - CV rezultati (24 rec-konfiguracije + char/union + naivni baseline-i).
- Kratak zakljucak u `results/tables/baseline_summary.md`.

## Testovi
- Svaki pipeline se fituje na malom uzorku i daje predikcije bez greske.
- `predict_proba`/`decision_function` dostupni gde se ocekuju.
