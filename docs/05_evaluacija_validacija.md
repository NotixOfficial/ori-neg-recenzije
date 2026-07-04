# Evaluacija i validaciona procedura

> Ovo se primenjuje na sve faze, pa sam izdvojio u poseban fajl.

## Metrike (`src/evaluation.py`)
Problem je binarna klasifikacija sa neuravnoteženim klasama (negativna ~ 33%), pa mi accuracy nije primarna metrika.

**Primarne:**
- **F1 negativne klase** - ovo mi je glavna metrika.
- **Recall negativne klase** (use case je takav da je bolji lažan alarm nego propuštena žalba).
- **macro F1** (cilj >= 75% na SerbMR, to mi je referenca za uspeh projekta).

**Sekundarne:**
- Precision negativne klase.
- ROC AUC i **precision-recall kriva** (bolje pokazuje ponašanje pri raznim threshold-ima).
- **Confusion matrix** (za kvalitativnu analizu).
- Accuracy (samo informativno).

Sve računam jednom funkcijom `evaluate(y_true, y_pred, y_score) -> dict` pa to izvozim u tabele i figure.

## Referentne tačke
Ovde stavljam okvirne brojeve da znam gde stojim:

| Sistem | Očekivani macro F1 |
|---|---|
| Slučajan (random) | ~50% |
| NB + BoW | ~70-72% |
| SVM / LogReg + TF-IDF + bigrami | ~75-78% |
| **Cilj projekta** | **>= 75%** |

## Validaciona procedura
1. **Split:** SerbMR 80/20, stratifikovano po klasama, fiksiran seed (42), keširan u `data/processed/`.
2. **Izbor hiperparametara:** 5-fold stratified CV samo na trening skupu (`GridSearchCV`).
3. **Finalna evaluacija:** jednom, na hold-out test skupu, bez „test set tuning"-a.
4. **Sekundarni skup:** isključivo out-of-domain test, ne ulazi ni u trening ni u izbor hiperparametara.

## Statistički testovi (`src/stats_tests.py`)
- **Paired t-test** nad accuracy/F1 vrednostima iz CV fold-ova, za poređenje dva klasična modela (`scipy.stats.ttest_rel`).
- **McNemar** za poređenje klasičan vs LLM na istom test skupu (`statsmodels`).
- **Cohen's kappa** za saglasnost klasičan vs LLM.
- Gde ima smisla, izveštavam i 95% interval poverenja (bootstrap nad test skupom).

## Izlazne tabele/figure
- `results/tables/final_test_metrics.md` - sve metrike za sve finalne modele.
- `results/figures/{roc,pr_curve,confusion}_*.png`.
- `results/tables/significance_tests.md` - t-test, McNemar, kappa sa interpretacijom.

## Testovi (`tests/test_models_eval.py`)
- `evaluate` daje poznate vrednosti na ručno konstruisanim y_true/y_pred (`test_evaluate_known_values`, `test_evaluate_all_correct`).
- Edge case-ovi: sve tačno, sve pogrešno, jedna klasa odsutna.
