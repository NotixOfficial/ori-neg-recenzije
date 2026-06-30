# Finalne metrike na HOLD-OUT test skupu (n=505)

Negativna klasa = 1. **Izbor najboljeg modela je po CV f1_macro** (ne po test skoru - izbegnut test-set tuning).
TEST kolone = jednokratna evaluacija na hold-out skupu.

| model       |   cv_f1_macro |   f1_macro |   f1_neg |   recall_neg |   precision_neg |   roc_auc |   avg_precision |   accuracy |
|:------------|--------------:|-----------:|---------:|-------------:|----------------:|----------:|----------------:|-----------:|
| logreg_char |        0.7375 |     0.7482 |   0.6585 |       0.6369 |          0.6815 |    0.8287 |          0.7051 |     0.7802 |
| svm_word    |        0.7211 |     0.7476 |   0.6627 |       0.6607 |          0.6647 |    0.8281 |          0.7026 |     0.7762 |
| logreg_word |        0.7213 |     0.7455 |   0.6543 |       0.631  |          0.6795 |    0.8299 |          0.7045 |     0.7782 |
| svm_char    |        0.7386 |     0.7445 |   0.6544 |       0.6369 |          0.673  |    0.8293 |          0.7072 |     0.7762 |
| nb_word     |        0.6809 |     0.6806 |   0.5566 |       0.5119 |          0.6099 |    0.7831 |          0.6711 |     0.7287 |

**Izabran (po CV): svm_char** - test macro F1 = 0.7445 (< cilj 0.75); CV f1_macro = 0.7386.
