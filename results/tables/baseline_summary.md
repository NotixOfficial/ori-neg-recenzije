# Baseline rezultati (5-fold CV na trening skupu)

Negativna klasa = 1. Sortirano po macro F1.

| model          | vec        | ngram      | stem              |   f1_macro |   f1_neg |   recall_neg |   f1_macro_std |
|:---------------|:-----------|:-----------|:------------------|-----------:|---------:|-------------:|---------------:|
| svm            | char(2-6)  | char/union | off               |     0.7367 |   0.6371 |       0.5944 |         0.0254 |
| logreg         | char(2-6)  | char/union | off               |     0.7358 |   0.6402 |       0.6138 |         0.0268 |
| svm            | word+char  | char/union | off               |     0.7212 |   0.6019 |       0.5202 |         0.0315 |
| logreg         | bow        | 1-1        | on                |     0.6782 |   0.5468 |       0.4844 |         0.0209 |
| svm            | bow        | 1-2        | on                |     0.6779 |   0.5397 |       0.4621 |         0.0197 |
| logreg         | bow        | 1-2        | on                |     0.6728 |   0.5233 |       0.4264 |         0.0167 |
| svm            | bow        | 1-1        | on                |     0.6711 |   0.5449 |       0.5037 |         0.0161 |
| svm            | bow        | 1-1        | off               |     0.6675 |   0.5364 |       0.4874 |         0.0184 |
| logreg         | bow        | 1-1        | off               |     0.6608 |   0.5147 |       0.4413 |         0.0202 |
| svm            | bow        | 1-2        | off               |     0.6576 |   0.4975 |       0.4012 |         0.0333 |
| logreg         | bow        | 1-2        | off               |     0.6431 |   0.4624 |       0.3462 |         0.033  |
| svm            | tfidf      | 1-1        | on                |     0.637  |   0.449  |       0.3255 |         0.0187 |
| logreg         | tfidf+hand | 1-2        | off (handcrafted) |     0.6297 |   0.4416 |       0.327  |         0.0334 |
| logreg         | tfidf      | 1-2        | off               |     0.6119 |   0.3975 |       0.2675 |         0.024  |
| svm            | tfidf      | 1-1        | off               |     0.597  |   0.3678 |       0.2393 |         0.0257 |
| nb             | bow        | 1-1        | on                |     0.5373 |   0.2602 |       0.1576 |         0.0245 |
| svm            | tfidf      | 1-2        | on                |     0.5258 |   0.2329 |       0.1338 |         0.0155 |
| textblob       | -          | -          | -                 |     0.5231 |   0.3449 |       0.3239 |       nan      |
| dummy_random   | -          | -          | -                 |     0.496  |   0.4135 |       0.5186 |       nan      |
| svm            | tfidf      | 1-2        | off               |     0.4899 |   0.1654 |       0.0907 |         0.0178 |
| nb             | bow        | 1-1        | off               |     0.4761 |   0.1432 |       0.0788 |         0.0163 |
| logreg         | tfidf      | 1-1        | on                |     0.4188 |   0.0348 |       0.0179 |         0.0129 |
| nb             | bow        | 1-2        | off               |     0.4126 |   0.0235 |       0.0119 |         0.0041 |
| nb             | bow        | 1-2        | on                |     0.4095 |   0.0176 |       0.0089 |         0.003  |
| logreg         | tfidf      | 1-2        | on                |     0.3999 |   0      |       0      |         0.0003 |
| logreg         | tfidf      | 1-2        | off               |     0.3999 |   0      |       0      |         0.0003 |
| dummy_majority | -          | -          | -                 |     0.3999 |   0      |       0      |       nan      |
| logreg         | tfidf      | 1-1        | off               |     0.3999 |   0      |       0      |         0.0003 |
| nb             | tfidf      | 1-2        | on                |     0.3999 |   0      |       0      |         0.0003 |
| nb             | tfidf      | 1-2        | off               |     0.3999 |   0      |       0      |         0.0003 |
| nb             | tfidf      | 1-1        | on                |     0.3999 |   0      |       0      |         0.0003 |
| nb             | tfidf      | 1-1        | off               |     0.3999 |   0      |       0      |         0.0003 |

**Cilj:** macro F1 >= 0.75. Najbolja konfiguracija: **svm / char(2-6) / ng=char/union / stem=off** -> macro F1 = 0.7367.
