# Kontrolni eksperiment: SerbMR-2C (pos vs neg)

Isti model (svm, char 2-6, balanced) i ista mera (5-fold CV) kao na 3C, ali bez neutralne klase. n=1682 (841 po klasi).

| skup | macro F1 | f1_neg | recall_neg |
|---|---|---|---|
| SerbMR-2C (pos-vs-neg) | 0.8305 | 0.8330 | 0.8455 |

Poredjenje sa binarizovanim 3C (neg vs pos+neutral, macro F1 ~0.74) pokazuje koliko neutralna klasa otezava zadatak.
