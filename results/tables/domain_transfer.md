# Domain transfer: filmovi -> proizvodi  [ILUSTRATIVNO - sintetički uzorak]

Model **svm_char** treniran na SerbMR (filmovi), testiran na recenzijama proizvoda (n=55), bez retreninga.

| domen | f1_macro | f1_neg | recall_neg | precision_neg | accuracy |
|---|---|---|---|---|---|
| filmovi (SerbMR test) | 0.7445 | 0.6544 | 0.6369 | 0.673 | 0.7762 |
| proizvodi (sekundarni) | 0.7556 | 0.8000 | 0.8667 | 0.7429 | 0.7636 |

**Razlika macro F1 (film - proizvod) = -0.0111.** 

> Rezultat je ILUSTRATIVAN (sintetički uzorak, n=55, ručno pisan). Negativna razlika (model deluje 'bolje' na proizvodima) je posledica toga što su sintetički primeri lako prepoznatljivi, a ne stvarne robusnosti. Za validan zaključak zameniti realnim skupom recenzija.
