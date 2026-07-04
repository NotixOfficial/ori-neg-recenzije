# POSTER - Detekcija negativnih recenzija na srpskim e-commerce platformama

> Izvor za poster (A1). Sekcije odgovaraju uputstvu kursa: **problem -> postupak -> rezultati**.
> Figure su u `results/figures/`. Predlog uputstva: poster „slikovito opisuje projekat".

---

### Naslov
**Detekcija negativnih recenzija proizvoda na srpskim e-commerce platformama**
Klasični ML (Naivni Bajes, logistička regresija, SVM) vs zero-shot LLM
Dragan Gavrić - SV 84/2024 - ORI - FTN Novi Sad 2025/2026

---

### 1. Problem (gornji levi blok)
- E-commerce u Srbiji raste; negativna recenzija = rani signal problema.
- Mali prodavci nemaju alat za praćenje negativnih recenzija **na srpskom**.
- Izazovi srpskog: morfologija, latinica+ćirilica, negacija („nije loše" = pozitivno).
- **Cilj:** binarni klasifikator (negativna / ne-negativna), **visok recall** negativne klase
  (alert sistem: bolje lažan alarm nego propuštena žalba).

### 2. Podaci (gornji srednji blok)
- **SerbMR-3C** (Batanović 2016): 2523 filmske recenzije, balansirano 841/841/841.
- Binarizacija: NEGATIVE=1 (33%), POSITIVE+NEUTRAL=0 (67%).
- Sekundarni skup: recenzije proizvoda (out-of-domain test, domain transfer).
- Split: 80/20 stratifikovano; 5-fold CV za hiperparametre; hold-out samo jednom.

### 3. Postupak / pipeline (gornji desni blok - dijagram)
```
sirov tekst
   │  cyrtranslit (ćir->lat) -> lowercase -> bez interpunkcije
   │  -> srpske stopwords (negacije zadržane) -> (opc.) stemmer
   ▼
vektorizacija:  reč-n-grami (BoW/TF-IDF, 1-2)  |  char-n-grami (2-6)
   ▼
klasifikatori:  Naivni Bajes - LogReg (L2) - LinearSVM
   ▼
GridSearchCV (alpha, C, min_df/max_df, class_weight)  ->  najbolji model
   ▼
evaluacija (F1 neg, recall neg, ROC/PR)  +  domain transfer  +  LLM poređenje
```

### 4. Rezultati (donji blok - tabela + figure)

**Hold-out test (n=505), macro F1 - model biran po CV:**

| Model | test macro F1 | recall (neg) |
|---|---|---|
| **SVM char n-grami** (izabran) | **0.745** | 0.64 (0.881 sa prag-tuningom) |
| SVM/LogReg reč/char n-grami | 0.746-0.748 | 0.63-0.66 |
| Naivni Bajes | 0.681 | 0.51 |
| TextBlob (engl., naivno) / random | 0.40-0.52 | - |

- Cilj **0.75** približen (0.745; 95% CI [0.702, 0.785], cilj unutar intervala).

**Klasičan ML vs zero-shot LLM (Llama 3.3 70B, Groq; n=120 hold-out, SerbMR):**

| sistem | macro F1 | recall (neg) |
|---|---|---|
| LLM (prompt `basic`) | **0.796** | 0.730 |
| klasičan SVM char (isti n=120) | 0.699 | 0.595 |

- LLM numerički bolji, ali razlika **nije statistički značajna** (McNemar p=0.11); kappa=0.38.
- Duži promptovi (`defined`, `oneshot`) oboreni Groq free-tier limitom (<30 validnih) - merodavan samo `basic`.
- Praktično: klasičan model ~1 ms/rec i $0; LLM tačniji ali sporiji, plaćen i limitiran propusnošću API-ja.
- **Figure:** `confusion_best.png`, `roc_best.png`, `pr_best.png`, `top_words.*`, `prompt_comparison.png` (samo `basic`; nepouzdani promptovi izostavljeni).

**Ključni uvidi:**
- Char n-grami > reč n-grami -> implicitno hvataju **morfologiju** srpskog.
- NEUTRALNA klasa je glavni izvor težine (pos-vs-neg sam daje macro F1 = 0.83).
- Negacija („nije loše") ostaje teška - vidi analizu grešaka.

### 5. Zaključak (futer)
Klasičan ML na ~2000 srpskih primera dostiže ~0.75 macro F1 i ostaje konkurentan,
brz i besplatan - relevantno za firme koje biraju između vlastitog modela i LLM API-ja.

---

**TODO za finalni poster (vizuelno):** ubaciti figure iz `results/figures/`, logo FTN-a,
QR kod ka GitHub repou. Predlog formata: A1, 3 kolone, naslovna traka + 4-5 blokova.
