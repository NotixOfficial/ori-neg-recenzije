# Validacija plana - nalazi i odluke

> Pre nego što sam krenuo da kodiram, prošao sam ceo plan još jednom i uporedio ga sa dokumentacijom i kriterijumima da vidim gde šteka. Ovde su nalazi i kako sam ih rešio u implementaciji.

## Prihvaćeni nalazi i odluke

| # | Nalaz | Odluka u implementaciji |
|---|---|---|
| 1 | **Nesklad veličine skupa:** prvobitno sam mislio da je 3490, ali stvarni SerbMR-3C ima **2523** (841x3 balansirano). | README i `data_loader` eksplicitno prijavljuju stvaran broj (2523) i objašnjavaju da je 3490 stariji/nebalansirani total. Sve tvrdnje računaju sa n=2523. |
| 2 | **TextBlob naivni baseline nije bio u prvobitnom planu.** | Dodao sam modul `src/baselines.py`: `DummyClassifier` (random, majority - referentne tačke) + opcioni **TextBlob** naivni baseline (engleski alat na srpskom, očekivano slab, ali lepo ilustruje zašto nam treba jezički-specifičan model). Citiran. |
| 3 | **Ručne karakteristike** (broj reči, prosečna dužina) su mi prvo ostale po strani, samo nabačene. | Sad su stvarno uvezane kao `add_handcrafted` toggle u `features.py` (FeatureUnion) i uključene kao jedna baseline varijanta, pa rezultat postoji. |
| 4 | **Snowball stemmer ne postoji za srpski**, što je premisa koja je bila netačna. | README/kod jasno označavaju to odstupanje; koristim sopstveni srpski stemmer (citirano). A/B zaključak iznosim oprezno jer dosta zavisi od kvaliteta samog stemmera. |
| 5 | **statsmodels** mi nije bio u prvobitnoj tabeli tehnologija. | Dodao ga u README „Reference/Tehnologije" sa citatom (treba mi za McNemar). |
| 6 | **Sintetički sekundarni skup** - postoji opasnost da neko pomisli da su ti brojevi realni. | Svaka tabela/figura iz sekundarnog skupa nosi oznaku `[ILUSTRATIVNO - sintetički uzorak]`. README i `domain_transfer.md` izlaz to ponavljaju. Realan nalaz dolazi tek kad se ubaci pravi skup. |
| 7 | **Threshold se mora birati na CV/train, ne na hold-out** (inače je to test-set tuning). | Operativni prag za negativnu klasu biram nad out-of-fold CV predikcijama na trening skupu; hold-out koristim samo za finalni izveštaj. |
| 8 | **LLM bez ključa** znači da su McNemar/kappa na mock izlazu prazni. | Mock rezultati nose oznaku `[MOCK - demonstracija pipeline-a, nije realan LLM rezultat]`. Za realan run dodaš `GROQ_API_KEY` i pokreneš `--provider groq`. |
| 9 | Referentni brojevi sa kojima poredim su 3-klasni, nisu strogo uporedivi sa našim binarnim. | Stavio sam napomenu u README pri poređenju tih referentnih tačaka. |
| 10 | **Char n-grami nisu bili u prvobitnoj baseline matrici** (plan je imao samo reč-n-grame). | Posle baseline-a sam dodao char n-grame (`char_wb` 2-6) i word+char union jer pobeđuju na CV-u (implicitno hvataju morfologiju srpskog); izabrani model je na kraju **svm_char**. |

## Zaključak validacije
Plan pokriva sve eksplicitne zahteve (pretprocesiranje, klasični modeli, tuning i LLM deo, metrike, validacija, tehnologije). Ovih 10 ispravki/dopuna uklanjaju praznine i rizike po bodove koje sam uočio, posebno oko pravila 1 (citiranje) i poštenja oko sintetičkih/mock podataka. Krećem u implementaciju sa svim ovim ugrađenim od starta.
