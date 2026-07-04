# Sekundarni skup - ručno prikupljene recenzije proizvoda

> Uloga: out-of-domain test (domain transfer) plus provera koliko stabilno označavam.

## Šta treba
- ~300-500 recenzija proizvoda sa javnih sekcija srpskih e-commerce platformi (Limundo, KupujemProdajem).
- Ručno prikupljanje u browseru, bez automatizovanog scraping-a.
- Korisnička imena anonimizovana pre čuvanja.
- Isključivo akademska upotreba, bez distribucije.
- Koristi se samo kao out-of-domain test, nikad za trening/tuning.

## Šema podataka (`data/secondary/product_reviews.csv`)
| Kolona | Tip | Opis |
|---|---|---|
| `id` | int | redni broj |
| `text` | str | tekst recenzije (anonimizovan) |
| `label` | int | 1 = negativna, 0 = ne-negativna (ručna oznaka) |
| `platform` | str | `limundo` / `kupujemprodajem` / ... |
| `category` | str | kategorija proizvoda (npr. elektronika, odeća) |
| `relabel` | int/NA | druga oznaka (nakon par dana) za proveru stabilnosti |
| `date_collected` | str | datum prikupljanja |

Ciljno obeležje je `label`. `relabel` popunjavam na uzorku da grubo izmerim koliko je moje sopstveno označavanje pouzdano (test-retest).

## Anonimizacija
- Skripta uklanja korisnička imena, @handle-ove, telefone i e-mailove pre čuvanja.
- U repozitorijum ide samo anonimizovan tekst.

## Status u ovoj implementaciji
Da budem transparentan: prikupljanje realnih recenzija je ručni zadatak (eksplicitno se traži ručno, bez scraping-a). Da bi ceo pipeline (domain transfer + LLM poređenje) mogao odmah da se vrti i testira, u repozitorijumu stoji:

1. **`product_reviews_TEMPLATE.csv`** - prazan šablon sa zaglavljem i uputstvom.
2. **`product_reviews_sample.csv`** - manji skup ručno napisanih, ilustrativnih primera recenzija proizvoda na srpskom (jasno označeni kao sintetički/placeholder). Pokrivaju jezičke izazove koji me zanimaju: negaciju („nije loše"), žargon („katastrofa", „haos"), mešanje latinice/ćirilice, kratke vs duge recenzije. Služe da pipeline radi i da mogu da demonstriram metodologiju.

> Sintetički uzorak nije prikupljen sa platformi i nije zamena za realan skup. README i kod ga eksplicitno tako označavaju. Zamenjuje se realnim, anonimizovanim skupom (CSV iste šeme) i ponovo se pokrene `scripts/04_domain_transfer.py`, bez ikakve izmene koda.

Ovo je svesna odluka iz dva razloga: (a) poštenje - ne predstavljam izmišljene podatke kao prave; (b) funkcionalnost - domain transfer i poređenje sa LLM-om rade end-to-end.
