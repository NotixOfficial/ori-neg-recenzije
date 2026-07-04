# Poređenje klasičnih ML modela sa LLM-om

> Ovo je centralno pitanje celog projekta: da li jeftin klasičan model može da parira LLM-u na ovom zadatku.

## Postavka
Isti hold-out test skup (plus sekundarni skup) propuštam kroz LLM u zero-shot režimu, dakle bez ikakvog fine-tuninga.
- **Primarni LLM:** Llama 3.3 70B (predlog je navodio 3.1; 3.1-70b je deprekovan na Groq-u) preko **Groq API** (besplatan do dnevnog limita). Kod podržava i druge Groq modele jer se ponuda menja, pa sam to izvukao u `config.yaml`.
- **Sekundarni (bonus):** Claude Haiku ili GPT-4o-mini, ako mi ostane vremena/credita.

## Implementacija (`src/llm_classifier.py`, `scripts/05_llm_classify.py`)
- **Provajderi:** `groq`, `anthropic` (opciono), i `mock` (offline, deterministički - koristim ga da istestiram ceo pipeline bez ključa i bez mreže).
- **Batchovanje + rate-limit handling:** eksponencijalni backoff na 429/5xx, podesiv razmak između poziva, checkpoint-ovanje tako da mogu da nastavim ako nešto pukne usred posla.
- **Parsiranje odgovora:** regex izvlači labelu (`negativn` / `pozitivn` / `neutraln`, pa to svedem na binarno), uz fallback heuristiku za slučaj da model vrati nešto neočekivano.
- **Sve raw odgovore čuvam u JSON** (`results/llm/raw_<model>_<prompt>.json`) pa analizu radim naknadno, bez novih API poziva (i bez dodatnog troška).

> Bez ključa (autonomni režim): `provider=mock` simulira odgovore (uzima labelu i doda malo šuma) tako da ceo lanac - batch, parsiranje, fallback, McNemar, kappa, kvadranti - prođe end-to-end. Realan rezultat dobijem kad dodam `GROQ_API_KEY` u `.env` i pokrenem sa `--provider groq`.

## Prompt eksperiment
Probavam tri varijante prompta:
1. **Bazičan** - samo tražim klasifikaciju (negativna / nije negativna).
2. **Sa definicijom** - prvo definišem šta je „negativna recenzija sa razlogom", pa onda tražim klasifikaciju.
3. **One-shot** - dam jedan primer (recenzija + očekivani odgovor) pre pravog pitanja.

Svi prompt-ovi stoje u `src/prompts.py`, na srpskom su i traže strogo strukturiran izlaz (npr. samo `NEGATIVNA` / `NIJE_NEGATIVNA`) da bih ih pouzdano isparsirao.

## Metrike specifične za poređenje (`src/stats_tests.py`)
- **McNemar test** - poredi dva klasifikatora na istom test skupu (`statsmodels.stats.contingency_tables.mcnemar`). Ovo mi je glavni statistički test za klasičan-vs-LLM.
- **Cohen's kappa** - saglasnost predikcija klasičnog modela i LLM-a (`sklearn.metrics.cohen_kappa_score`).
- **Analiza grešaka po kvadrantima:** uzimam po 20 primera iz {LLM tačan / klasičan ne}, {klasičan tačan / LLM ne}, {oba tačna}, {oba pogrešna} i to ide u `results/tables/quadrants.md`.
- **Vreme inferencije i cena:** sekundi po recenziji i $ na 1000 inferencija (klasičan model ~0$, vrti se lokalno; LLM po Groq ceni). Ovo je praktičan argument za deployment.

## Izlaz
- `results/llm/raw_*.json` (svi odgovori), `results/tables/llm_metrics.md`.
- `results/tables/mcnemar.md`, `cohens_kappa.md`, `quadrants.md`, `cost_latency.md`.
- `results/figures/prompt_comparison.png`.

## Testovi
- Parser ispravno mapira raznovrsne LLM izlaze, a fallback se aktivira kad dobije smeće.
- Mock provajder je deterministički reproducibilan (seed).
- McNemar/kappa daju očekivane vrednosti na sintetičkim contingency tabelama.
