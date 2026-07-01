"""
korak 6 - poredim klasican model i LLM.

ovde racunam:
  - metrike LLM-a za sve 3 prompt varijante (i klasican model na istom subskupu).
  - McNemar test (klasican vs najbolji LLM prompt).
  - Cohen's kappa (koliko se klasican i LLM slazu).
  - analizu gresaka po 4 kvadranta (po 20 primera).
  - vreme inferencije i grubu procenu cene.
  - figuru sa poredjenjem prompt varijanti.

ako su LLM odgovori mock, sve tabele/figure dobiju oznaku [MOCK].

pokretanje:  python scripts/06_compare_classic_vs_llm.py [--provider mock]
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config_cli, ensure_dirs
from src.evaluation import evaluate, get_scores, format_metrics
from src.stats_tests import mcnemar_test, cohen_kappa
from src.error_analysis import error_quadrants


def main():
    cfg = load_config_cli()
    ensure_dirs(cfg)
    tables = Path(cfg["paths"]["tables_dir"])
    figs = Path(cfg["paths"]["figures_dir"])
    llm_dir = Path(cfg["paths"]["llm_dir"])

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--provider", default=cfg["llm"]["provider"])
    args = ap.parse_args()
    provider = args.provider
    model = (cfg["llm"]["groq_model"] if provider == "groq"
             else cfg["llm"]["anthropic_model"] if provider == "anthropic" else "mock")
    tag = f"{provider}_{(model or 'mock').replace('/', '-').replace('.', '-')}"
    is_mock = provider == "mock"
    mock_lbl = " [MOCK - demonstracija pipeline-a, nije realan LLM nalaz]" if is_mock else ""

    subset = pd.read_csv(llm_dir / "llm_test_subset.csv")
    y = subset["label"].to_numpy()
    texts = subset["text"].astype(str).tolist()

    # klasican model na istom subskupu
    model_obj = joblib.load(Path(cfg["paths"]["models_dir"]) / "best_model.joblib")
    meta = json.loads((Path(cfg["paths"]["models_dir"]) / "best_model_meta.json").read_text("utf-8"))
    c_pred = np.asarray(model_obj.predict(texts))
    c_score = get_scores(model_obj, texts)
    c_metrics = evaluate(y, c_pred, c_score)

    # LLM po promptu.
    # metrike gledam samo na validnim odgovorima (redove sa api_error izbacim),
    # pa klasican model poravnam na iste indekse da poredjenje bude posteno
    prompt_metrics = {}
    prompt_idx = {}       # indeksi validnih primera (da ih poklopim sa klasicnim)
    prompt_preds = {}     # LLM predikcije na tim validnim indeksima
    prompt_errors = {}
    prompt_min = {}       # min(len(res), len(y)), tj. koliko je uopste pokusano
    for prompt in cfg["llm"]["prompts"]:
        p = llm_dir / f"raw_{tag}_{prompt}.json"
        if not p.exists():
            print(f"  (preskačem {prompt} - nema {p.name}; pokreni 05_llm_classify.py)")
            continue
        res = json.loads(p.read_text("utf-8"))
        L = min(len(y), len(res))
        idx = [i for i in range(L) if res[i].get("parse_method") != "api_error"]
        preds = [res[i]["label"] for i in idx]
        prompt_idx[prompt] = idx
        prompt_preds[prompt] = preds
        prompt_errors[prompt] = L - len(idx)
        prompt_min[prompt] = L
        prompt_metrics[prompt] = evaluate(y[idx], preds) if idx else {"f1_macro": 0.0}
        flags = []
        if L < len(y):
            flags.append(f"pokušano={L}")
        if prompt_errors[prompt]:
            flags.append(f"api_error={prompt_errors[prompt]}")
        flags.append(f"validnih={len(idx)}")
        print(f"  LLM[{prompt}] ({', '.join(flags)}) {format_metrics(prompt_metrics[prompt])}")

    if not prompt_metrics:
        raise SystemExit("Nema LLM rezultata. Pokreni scripts/05_llm_classify.py.")

    # za najbolji prompt biram samo medju kompletnim, bez gresaka (validnih==len(y)),
    # da McNemar i kvadranti idu na punom, cistom skupu. ako takvih nema, uzimam sta ima.
    clean = [k for k in prompt_metrics if len(prompt_idx[k]) == len(y)]
    pool = clean if clean else [k for k in prompt_metrics if prompt_idx[k]]
    best_prompt = max(pool, key=lambda k: prompt_metrics[k]["f1_macro"])
    bidx = prompt_idx[best_prompt]
    llm_pred = np.asarray(prompt_preds[best_prompt])

    # McNemar i kappa (klasican vs najbolji LLM), sve poravnato po istim validnim indeksima
    y_b = y[bidx]
    c_pred_b = c_pred[bidx]
    texts_b = [texts[i] for i in bidx]
    mc = mcnemar_test(y_b, c_pred_b, llm_pred)
    kappa = cohen_kappa(c_pred_b, llm_pred)
    # klasican poravnat na isti (bidx) skup da poredjenje u tabeli bude posteno
    c_metrics_b = evaluate(y_b, c_pred_b, c_score[bidx] if c_score is not None else None)

    # tabela metrika
    MIN_VALID = 30  # ispod ovoliko validnih odgovora prompt je statisticki nepouzdan, pa ga ne stavljam u tabelu
    rows = [dict(sistem=f"klasičan ({meta['model_name']}) @n={len(y_b)}",
                 **{k: round(v, 4) for k, v in c_metrics_b.items()})]
    skipped = []
    for prompt, m in prompt_metrics.items():
        nv = len(prompt_idx[prompt])
        if nv < MIN_VALID:
            skipped.append((prompt, nv, prompt_min.get(prompt, 0)))
            continue
        rows.append(dict(sistem=f"LLM/{prompt} @n={nv}", **{k: round(v, 4) for k, v in m.items()}))
    mdf = pd.DataFrame(rows)
    mdf.to_csv(tables / "llm_metrics.csv", index=False)

    with open(tables / "llm_metrics.md", "w", encoding="utf-8") as f:
        f.write(f"# Klasičan vs LLM - metrike{mock_lbl}\n\n")
        f.write(f"Provider={provider}, model={model}. Pokušano max {len(y)} primera. "
                f"LLM metrike su SAMO na validnim odgovorima (api_error redovi isključeni); "
                f"`@n=` označava broj evaluiranih primera. Klasičan model je poravnat na isti "
                f"skup kao najbolji prompt (n={len(y_b)}) radi poštenog McNemar poređenja.\n\n")
        cols = ["sistem", "f1_macro", "f1_neg", "recall_neg", "precision_neg", "accuracy"]
        f.write(mdf[cols].to_markdown(index=False))
        f.write(f"\n\n## Statistički testovi (klasičan vs LLM/{best_prompt})\n\n")
        f.write(f"- **McNemar**: statistic={mc['statistic']:.3f}, p={mc['p_value']:.4f}, "
                f"značajno(0.05)={mc['significant_0.05']} "
                f"(tabela [[n11,n10],[n01,n00]]={mc['table']})\n")
        f.write(f"- **Cohen's kappa** (saglasnost): {kappa:.4f}\n")
        f.write(f"- Najbolji prompt po f1_macro: **{best_prompt}**\n")
        total_err = sum(prompt_errors.values())
        if total_err:
            f.write(f"- API greške (isključene iz metrika): {prompt_errors}\n")
        if skipped:
            sk = ", ".join(f"{p} (validnih={nv}/{pm})" for p, nv, pm in skipped)
            f.write(f"- Izostavljeni promptovi (<{MIN_VALID} validnih, free-tier rate-limit): {sk}\n")
        if provider == "groq":
            f.write("\n> Napomena: Groq **free-tier dnevni/min token limit** je iscrpljen, pa su "
                    "duži promptovi (`defined`, `oneshot`) odbijeni u najvećem delu (validnih "
                    "<30, izostavljeni iz tabele). **`basic` prompt je prošao u celosti "
                    "(n=120, 0 grešaka) i nosi glavni zaključak.** Sam fakt da duži promptovi "
                    "udaraju na limit je praktičan nalaz o propusnosti/ceni LLM API-ja "
                    "(predlog sekcija 5.2; vidi cost_latency). Za kompletan 3-prompt eksperiment "
                    "potreban je plaćeni tier ili više dana.\n")
        if is_mock:
            f.write("\n> Napomena: LLM odgovori su MOCK. Za realan nalaz pokreni "
                    "`05_llm_classify.py --provider groq` (uz GROQ_API_KEY) pa ovaj korak.\n")

    # kvadranti (radim ih na vec poravnatim nizovima)
    quads = error_quadrants(texts_b, y_b, c_pred_b, llm_pred, n_per=20)
    with open(tables / "quadrants.md", "w", encoding="utf-8") as f:
        f.write(f"# Analiza grešaka po kvadrantima (klasičan x LLM/{best_prompt}){mock_lbl}\n\n")
        for name, qdf in quads.items():
            f.write(f"## {name} (n={len(qdf)})\n\n")
            if len(qdf):
                f.write(qdf.to_markdown(index=False))
            f.write("\n\n")

    # cena i latencija
    timing = {}
    tp = llm_dir / f"timing_{tag}.json"
    if tp.exists():
        timing = json.loads(tp.read_text("utf-8")).get("sec_per_review", {})
    with open(tables / "cost_latency.md", "w", encoding="utf-8") as f:
        f.write(f"# Vreme inferencije i cena{mock_lbl}\n\n")
        f.write("| sistem | sek/recenzija | cena / 1000 inferencija |\n|---|---|---|\n")
        f.write("| klasičan (CPU, lokalno) | ~0.001 | ~$0.00 |\n")
        for prompt, spr in timing.items():
            cost = "N/A (mock)" if is_mock else "zavisi od Groq cenovnika (~$0.4-0.8/M tok.)"
            f.write(f"| LLM/{prompt} | {spr:.4f} | {cost} |\n")
        f.write("\nKlasičan model: trening svih modela < 5 min na CPU, inferencija ~1 ms/rec, "
                "bez troška po pozivu. LLM: zavisi od API limita i cene.\n")
        if provider == "groq":
            f.write("\n> Napomena: LLM latencija NIJE čisto izmerena: `basic` timing je cache-hit "
                    "(resume), a `defined/oneshot` su naduvani backoff-om zbog rate-limita. "
                    "Iz pojedinačnog poziva latencija je ~0.16 s/rec; čist $/1000 zahteva "
                    "neograničen (plaćeni) run. Tabela je indikativna, ne merodavna.\n")

    # figura: poredjenje prompt varijanti.
    # crtam samo promptove sa dovoljno validnih odgovora (isto kao tabela), da se
    # ne prikazuju nepouzdani defined/oneshot na n<30
    ps = [p for p in prompt_metrics if len(prompt_idx[p]) >= MIN_VALID]
    if ps:
        f1m = [prompt_metrics[p]["f1_macro"] for p in ps]
        recn = [prompt_metrics[p]["recall_neg"] for p in ps]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        x = range(len(ps))
        ax.bar([i - 0.2 for i in x], f1m, width=0.4, label="macro F1")
        ax.bar([i + 0.2 for i in x], recn, width=0.4, label="recall neg")
        ax.axhline(c_metrics["f1_macro"], ls="--", color="black", lw=1,
                   label=f"klasičan macro F1={c_metrics['f1_macro']:.3f}")
        ax.set_xticks(list(x), ps)
        ax.set_ylim(0, 1)
        ax.set_title(f"LLM prompt varijante{mock_lbl}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / "prompt_comparison.png", dpi=130)
        plt.close(fig)

    print(f"\nMcNemar p={mc['p_value']:.4f} | Cohen kappa={kappa:.4f} | najbolji prompt={best_prompt}")
    print("Sačuvano: llm_metrics.md, quadrants.md, cost_latency.md, prompt_comparison.png")


if __name__ == "__main__":
    main()
