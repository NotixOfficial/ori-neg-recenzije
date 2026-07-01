"""
korak 5 - LLM zero-shot klasifikacija.

prvih `max_reviews` recenzija iz hold-out test skupa propustim kroz LLM, i to za
sve 3 prompt varijante (basic, defined, oneshot). sve sirove odgovore snimam u
results/llm/raw_<provider>_<prompt>.json, da analizu mogu da radim posle bez novih
poziva (da ne trosim API).

provajder se cita iz config.yaml (llm.provider): 'groq' | 'anthropic' | 'mock'.
ako nema API kljuca pada na 'mock' (offline), pa su ti rezultati jasno obelezeni
kao mock i ne znace nista realno - sluze samo da se vidi da pipeline radi.

usput merim i vreme inferencije (sek po recenziji) za tabelu cene/latencije.

pokretanje:  python scripts/05_llm_classify.py [--provider groq]
"""
import _bootstrap  # noqa: F401
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.config import load_config_cli, set_global_seed, ensure_dirs
from src.llm_classifier import LLMClassifier

try:
    from dotenv import load_dotenv
    from src.config import PROJECT_ROOT
    # dajem eksplicitnu putanju jer find_dotenv() ume da pukne na nekim verzijama Pythona
    load_dotenv(dotenv_path=str(PROJECT_ROOT / ".env"))
except Exception:
    pass


def main():
    cfg = load_config_cli()
    set_global_seed(cfg["seed"])
    ensure_dirs(cfg)
    llm_dir = Path(cfg["paths"]["llm_dir"])

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--provider", default=cfg["llm"]["provider"])
    ap.add_argument("--max-reviews", type=int, default=cfg["llm"]["max_reviews"])
    args = ap.parse_args()

    provider = args.provider
    model = (cfg["llm"]["groq_model"] if provider == "groq"
             else cfg["llm"]["anthropic_model"] if provider == "anthropic"
             else "mock")
    tag = f"{provider}_{(model or 'mock').replace('/', '-').replace('.', '-')}"

    test = pd.read_csv(cfg["paths"]["processed_dir"] + "/test.csv")
    n = min(args.max_reviews, len(test))
    subset = test.iloc[:n].copy()
    subset.to_csv(llm_dir / "llm_test_subset.csv", index=False)
    texts = subset["text"].astype(str).tolist()

    clf = LLMClassifier(provider=provider, model=model,
                        request_pause_s=cfg["llm"]["request_pause_s"],
                        max_retries=cfg["llm"]["max_retries"],
                        truncate_chars=cfg["llm"]["truncate_chars"],
                        seed=cfg["seed"])

    print(f"LLM klasifikacija: provider={provider} model={model} n={n}")
    if provider == "mock":
        print("  >>> MOCK režim (offline). Rezultati su demonstracija pipeline-a, "
              "NE realan LLM nalaz. Za realan run: --provider groq (uz GROQ_API_KEY).")

    timing = {}
    for prompt in cfg["llm"]["prompts"]:
        out = llm_dir / f"raw_{tag}_{prompt}.json"
        t0 = time.time()
        res = clf.classify_batch(texts, prompt_name=prompt, out_path=str(out), resume=True)
        dt = time.time() - t0
        timing[prompt] = dt / max(n, 1)
        methods = pd.Series([r["parse_method"] for r in res]).value_counts().to_dict()
        npos = sum(r["label"] for r in res)
        print(f"  [{prompt}] {n} primera za {dt:.1f}s ({timing[prompt]*1000:.1f} ms/rec) "
              f"| neg={npos} | parse={methods}")

    with open(llm_dir / f"timing_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"provider": provider, "model": model, "n": n,
                   "sec_per_review": timing}, f, ensure_ascii=False, indent=2)
    print(f"Sačuvano u {llm_dir} (raw_*.json, timing_*.json, llm_test_subset.csv)")


if __name__ == "__main__":
    main()
