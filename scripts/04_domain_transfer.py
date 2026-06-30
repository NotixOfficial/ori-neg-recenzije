"""
korak 4 - domain transfer, meni najzanimljiviji eksperiment.

ovde uzimam najbolji klasican model (treniran na SerbMR filmovima) i pustim ga
na sekundarni skup recenzija proizvoda, bez ikakvog dotreniravanja. gledam koliko
padne kad predje iz film-domena u proizvod-domen.

pazi: ako se vrti na sintetickom uzorku, brojevi su samo ilustrativni (detalji u
docs/06_sekundarni_skup.md). pravi zakljucak tek kad ubacim realan skup.

pokretanje:  python scripts/04_domain_transfer.py
"""
import _bootstrap  # noqa: F401
import json
from pathlib import Path

import joblib

from src.config import load_config_cli, ensure_dirs
from src.data_loader import load_secondary
from src.evaluation import evaluate, get_scores, format_metrics, plot_confusion


def main():
    cfg = load_config_cli()
    ensure_dirs(cfg)
    tables = Path(cfg["paths"]["tables_dir"])
    figs = Path(cfg["paths"]["figures_dir"])

    model_path = Path(cfg["paths"]["models_dir"]) / "best_model.joblib"
    if not model_path.exists():
        raise SystemExit("Nema best_model.joblib - prvo pokreni scripts/03_tune.py")
    model = joblib.load(model_path)
    meta = json.loads((Path(cfg["paths"]["models_dir"]) / "best_model_meta.json").read_text(encoding="utf-8"))

    # ako postoji realan skup koristim njega, inace padam na sinteticki uzorak
    real = load_secondary(cfg["paths"]["secondary_real"])
    if real is not None:
        df, synthetic = real, False
    else:
        df = load_secondary(cfg["paths"]["secondary_sample"])
        synthetic = True
    if df is None:
        raise SystemExit("Nema sekundarnog skupa - pokreni scripts/00_make_secondary_template.py")

    tag = "[ILUSTRATIVNO - sintetički uzorak]" if synthetic else "[REALAN skup]"
    texts = df["text"].astype(str).tolist()
    y = df["label"].to_numpy()
    y_pred = model.predict(texts)
    y_score = get_scores(model, texts)
    m = evaluate(y, y_pred, y_score)

    print(f"Domain transfer {tag}  (n={len(y)})")
    print(f"  Model: {meta['model_name']} (treniran na SerbMR filmovima)")
    print(f"  PROIZVOD-domen: {format_metrics(m)}")
    print(f"  Za poređenje, FILM-domen (SerbMR test): f1_macro={meta['test_metrics']['f1_macro']}")

    plot_confusion(y, y_pred, str(figs / "confusion_domain_transfer.png"),
                   f"Domain transfer (proizvodi) {tag}")

    drop = meta["test_metrics"]["f1_macro"] - m["f1_macro"]
    with open(tables / "domain_transfer.md", "w", encoding="utf-8") as f:
        f.write(f"# Domain transfer: filmovi -> proizvodi  {tag}\n\n")
        f.write(f"Model **{meta['model_name']}** treniran na SerbMR (filmovi), "
                f"testiran na recenzijama proizvoda (n={len(y)}), bez retreninga.\n\n")
        f.write("| domen | f1_macro | f1_neg | recall_neg | precision_neg | accuracy |\n")
        f.write("|---|---|---|---|---|---|\n")
        tm = meta["test_metrics"]
        f.write(f"| filmovi (SerbMR test) | {tm['f1_macro']} | {tm['f1_neg']} | "
                f"{tm['recall_neg']} | {tm['precision_neg']} | {tm['accuracy']} |\n")
        f.write(f"| proizvodi (sekundarni) | {m['f1_macro']:.4f} | {m['f1_neg']:.4f} | "
                f"{m['recall_neg']:.4f} | {m['precision_neg']:.4f} | {m['accuracy']:.4f} |\n\n")
        f.write(f"**Razlika macro F1 (film - proizvod) = {drop:.4f}.** ")
        if synthetic:
            f.write("\n\n> Rezultat je ILUSTRATIVAN (sintetički uzorak, n=%d, ručno pisan). "
                    "Negativna razlika (model deluje 'bolje' na proizvodima) je posledica toga "
                    "što su sintetički primeri lako prepoznatljivi, a ne stvarne robusnosti. "
                    "Za validan zaključak zameniti realnim skupom recenzija.\n" % len(y))
    print(f"  Razlika macro F1 (film - proizvod) = {drop:.4f}")
    print("Sačuvano: domain_transfer.md, confusion_domain_transfer.png")


if __name__ == "__main__":
    main()
