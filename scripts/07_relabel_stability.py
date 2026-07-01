"""
korak 7 - koliko je stabilno (pouzdano) moje sopstveno oznacavanje.

ideja: uzmem deo sekundarnog skupa i iste primere oznacim ponovo posle par dana,
pa vidim koliko se oznake poklapaju. posto sve oznake dolaze od jedne osobe, ovo je
samo gruba mera pouzdanosti oznacavanja, ne nista vise.

ovde racunam:
  - procenat slaganja (raw agreement) izmedju `label` i `relabel`,
  - Cohen's kappa izmedju prve i druge oznake,
  - listu primera gde se oznake razlikuju.

racunam samo za redove gde je `relabel` popunjen. u sintetickom uzorku je kolona
`relabel` prazna, pa skript samo to javi i izadje (popunjavam je tek kad ponovo
oznacim realan skup).

pokretanje:  python scripts/07_relabel_stability.py
"""
import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd

from src.config import load_config_cli, ensure_dirs
from src.stats_tests import cohen_kappa


def _load_with_relabel(cfg):
    for key in ("secondary_real", "secondary_sample"):
        p = Path(cfg["paths"][key])
        if p.exists():
            df = pd.read_csv(p)
            if "relabel" in df.columns:
                return df, p.name
    return None, None


def main():
    cfg = load_config_cli()
    ensure_dirs(cfg)
    tables = Path(cfg["paths"]["tables_dir"])

    df, src = _load_with_relabel(cfg)
    if df is None:
        print("Nema sekundarnog skupa sa 'relabel' kolonom.")
        return

    # samo redovi gde je relabel zaista popunjen (nije NaN ni prazan string)
    sub = df[df["relabel"].notna() & (df["relabel"].astype(str).str.strip() != "")].copy()
    out = tables / "relabel_stability.md"

    if len(sub) == 0:
        msg = (f"# Stabilnost označavanja (test-retest)\n\n"
               f"Kolona `relabel` u `{src}` je prazna - nema ponovo označenih primera.\n\n"
               f"> Student popunjava `relabel` nakon ponovnog označavanja uzorka "
               f"(nekoliko dana kasnije) pa ponovo pokreće ovaj skript. "
               f"Tada se računa raw agreement i Cohen's kappa između prve i druge oznake.\n")
        out.write_text(msg, encoding="utf-8")
        print(f"'relabel' je prazna (0 ponovo označenih). Uputstvo zapisano u {out.name}.")
        return

    a = sub["label"].astype(int).to_numpy()
    b = sub["relabel"].astype(int).to_numpy()
    agree = float((a == b).mean())
    kappa = cohen_kappa(a, b)
    diffs = sub[a != b]

    with open(out, "w", encoding="utf-8") as f:
        f.write("# Stabilnost označavanja (test-retest)\n\n")
        f.write(f"Izvor: `{src}`, ponovo označenih primera: **{len(sub)}**.\n\n")
        f.write(f"- Raw agreement (slaganje): **{agree:.3f}**\n")
        f.write(f"- Cohen's kappa (prva vs druga oznaka): **{kappa:.3f}**\n\n")
        f.write(f"Primeri sa različitom oznakom: {len(diffs)}\n\n")
        if len(diffs):
            f.write(diffs[["text", "label", "relabel"]].to_markdown(index=False))
    print(f"Stabilnost: agreement={agree:.3f}, kappa={kappa:.3f} ({len(sub)} primera). -> {out.name}")


if __name__ == "__main__":
    main()
