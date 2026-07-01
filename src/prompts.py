"""
razlicite varijante prompta za zero-shot klasifikaciju preko LLM-a.

imam tri: bazican, sa definicijom i one-shot.
svi su na srpskom i traze strogo strukturiran izlaz
(`NEGATIVNA` / `NIJE_NEGATIVNA`), da bih posle mogao pouzdano da ih parsiram.
"""
from __future__ import annotations

SYSTEM = (
    "Ti si precizan klasifikator sentimenta recenzija proizvoda na srpskom jeziku. "
    "Odgovaraš isključivo jednom rečju, bez objašnjenja."
)

_INSTRUKCIJA = (
    "Odgovori SAMO jednom reči, tačno jednom od: NEGATIVNA ili NIJE_NEGATIVNA. "
    "Bez dodatnog teksta."
)


def basic_prompt(review: str) -> str:
    """varijanta 1, bazicna: samo pita da li je recenzija negativna."""
    return (
        f"Da li je sledeća recenzija proizvoda negativna?\n\n"
        f"Recenzija: \"{review}\"\n\n"
        f"{_INSTRUKCIJA}"
    )


def defined_prompt(review: str) -> str:
    """varijanta 2: dodajem definiciju sta tacno smatram negativnom recenzijom."""
    return (
        "Zadatak: klasifikuj recenziju proizvoda kao NEGATIVNA ili NIJE_NEGATIVNA.\n\n"
        "Definicija: recenzija je NEGATIVNA ako kupac izražava nezadovoljstvo "
        "proizvodom, isporukom ili korisničkom podrškom - npr. kvar, prevara, "
        "kašnjenje, loš kvalitet, žaljenje zbog kupovine. Pazi na negaciju: "
        "'nije loše' i 'nije loš' su POZITIVNI iskazi (NIJE_NEGATIVNA). "
        "Neutralne i pozitivne recenzije su NIJE_NEGATIVNA.\n\n"
        f"Recenzija: \"{review}\"\n\n"
        f"{_INSTRUKCIJA}"
    )


# jedan primer za one-shot, namerno negativan i sa jasnim razlogom
_ONESHOT_EXAMPLE = (
    "Primer:\n"
    "Recenzija: \"Stiglo polomljeno i niko se ne javlja na reklamaciju, "
    "bačen novac.\"\n"
    "Odgovor: NEGATIVNA\n\n"
)


def oneshot_prompt(review: str) -> str:
    """varijanta 3, one-shot: prvo pokazem jedan primer pa tek onda postavim pitanje."""
    return (
        "Klasifikuj recenziju proizvoda kao NEGATIVNA ili NIJE_NEGATIVNA.\n\n"
        f"{_ONESHOT_EXAMPLE}"
        f"Sada klasifikuj sledeću recenziju:\n"
        f"Recenzija: \"{review}\"\n\n"
        f"{_INSTRUKCIJA}"
    )


PROMPTS = {
    "basic": basic_prompt,
    "defined": defined_prompt,
    "oneshot": oneshot_prompt,
}
