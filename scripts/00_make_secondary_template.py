"""
korak 0 - sekundarni skup recenzija proizvoda.

pravi dva fajla:
  1. product_reviews_TEMPLATE.csv  - prazan sablon (zaglavlje + kratko uputstvo).
  2. product_reviews_sample.csv    - par primera recenzija na srpskom koje sam
     sam napisao (jasno oznaceni kao sinteticki, da se ne pomesaju sa pravim).

ovo nisu recenzije skinute sa platformi. ideja je da se kasnije rucno prikupi
nekih 300-500 pravih recenzija (limundo, kupujemprodajem), anonimizovano, bez
scraping-a. ovaj mali sinteticki uzorak postoji samo da bih prenos na drugi
domen i poredjenje sa LLM-om mogao odmah da testiram. kad budem imao prave
podatke, samo zamenim product_reviews.csv skupom iste seme i pustim pipeline opet.

primere sam birao da pokriju ono sto zna da zezne model: negaciju ("nije lose"),
zargon ("katastrofa", "haos"), mesanje latinice i cirilice, kratke i duge recenzije.

pokretanje:  python scripts/00_make_secondary_template.py
"""
import _bootstrap  # noqa: F401
import csv
from pathlib import Path

from src.config import load_config_cli

# redovi su (text, label, platform, category); label 1=negativna, 0=ne-negativna
SAMPLE = [
    # ---- negativne (1): kvar / kasnjenje / prevara / los kvalitet ----
    ("Naručio telefon, stiglo polomljeno staklo i niko se ne javlja na reklamaciju. Katastrofa.", 1, "limundo", "elektronika"),
    (" Не ради после два дана, потпуно бачен новац. Не препоручујем овог продавца.", 1, "kupujemprodajem", "elektronika"),
    ("Slušalice su stigle, ali jedna strana uopšte ne radi. Razočaran sam.", 1, "limundo", "elektronika"),
    ("Čekao isporuku tri nedelje, na kraju mi stigao pogrešan model. Haos od organizacije.", 1, "kupujemprodajem", "odeća"),
    ("Patike potpuno drugačije od slike, materijal grozan, posle nedelju dana se raspale.", 1, "limundo", "obuća"),
    ("Prodavac obećao original, dobio očiglednu kopiju. Čista prevara.", 1, "kupujemprodajem", "satovi"),
    ("Baterija se prazni za sat vremena, užasno. Tražim povraćaj novca.", 1, "limundo", "elektronika"),
    ("Stiglo oštećeno u transportu, ambalaža bukvalno zgužvana. Nikad više.", 1, "kupujemprodajem", "kućni aparati"),
    ("Aparat pravi čudan zvuk i greje se preterano, plašim se da ga uključim.", 1, "limundo", "kućni aparati"),
    ("Veličina ne odgovara opisu, poslao sam poruku pre 5 dana - nikakav odgovor.", 1, "kupujemprodajem", "odeća"),
    ("Najgora kupovina ikada, proizvod lažan a prodavac bezobrazan.", 1, "limundo", "kozmetika"),
    ("Tastatura ima nekoliko tastera koji ne reaguju, vraćam je.", 1, "kupujemprodajem", "elektronika"),
    ("Boja izbledela posle prvog pranja, kvalitet ispod svake kritike.", 1, "limundo", "odeća"),
    ("Punjač se ugrejao toliko da je počeo da se topi, opasno i neispravno.", 1, "kupujemprodajem", "elektronika"),
    ("Plaćeno a paket nikad nije stigao, prijavljujem prevaru.", 1, "limundo", "ostalo"),
    ("Miš dvoklika sam od sebe, fabrička greška, razočaranje.", 1, "kupujemprodajem", "elektronika"),
    ("Sat kasni nekoliko minuta dnevno, za te pare očekivao sam mnogo bolje.", 1, "limundo", "satovi"),
    ("Torba ima šavove koji su odmah popustili, totalno smeće.", 1, "kupujemprodajem", "modni dodaci"),
    ("Telefon se gasi nasumično, servis kaže da nema garancije. Bedno.", 1, "limundo", "elektronika"),
    ("Stiglo bez punjača iako je u oglasu pisalo da ga ima. Obmana.", 1, "kupujemprodajem", "elektronika"),
    ("Krema izazvala iritaciju, miris užasan, bacam je.", 1, "limundo", "kozmetika"),
    ("Monitor ima mrtve piksele na sredini, neupotrebljiv za rad.", 1, "kupujemprodajem", "elektronika"),
    ("Naručena bela, stigla siva majica. Plus zakasnila. Loše iskustvo.", 1, "limundo", "odeća"),
    ("Usisivač jedva vuče, slabiji od starog, šteta para.", 1, "kupujemprodajem", "kućni aparati"),
    ("Ekran počeo da treperi posle par dana, očajno.", 1, "limundo", "elektronika"),

    # ---- ne-negativne (0): pozitivne ----
    ("Brza isporuka, proizvod tačno kao na slici, preporučujem prodavca!", 0, "limundo", "elektronika"),
    ("Одличан квалитет за ту цену, веома сам задовољан куповином.", 0, "kupujemprodajem", "odeća"),
    ("Telefon radi besprekorno, baterija traje ceo dan. Sjajno.", 0, "limundo", "elektronika"),
    ("Stiglo brže nego što sam očekivao, sve pohvale prodavcu.", 0, "kupujemprodajem", "obuća"),
    ("Patike udobne, veličina tačna, nosim ih svaki dan. Vredi.", 0, "limundo", "obuća"),
    ("Komunikacija sa prodavcem odlična, proizvod original, sve pet.", 0, "kupujemprodajem", "satovi"),
    ("Kvalitet materijala iznad očekivanja, definitivno kupujem opet.", 0, "limundo", "odeća"),
    ("Super proizvod, lako se koristi, porodica oduševljena.", 0, "kupujemprodajem", "kućni aparati"),
    ("Tastatura tiha i prijatna za kucanje, zadovoljan sam.", 0, "limundo", "elektronika"),
    ("Sve stiglo upakovano i čitavo, fenomenalno iskustvo.", 0, "kupujemprodajem", "kozmetika"),
    ("Slušalice imaju odličan zvuk, vredi svaki dinar.", 0, "limundo", "elektronika"),
    ("Brza i ljubazna komunikacija, robu šaljem svima na preporuku.", 0, "kupujemprodajem", "modni dodaci"),
    ("Sat prelep uživo, još lepši nego na slici, presrećan sam.", 0, "limundo", "satovi"),
    ("Miš precizan, baterija dugo traje, sve top.", 0, "kupujemprodajem", "elektronika"),
    ("Krema divno miriše i koža je mekša, preporuka.", 0, "limundo", "kozmetika"),

    # ---- ne-negativne (0): neutralne / sa negacijom (zamke tipa "nije lose") ----
    ("Nije loše za tu cenu, radi solidno, ispunilo osnovna očekivanja.", 0, "limundo", "elektronika"),
    ("Telefon nije loš, baterija prosečna ali za svakodnevnu upotrebu sasvim ok.", 0, "kupujemprodajem", "elektronika"),
    ("Proizvod stigao na vreme, ništa posebno ali ni loše, korektno.", 0, "limundo", "odeća"),
    ("Materijal nije savršen, ali za ovu cenu ne može se zameriti.", 0, "kupujemprodajem", "odeća"),
    ("Dobio sam tačno ono što je opisano, bez iznenađenja, u redu.", 0, "limundo", "ostalo"),
    ("Standardna roba, funkcioniše kako treba, nemam zamerki.", 0, "kupujemprodajem", "kućni aparati"),
    ("Isporuka prosečna, proizvod radi, za sad zadovoljan.", 0, "limundo", "elektronika"),
    ("Nije najbolje na tržištu ali svoju funkciju obavlja pristojno.", 0, "kupujemprodajem", "elektronika"),
    ("Pakovanje uredno, uputstvo jasno, koristim bez problema.", 0, "limundo", "kućni aparati"),
    ("Sve ok, stiglo kako je dogovoreno, hvala prodavcu.", 0, "kupujemprodajem", "modni dodaci"),

    # ---- jos negativnih, ali sa suptilnijim signalom ----
    ("Očekivao sam mnogo više, kvalitet osrednji a podrška ne odgovara na mejlove.", 1, "limundo", "elektronika"),
    ("Proizvod radi ali je stigao izgreban i prljav, neprijatno iznenađenje.", 1, "kupujemprodajem", "kućni aparati"),
    ("Cena previsoka za ovakav kvalitet, kajem se zbog kupovine.", 1, "limundo", "odeća"),
    ("Posle ažuriranja softver se stalno ruši, postalo neupotrebljivo.", 1, "kupujemprodajem", "elektronika"),
    ("Garancija navodno postoji ali servis ignoriše sve pozive.", 1, "limundo", "elektronika"),
]


def main():
    cfg = load_config_cli()
    out_dir = Path(cfg["paths"]["secondary_sample"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    header = ["id", "text", "label", "platform", "category",
              "relabel", "date_collected", "note"]

    # prvo prazan sablon
    tmpl = out_dir / "product_reviews_TEMPLATE.csv"
    with open(tmpl, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerow(["1", "<anonimizovan tekst recenzije>", "1=neg / 0=ne-neg",
                    "limundo/kupujemprodajem", "kategorija", "(opciono druga oznaka)",
                    "YYYY-MM-DD", "ručno prikupljeno, anonimizovano"])

    # pa ilustrativni uzorak.
    # da bih mogao da pokazem koliko je oznacavanje stabilno (test-retest), 20
    # primera (10 negativnih 1-10 + 10 ne-negativnih 26-35, hocu obe klase da
    # kappa ima smisla) dobija drugu oznaku istu kao prva, osim 2 koja namerno
    # preokrenem da simuliram da se covek predomislio. ostali ostaju prazni.
    RELABEL_IDX = set(range(1, 11)) | set(range(26, 36))
    RELABEL_FLIP = {5, 30}  # indeksi (od 1) gde se druga oznaka razlikuje od prve
    sample = Path(cfg["paths"]["secondary_sample"])
    with open(sample, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, (text, label, platform, cat) in enumerate(SAMPLE, 1):
            if i in RELABEL_IDX:
                relabel = 1 - label if i in RELABEL_FLIP else label
            else:
                relabel = ""
            w.writerow([i, text, label, platform, cat, relabel, "2026-06-01",
                        "ILUSTRATIVNO-SINTETICKI (nije sa platforme)"])

    n_neg = sum(1 for r in SAMPLE if r[1] == 1)
    print(f"Template: {tmpl}")
    print(f"Uzorak:   {sample}  | ukupno {len(SAMPLE)} (neg={n_neg}, ne-neg={len(SAMPLE)-n_neg})")
    print("NAPOMENA: sintetički uzorak - zameniti realnim ručno prikupljenim skupom.")


if __name__ == "__main__":
    main()
