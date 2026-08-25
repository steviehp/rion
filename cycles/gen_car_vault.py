"""
gen_car_vault.py -- populate the vault with structured synthetic CAR notes to give the vault-recall
kNN-LM test real, self-similar in-domain data. Consistent markdown templates (recurring sentence
frames) -> held-out notes are highly predictable from the rest -> the regime where token-level kNN
actually helps. Writes to rion_memory/03-Knowledge/cars/ (delete that folder to revert).

Usage:  python cycles/gen_car_vault.py --n 400
"""
import os
import re
import random
import argparse

MAKES = {
    "Toyota": ["Corolla", "Camry", "Supra", "RAV4", "Tacoma", "Prius", "Highlander", "4Runner"],
    "Honda": ["Civic", "Accord", "CR-V", "Pilot", "Odyssey", "HR-V", "Ridgeline"],
    "Ford": ["Mustang", "F-150", "Explorer", "Escape", "Bronco", "Focus", "Ranger"],
    "Chevrolet": ["Corvette", "Camaro", "Silverado", "Tahoe", "Malibu", "Equinox", "Bolt"],
    "BMW": ["M3", "M5", "X5", "330i", "X3", "M2", "i4"],
    "Mercedes-Benz": ["C-Class", "E-Class", "GLC", "S-Class", "A-Class", "GLE", "AMG GT"],
    "Audi": ["A4", "A6", "Q5", "RS5", "Q7", "TT", "e-tron"],
    "Tesla": ["Model 3", "Model S", "Model X", "Model Y", "Cybertruck"],
    "Porsche": ["911", "Cayenne", "Macan", "Panamera", "718 Cayman", "Taycan"],
    "Nissan": ["Altima", "GT-R", "Rogue", "Sentra", "Z", "Frontier", "Leaf"],
    "Subaru": ["Outback", "WRX", "Forester", "Impreza", "BRZ", "Crosstrek"],
    "Mazda": ["Mazda3", "CX-5", "MX-5 Miata", "CX-9", "Mazda6", "CX-30"],
    "Volkswagen": ["Golf", "Jetta", "Tiguan", "Atlas", "GTI", "ID.4", "Passat"],
    "Hyundai": ["Elantra", "Sonata", "Tucson", "Santa Fe", "Kona", "Ioniq 5", "Palisade"],
    "Jeep": ["Wrangler", "Grand Cherokee", "Cherokee", "Compass", "Gladiator"],
    "Lexus": ["IS", "RX", "ES", "NX", "GX", "LC"],
    "Kia": ["Forte", "Sportage", "Telluride", "Sorento", "Stinger", "EV6"],
    "GMC": ["Sierra", "Yukon", "Acadia", "Canyon"],
    "Aston Martin": ["Vantage", "DB11", "DBS", "DBX"],
    "Lamborghini": ["Huracan", "Aventador", "Urus", "Revuelto"],
    "Ferrari": ["Roma", "296 GTB", "SF90 Stradale", "812 Superfast", "Purosangue", "F8 Tributo", "Portofino M", "LaFerrari"],
    "Volvo": ["XC90", "XC60", "XC40", "EX30", "EX90", "S60", "V60"],
    "Mitsubishi": ["Outlander", "Eclipse Cross", "Mirage", "Lancer Evolution"],
    "BYD": ["Han EV", "Seal Premium", "Atto 3", "Dolphin"],
    "Renault": ["Clio", "Zoe", "Megane", "Captur"],
    "McLaren": ["720S", "Artura", "GT", "750S"],
    "Jaguar": ["F-Type", "F-Pace", "I-Pace", "XF"],
    "Land Rover": ["Defender", "Discovery", "Range Rover", "Evoque"],
}
TRIMS = ["Base", "Sport", "Touring", "Limited", "Premium", "GT", "SE", "SEL", "Platinum", "Type R"]
TRUCKS = {"F-150", "Silverado", "Tacoma", "Sierra", "Ranger", "Frontier", "Gladiator", "Canyon",
          "Ridgeline", "Cybertruck"}
SUVS = {"RAV4", "CR-V", "X5", "X3", "GLC", "GLE", "Q5", "Q7", "Cayenne", "Macan", "Rogue", "Forester",
        "CX-5", "CX-9", "CX-30", "Tiguan", "Atlas", "Tucson", "Santa Fe", "Kona", "Palisade", "Wrangler",
        "Grand Cherokee", "Cherokee", "Compass", "RX", "NX", "GX", "Sportage", "Telluride", "Sorento",
        "Yukon", "Acadia", "Tahoe", "Equinox", "Explorer", "Escape", "Bronco", "Highlander", "4Runner",
        "Pilot", "HR-V", "Crosstrek", "Outback", "Model X", "Model Y", "e-tron", "Ioniq 5", "EV6", "ID.4",
        "DBX", "Urus", "Purosangue", "XC90", "XC60", "XC40", "EX30", "EX90", "Outlander", "Eclipse Cross",
        "Atto 3", "Captur", "F-Pace", "I-Pace", "Defender", "Discovery", "Range Rover", "Evoque"}
EVS = {"Bolt", "i4", "e-tron", "Leaf", "Taycan", "Ioniq 5", "EV6", "ID.4", "Cybertruck",
       "Model 3", "Model S", "Model X", "Model Y", "EX30", "EX90", "Han EV", "Seal Premium", "Atto 3",
       "Dolphin", "Zoe", "I-Pace"}
COUPES = {"Supra", "Mustang", "Corvette", "Camaro", "M2", "AMG GT", "TT", "911", "718 Cayman", "GT-R",
          "Z", "BRZ", "MX-5 Miata", "LC", "Challenger", "Vantage", "DB11", "DBS", "Huracan", "Aventador",
          "Revuelto", "Roma", "296 GTB", "SF90 Stradale", "812 Superfast", "F8 Tributo", "Portofino M",
          "LaFerrari", "720S", "Artura", "750S", "GT", "F-Type", "Lancer Evolution"}
DRIVE = ["FWD", "RWD", "AWD"]
TRANS = ["6-speed manual", "8-speed automatic", "10-speed automatic", "CVT", "7-speed dual-clutch",
         "single-speed (EV)"]


def body_of(model):
    if model in TRUCKS:
        return "pickup truck"
    if model in COUPES:
        return "sports coupe"
    if model in SUVS:
        return "SUV"
    return "sedan"


def spec(rng, make, model):
    body = body_of(model)
    ev = model in EVS
    year = rng.randint(2015, 2025)
    if body == "sports coupe":
        hp = rng.randint(300, 700)
    elif body == "pickup truck":
        hp = rng.randint(280, 450)
    elif body == "SUV":
        hp = rng.randint(180, 400)
    else:
        hp = rng.randint(140, 320)
    accel = round(max(2.8, 13.5 - hp / 60 + rng.uniform(-0.4, 0.4)), 1)
    top = int(110 + hp * 0.18 + rng.randint(-8, 8))
    price = int(round((18000 + hp * 90 + (12000 if body == "SUV" else 0) +
                       (20000 if body == "sports coupe" else 0)) / 500.0) * 500)
    if ev:
        kwh = rng.choice([58, 64, 75, 82, 100, 123])
        engine = f"{kwh} kWh battery with a {'dual-motor' if rng.random() < 0.5 else 'single-motor'} setup"
        mpg = f"{rng.randint(95, 130)} MPGe"
        fuel = "electric"
    else:
        disp = rng.choice([1.5, 2.0, 2.4, 2.5, 3.0, 3.5, 5.0, 6.2])
        cyl = {1.5: 4, 2.0: 4, 2.4: 4, 2.5: 4, 3.0: 6, 3.5: 6, 5.0: 8, 6.2: 8}[disp]
        asp = rng.choice(["naturally aspirated", "turbocharged", "twin-turbocharged"])
        engine = f"{disp}L {cyl}-cylinder {asp} engine"
        mpg = f"{rng.randint(18, 38)} mpg combined"
        fuel = "gasoline"
    return dict(year=year, body=body, hp=hp, tq=int(hp * rng.uniform(0.8, 1.3)), accel=accel, top=top,
                price=price, engine=engine, mpg=mpg, fuel=fuel, ev=ev,
                drive=rng.choice(DRIVE), trans=rng.choice(TRANS),
                seats=2 if body == "sports coupe" else rng.choice([5, 5, 5, 7, 8]))


def _company_note(make):
    """Basename of the company note this make links to (mirrors gen_company_vault sanitization)."""
    override = {"Ford": "Ford-Motor-Company"}
    if make in override:
        return override[make]
    return re.sub(r"[^A-Za-z0-9]+", "-", make).strip("-")


def _mklink(make):
    base = _company_note(make)
    return f"[[{base}|{make}]]" if base != make else f"[[{make}]]"


def note(make, model, trim, s):
    mk = _mklink(make)
    name_header = f"{s['year']} {mk} {model} {trim}"
    name_text = f"The {s['year']} {mk} {model} {trim}"
    return f"""# {name_header}

## Overview
{name_text} is a {s['body']} produced by {mk}. It is powered by a {s['engine']}, producing
{s['hp']} horsepower and {s['tq']} lb-ft of torque, sent to the wheels through a {s['trans']} in a
{s['drive']} configuration.

## Specifications
- Make: {mk}
- Model: {model}
- Trim: {trim}
- Year: {s['year']}
- Body style: {s['body']}
- Fuel: {s['fuel']}
- Engine: {s['engine']}
- Horsepower: {s['hp']} hp
- Torque: {s['tq']} lb-ft
- 0-60 mph: {s['accel']} seconds
- Top speed: {s['top']} mph
- Drivetrain: {s['drive']}
- Transmission: {s['trans']}
- Fuel economy: {s['mpg']}
- Seating capacity: {s['seats']}
- Base price: ${s['price']:,}

## Notes
The {mk} {model} in {trim} trim targets buyers who want a {s['body']} with {s['hp']} horsepower.
With a 0-60 mph time of {s['accel']} seconds and a base price of ${s['price']:,}, it competes in the
{s['body']} segment. It seats {s['seats']} and returns {s['mpg']}.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default=os.path.join("rion_memory", "_fixtures", "cars"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--link-companies", action="store_true",
                    help="inject a ## Models backlink list into company notes (off: fixtures stay out of RAG)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    combos = [(mk, md, tr, yr) for mk, mds in MAKES.items() for md in mds
              for tr in TRIMS for yr in range(2015, 2026)]
    rng.shuffle(combos)
    combos = combos[:args.n]

    os.makedirs(args.out, exist_ok=True)
    nchar = 0
    for mk, md, tr, _yr in combos:
        s = spec(rng, mk, md)
        body = note(mk, md, tr, s)
        nchar += len(body)
        fname = re.sub(r"[^A-Za-z0-9]+", "-", f"{mk}-{md}-{tr}-{s['year']}").strip("-") + ".md"
        with open(os.path.join(args.out, fname), "w", encoding="utf-8") as f:
            f.write(body)
    print(f"wrote {len(combos)} car notes ({nchar:,} chars, ~{nchar // 4:,} tokens est.) -> {args.out}/")

    # Optionally acknowledge each car under its parent company note. OFF by default: car notes are
    # synthetic, RAG-excluded fixtures, so we don't inject their model lists into indexed company notes.
    if not args.link_companies:
        return
    print("Auto-linking generated cars in company profiles...")
    from pathlib import Path
    companies_dir = Path("rion_memory/03-Knowledge/companies")
    cars_dir = Path(args.out)

    if companies_dir.exists() and cars_dir.exists():
        # Clean existing model links in company files
        for comp_path in companies_dir.glob("*.md"):
            content = comp_path.read_text(encoding="utf-8")
            if "## Models" in content:
                content = content.split("## Models")[0].rstrip() + "\n"
                comp_path.write_text(content, encoding="utf-8")

        # Every car brand now has its own company note, so no parent remapping is needed.
        PARENT_MAP = {}
        company_to_cars = {}
        for car_path in cars_dir.glob("*.md"):
            parts = car_path.stem.split("-")
            co_name = parts[0].lower()
            if co_name in PARENT_MAP:
                co_name = PARENT_MAP[co_name]
            if co_name not in company_to_cars:
                company_to_cars[co_name] = []
            company_to_cars[co_name].append(car_path.stem)
            
        # Match each group to the corresponding company file
        for co_name, car_stems in company_to_cars.items():
            target_comp_path = None
            for comp_path in companies_dir.glob("*.md"):
                comp_stem_lower = comp_path.stem.lower()
                if co_name == comp_stem_lower or co_name in comp_stem_lower.split("-"):
                    target_comp_path = comp_path
                    break
            
            if target_comp_path:
                content = target_comp_path.read_text(encoding="utf-8")
                links_str = "\n## Models\n" + "\n".join(f"- [[{stem}]]" for stem in sorted(car_stems)) + "\n"
                target_comp_path.write_text(content.rstrip() + "\n" + links_str, encoding="utf-8")


if __name__ == "__main__":
    main()
