"""Held-out species of DS-10490 for shape-embedding pre-training (plan Section 4.2; families: human decision,
12 Dec 2026). Homologous or near-identical shapes are held out, or kept in training, together, so "unseen"
means an unseen shape. Families were assigned by name and PDB entry, not by a structural alignment.

Rules: a held-out species needs MIN_INSTANCES (enough for 20 references, calibration and test); families with a
CZII species stay in training (80S ribosome, thyroglobulin), so CZII keeps its seen and unseen species; the
families are drawn at random (SEED) to fill TARGET species with the size / elongation mix of the whole set.

Usage: python experiments/make_ds10490_heldout.py   # writes experiments/configs/ds10490_heldout_species.json
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "configs"
TARGET, MIN_INSTANCES, SEED = 32, 600, 42
FAMILIES = {
    "Hsp70 ATPase fold": [8, 53, 121], "calmodulin": [22, 23], "chaperonin": [47, 52, 101],
    "ribosome": [5, 36, 55, 114], "multi-subunit RNA polymerase": [82, 84, 85, 86, 113], "TFIID": [98, 99],
    "photosystem I": [32, 80], "AAA+ hexamer / proteasome": [2, 3, 27, 51, 81, 128],
    "actin-binding (myosin, actinin)": [67, 68, 115, 116], "cullin ligase": [7, 20, 24, 94],
    "pentameric ligand-gated channel": [4, 10], "ionotropic glutamate receptor": [44, 71],
    "voltage-gated K+ channel": [58, 76], "GPCR / G protein": [26, 105, 124], "phage / herpes portal": [15, 18, 29, 97, 119],
    "secretin / injectisome": [106, 132], "PI3K-related kinase": [64, 102], "alpha2-macroglobulin / complement": [28, 117],
    "thiamine-dependent enzyme": [9, 79],
}
CZII = {5: "80S ribosome", 103: "thyroglobulin"}


def main():
    rows = {int(r["class_number"]): r for r in csv.DictReader(open(HERE / "ds10490_species.csv"))}
    family = {n: f for f, members in FAMILIES.items() for n in members}
    groups = {}
    for n in rows:
        groups.setdefault(family.get(n, rows[n]["class_name"]), []).append(n)
    ok = {n for n, r in rows.items() if int(r["instances_total"]) >= MIN_INSTANCES}
    diam = {n: float(r["diameter_ang"]) for n, r in rows.items()}
    cuts = np.quantile(list(diam.values()), [1 / 3, 2 / 3])
    stratum = {n: (int(np.searchsorted(cuts, diam[n])), "elongated" in rows[n]["flags"]) for n in rows}
    want = {s: TARGET * np.mean([stratum[n] == s for n in ok]) for s in set(stratum.values())}
    held, count = [], dict.fromkeys(want, 0)
    order = [g for g in groups if not set(groups[g]) & set(CZII) and set(groups[g]) & ok]
    for g in np.random.default_rng(SEED).permutation(np.array(order, dtype=object)):
        members = groups[g]
        new = dict(count)
        for n in members:
            new[stratum[n]] += 1
        if len(held) + len(members) <= TARGET and all(new[s] <= np.ceil(want[s]) for s in {stratum[n] for n in members}):
            held, count = held + members, new
    held = sorted(held)
    out = {"dataset": "DS-10490", "rule": __doc__.split("\n\n")[1].replace("\n", " "), "seed": SEED, "heldout": held,
           "scored": [n for n in held if n in ok],
           "species": {str(n): {"name": rows[n]["class_name"], "family": family.get(n), "diameter_ang": diam[n],
                                "instances": int(rows[n]["instances_total"])} for n in held}}
    (HERE / "ds10490_heldout_species.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(held), "held out,", len(out["scored"]), "with enough instances to score; strata", {str(k): (count[k], round(want[k], 1)) for k in want})
    for n in held:
        print(n, rows[n]["class_name"], int(diam[n]), rows[n]["instances_total"], rows[n]["flags"], family.get(n, "-"), sep=" | ")


if __name__ == "__main__":
    main()
