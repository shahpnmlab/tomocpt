#!/usr/bin/env python
"""Training data of a joint DS-10490 + CZII shape-embedding pre-training (TODO 11h, human request 24 Dec 2026).

Adds CZII tomograms as a second dataset to an existing DS-10490 run directory (``config.yaml`` and
``training_data/dataset_1_class_all``). The ribosome and thyroglobulin of CZII are the DS-10490 classes 5 and 103;
the other four species get new class numbers. The CZII tomograms that are not listed in ``--train`` are never read:
they are linked in ``<out>/czii_test_tomograms``, for the benchmarks' ``--tomo_dir``.

    python experiments/prepare_embed_joint.py --boss benchmarks/out/ds10490_denoised/joint --out <dir>
    BOSS=<dir> experiments/run_embed_ds10490.sh <run dir>       # builds the tomogram store on first use
"""
import argparse
from pathlib import Path

import pandas as pd
import starfile
import yaml

REPO = Path(__file__).resolve().parents[1]
#: CZII class number -> (class number in the joint table, name and diameter in A of a class that DS-10490 lacks)
CLASSES = {1: (133, "beta-amylase", 130), 2: (134, "beta-galactosidase", 180), 3: (103, None, None), 4: (5, None, None),
           5: (135, "apo-ferritin", 120), 6: (136, "virus-like-particle", 270)}


def main():
    from tomocpt.labels.helpers import prepare_picking_star_multiclass
    from tomocpt.labels.multiclass import build_class_table, parse_class_diameters, parse_class_names

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boss", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--czii", type=Path, default=REPO / "data/czii")
    p.add_argument("--train", default="TS_73_6,TS_86_3,TS_99_9")
    a = p.parse_args()
    out, train = a.out.resolve(), a.train.split(",")
    td = out / "training_data"
    first, second = td / "dataset_1_class_all", td / "dataset_2_class_all"
    first.mkdir(parents=True)
    for f in (a.boss / "training_data/dataset_1_class_all").resolve().iterdir():
        (first / f.name).symlink_to(f.resolve())

    c = yaml.safe_load((a.boss / "config.yaml").read_text())
    prep = c["prepData"]
    new = [v for v in CLASSES.values() if v[1]]
    prep["class_diameters"] += "".join(f",{n}:{d}" for n, _, d in new)
    prep["class_names"] += "".join(f",{n}:{name}" for n, name, _ in new)
    for section in (c.get("shared", {}), prep, c["train"]):
        section["training_data_dir"] = str(td)
    for section in (c.get("shared", {}), c["train"]):
        section["chunks_dir"] = str(out / "chunks")
    diameters, names = parse_class_diameters(prep["class_diameters"]), parse_class_names(prep["class_names"])
    if len(diameters) != prep["class_diameters"].count(":"):
        raise ValueError("a new class number is already used")

    tomos = {t.stem: t.resolve() for t in sorted((a.czii / "tomograms").glob("*.mrc"))}
    for folder, stems in (("czii_train_tomograms", train), ("czii_test_tomograms", [s for s in tomos if s not in train])):
        (out / folder).mkdir()
        for s in stems:
            (out / folder / f"{s}.mrc").symlink_to(tomos[s])
    star = starfile.read(a.czii / "coords/all_objects.star", always_dict=True)
    df = star["particles"]
    df = df[df["rlnMicrographName"].map(lambda m: Path(str(m)).stem).isin(train)].copy()
    df["rlnClassNumber"] = df["rlnClassNumber"].astype(int).map(lambda k: CLASSES[k][0])
    star["particles"] = df
    starfile.write(star, out / "czii_train.star")
    prepare_picking_star_multiclass(input_file=out / "czii_train.star", tomo_path=out / "czii_train_tomograms",
                                    output_dir=second, class_table=build_class_table(diameters, names, {}),
                                    class_annotated=None, class_id_label="all",
                                    border_policy=prep["label_border_policy"], apix_override=None)
    n = pd.read_csv(second / "star_picking_tracking_multiclass.csv")
    (out / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False, width=10 ** 9))
    print(f"{out}: {len(n)} CZII training tomograms, {int(n['num_particles'].sum())} particles")


if __name__ == "__main__":
    main()
