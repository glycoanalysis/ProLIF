import sys
import warnings

warnings.filterwarnings("ignore")
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
from chpi_benchmark import fetch, protein

import prolif as plf
from prolif.io.glycan import read_glycan_pdb

code, resname = sys.argv[1], sys.argv[2]
path = fetch(code)
g, _ = read_glycan_pdb(path)
p = protein(path)
fp = plf.Fingerprint(
    ["CHPi"],
    parameters={
        "CHPi": {"chpi_angle": (0, 180), "normal_angle": (0, 90), "distance": 5.0}
    },
)
ifp = fp.generate(g, p, metadata=True)
for (l, r), d in ifp.items():
    if f"{r.name}{r.number}" != resname:
        continue
    for m in d["CHPi"]:
        c = (
            g.GetAtomWithIdx(m["parent_indices"]["ligand"][0])
            .GetPDBResidueInfo()
            .GetName()
            .strip()
        )
        ok = (
            m["distance"] <= 4.5
            and m["chpi_angle"] >= 120
            and min(m["normal_angle"], 180 - m["normal_angle"]) <= 40
        )
        print(
            f"{l} {r} C={c:4s} d={m['distance']:.2f} dH={m['h_distance']:.2f} CHpi={m['chpi_angle']:.0f} normal={m['normal_angle']:.0f} ring={len(m['indices']['protein'])} {'PASS' if ok else ''}"
        )
