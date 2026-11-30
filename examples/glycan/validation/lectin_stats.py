"""CH-pi statistics over the lectin set (sugar-binding proteins, X-ray <= 2.0 A).

For every aromatic residue (TRP, TYR, PHE, HIS) whose ring centroid lies within
6 A of a glycan carbon, record whether CHPi detects an interaction, and which
glycan atoms are involved.

usage: python lectin_stats.py reader_results.json OUT.json
"""

import json
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
from chpi_benchmark import protein

import prolif as plf
from prolif.io.glycan import read_glycan_pdb

HERE = Path(__file__).parent
RINGS = {
    "TRP": ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
}
reader = json.load(open(sys.argv[1]))
codes = [r["pdb"] for r in reader if r["set"] == "lectin" and r["status"] == "ok"]
near = Counter()
hit = Counter()
atoms = Counter()
sugars = Counter()
per_entry = {}
for code in codes:
    path = HERE / "pdb" / f"{code}.pdb"
    try:
        g, _ = read_glycan_pdb(path)
        p = protein(path)
    except Exception as exc:
        per_entry[code] = f"error: {type(exc).__name__}"
        print(code, per_entry[code], flush=True)
        continue
    gC = np.array(
        [
            g.GetConformer().GetAtomPosition(a.GetIdx())
            for a in g.GetAtoms()
            if a.GetAtomicNum() == 6
        ]
    )
    conf = p.GetConformer()
    near_res = set()
    for res in p.residues.values():
        ring = RINGS.get(res.resid.name)
        if not ring:
            continue
        xyz = [
            list(res.GetConformer().GetAtomPosition(a.GetIdx()))
            for a in res.GetAtoms()
            if a.GetPDBResidueInfo().GetName().strip() in ring
        ]
        if len(xyz) != len(ring):
            continue
        c = np.mean(xyz, axis=0)
        if np.min(np.linalg.norm(gC - c, axis=1)) <= 6.0:
            near_res.add(res.resid)
            near[res.resid.name] += 1
    ifp = plf.Fingerprint(["CHPi"], count=True).generate(g, p, metadata=True)
    hit_res = set()
    for (l, r), d in ifp.items():
        for m in d.get("CHPi", ()):
            hit_res.add(r)
            a = g.GetAtomWithIdx(m["parent_indices"]["ligand"][0])
            atoms[l.name, a.GetPDBResidueInfo().GetName().strip()] += 1
            sugars[l.name] += 1
    for r in hit_res:
        hit[r.name] += 1
    per_entry[code] = {
        "near": len(near_res),
        "chpi_residues": sorted(f"{r.name}{r.number}.{r.chain}" for r in hit_res),
    }
    print(code, per_entry[code]["chpi_residues"], flush=True)
out = {
    "entries": len(codes),
    "by_residue": {
        k: {
            "near": near[k],
            "chpi": hit[k],
            "fraction": round(hit[k] / near[k], 3) if near[k] else None,
        }
        for k in RINGS
    },
    "top_sugar_atoms": [[f"{a}:{b}", n] for (a, b), n in atoms.most_common(25)],
    "sugars": sugars.most_common(15),
    "per_entry": per_entry,
}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print(json.dumps(out["by_residue"]), out["top_sugar_atoms"][:12])
