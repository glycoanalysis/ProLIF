"""Compare read_glycan_pdb and read_glycan_cif on the same entries.

usage: python compare_pdb_cif.py OUT.json
"""

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger

from prolif.io.glycan import read_glycan_cif, read_glycan_pdb

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).parent


def summary(reader, path):
    t = time.perf_counter()
    try:
        mol, att = reader(path)
    except ValueError as exc:
        return {"status": f"no_glycan: {exc}"[:80]}
    except Exception as exc:
        return {"status": f"error: {type(exc).__name__}: {exc}"[:120]}
    return {
        "status": "ok",
        "seconds": round(time.perf_counter() - t, 3),
        "residues": sorted(f"{r.name}{r.number}{r.chain}" for r in mol.residues),
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "n_atoms": mol.GetNumAtoms(),
        "charge": Chem.GetFormalCharge(mol),
        "attachments": sorted(str(a) for a in att),
    }


out = {}
for cif in sorted((HERE / "cif").glob("*.cif.gz")):
    code = cif.name.split(".")[0]
    pdb = HERE / "pdb" / f"{code}.pdb"
    c = summary(read_glycan_cif, cif)
    p = summary(read_glycan_pdb, pdb) if pdb.exists() else None
    same = None
    if p is not None:
        keys = ["status", "residues", "smiles", "n_atoms", "charge", "attachments"]
        same = all(p.get(k) == c.get(k) for k in keys)
    out[code] = {"cif": c, "pdb": p, "identical": same}
    print(code, c["status"], "pdb" if p else "cif-only", same, flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
