"""CH-pi benchmark against a literature reference set of lectin/CBM complexes.

Positives: aromatic residues reported to stack on a sugar ring (CH-pi).
Negatives: aromatic residues close to the sugar but reported (or shown) not to
stack (edge-on, H-bond donors).

Each detector is run on every entry; a residue counts as detected if it has at
least one hit with any glycan residue in any chain.

usage: python chpi_benchmark.py OUT.json
"""

import json
import sys
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import MDAnalysis as mda
from openmm.app import PDBFile
from pdbfixer import PDBFixer
from rdkit import RDLogger

import prolif as plf
from prolif.io.glycan import read_glycan_pdb

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).parent
PDB_DIR = HERE / "pdb_truth"
PDB_DIR.mkdir(exist_ok=True)

# residue name + number (all chains). Sources: see README (literature subagent
# report: Bian 2011, Heim 2019, Quiocho 1997, Cheetham 1992, Saul 2000,
# Kostlanova 2005, Quiocho & Vyas 1984, Szabo 2001, Charnock 2002, Naismith 1996)
TRUTH = {
    "1GZW": {"pos": ["TRP68"], "neg": ["HIS52"]},
    "1KJL": {"pos": ["TRP181"], "neg": ["HIS158"]},
    "3CHB": {"pos": ["TRP88"], "neg": []},
    "1ANF": {"pos": ["TRP340", "TYR155"], "neg": ["TRP62"], "unsure": ["TRP230"]},
    "1HEW": {"pos": ["TRP62"], "neg": ["TRP63"]},
    "1EN2": {"pos": ["TRP21", "TRP23"], "neg": ["TYR30"]},
    "2BT9": {"pos": ["TRP76", "TRP31"], "neg": ["TRP81", "TRP36"]},
    "1ABE": {"pos": ["TRP16"], "neg": ["PHE17"]},
    "1GNY": {"pos": ["TRP176", "TRP181"], "neg": []},
    "1GWL": {"pos": ["TRP24", "TRP26", "TYR46"], "neg": []},
    "1CVN": {"pos": [], "neg": ["TYR12", "TYR100"]},
}

DETECTORS = {
    # Hudson et al. 2015 criteria (default CHPi)
    "CHPi": ("CHPi", {}),
    # Hudson criteria, sugar ring C-H only (no exocyclic CH2 / methyl)
    "CHPi_ring_CH": ("CHPi", {"ch": "[#6X4;R]-[#1]"}),
    # distance only: no orientation requirement
    "distance_only": ("CHPi", {"chpi_angle": (0, 180), "normal_angle": (0, 90)}),
    # pi-stacking as implemented in ProLIF (requires an aromatic ligand ring)
    "PiStacking": ("PiStacking", {}),
}


def fetch(code: str) -> Path:
    path = PDB_DIR / f"{code}.pdb"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{code}.pdb"
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return path


def protein(path: Path) -> plf.Molecule:
    fixer = PDBFixer(filename=str(path))
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    out = path.with_suffix(".protein_h.pdb")
    with out.open("w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    u = mda.Universe(str(out))
    u.add_TopologyAttr(
        "bonds", [(b.atom1.index, b.atom2.index) for b in fixer.topology.bonds()]
    )
    return plf.Molecule.from_mda(u.select_atoms("protein"))


def main() -> None:
    results = {}
    for code, truth in TRUTH.items():
        path = fetch(code)
        glycan, _ = read_glycan_pdb(path)
        prot = protein(path)
        entry = {"truth": truth, "glycan_residues": [str(r) for r in glycan.residues]}
        for label, (name, params) in DETECTORS.items():
            fp = plf.Fingerprint([name], parameters={name: params} if params else None)
            ifp = fp.generate(glycan, prot, metadata=True)
            hits = {}
            for (lres, pres), data in ifp.items():
                for meta in data.get(name, ()):
                    key = f"{pres.name}{pres.number}"
                    site = f"{pres.chain}:{lres}"
                    rec = hits.setdefault(key, {"sites": set(), "min_distance": 99.0})
                    rec["sites"].add(site)
                    rec["min_distance"] = min(rec["min_distance"], meta["distance"])
            entry[label] = {
                k: {
                    "sites": sorted(v["sites"]),
                    "min_distance": round(v["min_distance"], 2),
                }
                for k, v in sorted(hits.items())
            }
        results[code] = entry
        print(
            code,
            "CHPi:",
            list(entry["CHPi"]),
            "| distance_only:",
            list(entry["distance_only"]),
            flush=True,
        )
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
