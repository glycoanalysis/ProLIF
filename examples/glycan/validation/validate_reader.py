"""Validate prolif.io.glycan.read_glycan_pdb against wwPDB reference data.

For every PDB file in pdb/:
1. coverage: HETATM residues whose CCD type is a saccharide but whose name is not
   in SACCHARIDE_RESNAMES (would be silently ignored)
2. chemistry: bond orders of every intra-residue heavy-atom bond compared with the
   CCD definition (matched by atom name); radicals; sanitization
3. glycosidic bonds: every glycan-glycan LINK record must be a bond in the molecule
4. attachments: glycan-protein covalent bonds found vs. glycan-protein LINK records

usage: python validate_reader.py OUT.json
"""

import json
import sys
import urllib.request
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger

from prolif.io.glycan import SACCHARIDE_RESNAMES, read_glycan_pdb

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).parent
CCD_DIR = HERE / "ccd"
CCD_DIR.mkdir(exist_ok=True)
SKIP = {"HOH", "DOD"}


def ccd(code: str) -> dict:
    """type and bond list of a chemical component (cached)."""
    path = CCD_DIR / f"{code}.cif"
    if not path.exists():
        url = f"https://files.rcsb.org/ligands/view/{code}.cif"
        try:
            path.write_bytes(urllib.request.urlopen(url, timeout=30).read())
        except Exception:
            path.write_text("")
    text = path.read_text()
    ctype, bonds = "", {}
    lines = text.splitlines()
    for line in lines:
        if line.startswith("_chem_comp.type"):
            ctype = line.split(None, 1)[1].strip().strip('"').upper()
    # _chem_comp_bond loop
    i = 0
    while i < len(lines):
        if lines[i].startswith("_chem_comp_bond."):
            cols, inline = [], {}
            while lines[i].startswith("_chem_comp_bond."):
                parts = lines[i].split(".", 1)[1].split()
                cols.append(parts[0])
                if len(parts) > 1:
                    inline[parts[0]] = parts[1].strip('"')
                i += 1
            if inline:  # single bond written as key-value pairs, not a loop
                bonds[frozenset((inline["atom_id_1"], inline["atom_id_2"]))] = inline[
                    "value_order"
                ].upper()
                break
            a1, a2, vo = (
                cols.index(c) for c in ("atom_id_1", "atom_id_2", "value_order")
            )
            while (
                i < len(lines)
                and lines[i].strip()
                and not lines[i].startswith(("#", "_", "loop_"))
            ):
                f = lines[i].split()
                bonds[frozenset((f[a1].strip('"'), f[a2].strip('"')))] = f[vo].upper()
                i += 1
            break
        i += 1
    return {"type": ctype, "bonds": bonds}


def is_saccharide(code: str) -> bool:
    return "SACCHARIDE" in ccd(code)["type"]


def link_records(lines: list[str]):
    out = []
    for line in lines:
        if line.startswith("LINK  "):
            a = (
                line[17:20].strip(),
                int(line[22:26]),
                line[21].strip(),
                line[12:16].strip(),
            )
            b = (
                line[47:50].strip(),
                int(line[52:56]),
                line[51].strip(),
                line[42:46].strip(),
            )
            out.append((a, b))
    return out


def atom_key(atom: Chem.Atom):
    ri = atom.GetPDBResidueInfo()
    return (
        ri.GetResidueName().strip(),
        ri.GetResidueNumber(),
        ri.GetChainId().strip(),
        ri.GetName().strip(),
    )


def check(path: Path) -> dict:
    lines = path.read_text().splitlines()
    het = {
        line[17:20].strip()
        for line in lines
        if line.startswith("HETATM") and line[17:20].strip() not in SKIP
    }
    sugars_ccd = {c for c in het if is_saccharide(c)}
    res: dict = {
        "pdb": path.stem,
        "saccharide_codes": sorted(sugars_ccd),
        "missed_codes": sorted(sugars_ccd - SACCHARIDE_RESNAMES),
        "nonsugar_in_list": sorted((het & SACCHARIDE_RESNAMES) - sugars_ccd),
    }
    try:
        mol, attachments = read_glycan_pdb(path)
    except ValueError as exc:
        res["status"] = f"no_glycan: {exc}" if sugars_ccd else "no_glycan_expected"
        return res
    except Exception as exc:
        res["status"] = f"error: {type(exc).__name__}: {exc}"
        return res
    res["status"] = "ok"
    res["n_residues"] = mol.n_residues
    res["radicals"] = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())

    # bond orders vs CCD
    bo = Counter()
    mismatches = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() == 1 or b.GetAtomicNum() == 1:
            continue
        ka, kb = atom_key(a), atom_key(b)
        if ka[:3] != kb[:3]:
            continue
        ref = ccd(ka[0])["bonds"].get(frozenset((ka[3], kb[3])))
        ours = {
            Chem.BondType.SINGLE: "SING",
            Chem.BondType.DOUBLE: "DOUB",
            Chem.BondType.AROMATIC: "AROM",
        }.get(bond.GetBondType(), "OTHER")
        if ref is None:
            bo["not_in_ccd"] += 1
            continue
        if ref == ours:
            bo["match"] += 1
            continue
        if ours == "AROM" and ref in ("SING", "DOUB"):
            bo["aromatic_kekule_equivalent"] += 1  # RDKit aromatized a Kekule ring
            continue
        # carboxylate / sulfate / phosphate: which terminal O is drawn double is
        # arbitrary (resonance)
        center = a if a.GetAtomicNum() != 8 else b
        oxy = b if center is a else a
        term = [
            n
            for n in center.GetNeighbors()
            if n.GetAtomicNum() == 8 and n.GetDegree() == 1
        ]
        if oxy.GetDegree() == 1 and len(term) >= 2:
            bo["resonance_equivalent"] += 1
            continue
        bo["mismatch"] += 1
        mismatches.append(
            f"{ka[0]}{ka[1]}{ka[2]}:{ka[3]}-{kb[3]} ours={ours} ccd={ref}"
        )
    res["bond_orders"] = dict(bo)
    res["bond_mismatches"] = mismatches[:20]

    # LINK records
    glycan_res = {(r.name, r.number, r.chain) for r in mol.residues}
    bonded = set()
    for bond in mol.GetBonds():
        ka, kb = atom_key(bond.GetBeginAtom()), atom_key(bond.GetEndAtom())
        if ka[:3] != kb[:3]:
            bonded.add(frozenset((ka, kb)))
    gg_total = gg_found = 0
    link_gp = set()
    for a, b in link_records(lines):
        ga, gb = a[:3] in glycan_res, b[:3] in glycan_res
        if ga and gb:
            gg_total += 1
            gg_found += frozenset((a, b)) in bonded
        elif ga != gb:
            g, p = (a, b) if ga else (b, a)
            # metal coordination (e.g. Ca2+ in C-type lectins) is not covalent
            if p[0] not in SKIP and p[3] != p[0] and p[3][:1] in "CNOSP":
                link_gp.add((g, p))
    res["glycosidic_links"] = {"total": gg_total, "bonded": gg_found}
    found = {
        (
            (
                at.glycan_residue.name,
                at.glycan_residue.number,
                at.glycan_residue.chain,
                at.glycan_atom,
            ),
            (
                at.protein_residue.name,
                at.protein_residue.number,
                at.protein_residue.chain,
                at.protein_atom,
            ),
        )
        for at in attachments
    }
    res["attachments"] = {
        "link_records": len(link_gp),
        "found": len(found),
        "true_positive": len(found & link_gp),
        "missed": sorted(map(str, link_gp - found))[:10],
        "extra": sorted(map(str, found - link_gp))[:10],
    }
    return res


def main() -> None:
    sets = json.loads((HERE / "sets.json").read_text())
    group = dict.fromkeys(sets["lectins"], "lectin") | dict.fromkeys(
        sets["glycoproteins"], "glycoprotein"
    )
    results = []
    for path in sorted((HERE / "pdb").glob("*.pdb")):
        r = check(path)
        r["set"] = group.get(path.stem, "?")
        results.append(r)
        print(r["pdb"], r["set"], r["status"], r.get("n_residues", ""), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
