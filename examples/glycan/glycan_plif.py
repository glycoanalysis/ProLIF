"""Protein-glycan interaction fingerprint with the glycan-enabled ProLIF fork.

usage: python glycan_plif.py STRUCTURE OUTDIR [--chains B C] [--keep-attachment]
                             [--receptor-format {auto,pdb,cif}]

STRUCTURE is a PDB (.pdb) or PDBx/mmCIF (.cif, .mmcif) file, optionally gzipped.

- receptor: protein only, hydrogens added with PDBFixer (pH 7), written as PDB,
  or as mmCIF when it does not fit the PDB format (> 99,999 atoms or
  multi-character chain IDs); reading the mmCIF receptor needs gemmi
- glycan: prolif.io.glycan.read_glycan (one residue per monosaccharide)
- interactions: CHPi, implicit H-bonds, ionic, hydrophobic, pi stacking
- writes interactions.tsv, attachments.tsv and lignetwork.html into OUTDIR
"""

import argparse
import csv
import gzip
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import MDAnalysis as mda
from openmm.app import PDBFile, PDBxFile
from pdbfixer import PDBFixer

import prolif as plf
from prolif.io.glycan import drop_attachment_interactions, read_glycan

INTERACTIONS = [
    "CHPi",
    "ImplicitHBDonor",
    "ImplicitHBAcceptor",
    "Anionic",
    "Cationic",
    "Hydrophobic",
    "PiStacking",
    "CationPi",
]


def protein_with_h(
    src: Path, outdir: Path, fmt: str = "auto"
) -> tuple[Path, list[tuple[int, int]]]:
    if src.suffix == ".gz":  # PDBFixer reads uncompressed files only
        plain = outdir / src.stem
        with gzip.open(src, "rb") as fin, plain.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        src = plain
    fixer = PDBFixer(filename=str(src))
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    if fmt == "auto":
        fits_pdb = fixer.topology.getNumAtoms() <= 99_999 and all(
            len(chain.id) <= 1 for chain in fixer.topology.chains()
        )
        fmt = "pdb" if fits_pdb else "cif"
    out = outdir / f"receptor_h.{fmt}"
    with out.open("w") as fh:
        writer = PDBFile if fmt == "pdb" else PDBxFile
        writer.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    bonds = [(b.atom1.index, b.atom2.index) for b in fixer.topology.bonds()]
    return out, bonds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("structure", type=Path, help="PDB or mmCIF file")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--chains", nargs="*", help="glycan chains to keep")
    ap.add_argument(
        "--keep-attachment",
        action="store_true",
        help="keep contacts with the residue a glycan is covalently attached to",
    )
    ap.add_argument(
        "--receptor-format",
        choices=["auto", "pdb", "cif"],
        default="auto",
        help="format of the receptor file with hydrogens",
    )
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    glycan, attachments = read_glycan(args.structure, chains=args.chains)
    print(f"glycan: {glycan.n_residues} residues, {len(attachments)} attachment(s)")
    with (args.outdir / "attachments.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "glycan_residue",
                "glycan_atom",
                "protein_residue",
                "protein_atom",
                "distance",
            ]
        )
        for a in attachments:
            w.writerow(
                [
                    a.glycan_residue,
                    a.glycan_atom,
                    a.protein_residue,
                    a.protein_atom,
                    f"{a.distance:.2f}",
                ]
            )

    rec, bonds = protein_with_h(args.structure, args.outdir, args.receptor_format)
    u = mda.Universe(str(rec))
    # use the exact topology from PDBFixer instead of guessing bonds from distances
    u.add_TopologyAttr("bonds", bonds)
    ag = u.select_atoms("protein")
    protein = plf.Molecule.from_mda(ag)

    fp = plf.Fingerprint(INTERACTIONS, count=True)
    ifp = fp.generate(glycan, protein, metadata=True)
    n_all = sum(len(v) for v in ifp.values())
    if not args.keep_attachment:
        ifp = drop_attachment_interactions(ifp, attachments)
    fp.ifp = {0: ifp}

    rows = []
    for (lres, pres), data in ifp.items():
        for name, hits in data.items():
            best = min(hits, key=lambda h: h["distance"])
            rows.append(
                [str(lres), str(pres), name, len(hits), f"{best['distance']:.2f}"]
            )
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    with (args.outdir / "interactions.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "glycan_residue",
                "protein_residue",
                "interaction",
                "count",
                "min_distance",
            ]
        )
        w.writerows(rows)
    n_kept = sum(len(v) for v in ifp.values())
    print(
        f"interaction types (residue pairs x type): {n_all} -> {n_kept} after dropping attachment contacts"
    )
    for r in rows:
        print("\t".join(map(str, r)))

    if rows:
        net = fp.plot_lignetwork(glycan, kind="frame", frame=0, display_all=False)
        net.save(str(args.outdir / "lignetwork.html"))


if __name__ == "__main__":
    main()
