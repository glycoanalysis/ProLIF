"""
Reading glycans from PDB files --- :mod:`prolif.io.glycan`
==========================================================

Glycans in PDB files come without hydrogens and without bond orders, and
N-/O-linked glycans are covalently bonded to the protein. This module builds a
:class:`~prolif.molecule.Molecule` for the glycan part of a structure that can be
used directly as the ligand of a :class:`~prolif.fingerprint.Fingerprint`:

- one ProLIF residue per monosaccharide (``NAG1301.A``, ``GAL2.B``...),
- bond orders perceived from the heavy-atom graph (all bonds of a saccharide are
  single except C=O of N-acetyl / N-glycolyl groups, carboxyl groups of uronic and
  sialic acids, and sulfate/phosphate groups),
- explicit hydrogens with coordinates; the hydrogen of the anomeric carbon of a
  residue attached to the protein is placed using the protein attachment atom
  (e.g. Asn ND2), so that it does not point towards the protein,
- the list of protein-glycan covalent attachments, so that contacts between a
  glycan residue and the residue it is attached to can be dropped with
  :func:`drop_attachment_interactions`.

Notes
-----
The positions of hydroxyl hydrogens are not optimized (they are placed by RDKit
without considering the environment). Use the implicit hydrogen bond
interactions (``ImplicitHBDonor`` / ``ImplicitHBAcceptor``) for the glycan, or
protonate the complex with a dedicated tool (e.g. Protoss) beforehand.

Example
-------
::

    import MDAnalysis as mda
    import prolif as plf
    from prolif.io.glycan import read_glycan_pdb, drop_attachment_interactions

    glycan, attachments = read_glycan_pdb("1kjl.pdb", chains=["B"])
    protein = plf.Molecule.from_mda(mda.Universe("1kjl_protein_h.pdb"))
    fp = plf.Fingerprint(["CHPi", "ImplicitHBDonor", "ImplicitHBAcceptor"])
    fp.run_from_iterable([glycan], protein)
    ifp = drop_attachment_interactions(fp.ifp[0], attachments)

.. versionadded:: 2.2.3+glycan
"""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem

from prolif.molecule import Molecule
from prolif.residue import ResidueId

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "SACCHARIDE_RESNAMES",
    "GlycanAttachment",
    "drop_attachment_interactions",
    "read_glycan_pdb",
]

#: Chemical component codes of common monosaccharides found in the PDB.
SACCHARIDE_RESNAMES: frozenset[str] = frozenset(
    {
        # hexoses
        "GLC",
        "BGC",
        "MAN",
        "BMA",
        "GAL",
        "GLA",
        "ALL",
        "AFD",
        "GUP",
        "GL0",
        "TAL",
        "SDY",
        "IDO",
        "Z0H",
        "4N2",
        "BDF",
        "FRU",
        "SOE",
        "Z9N",
        # N-acetylhexosamines and hexosamines
        "NAG",
        "NDG",
        "NGA",
        "A2G",
        "BM3",
        "BM7",
        "PA1",
        "GCS",
        "X6X",
        "1GN",
        "95Z",
        "NAA",
        "HSQ",
        "SHD",
        # deoxyhexoses
        "FUC",
        "FUL",
        "FCA",
        "FCB",
        "RAM",
        "RM4",
        "XXR",
        "6DM",
        "QUI",
        # pentoses
        "XYS",
        "XYP",
        "LXC",
        "HSY",
        "ARA",
        "ARB",
        "AHR",
        "FUB",
        "RIB",
        "BDR",
        # uronic acids
        "GCU",
        "BDP",
        "ADA",
        "GTR",
        "IDR",
        "LGU",
        "MAV",
        "BEM",
        "IDS",
        # sialic acids and ulosonic acids
        "SIA",
        "SLB",
        "NGC",
        "NGE",
        "KDN",
        "KDM",
        "KDO",
        "KDA",
        # sulfated / phosphorylated / misc. common in glycans
        "NGS",
        "SGN",
        "ASG",
        "NG6",
        "SUS",
        "M6P",
        "G6P",
        "TOA",
        "GLP",
        # heptoses
        "GMH",
        "LDY",
    }
)

_WATER = frozenset({"HOH", "WAT", "DOD", "H2O"})


@dataclass(frozen=True)
class GlycanAttachment:
    """Covalent bond between a glycan residue and a non-glycan residue."""

    glycan_residue: ResidueId
    glycan_atom: str
    protein_residue: ResidueId
    protein_atom: str
    distance: float

    def __str__(self) -> str:
        return (
            f"{self.glycan_residue}:{self.glycan_atom}-"
            f"{self.protein_residue}:{self.protein_atom} ({self.distance:.2f} A)"
        )


def _read_lines(pdb: str | PathLike[str]) -> list[str]:
    text = str(pdb)
    if "\n" not in text and Path(text).exists():
        text = Path(text).read_text()
    return text.splitlines()


def _resid(line: str) -> ResidueId:
    return ResidueId(
        name=line[17:20].strip(), number=int(line[22:26]), chain=line[21].strip()
    )


def _xyz(line: str) -> tuple[float, float, float]:
    return float(line[30:38]), float(line[38:46]), float(line[46:54])


def _element(line: str) -> str:
    elem = line[76:78].strip()
    if not elem:
        elem = line[12:14].strip().lstrip("0123456789")[:1]
    return elem.capitalize()


def _distance(mol: Chem.Mol, a: Chem.Atom, b: Chem.Atom) -> float:
    conf = mol.GetConformer()
    return float(
        (conf.GetAtomPosition(a.GetIdx()) - conf.GetAtomPosition(b.GetIdx())).Length()
    )


def _is_planar(mol: Chem.Mol, atom: Chem.Atom, tolerance: float = 0.2) -> bool:
    """Whether a 3-connected atom is trigonal planar (sp2) rather than sp3.

    The distance between the atom and the plane of its 3 neighbors is ~0.0 A for
    sp2 carbons and ~0.5 A for sp3 carbons.
    """
    conf = mol.GetConformer()
    center = np.array(conf.GetAtomPosition(atom.GetIdx()))
    nbrs = [np.array(conf.GetAtomPosition(n.GetIdx())) for n in atom.GetNeighbors()]
    normal = np.cross(nbrs[1] - nbrs[0], nbrs[2] - nbrs[0])
    norm = np.linalg.norm(normal)
    if norm == 0:  # pragma: no cover
        return False
    return bool(abs(np.dot(center - nbrs[0], normal / norm)) < tolerance)


def _perceive_bond_orders(mol: Chem.RWMol, charged: bool) -> None:
    """Assigns double bonds and charges of a saccharide heavy-atom graph in place.

    Every bond is expected to be single on input.
    """

    def terminal_oxygens(atom: Chem.Atom) -> list[Chem.Atom]:
        return [
            nbr
            for nbr in atom.GetNeighbors()
            if nbr.GetAtomicNum() == 8 and nbr.GetDegree() == 1
        ]

    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        term_o = terminal_oxygens(atom)
        if not term_o:
            continue
        if anum == 6 and atom.GetDegree() == 3 and _is_planar(mol, atom):
            # amide / ketone (1 terminal O) or carboxylic acid (2 terminal O):
            # the shortest C-O bond is the double bond
            term_o.sort(key=lambda o: _distance(mol, atom, o))
            mol.GetBondBetweenAtoms(atom.GetIdx(), term_o[0].GetIdx()).SetBondType(
                Chem.BondType.DOUBLE
            )
            if len(term_o) >= 2 and charged:
                term_o[1].SetFormalCharge(-1)
        elif anum == 16 and len(term_o) >= 2:
            # sulfate ester / sulfamate: S(=O)(=O)O-
            for o in term_o[:2]:
                mol.GetBondBetweenAtoms(atom.GetIdx(), o.GetIdx()).SetBondType(
                    Chem.BondType.DOUBLE
                )
            if len(term_o) >= 3 and charged:
                term_o[2].SetFormalCharge(-1)
        elif anum == 15:
            # phosphate mono/diester: P(=O)(O-)...
            mol.GetBondBetweenAtoms(atom.GetIdx(), term_o[0].GetIdx()).SetBondType(
                Chem.BondType.DOUBLE
            )
            if charged:
                for o in term_o[1:]:
                    o.SetFormalCharge(-1)
    if charged:
        # free amines (e.g. glucosamine, neuraminic acid) are protonated
        for atom in mol.GetAtoms():
            if (
                atom.GetAtomicNum() == 7
                and atom.GetDegree() == 1
                and all(
                    b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()
                )
                and atom.GetNeighbors()[0].GetAtomicNum() == 6
            ):
                atom.SetFormalCharge(1)


def read_glycan_pdb(
    pdb: str | PathLike[str],
    chains: "Iterable[str] | None" = None,
    resnames: "Iterable[str] | None" = None,
    charged: bool = True,
    attachment_cutoff: float = 1.9,
    altloc: str = "A",
) -> tuple[Molecule, list[GlycanAttachment]]:
    """Reads the glycans of a PDB file as a ProLIF molecule.

    Parameters
    ----------
    pdb : str or PathLike
        Path to a PDB file, or the content of a PDB file.
    chains : list of str, optional
        Only keep glycan residues from these chains.
    resnames : list of str, optional
        Residue names treated as glycan residues. Defaults to
        :data:`SACCHARIDE_RESNAMES`.
    charged : bool
        Ionize carboxyl, sulfate and phosphate groups and protonate free amines
        (physiological pH).
    attachment_cutoff : float
        Maximum distance between a glycan atom and a non-glycan atom for them to
        be considered covalently bonded.
    altloc : str
        Alternate location kept in addition to atoms without one.

    Returns
    -------
    glycan : prolif.molecule.Molecule
        The glycan(s) with explicit hydrogens, one residue per monosaccharide.
    attachments : list of GlycanAttachment
        Covalent bonds between glycan residues and other residues (protein, lipid,
        aglycone...).

    Raises
    ------
    ValueError
        If no glycan residue is found.
    """
    names = frozenset(resnames) if resnames is not None else SACCHARIDE_RESNAMES
    chain_set = set(chains) if chains is not None else None

    glycan_lines: list[str] = []
    other_lines: list[str] = []
    for line in _read_lines(pdb):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line[16] not in (" ", altloc) or _element(line) in ("H", "D"):
            continue
        resname = line[17:20].strip()
        if resname in _WATER:
            continue
        is_glycan = (
            line.startswith("HETATM")
            and resname in names
            and (chain_set is None or line[21].strip() in chain_set)
        )
        (glycan_lines if is_glycan else other_lines).append(line)
    if not glycan_lines:
        raise ValueError("No glycan residue found in the input")

    # covalent attachments to non-glycan atoms
    gxyz = np.array([_xyz(line) for line in glycan_lines])
    attachments: list[GlycanAttachment] = []
    attach_lines: list[str] = []
    if other_lines:
        oxyz = np.array([_xyz(line) for line in other_lines])
        lo, hi = gxyz.min(0) - attachment_cutoff, gxyz.max(0) + attachment_cutoff
        near = np.where(((oxyz >= lo) & (oxyz <= hi)).all(1))[0]
        for j in near:
            d = np.linalg.norm(gxyz - oxyz[j], axis=1)
            i = int(d.argmin())
            if d[i] <= attachment_cutoff:
                gl, ol = glycan_lines[i], other_lines[j]
                attachments.append(
                    GlycanAttachment(
                        _resid(gl),
                        gl[12:16].strip(),
                        _resid(ol),
                        ol[12:16].strip(),
                        float(d[i]),
                    )
                )
                attach_lines.append(ol)

    n_glycan = len(glycan_lines)
    block = "".join(f"{line:<80}\n" for line in glycan_lines + attach_lines) + "END\n"
    mol = Chem.MolFromPDBBlock(
        block, removeHs=False, sanitize=False, proximityBonding=True
    )
    if mol is None:  # pragma: no cover
        raise ValueError("RDKit could not parse the glycan atoms")
    rwmol = Chem.RWMol(mol)
    for bond in rwmol.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
    # attachment atoms are only kept to place the anomeric hydrogen: cut their
    # bonds to anything but the glycan
    for idx in range(n_glycan, rwmol.GetNumAtoms()):
        for nbr in list(rwmol.GetAtomWithIdx(idx).GetNeighbors()):
            if nbr.GetIdx() >= n_glycan:
                rwmol.RemoveBond(idx, nbr.GetIdx())
    glycan_only = Chem.RWMol(rwmol)
    for idx in range(rwmol.GetNumAtoms() - 1, n_glycan - 1, -1):
        glycan_only.RemoveAtom(idx)
    # perceive bond orders on the glycan only (attachment atoms would look like
    # terminal atoms), then copy them back
    _perceive_bond_orders(glycan_only, charged)
    for bond in glycan_only.GetBonds():
        rwmol.GetBondBetweenAtoms(
            bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ).SetBondType(bond.GetBondType())
    for atom in glycan_only.GetAtoms():
        rwmol.GetAtomWithIdx(atom.GetIdx()).SetFormalCharge(atom.GetFormalCharge())
    for atom in rwmol.GetAtoms():
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)
    Chem.SanitizeMol(rwmol)
    withh = Chem.RWMol(Chem.AddHs(rwmol, addCoords=True, addResidueInfo=True))
    # replace each attachment atom by a capping hydrogen placed along the
    # glycan-protein bond (link atom), and remove the hydrogens added to it
    conf = withh.GetConformer()
    to_remove = set()
    for idx in range(n_glycan, rwmol.GetNumAtoms()):
        cap = withh.GetAtomWithIdx(idx)
        heavy = [n for n in cap.GetNeighbors() if n.GetAtomicNum() > 1]
        to_remove.update(
            n.GetIdx() for n in cap.GetNeighbors() if n.GetAtomicNum() == 1
        )
        if len(heavy) != 1:
            to_remove.add(idx)
            continue
        anchor = heavy[0]
        a_pos = conf.GetAtomPosition(anchor.GetIdx())
        vec = conf.GetAtomPosition(idx) - a_pos
        vec.Normalize()
        conf.SetAtomPosition(idx, a_pos + vec * 1.09)
        cap.SetAtomicNum(1)
        cap.SetFormalCharge(0)
        ainfo = anchor.GetPDBResidueInfo()
        cap.SetMonomerInfo(
            Chem.AtomPDBResidueInfo(
                " HL ",
                residueName=ainfo.GetResidueName(),
                residueNumber=ainfo.GetResidueNumber(),
                chainId=ainfo.GetChainId(),
                insertionCode=ainfo.GetInsertionCode(),
                isHeteroAtom=True,
            )
        )
    for atom in withh.GetAtoms():
        atom.SetNoImplicit(True)
    for idx in sorted(to_remove, reverse=True):
        withh.RemoveAtom(idx)
    out = withh.GetMol()
    Chem.SanitizeMol(out)
    return Molecule.from_rdkit(out), attachments


def drop_attachment_interactions(
    ifp: dict[tuple[ResidueId, ResidueId], Any],
    attachments: "Iterable[GlycanAttachment]",
) -> dict[tuple[ResidueId, ResidueId], Any]:
    """Removes interactions between a glycan residue and the residue it is
    covalently attached to (e.g. GlcNAc and its Asn).

    Parameters
    ----------
    ifp : dict
        Interaction fingerprint of a single frame, e.g. ``fp.ifp[0]``.
    attachments : list of GlycanAttachment
        As returned by :func:`read_glycan_pdb`.
    """

    def key(resid: ResidueId) -> tuple[str, int, str]:
        # the segment depends on how each molecule was built (RDKit, MDAnalysis),
        # so residues are matched on name, number and chain only
        return (resid.name, resid.number, resid.chain)

    pairs = {(key(a.glycan_residue), key(a.protein_residue)) for a in attachments}
    return type(ifp)(
        {k: v for k, v in ifp.items() if (key(k[0]), key(k[1])) not in pairs}
    )
