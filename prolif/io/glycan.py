"""
Reading glycans from PDB and PDBx/mmCIF files --- :mod:`prolif.io.glycan`
=========================================================================

Glycans in PDB and mmCIF files come without hydrogens and without bond orders, and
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
    from prolif.io.glycan import read_glycan, drop_attachment_interactions

    # PDB or mmCIF (.cif / .cif.gz), chosen from the extension
    glycan, attachments = read_glycan("1kjl.cif.gz", chains=["B"])
    protein = plf.Molecule.from_mda(mda.Universe("1kjl_protein_h.pdb"))
    fp = plf.Fingerprint(["CHPi", "ImplicitHBDonor", "ImplicitHBAcceptor"])
    fp.run_from_iterable([glycan], protein)
    ifp = drop_attachment_interactions(fp.ifp[0], attachments)

.. versionadded:: 2.2.3+glycan
"""

import gzip
import re
import string
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from prolif.io._saccharide_codes import CCD_SACCHARIDE_CODES
from prolif.molecule import Molecule
from prolif.residue import ResidueId

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "SACCHARIDE_RESNAMES",
    "GlycanAttachment",
    "drop_attachment_interactions",
    "read_glycan",
    "read_glycan_cif",
    "read_glycan_pdb",
]

#: Hand-picked codes of common monosaccharides, kept in addition to the CCD list.
_COMMON_SACCHARIDES: frozenset[str] = frozenset(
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

#: Chemical component codes treated as glycan residues by default: every code
#: whose wwPDB CCD type is a saccharide (see :mod:`prolif.io._saccharide_codes`)
#: plus a few common ones.
SACCHARIDE_RESNAMES: frozenset[str] = CCD_SACCHARIDE_CODES | _COMMON_SACCHARIDES

_WATER = frozenset({"HOH", "WAT", "DOD", "H2O"})

# covalent radii (A) used to decide whether a glycan atom is bonded to a
# non-glycan atom; only these elements can form a glycan attachment
_COVALENT_RADII = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07}
# allowed (glycan element, other element) pairs: anomeric C to N/O/S/C of the
# protein or aglycone, or glycan O to C/P/S (e.g. phosphodiester, O-acyl)
_ATTACHMENT_PAIRS = {
    ("C", "N"),
    ("C", "O"),
    ("C", "S"),
    ("C", "C"),
    ("O", "C"),
    ("O", "P"),
    ("O", "S"),
}
# maximum number of bonds per element for heavy-atom graphs without hydrogens
_MAX_DEGREE = {"C": 4, "N": 3, "O": 2, "S": 4, "P": 4}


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


@dataclass(frozen=True)
class _AtomRecord:
    """One heavy atom of the input structure, independent of the file format."""

    hetatm: bool
    name: str  # stripped atom name, e.g. "C1"
    pdb_name: str  # 4-character name as in a PDB file, e.g. " C1 "
    altloc: str  # "" when the atom has no alternate location
    resname: str
    chain: str
    resnum: int
    icode: str
    xyz: tuple[float, float, float]
    element: str  # capitalized, e.g. "C", "Fe"

    @property
    def residue_key(self) -> tuple[str, int, str]:
        return (self.chain, self.resnum, self.icode)

    @property
    def resid(self) -> ResidueId:
        return ResidueId(name=self.resname, number=self.resnum, chain=self.chain)


def _read_text(source: str | PathLike[str]) -> str:
    """Content of a file (optionally gzip-compressed), or the input string itself
    if it already is the content of a file."""
    text = str(source)
    if "\n" in text:
        return text
    path = Path(text)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return fh.read()
    return path.read_text()


def _pdb_name(name: str, element: str) -> str:
    if len(name) >= 4 or len(element) == 2:
        return f"{name:<4}"[:4]
    return f" {name:<3}"


def _element_from_name(name: str) -> str:
    return name.strip().lstrip(string.digits)[:1].capitalize()


def _atoms_from_pdb(text: str) -> list[_AtomRecord]:
    """Heavy atoms of the first model of a PDB file."""
    atoms = []
    for raw in text.splitlines():
        if raw.startswith("ENDMDL"):
            break
        if not raw.startswith(("ATOM  ", "HETATM")):
            continue
        line = f"{raw:<80}"
        element = line[76:78].strip().capitalize() or _element_from_name(line[12:16])
        if element in {"H", "D"}:
            continue
        atoms.append(
            _AtomRecord(
                hetatm=line.startswith("HETATM"),
                name=line[12:16].strip(),
                pdb_name=line[12:16],
                altloc=line[16].strip(),
                resname=line[17:20].strip(),
                chain=line[21].strip(),
                resnum=int(line[22:26]),
                icode=line[26].strip(),
                xyz=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
                element=element,
            )
        )
    return atoms


_CIF_TOKEN = re.compile(r"'(.*?)'(?=\s|$)|\"(.*?)\"(?=\s|$)|(\S+)")


def _cif_loop(text: str, category: str) -> tuple[list[str], list[list[str]]]:
    """Column names and rows of a ``loop_`` category of an mmCIF file."""
    lines = text.splitlines()
    prefix = f"{category}."
    i = 0
    while i < len(lines):
        if (
            lines[i].strip() == "loop_"
            and i + 1 < len(lines)
            and lines[i + 1].startswith(prefix)
        ):
            break
        i += 1
    else:
        raise ValueError(f"No {category} loop found in the mmCIF input")
    i += 1
    columns = []
    while i < len(lines) and lines[i].startswith(prefix):
        columns.append(lines[i].split()[0][len(prefix) :])
        i += 1
    tokens: list[str] = []
    while i < len(lines):
        line = lines[i]
        if line.startswith(("_", "loop_", "#", "data_")):
            break
        if not line.strip():
            i += 1
            continue
        if line.startswith(";"):  # multi-line text field
            field = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                field.append(lines[i])
                i += 1
            tokens.append("\n".join(field).strip())
            i += 1
            continue
        tokens.extend(
            next(g for g in m.groups() if g is not None)
            for m in _CIF_TOKEN.finditer(line)
        )
        i += 1
    n = len(columns)
    return columns, [tokens[k : k + n] for k in range(0, len(tokens) - n + 1, n)]


def _atoms_from_cif(text: str) -> list[_AtomRecord]:
    """Heavy atoms of the first model of a PDBx/mmCIF file.

    Author chain IDs and residue numbers (``auth_asym_id``, ``auth_seq_id``) are
    used, as in PDB-format files.
    """
    columns, rows = _cif_loop(text, "_atom_site")
    col = {c: k for k, c in enumerate(columns)}

    def get(row: list[str], *names: str) -> str:
        for name in names:
            k = col.get(name)
            if k is not None and row[k] not in {"?", "."}:
                return row[k]
        return ""

    atoms = []
    first_model = None
    for row in rows:
        model = get(row, "pdbx_PDB_model_num")
        if first_model is None:
            first_model = model
        elif model != first_model:
            break
        name = get(row, "auth_atom_id", "label_atom_id")
        element = get(row, "type_symbol").capitalize() or _element_from_name(name)
        if element in {"H", "D"}:
            continue
        atoms.append(
            _AtomRecord(
                hetatm=get(row, "group_PDB") == "HETATM",
                name=name,
                pdb_name=_pdb_name(name, element),
                altloc=get(row, "label_alt_id"),
                resname=get(row, "auth_comp_id", "label_comp_id"),
                chain=get(row, "auth_asym_id", "label_asym_id"),
                resnum=int(get(row, "auth_seq_id", "label_seq_id") or 0),
                icode=get(row, "pdbx_PDB_ins_code"),
                xyz=(
                    float(get(row, "Cartn_x")),
                    float(get(row, "Cartn_y")),
                    float(get(row, "Cartn_z")),
                ),
                element=element,
            )
        )
    return atoms


def _build_mol(atoms: list[_AtomRecord], tolerance: float = 0.45) -> Chem.RWMol:
    """Heavy-atom molecule with residue information and single bonds between
    atoms closer than the sum of their covalent radii plus ``tolerance`` (same
    rule as RDKit's proximity bonding for PDB files)."""
    pt = Chem.GetPeriodicTable()
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(atoms))
    radii = []
    for k, rec in enumerate(atoms):
        try:
            anum = pt.GetAtomicNumber(rec.element)
        except RuntimeError:  # pragma: no cover
            anum = 0
        atom = Chem.Atom(anum)
        atom.SetMonomerInfo(
            Chem.AtomPDBResidueInfo(
                rec.pdb_name,
                serialNumber=k + 1,
                residueName=rec.resname,
                residueNumber=rec.resnum,
                chainId=rec.chain,
                insertionCode=rec.icode,
                isHeteroAtom=rec.hetatm,
            )
        )
        mol.AddAtom(atom)
        conf.SetAtomPosition(k, Point3D(*rec.xyz))
        radii.append(pt.GetRcovalent(anum) if anum else 0.0)
    mol.AddConformer(conf, assignId=True)
    xyz = np.array([rec.xyz for rec in atoms])
    radii_arr = np.array(radii)
    # cell list to avoid an all-pairs distance matrix on large glycoproteins
    cell = 2 * float(radii_arr.max(initial=0.0)) + tolerance
    keys = np.floor(xyz / cell).astype(int)
    cells: dict[tuple[int, int, int], list[int]] = {}
    for k, key in enumerate(map(tuple, keys)):
        cells.setdefault(key, []).append(k)
    offsets = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    for key, members in cells.items():
        neighbors = [
            m
            for off in offsets
            for m in cells.get((key[0] + off[0], key[1] + off[1], key[2] + off[2]), ())
        ]
        nb = np.array(neighbors)
        for a in members:
            cand = nb[nb > a]
            if not len(cand):
                continue
            d = np.linalg.norm(xyz[cand] - xyz[a], axis=1)
            limit = radii_arr[cand] + radii_arr[a] + tolerance
            for b in cand[(d < limit) & (d > 0.4)]:
                mol.AddBond(a, int(b), Chem.BondType.SINGLE)
    return mol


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


def _remove_spurious_bonds(mol: Chem.RWMol) -> None:
    """Removes the longest bonds of atoms that have more neighbors than allowed.

    Proximity bonding connects atoms that are merely close (clashes, overlapping
    conformers). Bonds between different residues are removed first, then the
    longest ones.
    """

    def resid(atom: Chem.Atom) -> tuple:
        info = atom.GetPDBResidueInfo()
        return (info.GetResidueNumber(), info.GetChainId(), info.GetInsertionCode())

    for atom in mol.GetAtoms():
        max_degree = _MAX_DEGREE.get(atom.GetSymbol())
        if max_degree is None or atom.GetDegree() <= max_degree:
            continue
        nbrs = sorted(
            atom.GetNeighbors(),
            key=lambda n: (resid(n) == resid(atom), -_distance(mol, atom, n)),
        )
        for nbr in nbrs[: atom.GetDegree() - max_degree]:
            mol.RemoveBond(atom.GetIdx(), nbr.GetIdx())


def _perceive_carbon_double_bonds(
    mol: Chem.RWMol,
    anchored: "frozenset[int]" = frozenset(),
    max_length: float = 1.42,
) -> None:
    """Assigns C=C double bonds between trigonal planar carbons (unsaturated
    uronic acids, aromatic or olefinic aglycones). Shortest bonds first, each
    carbon gets at most one double bond (Kekule structure for aromatic rings).
    """

    def trigonal(atom: Chem.Atom) -> bool:
        if atom.GetAtomicNum() != 6 or atom.GetDegree() not in {2, 3}:
            return False
        if atom.GetIdx() in anchored:  # bonded to the protein: sp3 anomeric C
            return False
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()):
            return False
        return atom.GetDegree() == 2 or _is_planar(mol, atom)

    candidates = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if not (trigonal(a) and trigonal(b)):
            continue
        d = _distance(mol, a, b)
        if d <= max_length:
            candidates.append((d, a.GetIdx(), b.GetIdx()))
    used: set[int] = set()
    for _, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        mol.GetBondBetweenAtoms(i, j).SetBondType(Chem.BondType.DOUBLE)
        used.update((i, j))


def _perceive_bond_orders(
    mol: Chem.RWMol, charged: bool, anchored: "frozenset[int]" = frozenset()
) -> None:
    """Assigns double bonds and charges of a saccharide heavy-atom graph in place.

    Every bond is expected to be single on input. ``anchored`` atoms are bonded to
    an atom outside of ``mol`` (protein, aglycone) and are never terminal.
    """

    def terminal_oxygens(atom: Chem.Atom) -> list[Chem.Atom]:
        return [
            nbr
            for nbr in atom.GetNeighbors()
            if nbr.GetAtomicNum() == 8
            and nbr.GetDegree() == 1
            and nbr.GetIdx() not in anchored
        ]

    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        term_o = terminal_oxygens(atom)
        if not term_o:
            continue
        if anum == 6 and atom.GetDegree() == 3 and _is_planar(mol, atom):
            # amide / ketone (1 terminal O) or carboxylic acid (2 terminal O):
            # the shortest C-O bond is the double bond. A C-O bond longer than
            # 1.32 A is a hydroxyl on a distorted sp3 carbon, not a carbonyl
            term_o.sort(key=lambda o: _distance(mol, atom, o))
            if _distance(mol, atom, term_o[0]) > 1.32:
                continue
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
    _perceive_carbon_double_bonds(mol, anchored)
    if charged:
        # free amines (e.g. glucosamine, neuraminic acid) are protonated
        for atom in mol.GetAtoms():
            if (
                atom.GetAtomicNum() == 7
                and atom.GetDegree() == 1
                and atom.GetIdx() not in anchored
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
    bond_tolerance: float = 0.3,
) -> tuple[Molecule, list[GlycanAttachment]]:
    """Reads the glycans of a PDB file as a ProLIF molecule.

    Parameters
    ----------
    pdb : str or PathLike
        Path to a PDB file (optionally gzip-compressed, ``.pdb.gz``), or the
        content of a PDB file.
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
        Alternate location kept in addition to atoms without one. Residues that
        do not have this altloc keep their first one.
    bond_tolerance : float
        A glycan atom and a non-glycan atom are only considered bonded if their
        distance is below the sum of their covalent radii plus this tolerance,
        and if the pair of elements can form a glycosidic-type bond (C-N, C-O,
        C-S, C-C, O-P, O-S). Metal coordination and close contacts such as
        hydrogen bonds are therefore not reported as attachments.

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

    See Also
    --------
    read_glycan_cif : same for PDBx/mmCIF files
    read_glycan : picks the reader from the file extension
    """
    return _read_glycan(
        _atoms_from_pdb(_read_text(pdb)),
        chains=chains,
        resnames=resnames,
        charged=charged,
        attachment_cutoff=attachment_cutoff,
        altloc=altloc,
        bond_tolerance=bond_tolerance,
    )


def read_glycan_cif(
    cif: str | PathLike[str],
    chains: "Iterable[str] | None" = None,
    resnames: "Iterable[str] | None" = None,
    charged: bool = True,
    attachment_cutoff: float = 1.9,
    altloc: str = "A",
    bond_tolerance: float = 0.3,
) -> tuple[Molecule, list[GlycanAttachment]]:
    """Reads the glycans of a PDBx/mmCIF file as a ProLIF molecule.

    Unlike PDB-format files, mmCIF files are available for every entry of the
    PDB, including large structures, multi-character chain IDs and 5-character
    chemical component codes. Atoms are read from the ``_atom_site`` category
    of the first model, using author chain IDs and residue numbers
    (``auth_asym_id``, ``auth_seq_id``) like PDB-format files, so that residues
    match those of a protein read from the PDB file of the same entry.

    Parameters
    ----------
    cif : str or PathLike
        Path to an mmCIF file (optionally gzip-compressed, ``.cif.gz``), or the
        content of an mmCIF file.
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
        Alternate location kept in addition to atoms without one. Residues that
        do not have this altloc keep their first one.
    bond_tolerance : float
        A glycan atom and a non-glycan atom are only considered bonded if their
        distance is below the sum of their covalent radii plus this tolerance,
        and if the pair of elements can form a glycosidic-type bond (C-N, C-O,
        C-S, C-C, O-P, O-S). Metal coordination and close contacts such as
        hydrogen bonds are therefore not reported as attachments.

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

    See Also
    --------
    read_glycan_pdb : same for PDB files
    read_glycan : picks the reader from the file extension

    .. versionadded:: 2.2.3+glycan.mmcif
    """
    return _read_glycan(
        _atoms_from_cif(_read_text(cif)),
        chains=chains,
        resnames=resnames,
        charged=charged,
        attachment_cutoff=attachment_cutoff,
        altloc=altloc,
        bond_tolerance=bond_tolerance,
    )


def read_glycan(
    path: str | PathLike[str], **kwargs: Any
) -> tuple[Molecule, list[GlycanAttachment]]:
    """Reads the glycans of a PDB or PDBx/mmCIF file, chosen from the file
    extension (``.cif``, ``.mmcif``, optionally ``.gz``: mmCIF; otherwise PDB).

    Keyword arguments are passed to :func:`read_glycan_cif` or
    :func:`read_glycan_pdb`.

    .. versionadded:: 2.2.3+glycan.mmcif
    """
    suffixes = [s.lower() for s in Path(str(path)).suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    if suffixes and suffixes[-1] in {".cif", ".mmcif"}:
        return read_glycan_cif(path, **kwargs)
    return read_glycan_pdb(path, **kwargs)


def _read_glycan(
    records: list[_AtomRecord],
    chains: "Iterable[str] | None",
    resnames: "Iterable[str] | None",
    charged: bool,
    attachment_cutoff: float,
    altloc: str,
    bond_tolerance: float,
) -> tuple[Molecule, list[GlycanAttachment]]:
    names = frozenset(resnames) if resnames is not None else SACCHARIDE_RESNAMES
    chain_set = set(chains) if chains is not None else None

    # alternate locations: per residue, keep atoms without altloc plus the
    # requested altloc, or the first altloc found if the residue lacks it
    # (residues are keyed by chain and number only: microheterogeneity can give
    # each altloc a different residue name, e.g. MAF / MBF)
    res_altlocs: dict[tuple[str, int, str], set[str]] = {}
    for rec in records:
        if rec.altloc:
            res_altlocs.setdefault(rec.residue_key, set()).add(rec.altloc)
    keep_altloc = {
        key: altloc if altloc in locs else min(locs)
        for key, locs in res_altlocs.items()
    }

    glycan_atoms: list[_AtomRecord] = []
    other_atoms: list[_AtomRecord] = []
    for rec in records:
        if rec.altloc and rec.altloc != keep_altloc[rec.residue_key]:
            continue
        if rec.resname in _WATER:
            continue
        is_glycan = (
            rec.hetatm
            and rec.resname in names
            and (chain_set is None or rec.chain in chain_set)
        )
        (glycan_atoms if is_glycan else other_atoms).append(rec)
    if not glycan_atoms:
        raise ValueError("No glycan residue found in the input")

    # covalent attachments to non-glycan atoms
    gxyz = np.array([rec.xyz for rec in glycan_atoms])
    attachments: list[GlycanAttachment] = []
    attach_atoms: list[_AtomRecord] = []
    attach_partner: list[int] = []  # index of the bonded glycan atom
    if other_atoms:
        oxyz = np.array([rec.xyz for rec in other_atoms])
        lo, hi = gxyz.min(0) - attachment_cutoff, gxyz.max(0) + attachment_cutoff
        near = np.where(((oxyz >= lo) & (oxyz <= hi)).all(1))[0]
        for j in near:
            orec = other_atoms[j]
            oelem = orec.element
            if oelem not in _COVALENT_RADII:
                continue  # metal coordination is not a covalent attachment
            d = np.linalg.norm(gxyz - oxyz[j], axis=1)
            i = int(d.argmin())
            grec = glycan_atoms[i]
            gelem = grec.element
            if (
                d[i] <= attachment_cutoff
                and (gelem, oelem) in _ATTACHMENT_PAIRS
                # a glycan O bonded to a carbon is only plausible for the
                # reducing-end O1 (aglycone); otherwise it is a close contact
                and not ((gelem, oelem) == ("O", "C") and grec.name != "O1")
                and d[i]
                <= _COVALENT_RADII[gelem] + _COVALENT_RADII[oelem] + bond_tolerance
            ):
                attachments.append(
                    GlycanAttachment(
                        grec.resid, grec.name, orec.resid, orec.name, float(d[i])
                    )
                )
                attach_atoms.append(orec)
                attach_partner.append(i)

    n_glycan = len(glycan_atoms)
    rwmol = _build_mol(glycan_atoms + attach_atoms)
    _remove_spurious_bonds(rwmol)
    # attachment atoms are only kept to place the anomeric hydrogen: keep only
    # their bond to the glycan atom they are attached to
    for k, idx in enumerate(range(n_glycan, rwmol.GetNumAtoms())):
        partner = attach_partner[k]
        for nbr in list(rwmol.GetAtomWithIdx(idx).GetNeighbors()):
            if nbr.GetIdx() != partner:
                rwmol.RemoveBond(idx, nbr.GetIdx())
        if rwmol.GetBondBetweenAtoms(idx, partner) is None:
            rwmol.AddBond(idx, partner, Chem.BondType.SINGLE)
    anchored = frozenset(
        nbr.GetIdx()
        for idx in range(n_glycan, rwmol.GetNumAtoms())
        for nbr in rwmol.GetAtomWithIdx(idx).GetNeighbors()
        if nbr.GetIdx() < n_glycan
    )
    glycan_only = Chem.RWMol(rwmol)
    for idx in range(rwmol.GetNumAtoms() - 1, n_glycan - 1, -1):
        glycan_only.RemoveAtom(idx)
    # perceive bond orders on the glycan only (attachment atoms would look like
    # terminal atoms), then copy them back
    _perceive_bond_orders(glycan_only, charged, anchored)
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
    to_remove: set[int] = set()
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
