"""Tests for the glycan support: CH-pi interaction and PDB glycan reader."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

import prolif as plf
from prolif.interactions import CHPi, PiCH
from prolif.io.glycan import (
    GlycanAttachment,
    drop_attachment_interactions,
    read_glycan,
    read_glycan_cif,
    read_glycan_pdb,
)
from prolif.residue import ResidueId

# 6VXX: chitobiose (NAG D1-D2) N-linked to ASN A234
CHITOBIOSE_ASN = """\
ATOM   1327  N   ASN A 234     189.411 239.366 243.761  1.00 45.19           N
ATOM   1328  CA  ASN A 234     188.413 238.695 242.927  1.00 45.24           C
ATOM   1329  C   ASN A 234     187.420 239.747 242.426  1.00 44.64           C
ATOM   1330  O   ASN A 234     186.600 240.251 243.205  1.00 44.63           O
ATOM   1331  CB  ASN A 234     187.731 237.580 243.714  1.00 46.28           C
ATOM   1332  CG  ASN A 234     186.584 236.883 242.961  1.00 47.63           C
ATOM   1333  OD1 ASN A 234     186.625 236.736 241.724  1.00 47.13           O
ATOM   1334  ND2 ASN A 234     185.580 236.462 243.714  1.00 48.72           N
HETATM22816  C1  NAG D   1     184.392 235.762 243.099  1.00 49.81           C
HETATM22817  C2  NAG D   1     184.504 234.208 243.306  1.00 50.04           C
HETATM22818  C3  NAG D   1     183.240 233.541 242.674  1.00 49.84           C
HETATM22819  C4  NAG D   1     181.961 234.088 243.373  1.00 50.21           C
HETATM22820  C5  NAG D   1     181.930 235.644 243.181  1.00 49.41           C
HETATM22821  C6  NAG D   1     180.757 236.292 243.920  1.00 49.62           C
HETATM22822  C7  NAG D   1     186.552 232.844 243.220  1.00 52.73           C
HETATM22823  C8  NAG D   1     187.752 232.408 242.436  1.00 56.97           C
HETATM22824  N2  NAG D   1     185.714 233.702 242.650  1.00 50.62           N
HETATM22825  O3  NAG D   1     183.319 232.112 242.859  1.00 50.61           O
HETATM22826  O4  NAG D   1     180.832 233.523 242.646  1.00 50.29           O
HETATM22827  O5  NAG D   1     183.166 236.240 243.737  1.00 48.22           O
HETATM22828  O6  NAG D   1     180.806 237.708 243.828  1.00 47.96           O
HETATM22829  O7  NAG D   1     186.339 232.401 244.364  1.00 54.80           O
HETATM22830  C1  NAG D   2     179.974 232.562 243.429  1.00 50.28           C
HETATM22831  C2  NAG D   2     178.484 232.651 242.940  1.00 50.58           C
HETATM22832  C3  NAG D   2     177.626 231.714 243.829  1.00 50.38           C
HETATM22833  C4  NAG D   2     178.174 230.259 243.714  1.00 50.43           C
HETATM22834  C5  NAG D   2     179.657 230.239 244.193  1.00 50.28           C
HETATM22835  C6  NAG D   2     180.284 228.855 244.032  1.00 50.44           C
HETATM22836  C7  NAG D   2     177.553 234.766 241.995  1.00 50.71           C
HETATM22837  C8  NAG D   2     177.063 236.164 242.268  1.00 50.04           C
HETATM22838  N2  NAG D   2     177.977 234.040 243.033  1.00 50.50           N
HETATM22839  O3  NAG D   2     176.254 231.764 243.401  1.00 50.67           O
HETATM22840  O4  NAG D   2     177.385 229.386 244.518  1.00 50.29           O
HETATM22841  O5  NAG D   2     180.442 231.181 243.371  1.00 50.41           O
HETATM22842  O6  NAG D   2     181.568 228.793 244.641  1.00 51.39           O
HETATM22843  O7  NAG D   2     177.563 234.314 240.842  1.00 50.55           O
END
"""


def _benzene_and_methane(offset: tuple[float, float, float], flip: bool = False):
    """Benzene in the xy plane centered on the origin, and a methane whose carbon
    is at ``offset`` with one C-H bond pointing towards the origin (or away from
    it if ``flip``)."""
    benzene = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    conf = Chem.Conformer(benzene.GetNumAtoms())
    for i in range(6):
        a = np.pi / 3 * i
        conf.SetAtomPosition(i, Point3D(1.39 * np.cos(a), 1.39 * np.sin(a), 0.0))
        conf.SetAtomPosition(i + 6, Point3D(2.47 * np.cos(a), 2.47 * np.sin(a), 0.0))
    benzene.AddConformer(conf)

    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(methane, randomSeed=42)
    mconf = methane.GetConformer()
    pos = np.array([list(mconf.GetAtomPosition(i)) for i in range(5)])
    pos -= pos[0]
    # rotate so that H1 points along -offset (towards the ring), or +offset
    target = -np.array(offset) / np.linalg.norm(offset)
    if flip:
        target = -target
    h = pos[1] / np.linalg.norm(pos[1])
    v = np.cross(h, target)
    s, c = np.linalg.norm(v), np.dot(h, target)
    if s > 1e-8:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)
        pos @= rot.T
    pos += np.array(offset)
    for i, p in enumerate(pos):
        mconf.SetAtomPosition(i, Point3D(*p))
    lig = plf.Molecule.from_rdkit(methane, resname="MET")
    prot = plf.Molecule.from_rdkit(benzene, resname="PHE")
    return lig[0], prot[0]


class TestCHPi:
    def test_detected_above_ring(self) -> None:
        lig, prot = _benzene_and_methane((0.0, 0.0, 3.6))
        hits = CHPi().all(lig, prot, metadata=True)
        assert len(hits) == 1
        meta = hits[0]
        assert meta["distance"] == pytest.approx(3.6, abs=1e-3)
        assert meta["h_distance"] < meta["distance"]
        assert meta["chpi_angle"] == pytest.approx(180, abs=1)
        assert meta["normal_angle"] == pytest.approx(0, abs=1)
        assert len(meta["indices"]["ligand"]) == 2
        assert len(meta["indices"]["protein"]) == 6

    def test_below_ring_also_detected(self) -> None:
        lig, prot = _benzene_and_methane((0.0, 0.0, -3.6))
        assert CHPi().any(lig, prot)

    @pytest.mark.parametrize(
        ("offset", "flip"),
        [
            ((0.0, 0.0, 5.0), False),  # too far
            ((3.6, 0.0, 0.5), False),  # on the edge of the ring, not above it
            ((0.0, 0.0, 3.6), True),  # C-H pointing away from the ring
        ],
    )
    def test_not_detected(self, offset, flip) -> None:
        lig, prot = _benzene_and_methane(offset, flip)
        assert CHPi().any(lig, prot) is None

    def test_parameters(self) -> None:
        lig, prot = _benzene_and_methane((0.0, 0.0, 4.8))
        assert CHPi().any(lig, prot) is None
        assert CHPi(distance=5.0).any(lig, prot)

    def test_inverted_role(self) -> None:
        lig, prot = _benzene_and_methane((0.0, 0.0, 3.6))
        assert PiCH().any(prot, lig)

    def test_in_fingerprint(self) -> None:
        fp = plf.Fingerprint(["CHPi", "PiCH"])
        assert "CHPi" in fp.interactions
        assert "PiCH" in fp.interactions


@pytest.fixture(scope="module")
def glycan():
    return read_glycan_pdb(CHITOBIOSE_ASN)


class TestReadGlycanPdb:
    def test_residues(self, glycan) -> None:
        mol, _ = glycan
        assert [(r.name, r.number, r.chain) for r in mol.residues] == [
            ("NAG", 1, "D"),
            ("NAG", 2, "D"),
        ]

    def test_chemistry(self, glycan) -> None:
        mol, _ = glycan
        expected = Chem.MolFromSmiles(
            "CC(=O)NC1C(O)C(O)C(CO)OC1"  # GlcNAc whose C1 is capped by H
        )
        assert Chem.GetFormalCharge(mol) == 0
        assert sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) == 0
        heavy = Chem.RemoveHs(mol)
        # two N-acetyl C=O double bonds, nothing else
        doubles = [
            b for b in heavy.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
        ]
        assert len(doubles) == 2
        assert all(
            {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {"C", "O"}
            for b in doubles
        )
        assert heavy.GetNumAtoms() == 28
        # chitobiose has 28 H; the reducing-end OH is replaced by the capping H
        assert mol.GetNumAtoms() == 28 + 28
        assert heavy.HasSubstructMatch(expected)

    def test_attachment(self, glycan) -> None:
        mol, attachments = glycan
        assert len(attachments) == 1
        att = attachments[0]
        assert att.glycan_residue == ResidueId("NAG", 1, chain="D")
        assert att.glycan_atom == "C1"
        assert att.protein_residue == ResidueId("ASN", 234, chain="A")
        assert att.protein_atom == "ND2"
        assert att.distance == pytest.approx(1.51, abs=0.01)
        assert f"{att.protein_residue}:ND2" in str(att)
        # anomeric carbon: O5, C2, its own H and the capping H on the ND2 side
        conf = mol.GetConformer()
        c1 = next(
            a
            for a in mol.GetAtoms()
            if a.GetPDBResidueInfo().GetName().strip() == "C1"
            and a.GetPDBResidueInfo().GetResidueNumber() == 1
        )
        hs = [n for n in c1.GetNeighbors() if n.GetAtomicNum() == 1]
        assert len(hs) == 2
        cap = next(h for h in hs if h.GetPDBResidueInfo().GetName().strip() == "HL")
        assert cap.GetPDBResidueInfo().GetResidueName() == "NAG"
        d = (
            conf.GetAtomPosition(cap.GetIdx()) - conf.GetAtomPosition(c1.GetIdx())
        ).Length()
        assert d == pytest.approx(1.09, abs=1e-3)

    def test_no_protein_atoms_kept(self, glycan) -> None:
        mol, _ = glycan
        assert {r.name for r in mol.residues} == {"NAG"}

    def test_chain_filter(self) -> None:
        with pytest.raises(ValueError, match="No glycan residue"):
            read_glycan_pdb(CHITOBIOSE_ASN, chains=["Z"])

    def test_resnames(self) -> None:
        with pytest.raises(ValueError, match="No glycan residue"):
            read_glycan_pdb(CHITOBIOSE_ASN, resnames=["MAN"])

    def test_path_input(self, tmp_path) -> None:
        path = tmp_path / "chitobiose.pdb"
        path.write_text(CHITOBIOSE_ASN)
        mol, attachments = read_glycan_pdb(path)
        assert mol.n_residues == 2
        assert len(attachments) == 1

    def test_carboxylate(self) -> None:
        # acetic acid as a stand-in for a uronic/sialic acid carboxyl group
        block = (
            "HETATM    1  C1  SIA S   1       0.000   0.000   0.000  1.00  0.00           C\n"  # noqa: E501
            "HETATM    2  C2  SIA S   1       1.520   0.000   0.000  1.00  0.00           C\n"  # noqa: E501
            "HETATM    3  O1A SIA S   1      -0.620   1.070   0.000  1.00  0.00           O\n"  # noqa: E501
            "HETATM    4  O1B SIA S   1      -0.680  -1.140   0.000  1.00  0.00           O\n"  # noqa: E501
            "END\n"
        )
        mol, _ = read_glycan_pdb(block)
        assert Chem.GetFormalCharge(mol) == -1
        mol, _ = read_glycan_pdb(block, charged=False)
        assert Chem.GetFormalCharge(mol) == 0
        assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "CC(=O)O"


def test_drop_attachment_interactions() -> None:
    nag = ResidueId("NAG", 1, chain="D")
    asn = ResidueId("ASN", 234, chain="A")
    trp = ResidueId("TRP", 10, chain="A")
    att = GlycanAttachment(nag, "C1", asn, "ND2", 1.5)
    ifp = {(nag, asn): {"HBDonor": ()}, (nag, trp): {"CHPi": ()}}
    out = drop_attachment_interactions(ifp, [att])
    assert list(out) == [(nag, trp)]
    # residues are matched regardless of their segment number
    ifp = {(ResidueId("NAG", 1, 0, "D"), ResidueId("ASN", 234, 3, "A")): {}}
    assert drop_attachment_interactions(ifp, [att]) == {}


def _with_altloc(block: str, altloc: str) -> str:
    return "\n".join(
        line[:16] + altloc + line[17:] if line.startswith("HETATM") else line
        for line in block.splitlines()
    )


class TestReaderRobustness:
    """Cases found while validating on ~280 PDB lectin/glycoprotein entries."""

    def test_ccd_saccharide_codes(self) -> None:
        from prolif.io.glycan import SACCHARIDE_RESNAMES

        # methyl alpha-mannoside, very common in lectin structures
        assert {"MMA", "NAG", "SIA", "MBF"} <= SACCHARIDE_RESNAMES
        assert len(SACCHARIDE_RESNAMES) > 1000

    def test_residue_with_only_altloc_b(self) -> None:
        mol, attachments = read_glycan_pdb(_with_altloc(CHITOBIOSE_ASN, "B"))
        assert mol.n_residues == 2
        assert len(attachments) == 1

    def test_pdb_formal_charges_ignored(self) -> None:
        # CCD-style charge in columns 79-80 on a carboxylate oxygen
        block = (
            "HETATM    1  C1  SIA S   1       0.000   0.000   0.000  1.00  0.00"
            "           C\n"
            "HETATM    2  C2  SIA S   1       1.520   0.000   0.000  1.00  0.00"
            "           C\n"
            "HETATM    3  O1A SIA S   1      -0.620   1.070   0.000  1.00  0.00"
            "           O\n"
            "HETATM    4  O1B SIA S   1      -0.680  -1.140   0.000  1.00  0.00"
            "           O1-\n"
            "END\n"
        )
        mol, _ = read_glycan_pdb(block)
        assert Chem.GetFormalCharge(mol) == -1

    def test_metal_is_not_an_attachment(self) -> None:
        block = CHITOBIOSE_ASN.replace(
            "END",
            "HETATM 9999 CA    CA A 900     194.000 243.000 247.000  1.00 20.00"
            "          CA\nEND",
        )
        # put the calcium 1.8 A from an oxygen of the second NAG
        o6 = next(
            line
            for line in block.splitlines()
            if line.startswith("HETATM") and line[12:16] == " O6 " and line[25] == "2"
        )
        x, y, z = (float(o6[i : i + 8]) for i in (30, 38, 46))
        ca = (
            f"HETATM 9999 CA    CA A 900    {x + 1.8:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00"
            "          CA"
        )
        block = "\n".join(
            ca if line.startswith("HETATM 9999") else line
            for line in block.splitlines()
        )
        _, attachments = read_glycan_pdb(block)
        assert [a.protein_residue.name for a in attachments] == ["ASN"]

    def test_close_contact_is_not_an_attachment(self) -> None:
        o6 = next(
            line
            for line in CHITOBIOSE_ASN.splitlines()
            if line.startswith("HETATM") and line[12:16] == " O6 " and line[25] == "2"
        )
        x, y, z = (float(o6[i : i + 8]) for i in (30, 38, 46))
        arg = (
            f"ATOM   9999  NH1 ARG A 500    {x + 1.7:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00"
            "           N"
        )
        block = CHITOBIOSE_ASN.replace("END", arg + "\nEND")
        mol, attachments = read_glycan_pdb(block)
        assert [a.protein_residue.name for a in attachments] == ["ASN"]
        assert sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) == 0


def _pdb_to_cif(
    block: str, chain_map: dict[str, str] | None = None, models: int = 1
) -> str:
    """Minimal mmCIF (_atom_site loop) equivalent of a PDB block."""
    chain_map = chain_map or {}
    cols = [
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
        "label_comp_id", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code",
        "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
        "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id",
        "pdbx_PDB_model_num",
    ]  # fmt: skip
    rows = []
    serial = 0
    for model in range(1, models + 1):
        for line in block.splitlines():
            if not line.startswith(("ATOM", "HETATM")):
                continue
            serial += 1
            name = line[12:16].strip()
            qname = f'"{name}"' if "'" in name else name
            chain = chain_map.get(line[21], line[21])
            rows.append(
                " ".join([
                    line[:6].strip(), str(serial), line[76:78].strip(), qname,
                    line[16].strip() or ".", line[17:20].strip(), "X",
                    ".", line[26].strip() or "?",
                    f"{float(line[30:38]) + model - 1:.3f}", line[38:46].strip(),
                    line[46:54].strip(), "1.00", "20.00", line[22:26].strip(),
                    line[17:20].strip(), chain, qname, str(model),
                ])
            )  # fmt: skip
    header = "\n".join(f"_atom_site.{c}" for c in cols)
    return f"data_TEST\n#\nloop_\n{header}\n" + "\n".join(rows) + "\n#\n"


class TestReadGlycanCif:
    def test_same_as_pdb(self, glycan) -> None:
        pdb_mol, pdb_att = glycan
        cif_mol, cif_att = read_glycan_cif(_pdb_to_cif(CHITOBIOSE_ASN))
        assert [str(r) for r in cif_mol.residues] == [str(r) for r in pdb_mol.residues]
        assert Chem.MolToSmiles(cif_mol) == Chem.MolToSmiles(pdb_mol)
        assert [str(a) for a in cif_att] == [str(a) for a in pdb_att]

    def test_multi_character_chain_ids(self) -> None:
        cif = _pdb_to_cif(CHITOBIOSE_ASN, chain_map={"D": "AAA", "A": "BB"})
        mol, attachments = read_glycan_cif(cif)
        assert {r.chain for r in mol.residues} == {"AAA"}
        assert attachments[0].protein_residue == ResidueId("ASN", 234, chain="BB")
        mol, _ = read_glycan_cif(cif, chains=["AAA"])
        assert mol.n_residues == 2

    def test_long_residue_names(self) -> None:
        # CCD codes can have up to 5 characters in mmCIF files
        cif = _pdb_to_cif(CHITOBIOSE_ASN).replace(" NAG ", " A1XYZ ")
        mol, _ = read_glycan_cif(cif, resnames=["A1XYZ"])
        assert {r.name for r in mol.residues} == {"A1XYZ"}

    def test_first_model_only(self) -> None:
        mol, _ = read_glycan_cif(_pdb_to_cif(CHITOBIOSE_ASN, models=2))
        assert mol.n_residues == 2

    def test_gzip_file_and_dispatch(self, tmp_path) -> None:
        import gzip

        path = tmp_path / "test.cif.gz"
        with gzip.open(path, "wt") as fh:
            fh.write(_pdb_to_cif(CHITOBIOSE_ASN))
        mol, attachments = read_glycan(path)
        assert mol.n_residues == 2
        assert len(attachments) == 1
        pdb_path = tmp_path / "test.pdb"
        pdb_path.write_text(CHITOBIOSE_ASN)
        mol, _ = read_glycan(pdb_path)
        assert mol.n_residues == 2

    def test_no_atom_site(self) -> None:
        with pytest.raises(ValueError, match="_atom_site"):
            read_glycan_cif("data_X\n#\n_entry.id X\n#\n")
