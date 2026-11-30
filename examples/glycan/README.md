# Protein–glycan interactions

`glycan_plif.py` runs an interaction fingerprint between a protein and its
glycans straight from a PDB or PDBx/mmCIF file (`.pdb`, `.cif`, `.mmcif`,
optionally gzipped):

- glycans are read with `prolif.io.glycan.read_glycan` (one residue per
  monosaccharide, bond orders and hydrogens added, protein attachments found),
- the protein gets hydrogens with PDBFixer (pH 7),
- interactions: `CHPi` (new), implicit hydrogen bonds, ionic, hydrophobic,
  π-stacking, cation–π,
- contacts between a glycan residue and the residue it is covalently attached
  to (e.g. GlcNAc–Asn) are dropped unless `--keep-attachment` is given.

```bash
pip install -e . pdbfixer openmm ipython
python examples/glycan/glycan_plif.py 1KJL.pdb out_1KJL --chains B
python examples/glycan/glycan_plif.py 1KJL.cif.gz out_1KJL --chains B
```

mmCIF files are available for every PDB entry, including large structures
that have no PDB-format file (> 99,999 atoms, multi-character chain IDs,
5-character CCD codes). The receptor with hydrogens is written as PDB, or as
mmCIF when it does not fit the PDB format (`--receptor-format` forces one);
reading an mmCIF receptor with MDAnalysis needs `gemmi`.

Outputs `interactions.tsv`, `attachments.tsv`, `lignetwork.html` and the
receptor with hydrogens (`receptor_h.pdb` or `receptor_h.cif`) in the output
folder.

## CH–π: any C–H or sugar ring C–H only

By default `CHPi` considers every sp3 C–H of the ligand, including exocyclic
groups (hexose C6 hydroxymethyl, fucose/rhamnose C6 methyl, N-acetyl methyl,
sialic acid side chain). To only consider the C–H groups of the sugar ring
(stacking of the ring face on the aromatic ring), restrict the SMARTS:

```python
import prolif as plf

fp = plf.Fingerprint(["CHPi"], parameters={"CHPi": {"ch": "[#6X4;R]-[#1]"}})
```

To get both in the same fingerprint, register the ring-only variant as its own
interaction:

```python
class CHPiRing(plf.interactions.CHPi):
    def __init__(self, **kwargs):
        super().__init__(ch="[#6X4;R]-[#1]", **kwargs)


fp = plf.Fingerprint(["CHPi", "CHPiRing"])
```

On the literature set in `validation/` (16 positive and 10 negative aromatic
residues), the ring-only setting keeps the recall at 0.94 and raises the
specificity from 0.80 to 0.90: it removes the 1CVN Tyr12 hit made by a C6–H
only. In 1CVN the default `CHPi` reports Tyr12 and `CHPiRing` does not; in 2BT9
both report the fucose stacking on Trp31 and Trp76. Contacts made only by
exocyclic groups are lost with the ring-only setting.

Results on test structures:

| PDB | system | result |
|---|---|---|
| 1KJL | galectin-3 / LacNAc | H-bonds to His158, Arg162, Asn174, Glu184; CH–π Gal–Trp181 |
| 1CVN | concanavalin A / trimannoside | H-bonds to Tyr12, Pro13, Asn14, Thr15, Asp16, Asp208, Arg228 |
| 6VXX | SARS-CoV-2 spike (63 NAG) | 63 glycan residues, 48 Asn attachments; 24 attachment contacts dropped, 12 kept |
