# Protein–glycan interactions

`glycan_plif.py` runs an interaction fingerprint between a protein and its
glycans straight from a PDB file:

- glycans are read with `prolif.io.glycan.read_glycan_pdb` (one residue per
  monosaccharide, bond orders and hydrogens added, protein attachments found),
- the protein gets hydrogens with PDBFixer (pH 7),
- interactions: `CHPi` (new), implicit hydrogen bonds, ionic, hydrophobic,
  π-stacking, cation–π,
- contacts between a glycan residue and the residue it is covalently attached
  to (e.g. GlcNAc–Asn) are dropped unless `--keep-attachment` is given.

```bash
pip install -e . pdbfixer openmm ipython
python examples/glycan/glycan_plif.py 1KJL.pdb out_1KJL --chains B
```

Outputs `interactions.tsv`, `attachments.tsv` and `lignetwork.html` in the
output folder.

Results on test structures:

| PDB | system | result |
|---|---|---|
| 1KJL | galectin-3 / LacNAc | H-bonds to His158, Arg162, Asn174, Glu184; CH–π Gal–Trp181 |
| 1CVN | concanavalin A / trimannoside | H-bonds to Tyr12, Pro13, Asn14, Thr15, Asp16, Asp208, Arg228 |
| 6VXX | SARS-CoV-2 spike (63 NAG) | 63 glycan residues, 48 Asn attachments; 24 attachment contacts dropped, 12 kept |
