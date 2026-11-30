# Validation of the glycan support

Scripts used to validate `prolif.io.glycan.read_glycan_pdb` and the `CHPi`
interaction on PDB data (run on 2026-11-30, RDKit 2026.09.2, ProLIF develop).

```bash
python fetch_sets.py 150 150          # sample entries from the RCSB Search API -> sets.json
# download PDB-format files into pdb/ (entries without a PDB-format file are skipped)
python validate_reader.py reader_results.json && python summarize_reader.py reader_results.json
python chpi_benchmark.py chpi_benchmark.json
python lectin_stats.py reader_results.json lectin_stats.json
# download mmCIF files (<code>.cif.gz) into cif/
python compare_pdb_cif.py compare_pdb_cif.json
```

## Data

- **lectins**: 150 entries sampled from 1,728 X-ray structures (≤ 2.0 Å,
  keyword `SUGAR BINDING PROTEIN`, ≤ 20,000 atoms)
- **glycoproteins**: 150 entries sampled from 6,671 X-ray structures (≤ 2.5 Å,
  ≥ 1 branched (oligosaccharide) entity, not `SUGAR BINDING PROTEIN`)
- 282 of the 300 entries have a PDB-format file; 223 contain a saccharide
  according to the wwPDB Chemical Component Dictionary (CCD).

## 1. Glycan reader vs. wwPDB reference data

| check | result |
|---|---|
| entries with a saccharide that are read | **223 / 223** |
| saccharide CCD codes not recognized | 0 (default list = all 1,193 CCD saccharide codes) |
| intra-residue bond orders vs. CCD | 19,044 match, 88 resonance-equivalent (carboxylate/sulfate), 66 aromatic vs. Kekulé, **36 mismatches (0.19 %)**, all in non-standard aglycone/unsaturated parts (XMM, MAW, TVV, TVS, 5KS, MQT, MUB) |
| radicals | 0 |
| glycosidic LINK records present as bonds | 883 / 887 (the 4 others: 9SD8, overlapping GLC/BGC anomers annotated as LINKs) |
| glycan–protein covalent attachments vs. LINK records (metal coordination excluded) | recall **0.991** (329/332; 3 LINKs refer to the other altloc), precision **0.973** (all 9 extra are Asn ND2–NAG C1 at 1.4–1.5 Å without a LINK record in the file) |

Issues found and fixed during this validation: default residue list too narrow
(e.g. MMA), residues with only altloc B, altlocs with different residue names
(MAF/MBF), charges written in PDB columns 79–80, spurious proximity bonds,
metal coordination and close contacts reported as attachments, a distorted
C–OH perceived as C=O.

## 2. CH–π against a literature reference set

11 lectin / CBM / periplasmic binding protein / lysozyme complexes. Positives are
aromatic residues reported to stack on a sugar ring; negatives are aromatic
residues close to the sugar but reported or shown not to stack.

| detector | TP | FN | FP | TN | recall | specificity |
|---|---|---|---|---|---|---|
| `CHPi` (default, Hudson et al. 2015 criteria) | 15 | 1 | 2 | 8 | 0.94 | 0.80 |
| `CHPi` with `ch="[#6X4;R]-[#1]"` (ring C–H only) | 15 | 1 | 1 | 9 | 0.94 | 0.90 |
| distance only (no angle criteria) | 16 | 0 | 4 | 6 | 1.00 | 0.60 |
| `PiStacking` (existing ProLIF) | 0 | 16 | 0 | 10 | 0.00 | 1.00 |

- FN: 1ABE Trp16 (C–H…centroid angle ~80°, tilted ring; described only as
  "in the vicinity" of C3–C5).
- FP: 1GZW His52 (Gal C2–H 3.9 Å above the imidazole face; described as a vdW
  contact on the face opposite Trp68), 1CVN Tyr12 (exocyclic C6–H in 1 of 4
  copies; removed by the ring-only variant).
- Not labelled: 3CHB Tyr12 with the Neu5Ac N-acetyl methyl group.

## 3. CH–π statistics over the lectin set

75 lectin entries, aromatic residues with the ring centroid within 6 Å of a
glycan carbon:

| residue | near glycan | with CHPi | fraction |
|---|---|---|---|
| TRP | 129 | 84 | 0.65 |
| TYR | 98 | 27 | 0.28 |
| PHE | 60 | 17 | 0.28 |
| HIS | 48 | 8 | 0.17 |

Most frequent sugar carbons: Glc/BGC C5, C4, C6; Gal C4, C5, C6, C3, i.e. the
α-face H3/H4/H5 of galactose. Both trends (Trp ≫ Tyr ≈ Phe > His; Gal C4–H/C5–H)
agree with the survey of Hudson et al. 2015 (doi:10.1021/jacs.5b08424).
2 entries (4CE8, 9GR4) failed in the protein preparation (PDBFixer/MDAnalysis),
not in the glycan code.

## 4. PDB vs. PDBx/mmCIF input

The same 300 entries were read from their mmCIF files with `read_glycan_cif`
and compared with `read_glycan_pdb` (residues, canonical SMILES of the glycan
with hydrogens, number of atoms, formal charge, attachments):

- 282 entries with both formats: **281 identical**; the remaining one (9SYA)
  differs only in an attachment distance printed as 1.43 vs. 1.44 Å
  (coordinate rounding).
- 18 entries available as mmCIF only: 10 contain glycans, all read (up to 28
  residues and 6 attachments); the other 8 contain no saccharide according
  to the CCD (their 5-character ligand codes are non-polymers). Heavy-atom
  counts match gemmi.
- Large mmCIF-only structures: 9N9J (183,289 heavy atoms, 74 chains) and 4YD9
  (261,470 heavy atoms, 80 chains with 2-character IDs) give 20 and 130 glycan
  residues, 4 and 50 attachments, no radicals, in about 10 and 15 s.
- `examples/glycan/glycan_plif.py` gives identical `interactions.tsv` and
  `attachments.tsv` for 1KJL and 6VXX from PDB and from mmCIF, with the
  receptor written as PDB or as mmCIF.
