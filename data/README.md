# Real powder patterns of cubic phases

Fifteen measured powder XRD patterns of cubic minerals with literature unit
cells, used to check the pipeline on data it was not built on.

Nothing measured is committed here. `manifest.json` lists every file with its
URL and checksum and every case with its reference cell; the files are fetched
on demand into `data/raw/` (gitignored).

## Fetch

```bash
python scripts/fetch_real_data.py           # 3 USGS files + 15 COD CIFs, about 2 minutes
python scripts/fetch_real_data.py --no-cod  # the patterns only (3 requests)
python scripts/fetch_real_data.py --check   # verify what is on disk, no network
```

Standard library only, one request at a time with a 6 s pause, generic
User-Agent. Then:

```python
from groundedlab.xrd.datasets import load_real_cases
cases = load_real_cases()                # 11 reference-quality (Pattern, Truth) pairs
cases = load_real_cases(quality="all")   # all 15
```

```bash
python scripts/eval_real.py              # pipeline results and diagnostics per pattern
python -m pytest tests/xrd/test_real_data.py # the last test runs only once data is fetched
```

Set `GROUNDEDXRD_DATA` to keep the data somewhere other than `data/`.

## Sources and terms

Checked on 2026-12-14.

### Patterns: USGS RockJock library (used)

Kane, T.J., Campbell, K.M., and Eberl, D.D., 2021, *An updated X-ray
diffractogram library of geologic materials*: U.S. Geological Survey data
release, <https://doi.org/10.5066/P9ID8IX1>
(ScienceBase item <https://www.sciencebase.gov/catalog/item/5fbc5aa6d34eb413d5e26d42>).

- One CSV, `RJ_ComparisonMaterials_purePatterns.csv` (1.8 MB): a `TwoTheta`
  column and 156 phase columns of counts.
- Siemens D500, Cu tube, graphite monochromator, scintillation detector,
  5 to 65° 2θ in 0.02° steps. No Kα2 stripping, so each line is a Kα1/Kα2
  doublet; cases carry the weighted mean wavelength 1.541874 Å.
- Terms: the FGDC metadata shipped with the release states access constraints
  "None" and use constraints that are a no-warranty and no-endorsement
  disclaimer only. USGS-authored data releases are generally U.S. public
  domain, but the record carries no explicit licence statement, so the file
  is fetched rather than committed. Cite the release when using it.
- `https://www.sciencebase.gov/robots.txt` allows all paths for generic
  agents, disallows a list of named AI training crawlers, and declares the
  content signal `search=yes, ai-train=no, use=reference`. **Do not use
  these files to train or fine-tune a model.** Evaluation only.
- The authors subtracted identified trace impurities from some patterns, so
  these are lightly processed measurements, not untouched scans.
- No unit cells are given. The specimens are natural or synthetic minerals
  of unreported composition.

### Reference cells: Crystallography Open Database (used)

<https://www.crystallography.net/cod/>. "All data in the COD and the database
itself are dedicated to the public domain and licensed under the CC0 License.
Users of the data should acknowledge the original authors of the structural
data." Entries that came through the American Mineralogist Crystal Structure
Database carry a header asking for attribution to the original article; the
manifest records that article for every cell.

- `https://www.crystallography.net/cod/robots.txt`: `Crawl-delay: 5`; the
  search pages (`/result.php`, `/cod/result.php`) are disallowed; entry files
  `/cod/<id>.cif` are not. The fetch script requests entry files only.
- COD CIFs hold structures, not measured profiles. Fourteen powder-refinement
  entries were inspected: they keep `_pd_` range and R-factor items but no
  intensity loops. COD is therefore the source of the cells, not of patterns.
- Only the cell lengths, space groups and citations are copied into the
  manifest. The CIFs are fetched to `data/raw/cod/` to verify them. COD
  revises files in place, so a changed checksum is accepted when the cell and
  space group still match.

### RRUFF (not used)

`https://rruff.info/` redirects to `https://www.rruff.net/`, which answers
every request, including `/robots.txt`, with a "Confirm you are human"
challenge page ("Automated traffic has been overwhelming this site"). The
block was not worked around: no RRUFF file was downloaded, the terms page
could not be read, and no RRUFF data or third-party mirror of it is used.
`groundedlab.xrd.io.load_rruff` is written from the commonly described layout
(`##NAMES=`, `##CELL PARAMETERS=`, `##WAVELENGTH=`, two-column data,
`##END=`) and tested against a synthetic fixture only. Check it against a
real file, downloaded by hand, before relying on it.

### Considered and left out

- opXRD (<https://zenodo.org/records/15298026>, CC BY 4.0): one 1.4 GB
  archive, mostly unlabelled patterns. Too large for a handful of cases.

## The cases

`a` is the reference value in Å. "From lines" is the cell that the measured
line positions give for the true lattice, a check on the reference that uses
the answer; it carries about ±0.1 % from zero shift and the doublet.

| Case | Space group | Lattice | a (ref) | Reference | a from lines | Quality | Single phase |
|---|---|---|---|---|---|---|---|
| Halite | F m -3 m | F | 5.64056 | COD 9008678 | 5.639 | reference | yes |
| Sylvite | F m -3 m | F | 6.29294 | COD 9008651 | 6.288 | reference | yes |
| Fluorite | F m -3 m | F | 5.46295 | COD 9009005 | 5.464 | reference | yes |
| Galena | F m -3 m | F | 5.9362 | COD 9008694 | 5.930 | reference | yes |
| Sphalerite | F -4 3 m | F | 5.4093 | COD 9000107 | 5.409 | reference | yes |
| Pyrite | P a -3 | P | 5.4166 | COD 9000594 | 5.419 | reference | yes |
| Magnetite | F d -3 m | F | 8.3958 | COD 9000926 | 8.395 | reference | yes |
| Spinel | F d -3 m | F | 8.08435 | COD 9001364 | 8.091 | reference | yes |
| Almandine | I a -3 d | I | 11.525 | COD 9001431 | 11.536 | reference | yes |
| Iron | I m -3 m | I | 2.8665 | COD 9008536 | 2.865 | reference | yes |
| Katoite | I a -3 d | I | 12.57379 | COD 7719061 | 12.577 | reference | no, minor second phase |
| Grossular | I a -3 d | I | 11.846 | COD 9000439 | 11.543 | nominal | yes |
| Andradite | I a -3 d | I | 12.058 | COD 9000239 | 12.027 and about 11.94 | nominal | no, two garnets |
| Analcime | I a -3 d | I | 13.73 | COD 9008207 | 13.678 | nominal | yes |
| Faujasite | F d -3 m | F | 24.74 | COD 9000124 | 24.937 | nominal | yes |

All: Cu Kα, 5 to 65° 2θ, 3001 points.

- **reference** (11): the species has a well-defined cell and the lines agree
  with it within about 0.1 %. These can be scored at the benchmark's 0.2 %
  tolerance.
- **nominal** (4): the reference is a species value that this specimen does
  not match. For grossular it is off by 2.6 % (the specimen's cell is that of
  an almandine-like garnet). Useful as hard patterns; do not score `a` on them.
- Most patterns contain weak extra lines that are not the named phase: trace
  quartz near 20.9° and 26.7°, and tungsten Lα satellites of the strongest
  lines (tube contamination). Both are assigned from line positions alone,
  here and in the manifest notes; neither is confirmed by the source.
  "Single phase" above refers to anything stronger than that. Per-case notes
  are in `manifest.json`.
- Only one primitive lattice (pyrite) exists in the source library.
- `Truth.line_positions` holds every reflection the space group allows in the
  scan range at the reference cell, not the lines actually observed, so peak
  recall against it is a lower bound.
- Left out: `Magnetite_SYN` (93 % identical to `Magnetite`), `Zeolite_A` (no
  reference cell for the hydrated sodium form was found, and its F-centred
  24.6 Å cell is indistinguishable in practice from a primitive 12.3 Å one).
