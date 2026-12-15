# Real electron micrographs of particles

31 real SEM micrographs with independent size references, used to check the
SEM solvers on data they were not built on: 25 of silica spheres (the
evaluation proper) and 6 of agglomerated titania rods (a should-not-measure
check).

Nothing measured is committed. `sem_manifest.json` lists every file with its
URL, byte range and checksum, and every case with its pixel size, scale-bar
length and reference. Files are fetched into `data/raw/sem/` (gitignored).

## Fetch and evaluate

```bash
python scripts/fetch_sem_data.py          # 8 requests (one per source file or byte range), about 2 min, 50 MB
python scripts/fetch_sem_data.py --check  # verify what is on disk, no network
python scripts/eval_sem_real.py           # per-image status, sizes vs reference, diagnostics
python scripts/eval_sem_real.py --split held_out
python -m pytest tests/sem/test_sem_real_data.py  # the last test runs only once data is fetched
```

Standard library only, plus `7z` for one archive and `h5py` to read the
nPSize images. One request at a time with an 11 s pause (zenodo.org asks for
Crawl-delay 10), generic User-Agent, one retry on a gateway error. Manifest
paths must stay inside `data/raw/sem/`. Every file is checked against its
sha256, every zip member against its CRC-32, and the archive's checksum is
verified before `7z` is run. Set `GROUNDEDSEM_DATA` to keep the data
elsewhere.

Split, fixed before any result was seen: within each source, cases sorted by
id, every third (index 2, 5, 8, ...) is held out (10 of 31).

## Sources and terms

Checked on 2026-12-15. `https://zenodo.org/robots.txt` allows all agents
except on /search, /api (apart from /api/records/*/files), /account and
/records/*/preview, with Crawl-delay 10. It has no AI-crawler rules or
content signals. Only record pages and /records/*/files/... were fetched.

### npsize_lne: silica spheres, SEM, CC0

- Images: pollen-metrology.com for EMPIR project 17NRM04 nPSize (2021),
  *nPSize LNE images as 2D arrays*, Zenodo,
  <https://doi.org/10.5281/zenodo.5578878>. CC0-1.0.
- Reference: *nPSize JSON file: image annotations*, Zenodo,
  <https://doi.org/10.5281/zenodo.5577401>. CC0-1.0.
- Zeiss SEM at LNE, InLens detector, 3 kV, 30 kX, 2048 x 1536 px, 8-bit,
  1.861 nm/px (the annotation file's pixel size), 200 nm scale bar (read
  off the info strip). Samples 10 and 14 are monodisperse silica ("SM"),
  sample 11 polydisperse silica ("SP"), particles about 47 nm and 60 nm.
- The images sit in three 70 MB zips of .h5 files; only the 25 members
  used are read, by HTTP Range, in three requests.
- The per-image previews (nPSize 10/11/14 SEM LNE records, 640 x 480
  matplotlib renderings with axes) are not usable as data.

**Reference.** 15 to 122 particles per image have an outline (integer pixel
centres of the region's boundary pixels, at about half the
particle-to-substrate contrast) and the authors' minimum and maximum Feret
diameters. The record does not say how the outlines were drawn. The
reference is the number-weighted equivalent circular diameter of the outlined
regions: pixel count from Pick's theorem (polygon area + boundary points / 2
+ 1). That is the quantity `segment_particles` measures. The bare polygon
area gives about 1 px (3 to 4 %) less, kept as `polygon_ecd_d50_nm`. Only a
subset of the particles in each field is outlined, so there is no reference
count. With 15 to 40 outlines per image (samples 10 and 11), the reference
d50 itself has a sampling error of a few per cent.

### jrc_titania: Al-coated rutile, SEM, CC-BY-4.0

- Hodoroaba, V.-D. et al. (2021), *BAM reference data: SEM raw data for the
  Particles Size Distribution of Al-coated titania nanoparticles
  (JRCNM62001a and JRCNM62002a)*, Zenodo,
  <https://doi.org/10.5281/zenodo.5007367>. CC-BY-4.0: cite when used.
  Paper: Radnik, J. et al., *Nanomaterials* 11 (2021) 639,
  <https://doi.org/10.3390/nano11030639>.
- Zeiss Supra 40, InLens, 5 kV, 1024 x 768 palette TIFF. Pixel size from
  the Zeiss TIFF tag 34118 (1.224 nm, or 0.734 nm for 2000944 at 500 kX).
- Reference: `NP Measurement.xlsx`, minimum Feret widths drawn by hand in
  ImageJ on clearly visible particles (311 to 765 per image). This is **not**
  an ECD: the particles are rods and platelets in a dense agglomerate, so
  only the outcome is judged (measuring them would be unsupported).

## Rejected

- BAM TiO2 segmentation dataset (Zenodo 4563941): CC-BY-NC-ND, and
  non-spherical particles.
- Gold spherical nanoparticles from TEM (Zenodo 10497956): files
  restricted.
