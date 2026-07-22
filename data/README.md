# Data Download Instructions

The large `.npy` data files are tracked via **Git LFS** and are not stored directly in this repository.

## After Cloning

Run the following to download the data files:

```bash
git lfs pull
```

This will download:
- `master_region_data_new.npy` — ~179 MB (OISST SST data, 60×50 spatial grid)
- `master_region_anomalies_new.npy` — ~179 MB (SST anomalies, daily mean removed)

## Dataset Source

**NOAA OISST v2.1** — Optimum Interpolation Sea Surface Temperature

| Property | Value |
|----------|-------|
| Publisher | NOAA / NCEI |
| Version | v2.1 |
| DOI | https://doi.org/10.25921/RE9P-PT57 |
| Coverage | 1981-09-01 to 2026 |
| Resolution | 0.25° × 0.25° |
| Region | Arabian Sea: 5°N–20°N, 60°E–72°E |

## Manual Download

If Git LFS is not available, download raw OISST data from:
- NOAA NCEI: https://www.ncei.noaa.gov/products/optimum-interpolation-sst

Then preprocess to extract the Arabian Sea region (5°N–20°N, 60°E–72°E).
