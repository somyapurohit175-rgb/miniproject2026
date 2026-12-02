# Raw data required to reproduce the preprocessing notebooks

The supplied project archive does **not** contain the original GLORIA source
files (`GLORIA_meta_and_lab.csv`, `GLORIA_qc_flags.csv`, `GLORIA_Rrs.csv`).
Place those licensed/source files under `data/raw/gloria/` before running
`ml/01_gloria_eda.ipynb` from the `ml/` directory. Do not substitute the
notebook's three-row display preview for the full source dataset.

Sentinel-2 source scenes are streamed from Microsoft Planetary Computer by
`ml/02_sentinel_fetch.ipynb`; access to the STAC service and remote COGs is
required to regenerate the time series and spatial patches.
