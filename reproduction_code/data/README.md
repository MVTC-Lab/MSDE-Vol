# Reproduction inputs

The following layout applies after restoring the inputs. They are excluded from the compact ZIP.

`09_repaired_v1_20261031/` contains 195 CSVs, one per asset and horizon.
Each of `H1/`, `H5_POINT/` and `H22_POINT/` includes 40 US equities in
`volare_stocks/`, 20 Chinese indices in `csi_indices/` and five cryptocurrency
pairs in `binance/`. The 60 CLOCK7 observation packs for Chinese indices are
stored in `artifacts/clock_features/` at the project root.

Use the fixed roles in `configs/support_plan.json.gz`. Run
`python tools/bind_data.py` from the project root to verify all 255 files
against `configs/data_manifest.json`. To restore missing inputs from the
original project, use `python tools/bind_data.py --from-project /path/to/TB-main --copy`.
