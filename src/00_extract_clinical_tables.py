"""Exports the ADNIMERGE2 clinical tables used by Exp 88-89 (DXSUM, CDR, MMSE, ADAS, ADSL) from .rda to CSV."""
from pathlib import Path
import pyreadr

root = Path(__file__).resolve().parents[1]
source = root / "data/raw/clinical/ADNIMERGE2_extracted/clinical_data/ADNIMERGE2/data"
output = root / "data/processed/clinical_exp27"
output.mkdir(parents=True, exist_ok=True)
for name in ["DXSUM", "CDR", "MMSE", "ADAS", "ADSL"]:
    path = source / f"{name}.rda"
    if not path.exists():
        print(f"[MISSING] {name}: {path}"); continue
    df = next(iter(pyreadr.read_r(str(path)).values()))
    target = output / f"{name}.csv"
    if target.exists():
        print(f"[PRESERVED] {target.name}"); continue
    df.to_csv(target, index=False)
    print(f"[OK] {name}: {len(df):,} rows, {len(df.columns)} columns")
