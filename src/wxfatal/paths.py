from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
REFERENCE = ROOT / "data" / "reference"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"

FATALITIES_CSV = RAW / "mom_workplace_fatalities_2021_2023H1.csv"

# The MOM list covers this window completely (months with no rows are true zeros).
STUDY_START = "2021-01-01"
STUDY_END = "2023-06-30"
