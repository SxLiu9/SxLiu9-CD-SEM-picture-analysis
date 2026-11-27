"""Paths and constants. The analyzer only reads the data folders; everything it writes goes to OUT.

Like floAnalyzer, outputs go to analysisOutput/ in the folder holding etchAnalyzer, wherever that is.
"""

from pathlib import Path

ANALYZER = Path(__file__).resolve().parent.parent
PROJECT = ANALYZER.parent
DATA_ROOT = ANALYZER / "data"
PRE_ETCH_FOLDER = "TGAP_PreEtch_W1-W9"
PREPARED_FULL = DATA_ROOT / "prepared" / "w1_w9_full"
PREPARED_PILOT = DATA_ROOT / "prepared" / "w1_w9_pilot"
REFERENCE_W1 = DATA_ROOT / "reference" / "W1"
OUT = ANALYZER / "output" / "etch_W1"  # replaced by run.py -o; keep outputs inside this project
WAFERS = tuple(f"W{i}" for i in range(1, 10))
PILOT_TEST_WAFERS = ("W8", "W9")

# --- inputs (read only): Wafer 1, TGAP
PRE_RUN_W1 = "20200121_195959_01-TGAP_Jan20_W1"
POST_RUN_W1 = "20200317_122851_01-TGAP_Mar20_W1P1"
IMAGES = {  # image folders (unzipped): *-02MS.tif, each with its *-02MS.tif_cnd/cond.txt
    "pre": DATA_ROOT / PRE_ETCH_FOLDER / PRE_RUN_W1,
    "post": DATA_ROOT / "extracted" / POST_RUN_W1,
}
POST_MSR = DATA_ROOT / "extracted" / f"{POST_RUN_W1}.msr"

# --- geometry
NM_PER_PX = 1999.0 / 512  # Field_Size 1.999 um over 512 px
CELL_PITCH_UM = 50  # test cells on a chip: 6 x 6 grid
GRID = [1, 2, 3, 4, 5, 6]  # grid column and row numbers, counted from the smallest chip coordinate
GRID_TOLERANCE_UM = 1.0
SAMPLED_CHIPS = ("-4,0", "0,-5", "0,0", "0,5", "4,0")
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261115


# --- U-Net
HOLDOUT_CHIP = "0,5"  # held out of training, to measure agreement on unseen sites


def pilot_data_path(out, override=None):
    if override is not None:
        return override.resolve()
    # Older pilot runs stored the manifest beside their generated reports.
    return out if (out / "samples.csv").is_file() else PREPARED_PILOT


def image(kind: str, name: str) -> Path:
    """Path of an input image; kind is "pre" or "post", name e.g. "E04_M0002-02MS"."""
    return IMAGES[kind] / f"{name}.tif"


def out(*parts: str) -> Path:
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
