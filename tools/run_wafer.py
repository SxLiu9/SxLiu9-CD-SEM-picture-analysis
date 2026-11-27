"""Run the etchAnalyzer on any wafer. Paths come from environment variables so that
Windows worker processes (spawned, which re-import this module) see the same config."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
config.OUT = Path(os.environ["TGAP_OUT"]).resolve()
config.IMAGES["pre"] = Path(os.environ["TGAP_PRE"]).resolve()
config.IMAGES["post"] = Path(os.environ["TGAP_POST"]).resolve()
config.POST_MSR = Path(os.environ["TGAP_MSR"]).resolve()

if __name__ == "__main__":
    import run
    sys.exit(run.main())
