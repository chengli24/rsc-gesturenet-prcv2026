from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rsc_gesturenet.train_baseline import main


if __name__ == "__main__":
    main()
