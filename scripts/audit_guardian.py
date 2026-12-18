"""Optional CLI; notebooks/01_dataset_exploration.ipynb is the primary workflow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.guardian_audit import main

if __name__ == '__main__':
    main()
