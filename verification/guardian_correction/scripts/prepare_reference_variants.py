"""Prepare original text variants for a portable scientific replay; never fit models."""
from pathlib import Path
import os
import sys
REFERENCE=Path(os.environ['NLP_REFERENCE_ROOT']).resolve()
sys.path.insert(0,str(REFERENCE))
from src.phase3_transformations import prepare_variants
if __name__=='__main__':
    prepare_variants()
