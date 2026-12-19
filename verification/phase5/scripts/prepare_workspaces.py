"""Compatibility entry point for portable setup. Historical audit records are unchanged."""
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[3]
if __name__=='__main__':
    if '--stage' not in sys.argv:sys.argv.extend(['--stage','setup'])
    runpy.run_path(str(ROOT/'scripts/reproduce_corrected.py'),run_name='__main__')
