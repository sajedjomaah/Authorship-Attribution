"""Continue approved finalization automatically after six-model selection/testing."""
from pathlib import Path
import json,time,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
status=ROOT/'verification/guardian_correction/local/workspace/results/guardian_neural/execution_status.json'
started=time.monotonic()
while True:
    state=json.loads(status.read_text())
    if state['status']=='completed':break
    if state['status']=='failed':raise RuntimeError(state)
    if time.monotonic()-started>10800:raise TimeoutError('Guardian coordinator did not complete within three hours')
    time.sleep(5)
subprocess.run([sys.executable,'-B',str(ROOT/'verification/guardian_correction/scripts/finalize_results.py')],cwd=ROOT,check=True)
