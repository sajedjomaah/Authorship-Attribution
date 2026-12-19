"""Execute frozen tasks 3A-3F sequentially, then reports/notebooks/tests/audit."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phase3_methods import OUT,PROTOCOL,save_json,check_protocol


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(action='plan_only',protocol_sha256=check_protocol(),tasks=PROTOCOL['scope_order']),indent=2));return
    if (OUT/'run_state.json').exists():raise FileExistsError('Scientific phase already started; preserve results and investigate instead of silently rerunning.')
    check_protocol()
    for relative,digest in PROTOCOL['masking']['resources'].items():assert hashlib.sha256((OUT/'local/nltk_data'/relative).read_bytes()).hexdigest()==digest
    started=datetime.datetime.now(datetime.timezone.utc).isoformat();timing=[]
    save_json(OUT/'run_state.json',dict(status='running',started_utc=started,protocol_sha256=check_protocol(),protocol_freeze_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),completed_tasks=[]))
    from src.phase3_transformations import prepare_variants
    from src.phase3_experiments import variant_experiments,size_curves
    from src.phase3_diagnostics import feature_analysis,topic_probes
    from src.phase3_errors import error_analysis
    from src.phase3_bootstrap import bootstrap_analysis
    try:
        tick=time.perf_counter();masked,formatted=prepare_variants();variant_experiments('3A',masked,PROTOCOL['protocols'],structural_control=True)
        timing.append(dict(task='3A',seconds=time.perf_counter()-tick));pd_save(timing)
        for task,action in [('3B',size_curves),('3C',feature_analysis),('3D',topic_probes)]:
            tick=time.perf_counter();action();timing.append(dict(task=task,seconds=time.perf_counter()-tick));pd_save(timing)
        tick=time.perf_counter();variant_experiments('3E_format',formatted,['guardian_A','guardian_B']);error_analysis()
        timing.append(dict(task='3E',seconds=time.perf_counter()-tick));pd_save(timing)
        tick=time.perf_counter();bootstrap_analysis();timing.append(dict(task='3F',seconds=time.perf_counter()-tick));pd_save(timing)
        state=json.loads((OUT/'run_state.json').read_text());state.update(status='experiments_completed',completed_tasks=PROTOCOL['scope_order']);save_json(OUT/'run_state.json',state)
        command=[sys.executable,'-B',str(ROOT/'scripts/finish_scientific_analysis_phase3.py')]
        with (OUT/'finalization.log').open('x',encoding='utf-8') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(status='completed',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save_json(OUT/'run_state.json',state)
        print('ALL_SCIENTIFIC_TASKS_COMPLETED',flush=True)
    except Exception as error:
        state=json.loads((OUT/'run_state.json').read_text());state.update(status='failed',error=str(error));save_json(OUT/'run_state.json',state);raise


def pd_save(timing):
    import pandas as pd
    pd.DataFrame(timing).to_csv(OUT/'task_runtime.csv',index=False)
    state=json.loads((OUT/'run_state.json').read_text());state['completed_tasks']=[t['task'] for t in timing];save_json(OUT/'run_state.json',state)
    print('TASK_COMPLETE',timing[-1],flush=True)


if __name__=='__main__':main()
