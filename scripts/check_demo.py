"""Read-only demo handoff checks: saved outputs, live classical scores, Windows launch."""
from pathlib import Path
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'demo/local/ui_deps'))
sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
import requests
from streamlit.testing.v1 import AppTest
from demo.run_demo import infer,saved_prediction


def control(app,kind,label):
    return next(x for x in getattr(app,kind) if x.label==label)


def clean(app):
    assert not app.exception,[x.message for x in app.exception]
    assert not app.error,[x.value for x in app.error]


def server_check(command,label):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    env=dict(os.environ,NLP_DEMO_PYTHON=sys.executable,NLP_DEMO_HEADLESS='1',NLP_DEMO_PORT=str(port))
    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if process.poll() is not None:raise RuntimeError(label+' exited early')
            try:
                if requests.get(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).text.strip()=='ok':return
            except requests.RequestException:pass
            time.sleep(.25)
        raise TimeoutError(label+' health check timed out')
    finally:
        try:
            owned=psutil.Process(process.pid)
            children=owned.children(recursive=True)
            for child in reversed(children):
                try:child.terminate()
                except psutil.NoSuchProcess:pass
            owned.terminate()
            psutil.wait_procs(children+[owned],timeout=5)
            for child in children:
                if child.is_running():child.kill()
        except psutil.NoSuchProcess:pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    started=time.perf_counter();checks=[]
    app=AppTest.from_file(str(ROOT/'demo/app.py'),default_timeout=60).run()
    clean(app)
    # Every published saved model/protocol combination, then real custom inference.
    with patch('sklearn.linear_model.LogisticRegression.fit',side_effect=AssertionError('No training permitted')),patch('sklearn.pipeline.Pipeline.fit',side_effect=AssertionError('No fitting permitted')):
        for dataset in ['Guardian','Reuters']:
            control(app,'selectbox','Dataset').select(dataset).run()
            control(app,'radio','Execution').set_value('Saved-output fallback').run()
            for suffix in (['A','B'] if dataset=='Guardian' else ['official']):
                if dataset=='Guardian':
                    selector=control(app,'selectbox','Guardian protocol')
                    selector.select(next(x for x in selector.options if x.startswith(suffix))).run()
                protocol='guardian_'+suffix if dataset=='Guardian' else 'reuters'
                for method in ['tfidf','stylometry','minilm','neural-frozen','neural-partial','neural-full']:
                    control(app,'selectbox','Classifier').select(method).run()
                    app.button[0].click().run();clean(app)
                    payload=app.session_state['prediction_payload'];result=payload['results'][0]
                    expected=saved_prediction(protocol,method,payload['record_id'])
                    assert result['predicted_author']==expected['predicted_author']
                    assert result['top_candidates'] is None and payload['measurements'] is None
                checks.append(protocol+': all six saved models verified against published predictions')
                control(app,'radio','Execution').set_value('Live CPU inference').run()
                control(app,'radio','Article source').set_value('Synthetic example').run()
                for method in ['tfidf','stylometry']:
                    control(app,'selectbox','Classifier').select(method).run()
                    app.button[0].click().run();clean(app)
                    payload=app.session_state['prediction_payload'];result=payload['results'][0]
                    text=control(app,'text_area','Article text (kept in this local session)').value
                    labels,values=infer(text,protocol,method)
                    order=np.argsort(-values,kind='stable')[:3]
                    assert [v['author'] for v in result['top_candidates']]==[str(labels[i]) for i in order]
                    np.testing.assert_allclose([v['score'] for v in result['top_candidates']],values[order])
                    assert result['true_author'] is None and payload['record_id'] is None
                    assert len(payload['measurements'])==5
                    checks.append(protocol+': live '+method+' custom-input top-three scores and measurements verified')
                control(app,'radio','Execution').set_value('Saved-output fallback').run()
        control(app,'checkbox','Compare representations').check().run()
        app.button[0].click().run();clean(app)
        assert len(app.session_state['prediction_payload']['results'])>=3
        checks.append('Saved representation comparison rendered')
    if os.name=='nt':
        server_check(['cmd.exe','/c',str(ROOT/'demo/Launch_Demo.cmd')],'Windows launcher')
        checks.append('Actual Windows launcher: loopback HTTP health passed')
        env=dict(os.environ,NLP_DEMO_PYTHON=sys.executable)
        fallback=subprocess.run(['cmd.exe','/c',str(ROOT/'demo/Fallback_Demo.cmd')],cwd=ROOT,env=env,capture_output=True,text=True,timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
        assert fallback.returncode==0 and len(json.loads(fallback.stdout)['results'])==6
        checks.append('Actual Windows fallback: six saved predictions passed')
    server_check([sys.executable,'-B','demo/start_dashboard.py','--headless'],'Manual launch')
    checks.append('Documented manual launch: loopback HTTP health passed')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='passed',checks=checks,official_training_executed=False,
                article_bodies_exported=False,elapsed_seconds=time.perf_counter()-started)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
