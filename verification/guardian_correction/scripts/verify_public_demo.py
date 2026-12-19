"""Verify public UI behavior without articles, encoder weights or neural checkpoints."""
from pathlib import Path
import sys,json,os,time,subprocess
import requests,psutil
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[3];PUB=ROOT/'verification/phase5/local/public_candidate'
def control(at,kind,label):return next(x for x in getattr(at,kind) if x.label==label)
def clean(at):assert not at.exception,[e.message for e in at.exception]
at=AppTest.from_file(str(PUB/'demo/app.py'),default_timeout=60).run();clean(at);checks=['Public dashboard rendered without private assets']
at.button[0].click().run();clean(at);assert len(at.error)==1;checks.append('Missing held-out pool handled gracefully')
control(at,'radio','Execution').set_value('Saved-output fallback').run()
for dataset in ['Guardian','Reuters']:
    control(at,'selectbox','Dataset').select(dataset).run()
    protocols=['A','B'] if dataset=='Guardian' else ['official']
    for protocol in protocols:
        if dataset=='Guardian':
            selector=control(at,'selectbox','Guardian protocol');selector.select(next(x for x in selector.options if x.startswith(protocol))).run()
        for method in ['tfidf','stylometry','minilm','neural-frozen','neural-partial','neural-full']:
            control(at,'selectbox','Classifier').select(method).run();at.button[0].click().run();clean(at)
            payload=at.session_state['prediction_payload'];assert payload['results'][0]['top_candidates'] is None and payload['measurements'] is None
    checks.append(dataset+' corpus-free saved predictions for all six model configurations')
control(at,'selectbox','Dataset').select('Guardian').run();control(at,'radio','Execution').set_value('Live CPU inference').run();control(at,'radio','Article source').set_value('Synthetic example').run();control(at,'selectbox','Classifier').select('tfidf').run();at.button[0].click().run();clean(at)
payload=at.session_state['prediction_payload'];assert payload['results'][0]['true_author'] is None and len(payload['results'][0]['top_candidates'])==3;checks.append('Real corrected Guardian TF-IDF custom-input scores without article pool')
port=8552;env=dict(os.environ,NLP_DEMO_PYTHON=sys.executable,NLP_DEMO_HEADLESS='1',NLP_DEMO_PORT=str(port))
with (ROOT/'verification/phase5/local/public_launcher.log').open('w',encoding='utf-8') as log:
    process=subprocess.Popen(['cmd.exe','/c',str(PUB/'demo/Launch_Demo.cmd')],cwd=PUB,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(60):
            try:
                if requests.get(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).text.strip()=='ok':break
            except requests.RequestException:pass
            time.sleep(1)
        else:raise TimeoutError('Public launcher failed health check')
        checks.append('Actual public Windows launcher and loopback HTTP health')
    finally:
        try:
            for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                try:child.terminate()
                except psutil.NoSuchProcess:pass
            process.terminate();process.wait(timeout=10)
        except psutil.NoSuchProcess:pass
result=dict(status='passed',checks=checks,private_assets_present=False,weights_downloaded=False,model_training=False)
(ROOT/'verification/phase5/public_demo_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
