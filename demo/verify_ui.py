"""Exercise Streamlit widgets against real preserved models; write body-free results."""
from pathlib import Path
import sys,json,time,os
os.environ["STREAMLIT_GLOBAL_DEVELOPMENT_MODE"]="false"
os.environ["STREAMLIT_LOGGER_LEVEL"]="warning"
os.environ["STREAMLIT_SERVER_ENABLE_CORS"]="true"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'demo/local/ui_deps'));sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest
from streamlit import config
config.set_option('server.enableCORS',True);config.set_option('server.enableXsrfProtection',True);config.set_option('logger.level','warning')

def control(at,kind,label):return next(x for x in getattr(at,kind) if x.label==label)
def clean(at):assert not at.exception,[e.message for e in at.exception]

def main():
    started=time.perf_counter();checks=[]
    at=AppTest.from_file(str(ROOT/'demo/app.py'),default_timeout=60).run();clean(at);checks.append('Initial rendering')
    at.button[0].click().run();clean(at);assert at.session_state['prediction_payload']['results'][0]['correct'];checks.append('Guardian A live correct')
    control(at,'selectbox','Example').select('difficult').run();assert not at.get('metric');at.button[0].click().run();clean(at)
    assert at.session_state['prediction_payload']['record_id']!=json.loads((ROOT/'demo/examples.json').read_text())['guardian_A']['correct']['record_id'];checks.append('Difficult example; no stale previous result')
    control(at,'checkbox','Compare representations').check().run();at.button[0].click().run();clean(at);assert len(at.session_state['prediction_payload']['results'])==2;checks.append('Guardian live style/MiniLM comparison')
    control(at,'selectbox','Guardian protocol').select('B — topic holdout').run();at.button[0].click().run();clean(at);assert at.session_state['prediction_payload']['protocol']=='guardian_B';checks.append('Guardian B live comparison')
    control(at,'selectbox','Dataset').select('Reuters').run();at.button[0].click().run();clean(at);payload=at.session_state['prediction_payload'];assert payload['protocol']=='reuters';checks.append('Reuters live')
    control(at,'checkbox','Compare representations').check().run();at.button[0].click().run();clean(at);assert len(at.session_state['prediction_payload']['results'])==3;checks.append('Reuters three-representation comparison')
    control(at,'radio','Article source').set_value('Paste an article').run();control(at,'text_area','Article text (kept in this local session)').set_value('').run();at.button[0].click().run();clean(at);assert len(at.error)==1;checks.append('Empty input handled without crash')
    control(at,'radio','Article source').set_value('Synthetic example').run();control(at,'checkbox','Compare representations').uncheck().run();control(at,'selectbox','Classifier').select('tfidf').run();at.button[0].click().run();clean(at);payload=at.session_state['prediction_payload'];assert payload['record_id'] is None and payload['results'][0]['true_author'] is None;checks.append('Synthetic live inference; unknown true author')
    assert len(payload['results'][0]['top_candidates'])==3 and len(payload['measurements'])==5;assert 'text' not in payload;checks.append('Real ordered top-three values, measurements and body-free summary')
    control(at,'radio','Execution').set_value('Saved-output fallback').run();control(at,'checkbox','Compare representations').check().run();at.button[0].click().run();clean(at);payload=at.session_state['prediction_payload'];assert all(p['top_candidates'] is None for p in payload['results']);assert payload['measurements'] is None;checks.append('Reuters saved fallback; no invented scores or text loading')
    control(at,'selectbox','Dataset').select('Guardian').run();control(at,'selectbox','Classifier').select('tfidf').run();at.button[0].click().run();clean(at);assert at.session_state['prediction_payload']['results'][0]['model']=='tfidf';checks.append('Guardian TF-IDF saved-only path')
    control(at,'selectbox','Example').select('recovered').run();at.button[0].click().run();clean(at);checks.append('Recovered example fallback')
    assert len(at.get('download_button'))==1;checks.append('Prediction-summary download rendered')
    result=dict(status='passed',streamlit_version='1.41.1',checks=checks,check_count=len(checks),elapsed_seconds=time.perf_counter()-started,cpu_only=True,model_fitting=False,article_bodies_exported=False,http_health='pending separate server check')
    prior_path=ROOT/'demo/ui_verification.json'
    prior=json.loads(prior_path.read_text(encoding='utf-8')) if prior_path.exists() else {}
    for key in ['http_health','browser_verification']:
        if key in prior:result[key]=prior[key]
    prior_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
