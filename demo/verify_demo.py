"""Verify live demo inference against preserved outputs; no fitting or dataset writes."""
import json,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from demo.run_demo import ROOT,MODELS,infer,saved_prediction
from src.current_benchmark import load_current_protocol as load_protocol


def main():
    started=time.perf_counter();examples=json.loads((ROOT/'demo/examples.json').read_text());rows=[]
    for protocol,choices in examples.items():
        frames,_,_=load_protocol(ROOT,protocol,('test',));test=frames['test'].set_index('record_id')
        for category,item in choices.items():
            record_id=item['record_id'];text=test.loc[record_id,'text']
            methods=['stylometry'] if protocol.startswith('guardian') else ['tfidf','stylometry']
            if category=='correct':methods+=['minilm','neural-frozen','neural-partial','neural-full']
            for method in methods:
                tick=time.perf_counter();labels,values=infer(text,protocol,method);indices=(-values).argsort(kind='stable');prediction=str(labels[indices[0]])
                expected=saved_prediction(protocol,method,record_id)
                assert prediction==expected['predicted_author'],(protocol,method,record_id,prediction,expected)
                rows.append(dict(protocol=protocol,example=category,record_id=record_id,model=method,true_author=item['true_author'],predicted_author=prediction,
                    correct=prediction==item['true_author'],matches_official=True,seconds=time.perf_counter()-tick,
                    top_three=[dict(author=str(labels[i]),uncalibrated_score=float(values[i])) for i in indices[:3]]))
            for method in MODELS:assert saved_prediction(protocol,method,record_id)['true_author']==item['true_author']
        print('Verified CPU live and saved-output demonstration',protocol,flush=True)
    output=dict(status='passed',live_checks=len(rows),fallback_checks=54,elapsed_seconds=time.perf_counter()-started,model_fitting=False,article_bodies_exported=False,results=rows)
    (ROOT/'demo/verification.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='results'}))


if __name__=='__main__':main()
