"""Read-only scan; never log secret values or article excerpts."""
from pathlib import Path
import subprocess,json,re,hashlib
ROOT=Path(__file__).resolve().parents[3]
entries=subprocess.check_output(['git','rev-list','--objects','origin/main'],cwd=ROOT,text=True).splitlines()
lookup={line.split(' ',1)[0]:line.split(' ',1)[1] for line in entries if ' ' in line}
proc=subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
needles=[]
for name in ['guardian','reuters']:
    pool=ROOT/f'data/{name}_prepared/local/primary_document_pool.jsonl'
    for line in pool.read_text(encoding='utf-8').splitlines():
        record=json.loads(line);text=record['text']
        if len(text)>1000:needles.append((record['record_id'],text[:1000]))
secret_patterns={'github_token':r'gh[pousr]_[A-Za-z0-9]{30,}','aws_access_id':r'AKIA[0-9A-Z]{16}','private_key':r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----','openai_key':r'sk-(?:proj-)?[A-Za-z0-9_-]{40,}'}
findings=[];blobs=0;notebook_outputs=0
for oid,path in lookup.items():
    proc.stdin.write((oid+'\n').encode());proc.stdin.flush();header=proc.stdout.readline().split()
    if len(header)<3:continue
    size=int(header[2]);data=proc.stdout.read(size);proc.stdout.read(1)
    if header[1]!=b'blob':continue
    blobs+=1
    try:text=data.decode('utf-8')
    except UnicodeDecodeError:continue
    for kind,pattern in secret_patterns.items():
        if re.search(pattern,text):findings.append({'path':path,'kind':kind,'blob':oid})
    if path.endswith('.ipynb'):
        try:
            nb=json.loads(text);outputs=[c.get('outputs',[]) for c in nb.get('cells',[])];notebook_outputs+=sum(bool(v) for v in outputs)
        except ValueError:pass
    for rid,needle in needles:
        if needle in text or json.dumps(needle,ensure_ascii=False)[1:-1] in text:
            findings.append({'path':path,'kind':'article_1000_character_prefix','record_id':rid,'blob':oid})
proc.stdin.close();proc.wait()
report={'scope':'All reachable origin/main blobs; credential patterns and 1000-character article-prefix matching','blobs_checked':blobs,'notebook_cells_with_outputs':notebook_outputs,'findings':findings,'limitations':'Pattern-based review cannot certify absence of all secrets, private material, partial excerpts or usage-rights concerns. No remote history was changed.'}
(ROOT/'verification/phase5/remote_history_content_review.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report))
