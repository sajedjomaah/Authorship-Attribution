"""Exhaustive automated screen and body-free review ledger for all284articles."""
from pathlib import Path
import json,re,html,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'verification/guardian_correction';LOCAL=OUT/'local';LOCAL.mkdir(exist_ok=True)
NAMES={'catherinebennett':'Catherine Bennett','georgemonbiot':'George Monbiot','hugoyoung':'Hugo Young','jonathanfreedland':'Jonathan Freedland','martinkettle':'Martin Kettle','maryriddell':'Mary Riddell','nickcohen':'Nick Cohen','peterpreston':'Peter Preston','pollytoynbee':'Polly Toynbee','royhattersley':'Roy Hattersley','simonhoggart':'Simon Hoggart','willhutton':'Will Hutton','zoewilliams':'Zoe Williams'}
POOL=ROOT/'data/guardian_prepared/local/primary_document_pool.jsonl'
rows=[json.loads(line) for line in POOL.read_text(encoding='utf-8').splitlines()]
# Normalize only the screen's view;this never changes article text.
def screen_view(text):return html.unescape(re.sub(r'<[^>]*>',' ',text))
name_patterns={a:re.compile(r'(?<![A-Za-z])'+r'[\W_]*'.join(re.escape(w) for w in name.split())+r'(?![A-Za-z])',re.I) for a,name in NAMES.items()}
byline=re.compile(r'(?im)(?:^|\n|<\s*br\s*/?\s*>|<\s*p[^>]*>)\s*(?:by|written\s+by|author\s*:)\s+([A-Z][A-Za-z\u00c0-\u024f\x27\u2019-]+(?:\s+[A-Z][A-Za-z\u00c0-\u024f\x27\u2019-]+){0,3})')
metadata=re.compile(r'(?i)\b(?:more\s+from|written\s+by|about\s+the\s+author|author\s+biograph\w*|author\s*:|contributor\s*:|columnist\s*:|correspondent\s*:|editor\s*:|contact\s+the\s+author|mailto:|twitter\.com/|theguardian\.com/profile/|guardian\.co\.uk/profile/)')
email=re.compile(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}')
url=re.compile(r'(?i)(?:https?://|www\.)[^\s<>]+')
review=[];inventory=[];boundaries=[];candidate_number=0
for row in rows:
 text=row['text'];view=screen_view(text);signals=[]
 def candidate(kind,start,end,detail,own=False):
  global candidate_number
  candidate_number+=1;key=f'C{candidate_number:04d}'
  record=dict(candidate_id=key,record_id=row['record_id'],author=row['author'],topic=row['topic'],kind=kind,start=start,end=end,own_author=own,matched_label=detail,relative_start=start/max(1,len(view)),review_context=view[max(0,start-180):min(len(view),end+220)])
  review.append(record);signals.append(key)
 for label,pattern in name_patterns.items():
  for m in pattern.finditer(view):candidate('full_author_name',m.start(),m.end(),label,label==row['author'])
 for m in metadata.finditer(view):candidate('metadata_marker',m.start(),m.end(),m.group().casefold())
 for m in byline.finditer(text):candidate('byline_pattern_raw',m.start(),m.end(),'explicit_by_pattern')
 for m in email.finditer(view):candidate('email',m.start(),m.end(),'email_address')
 for m in url.finditer(view):candidate('url',m.start(),m.end(),'url')
 # Check aliases/surnames only in leading/trailing regions. These can be ordinary
 # prose and are review candidates,never automatic deletion rules.
 first,last=NAMES[row['author']].split()[0],NAMES[row['author']].split()[-1]
 for m in re.finditer(r'(?<![A-Za-z])'+re.escape(last)+r'(?![A-Za-z])',view,re.I):
  if m.start()<350 or m.start()>len(view)-1000:candidate('own_surname_edge',m.start(),m.end(),row['author'],True)
 blocks=[b.strip() for b in re.split(r'\n|<\s*br\s*/?\s*>|</?p\b[^>]*>',text,flags=re.I) if b.strip()]
 for block in blocks:
  plain=screen_view(block).strip()
  if re.fullmatch(r'(?:By\s+)?[A-Z][A-Za-z\u00c0-\u024f\x27\u2019-]+(?:\s+[A-Z][A-Za-z\u00c0-\u024f\x27\u2019-]+){1,3}[.!]?',plain):
   start=view.find(plain)
   if start>=0:candidate('standalone_name_shape',start,start+len(plain),'capitalized_name_like_block')
 inventory.append(dict(record_id=row['record_id'],author=row['author'],topic=row['topic'],chars=len(text),clean_sha256=row['clean_sha256'],actual_sha256=hashlib.sha256(text.encode()).hexdigest(),automated_full_text_screen=True,boundary_review_required=True,candidate_count=len(signals),candidate_ids=';'.join(signals)))
 boundaries.append(dict(record_id=row['record_id'],author=row['author'],head=view[:160],tail=view[-300:]))
assert len(rows)==284 and len({r['record_id'] for r in rows})==284
assert all(r['actual_sha256']==r['clean_sha256'] for r in inventory)
pd.DataFrame(inventory).to_csv(OUT/'article_screen.csv',index=False)
# Contexts are kept private and never included in the shareable review ledger.
(LOCAL/'candidate_contexts.json').write_text(json.dumps(review,indent=2,ensure_ascii=False),encoding='utf-8')
(LOCAL/'all_boundaries.json').write_text(json.dumps(boundaries,indent=2,ensure_ascii=False),encoding='utf-8')
pd.DataFrame([{k:v for k,v in r.items() if k!='review_context'} for r in review]).to_csv(OUT/'candidate_ledger.csv',index=False)
print('SCREENED',len(rows),'articles;',len(review),'candidate signals;',len({r['record_id'] for r in review}),'candidate articles')
print(pd.DataFrame(review).groupby('kind').size().to_string())
