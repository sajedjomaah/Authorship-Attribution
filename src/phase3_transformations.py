"""Frozen POS masking with aligned spans; transformed text is local-only."""
import hashlib
import html
import re
import numpy as np
import pandas as pd
from src.phase3_methods import ROOT,OUT,PROTOCOL,save_json
from src.stylometric_features import FUNCTION_WORDS,WORD_PATTERN

LETTERS=re.compile(r"[^\W\d_]+",re.UNICODE)
BROAD_HTML=re.compile(r"<\s*/?\s*[A-Za-z][^>]*>")
KNOWN_HTML=re.compile(r"<\s*(/?)\s*("+'|'.join(PROTOCOL['formatting']['recognized_tags'])+r")\b[^>]*>",re.I)


class ContentMasker:
    def __init__(self):
        import nltk
        from nltk.tag.perceptron import PerceptronTagger
        from nltk.tokenize.punkt import PunktTokenizer
        from nltk.tokenize import TreebankWordTokenizer
        nltk.data.path.insert(0,str(OUT/'local/nltk_data'))
        self.tagger=PerceptronTagger(lang='eng');self.sentences=PunktTokenizer('english');self.words=TreebankWordTokenizer()
        self.keep=set(FUNCTION_WORDS)|set(PROTOCOL['masking']['auxiliary_forms'])
        self.tags=PROTOCOL['masking']['mask_tags']

    def transform(self,text):
        pieces=[];cursor=0;tokens=masked_tokens=masked_runs=0
        for begin,end in self.sentences.span_tokenize(text):
            spans=[(begin+a,begin+b) for a,b in self.words.span_tokenize(text[begin:end].replace('\u2019', chr(39)))]
            surface=[text[a:b] for a,b in spans];tagged=self.tagger.tag([w.replace('\u2019', chr(39)) for w in surface])
            assert len(tagged)==len(spans)
            for (a,b),word,(_,tag) in zip(spans,surface,tagged):
                assert a>=cursor and word==text[a:b]
                pieces.append(text[cursor:a]);replacement=word;changed=0
                if tag in self.tags and word.casefold().replace('\u2019', chr(39)) not in self.keep and not any(c.isdigit() for c in word):
                    def replace(match):
                        nonlocal changed
                        value=match.group()
                        if value.casefold() in self.keep:return value
                        changed+=1;placeholder=self.tags[tag]
                        return placeholder.upper() if value.isupper() else placeholder.capitalize() if value.istitle() else placeholder
                    replacement=LETTERS.sub(replace,word)
                pieces.append(replacement);cursor=b;tokens+=1;masked_tokens+=bool(changed);masked_runs+=changed
        pieces.append(text[cursor:]);result=''.join(pieces)
        # Nonletters include every punctuation mark, number and whitespace character.
        assert LETTERS.sub('',text)==LETTERS.sub('',result)
        assert len(WORD_PATTERN.findall(text))==len(WORD_PATTERN.findall(result))
        return result,dict(tokens=tokens,masked_tokens=masked_tokens,masked_runs=masked_runs,
            mask_rate=masked_tokens/tokens if tokens else 0,original_chars=len(text),masked_chars=len(result),
            word_tokens=len(WORD_PATTERN.findall(text)),nonletters_preserved=True)


def strip_formatting(text):
    blocks=set(PROTOCOL['formatting']['block_tags'])
    return html.unescape(KNOWN_HTML.sub(lambda m:'\n' if m.group(2).lower() in blocks else '',text))


def prepare_variants():
    import json
    from src.phase3_methods import load_frames
    destination=OUT/'local';destination.mkdir(parents=True,exist_ok=True)
    masker=ContentMasker();masked={};formatted={};ledger=[];flags=[]
    for dataset,protocol in [('guardian','guardian_A'),('reuters','reuters')]:
        frames,_,_=load_frames(protocol);pool=pd.concat(frames.values(),ignore_index=True)
        masked[dataset]={};formatted[dataset]={}
        for index,row in enumerate(pool.itertuples()):
            transformed,info=masker.transform(row.text)
            assert masker.transform(row.text)[0]==transformed
            masked[dataset][row.record_id]=transformed;formatted[dataset][row.record_id]=strip_formatting(row.text)
            ledger.append(dict(dataset=dataset,record_id=row.record_id,author=row.author,topic=getattr(row,'topic','unannotated'),
                original_sha256=row.clean_sha256,masked_sha256=hashlib.sha256(transformed.encode()).hexdigest(),**info))
            flags.append(dict(dataset=dataset,record_id=row.record_id,author=row.author,topic=getattr(row,'topic','unannotated'),
                broad_html=bool(BROAD_HTML.search(row.text)),known_html=bool(KNOWN_HTML.search(row.text)),br=bool(re.search(r'<\s*/?\s*br\b[^>]*>',row.text,re.I)),
                entity=bool(re.search(r'&(?:[A-Za-z][A-Za-z0-9]+|#\d+|#x[0-9a-fA-F]+);',row.text)),email=bool(re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',row.text)),
                own_author_label=bool(re.search(re.escape(row.author),re.sub(r'[^A-Za-z]','',row.text),re.I)),guardian_marker=bool(re.search(r'guardian\.(?:co\.uk|com)',row.text,re.I))))
            if (index+1)%100==0:print('POS masking',dataset,index+1,'/',len(pool),flush=True)
    save_json(destination/'masked_texts.json',masked);save_json(destination/'format_clean_texts.json',formatted)
    pd.DataFrame(ledger).to_csv(OUT/'masking_ledger.csv',index=False);pd.DataFrame(flags).to_csv(OUT/'formatting_flags.csv',index=False)
    frame=pd.DataFrame(ledger)
    for fields,name in [(['dataset'],'dataset'),(['dataset','author'],'author'),(['dataset','topic'],'topic')]:
        grouped=frame.groupby(fields)[['tokens','masked_tokens']].sum();grouped['mask_rate']=grouped.masked_tokens/grouped.tokens;grouped.to_csv(OUT/f'masking_rates_{name}.csv')
    return masked,formatted
