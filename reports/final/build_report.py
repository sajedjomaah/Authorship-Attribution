"""Verify saved experiments, refresh report tables/figures, render PDF/DOCX; never fit models."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / '.deps'))
import json
import re
import html
import hashlib
from datetime import datetime, timezone
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

DIRECTORIES = {'TF-IDF': ROOT/'results/tfidf_baseline', 'Stylometry': ROOT/'results/stylometric',
               'MiniLM': ROOT/'results/transformer_embeddings', 'MPNet': ROOT/'results/mpnet_embeddings'}
SCI = ROOT/'results/scientific_analysis'
PREP = ROOT/'data/guardian_prepared'
FIG = HERE/'figures'
TABLES = HERE/'tables'
QA = HERE/'qa'
for folder in (FIG, TABLES, QA):
    folder.mkdir(parents=True, exist_ok=True)
READ = set()
NAMES = ['Catherine Bennett','George Monbiot','Hugo Young','Jonathan Freedland','Martin Kettle',
         'Mary Riddell','Nick Cohen','Peter Preston','Polly Toynbee','Roy Hattersley',
         'Simon Hoggart','Will Hutton','Zoe Williams']
CODES = ['CB','GM','HY','JF','MK','MR','NC','PP','PT','RH','SH','WH','ZW']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path, **kwargs):
    READ.add(path)
    return pd.read_csv(path, **kwargs)


def read_json(path):
    READ.add(path)
    return json.loads(path.read_text(encoding='utf-8'))


def md_table(headers, rows):
    def escape(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| '+' | '.join(map(escape, headers))+' |',
                      '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(escape, row))+' |' for row in rows])


def verify_and_prepare():
    a = read_csv(PREP/'manifests/experiment_A.csv')
    b = read_csv(PREP/'manifests/experiment_B.csv')
    labels = sorted(a.author.unique())
    assert len(labels) == 13 and len(a) == len(b) == 284
    names = dict(zip(labels, NAMES)); codes = dict(zip(labels, CODES))
    for frame in (a, b):
        assert frame.record_id.is_unique
        assert frame.split.value_counts()[['train','validation','test']].tolist() == [97,78,109]
    assert set(a.record_id) == set(b.record_id)
    pd.testing.assert_frame_equal(pd.crosstab(a.author,a.split),pd.crosstab(b.author,b.split))
    prep = read_json(PREP/'summary.json')
    for relative, expected in prep['artifact_sha256'].items():
        path = PREP/relative; READ.add(path); assert digest(path) == expected, str(path)
    rows, validation_rows, audit, reports, cms, predictions = [], [], [], {}, {}, {}
    expected = {'TF-IDF': [(0.5138,0.4718),(0.5229,0.4805)],
                'Stylometry': [(0.7431,0.7292),(0.6881,0.6677)],
                'MiniLM': [(0.3394,0.3239),(0.3853,0.3667)],
                'MPNet': [(0.3211,0.3017),(0.2936,0.2708)]}
    for method, folder in DIRECTORIES.items():
        summary = read_csv(folder/'test_comparison.csv').set_index('Experiment')
        status = read_json(folder/'run_status.json')
        assert status['status'] == 'completed'
        for j, (experiment, manifest) in enumerate([('A',a),('B',b)]):
            pred = read_csv(folder/f'test_predictions_{experiment}.csv')
            target = manifest.loc[manifest.split.eq('test'),['record_id','author']].reset_index(drop=True)
            pd.testing.assert_frame_equal(pred[['record_id','author']], target)
            p,r,f,_ = precision_recall_fscore_support(pred.author,pred.predicted_author,labels=labels,
                                                     average='macro',zero_division=0)
            measured = {'accuracy':accuracy_score(pred.author,pred.predicted_author),
                        'macro_f1':f,'macro_precision':p,'macro_recall':r}
            for metric,value in measured.items():
                difference = abs(value-float(summary.loc[experiment,metric]))
                assert difference < 1e-12, (method,experiment,metric)
                audit.append({'Method':method,'Experiment':experiment,'Metric':metric,
                              'Recomputed':value,'Saved':summary.loc[experiment,metric],
                              'Absolute_difference':difference})
            assert round(measured['accuracy'],4) == expected[method][j][0]
            assert round(f,4) == expected[method][j][1]
            cm = confusion_matrix(pred.author,pred.predicted_author,labels=labels)
            original_cm = read_csv(folder/f'confusion_matrix_{experiment}.csv',index_col=0).loc[labels,labels]
            np.testing.assert_array_equal(cm,original_cm)
            report = pd.DataFrame(classification_report(pred.author,pred.predicted_author,labels=labels,
                                  output_dict=True,zero_division=0)).T.loc[labels]
            saved_report = read_csv(folder/f'classification_report_{experiment}.csv',index_col=0).loc[labels]
            np.testing.assert_allclose(report.to_numpy(),saved_report[report.columns].to_numpy(),atol=1e-12)
            rows.append({'Method':method,'Experiment':experiment,'C':summary.loc[experiment,'selected_C'],
                         'Correct':int(np.trace(cm)),**measured})
            reports[(method,experiment)] = report; cms[(method,experiment)] = cm
            predictions[(method,experiment)] = pred
            val = read_csv(folder/f'validation_{experiment}.csv')
            order = ['macro_f1','accuracy','C'] if method in ('TF-IDF','Stylometry') else ['macro_f1','C']
            ascending = [False,False,True] if len(order)==3 else [False,True]
            best = val.sort_values(order,ascending=ascending,kind='stable').iloc[0]
            assert best.C == summary.loc[experiment,'selected_C']
            validation_rows.append([method,experiment,f'{best.C:g}',f'{best.accuracy:.4f}',f'{best.macro_f1:.4f}'])
    comparison = pd.DataFrame(rows)
    comparison.to_csv(TABLES/'verified_main_results.csv',index=False)
    pd.DataFrame(audit).to_csv(QA/'metric_verification.csv',index=False)
    ab = read_csv(SCI/'ablation_validation_summary.csv')
    candidates = read_csv(SCI/'ablation_validation_candidates.csv')
    valpred = read_csv(SCI/'ablation_validation_predictions.csv')
    full = read_csv(SCI/'full_stylometry_validation_reference.csv').set_index('Experiment')
    for row in ab.itertuples():
        pred = valpred.loc[valpred.Experiment.eq(row.Experiment)&valpred.Removed_group.eq(row.Removed_group)]
        _,_,f,_=precision_recall_fscore_support(pred.author,pred.predicted_author,labels=labels,average='macro',zero_division=0)
        assert len(pred)==78 and np.isclose(f,row.Validation_macro_f1,atol=1e-12)
        selected=candidates.loc[candidates.Experiment.eq(row.Experiment)&candidates.Removed_group.eq(row.Removed_group)].sort_values(
            ['macro_f1','accuracy','C'],ascending=[False,False,True]).iloc[0]
        assert selected.C==row.Selected_C and np.isclose(selected.macro_f1,f)
        assert np.isclose(row.Delta_macro_f1,f-full.loc[row.Experiment,'macro_f1'])
    groups=read_csv(SCI/'feature_groups.csv'); assert len(groups)==93 and groups.feature.is_unique
    groups.to_csv(TABLES/'feature_definitions.csv',index=False)
    per_author = read_csv(SCI/'per_author_performance.csv')
    for (method,experiment), report in reports.items():
        original=per_author.loc[per_author.Method.eq(method)&per_author.Experiment.eq(experiment)].set_index('Author').loc[labels]
        np.testing.assert_allclose(report[['precision','recall','f1-score','support']],original[['precision','recall','f1-score','support']])
    configmini=read_json(DIRECTORIES['MiniLM']/'model_configuration.json')
    configmp=read_json(DIRECTORIES['MPNet']/'model_configuration.json')
    diagnostics={method:read_csv(DIRECTORIES[method]/'chunk_diagnostics.csv') for method in ['MiniLM','MPNet']}
    assert diagnostics['MiniLM'].chunk_count.sum()==1607 and diagnostics['MPNet'].chunk_count.sum()==1105
    assert diagnostics['MiniLM'].token_count.sum()==diagnostics['MPNet'].token_count.sum()==376751
    tables={}
    tables['curation']=md_table(['Stage / diagnostic','Articles / files'],[
        ['Original archive records',444],['Opinion articles before cleaning',381],['Book reviews (excluded genre)',63],
        ['Files failing strict UTF-8 (CP1252 fallback)',131],['Multiline files recovered',13],
        ['Clean opinion pool after exclusions',333],['Clean Society articles, diagnostic only',49],['Primary Politics/UK/World pool',284]])
    quota=pd.crosstab(b.author,b.split).loc[labels,['train','validation','test']]
    tables['support']=md_table(['Code','Author','Train','Validation','Test'],[
        [codes[label],names[label],*[int(x) for x in quota.loc[label]]] for label in labels])
    topic_rows=[]
    for experiment,frame in [('A',a),('B',b)]:
        ct=pd.crosstab(frame.split,frame.topic).reindex(index=['train','validation','test'],columns=['Politics','UK','World'],fill_value=0)
        for split,row in ct.iterrows(): topic_rows.append([experiment,split,*map(int,row)])
    tables['topics']=md_table(['Experiment','Split','Politics','UK','World'],topic_rows)
    tables['representations']=md_table(['Representation','Dimensions A / B','Scaling','Selected C A / B'],[
        ['Word TF-IDF','5863 / 5715','L2 document norm','10 / 10'],['Stylometry','93 / 93','Training StandardScaler','1 / 1'],
        ['MiniLM','384 / 384','Training StandardScaler','10 / 10'],['MPNet','768 / 768','Training StandardScaler','10 / 10']])
    tables['groups']=md_table(['Group','Features','Measurements'],[
        ['Punctuation',12,'Overall punctuation and eleven character-specific rates'],['Function words',69,'Fixed exact-token frequencies'],
        ['Sentence length',2,'Mean and population SD of words per sentence segment'],['Word length',4,'Mean/SD letter counts; short/long word ratios'],
        ['Vocabulary richness',2,'Type-token and hapax-token ratios'],['Other ratios',4,'Apostrophe-containing words, uppercase, digits, whitespace']])
    tables['chunks']=md_table(['Encoder','Dimension','Total limit','Content limit','Total chunks'],[
        ['MiniLM',384,256,254,1607],['MPNet',768,384,382,1105]])
    tables['main']=md_table(['Representation','A accuracy','A macro-F1','B accuracy','B macro-F1'],[
        [method,f'{comparison.loc[(comparison.Method==method)&(comparison.Experiment=="A"),"accuracy"].iloc[0]*100:.2f}%',
         f'{comparison.loc[(comparison.Method==method)&(comparison.Experiment=="A"),"macro_f1"].iloc[0]:.4f}',
         f'{comparison.loc[(comparison.Method==method)&(comparison.Experiment=="B"),"accuracy"].iloc[0]*100:.2f}%',
         f'{comparison.loc[(comparison.Method==method)&(comparison.Experiment=="B"),"macro_f1"].iloc[0]:.4f}'] for method in DIRECTORIES])
    tables['validation']=md_table(['Representation','Experiment','C','Val. accuracy','Val. macro-F1'],validation_rows)
    tables['metrics']=md_table(['Representation','Exp.','Correct / 109','Macro P','Macro R','Macro-F1'],[
        [r.Method,r.Experiment,r.Correct,f'{r.macro_precision:.4f}',f'{r.macro_recall:.4f}',f'{r.macro_f1:.4f}'] for r in comparison.itertuples()])
    abrows=[['Full reference','1',f'{full.loc["A","macro_f1"]:.4f}','1',f'{full.loc["B","macro_f1"]:.4f}']]
    for group in ab.Removed_group.unique():
        sel=ab.loc[ab.Removed_group.eq(group)].set_index('Experiment')
        abrows.append([f'Without {group.lower()}',f'{sel.loc["A","Selected_C"]:g}',f'{sel.loc["A","Validation_macro_f1"]:.4f}',
                       f'{sel.loc["B","Selected_C"]:g}',f'{sel.loc["B","Validation_macro_f1"]:.4f}'])
    tables['ablation']=md_table(['Validation feature set','C A','A macro-F1','C B','B macro-F1'],abrows)
    recovery=read_csv(SCI/'poor_tfidf_author_summary.csv').set_index('Experiment')
    tables['recovery']=md_table(['Experiment','Low-recall authors','Improved','TF-IDF errors corrected','New errors'],[
        [e,int(recovery.loc[e,'Authors']),int(recovery.loc[e,'Improved_authors']),
         f'{int(recovery.loc[e,"Corrected_errors"])}/{int(recovery.loc[e,"Original_TFIDF_errors"])}',int(recovery.loc[e,'New_errors'])] for e in ['A','B']])
    confusion_rows=[]
    h,k=labels.index('hugoyoung'),labels.index('martinkettle')
    for method in DIRECTORIES:
        confusion_rows.append([method,*[int(cms[(method,e)][i,j]) for e in ['A','B'] for i,j in [(h,k),(k,h)]]])
    tables['confusions']=md_table(['Representation','A HY to MK','A MK to HY','B HY to MK','B MK to HY'],confusion_rows)
    for m,method in enumerate(DIRECTORIES,1):
        for e in ['A','B']:
            report=reports[(method,e)]
            tables[f'report_{m}_{e}']=md_table(['Author','Precision','Recall','F1','Support'],[
                [names[label],*[f'{report.loc[label,k]:.3f}' for k in ['precision','recall','f1-score']],int(report.loc[label,'support'])] for label in labels])
    versions=read_json(DIRECTORIES['MiniLM']/'run_status.json')['versions']
    tables['versions']=md_table(['Software / run setting','Recorded value'],[[k,v] for k,v in versions.items()]+[
        ['Logistic Regression solver','lbfgs; L2; max_iter=2000; tol=0.0001'],['Random seed',42],['CPU threads',4],
        ['MiniLM / MPNet chunk batch size','16 / 4']])
    return dict(a=a,b=b,labels=labels,codes=codes,names=names,comparison=comparison,ab=ab,groups=groups,
                reports=reports,cms=cms,tables=tables,prep=prep,configmini=configmini,configmp=configmp)


def create_figures(data):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#245780','#d38b35']; methods=list(DIRECTORIES)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(FIG/name,dpi=210,bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
    for ax,e in zip(axes,['A','B']):
        ct=pd.crosstab(data[e.lower()].split,data[e.lower()].topic).reindex(index=['train','validation','test'],columns=['Politics','UK','World'],fill_value=0)
        ct.plot.bar(stacked=True,ax=ax,rot=0,color=['#245780','#69a291','#d38b35'])
        ax.set_title(f'Experiment {e}'); ax.set_xlabel(''); ax.set_ylabel('Articles'); ax.legend(fontsize=8)
    save(fig,'figure_01_topic_composition.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,metric in zip(axes,['accuracy','macro_f1']):
        values=data['comparison'].pivot(index='Method',columns='Experiment',values=metric).reindex(methods)
        values.plot.bar(ax=ax,color=colors,rot=12)
        ax.set_ylim(0,1); ax.set_title('Test accuracy' if metric=='accuracy' else 'Test macro-F1'); ax.set_xlabel('')
        for container in ax.containers: ax.bar_label(container,fmt='%.3f',fontsize=8,padding=2)
    save(fig,'figure_02_main_results.png')
    for number,method in [(5,'Stylometry'),(7,'TF-IDF'),(8,'MiniLM'),(9,'MPNet')]:
        fig,axes=plt.subplots(1,2,figsize=(10,4.6))
        maximum=max(data['cms'][(method,e)].max() for e in ['A','B'])
        for ax,e in zip(axes,['A','B']):
            cm=data['cms'][(method,e)]
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=maximum)
            ax.set_xticks(range(13),CODES,rotation=90,fontsize=10); ax.set_yticks(range(13),CODES,fontsize=10)
            ax.set_xlabel('Predicted author'); ax.set_ylabel('True author'); ax.set_title(f'{method}: experiment {e}')
            for i in range(13):
                for j in range(13):
                    if cm[i,j]: ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12,color='white' if cm[i,j]>maximum*.55 else 'black')
        save(fig,f'figure_{number:02d}_{method.lower().replace("-","")}_confusions.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),sharex=True)
    short={'Other character/token ratios':'Other ratios','Vocabulary richness':'Vocabulary richness'}
    for ax,e in zip(axes,['A','B']):
        rows=data['ab'].loc[data['ab'].Experiment.eq(e)]
        ax.barh([short.get(g,g) for g in rows.Removed_group],rows.Delta_macro_f1,
                color=['#b94f4b' if x<0 else '#245780' for x in rows.Delta_macro_f1])
        ax.axvline(0,color='black',linewidth=.8); ax.invert_yaxis(); ax.set_title(f'Validation only: {e}')
        ax.set_xlabel('Ablated minus full macro-F1')
    save(fig,'figure_03_ablation.png')
    per=read_csv(SCI/'per_author_performance.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    for ax,e in zip(axes,['A','B']):
        values=per.loc[per.Experiment.eq(e)].pivot(index='Author',columns='Method',values='f1-score').reindex(index=data['labels'],columns=methods)
        ax.imshow(values,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(4),['TF-IDF','Style','MiniLM','MPNet'],rotation=15); ax.set_yticks(range(13),CODES)
        ax.set_title(f'Per-author F1: {e}')
        for i in range(13):
            for j in range(4):
                value=values.iloc[i,j]; ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=11,color='white' if value>.6 else 'black')
    save(fig,'figure_04_author_f1.png')
    coef=read_csv(SCI/'full_model_coefficient_groups.csv')
    values=coef.pivot(index='Group',columns='Experiment',values='Mean_absolute_standardized_coefficient')
    fig,ax=plt.subplots(figsize=(10,3.9))
    values.rename(index={'Other character/token ratios':'Other ratios'}).plot.barh(ax=ax,color=colors)
    ax.set_xlabel('Mean absolute standardized coefficient per feature'); ax.set_ylabel('')
    save(fig,'figure_06_coefficients.png')


def refresh_tables(data):
    path=HERE/'report.md'; source=path.read_text(encoding='utf-8')
    for name,table in data['tables'].items():
        pattern=rf'<!-- table:{re.escape(name)} -->.*?<!-- /table:{re.escape(name)} -->'
        source,count=re.subn(pattern,lambda _:f'<!-- table:{name} -->\n{table}\n<!-- /table:{name} -->',source,flags=re.S)
        assert count==1,name
    path.write_text(source,encoding='utf-8')
    return source


def blocks(source):
    """A deliberately small Markdown reader for this report's documented syntax."""
    lines=source.splitlines(); i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line=='<!-- pagebreak -->': yield 'pagebreak',None; i+=1; continue
        if line=='<!-- toc -->': yield 'toc',None; i+=1; continue
        if line.startswith('<!--'): i+=1; continue
        if line.startswith('```'):
            content=[]; i+=1
            while i<len(lines) and not lines[i].strip().startswith('```'):
                content.append(lines[i]); i+=1
            yield 'code','\n'.join(content); i+=1; continue
        match=re.match(r'^(#{1,3})\s+(.*)',line)
        if match: yield f'h{len(match[1])}',match[2]; i+=1; continue
        match=re.match(r'^!\[(.*)\]\((.*)\)$',line)
        if match: yield 'image',(match[1],match[2]); i+=1; continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                value=lines[i].strip()
                if not re.fullmatch(r'[|\s:\-]+',value): rows.append([cell.strip().replace('\\|','|') for cell in re.split(r'(?<!\\)\|',value)[1:-1]])
                i+=1
            yield 'table',rows; continue
        if line.startswith('- '): yield 'bullet',line[2:]; i+=1; continue
        paragraph=[line]; i+=1
        while i<len(lines) and lines[i].strip() and not re.match(r'^(#|\||!\[|<!--|```|- )',lines[i].strip()):
            paragraph.append(lines[i].strip()); i+=1
        yield 'paragraph',' '.join(paragraph)


def rich(text):
    text=html.escape(text,quote=False)
    text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:f'<link href="{html.escape(m[2],quote=True)}" color="#245780">{m[1]}</link>',text)
    text=re.sub(r'`([^`]+)`',r'<font name="ReportMono" size="8.4">\1</font>',text)
    text=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',text)
    text=re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)',r'<i>\1</i>',text)
    return text


def make_pdf(source):
    from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak, Table, TableStyle, Image
    from reportlab.platypus.tableofcontents import TableOfContents
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from PIL import Image as PILImage
    fonts=Path('C:/Windows/Fonts')
    candidates={'ReportSerif':'georgia.ttf','ReportSerifBold':'georgiab.ttf',
                'ReportSerifItalic':'georgiai.ttf','ReportSerifBoldItalic':'georgiaz.ttf',
                'ReportSans':'arial.ttf','ReportSansBold':'arialbd.ttf','ReportMono':'consola.ttf'}
    for name,file in candidates.items():
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily('ReportSerif',normal='ReportSerif',bold='ReportSerifBold',italic='ReportSerifItalic',boldItalic='ReportSerifBoldItalic')
    pdfmetrics.registerFontFamily('ReportSans',normal='ReportSans',bold='ReportSansBold',italic='ReportSans',boldItalic='ReportSansBold')
    width,height=A4; margin=55; usable=width-2*margin
    styles={
        'body':ParagraphStyle('Body',fontName='ReportSerif',fontSize=10,leading=14,spaceAfter=8),
        'h1':ParagraphStyle('Title',fontName='ReportSansBold',fontSize=27,leading=34,spaceAfter=24,alignment=TA_CENTER),
        'h2':ParagraphStyle('H2',fontName='ReportSansBold',fontSize=16,leading=21,spaceBefore=2,spaceAfter=14,keepWithNext=True,textColor=colors.HexColor('#173b57')),
        'h3':ParagraphStyle('H3',fontName='ReportSansBold',fontSize=11.5,leading=15,spaceBefore=8,spaceAfter=8,keepWithNext=True),
        'caption':ParagraphStyle('Caption',fontName='ReportSans',fontSize=8.5,leading=11,spaceBefore=5,spaceAfter=9),
        'tablecaption':ParagraphStyle('TableCaption',fontName='ReportSansBold',fontSize=8.5,leading=11,spaceBefore=6,spaceAfter=6,keepWithNext=True),
        'cell':ParagraphStyle('Cell',fontName='ReportSans',fontSize=8.1,leading=10.3,wordWrap='CJK'),
        'ref':ParagraphStyle('Reference',fontName='ReportSerif',fontSize=8.4,leading=11,spaceAfter=6,wordWrap='CJK'),
        'cover':ParagraphStyle('CoverText',fontName='ReportSans',fontSize=12,leading=19,spaceAfter=18,alignment=TA_CENTER),
        'code':ParagraphStyle('Code',fontName='ReportMono',fontSize=8.2,leading=11,spaceAfter=8,wordWrap='CJK'),
    }
    class ReportDoc(BaseDocTemplate):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs); self.heading_pages={}
        def afterFlowable(self,flowable):
            if isinstance(flowable,Paragraph) and flowable.style.name=='H2':
                title=flowable.getPlainText()
                if title not in ('Abstract','Contents'):
                    key='heading_'+hashlib.sha1(title.encode()).hexdigest()[:12]
                    self.canv.bookmarkPage(key)
                    self.canv.addOutlineEntry(title,key,level=0,closed=False)
                    self.notify('TOCEntry',(0,title,self.page,key)); self.heading_pages[title]=self.page
    def page(canvas,doc):
        canvas.saveState()
        if doc.page>1:
            canvas.setStrokeColor(colors.HexColor('#ccd5dc')); canvas.setLineWidth(.5)
            canvas.line(margin,height-37,width-margin,height-37)
            canvas.setFont('ReportSans',8); canvas.setFillColor(colors.HexColor('#52616d'))
            canvas.drawString(margin,height-29,'AUTHORSHIP ATTRIBUTION | FINAL RESEARCH REPORT')
        canvas.setFont('ReportSans',8); canvas.setFillColor(colors.HexColor('#52616d'))
        canvas.drawString(margin,27,'University NLP project | exploratory evidence')
        canvas.drawRightString(width-margin,27,f'{doc.page}')
        canvas.restoreState()
    document=ReportDoc(str(HERE/'report.pdf'),pagesize=A4,leftMargin=margin,rightMargin=margin,
                       topMargin=54,bottomMargin=48,title='Authorship Attribution: Stylometric Features vs. Embeddings',
                       author='University NLP project; author details not supplied')
    frame=Frame(margin,48,usable,height-102,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    document.addPageTemplates(PageTemplate(id='Report',frames=[frame],onPage=page))
    story=[]; cover=True; references=False
    for kind,value in blocks(source):
        if kind=='pagebreak': story.append(PageBreak()); cover=False; continue
        if kind=='toc':
            toc=TableOfContents()
            toc.levelStyles=[ParagraphStyle('TOC',fontName='ReportSans',fontSize=8.6,leading=12.3,leftIndent=0,firstLineIndent=0,spaceBefore=1)]
            toc.dotsMinLevel=0; story.append(toc); continue
        if kind in ('h1','h2','h3'):
            if kind=='h1': story.append(Spacer(1,105))
            if kind=='h2' and value.startswith('12. References'): references=True
            if kind=='h2' and value.startswith('Appendix'): references=False
            story.append(Paragraph(rich(value),styles[kind])); continue
        if kind=='image':
            caption,path=value; imagepath=HERE/path
            with PILImage.open(imagepath) as image: iw,ih=image.size
            w=usable; h=w*ih/iw
            if h>335: h=335; w=h*iw/ih
            story.append(Image(str(imagepath),width=w,height=h,hAlign='CENTER'))
            story.append(Paragraph(rich(caption),styles['caption'])); continue
        if kind=='table':
            count=len(value[0]); first=usable*(.34 if count>=5 else .40)
            widths=[first]+[(usable-first)/(count-1)]*(count-1) if count>1 else [usable]
            rows=[[Paragraph(rich(cell),styles['cell']) for cell in row] for row in value]
            table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eff4')),
                ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#245780')),
                ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#b4c2cc')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f6f8fa')]),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
                ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
            story.extend([table,Spacer(1,8)]); continue
        if kind=='code':
            for line in value.splitlines(): story.append(Paragraph(html.escape(line),styles['code']))
            continue
        style=styles['cover'] if cover else styles['ref'] if references else styles['body']
        if re.match(r'^Table [A-C]?\d+\.',value): style=styles['tablecaption']
        prefix='• ' if kind=='bullet' else ''
        story.append(Paragraph(rich(prefix+value),style))
    document.multiBuild(story,maxPasses=5)
    return document.heading_pages


def make_docx(source):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    document=Document(); section=document.sections[0]
    section.page_width=Inches(8.2677); section.page_height=Inches(11.6929)
    section.top_margin=section.bottom_margin=Inches(.65)
    section.left_margin=section.right_margin=Inches(.76)
    normal=document.styles['Normal']; normal.font.name='Georgia'; normal.font.size=Pt(10)
    normal.paragraph_format.line_spacing=1.12; normal.paragraph_format.space_after=Pt(7)
    for name,size in [('Title',27),('Heading 1',16),('Heading 2',11.5)]:
        style=document.styles[name]; style.font.name='Arial'; style.font.size=Pt(size); style.font.color.rgb=RGBColor.from_string('173B57')
    footer=section.footer.paragraphs[0]; footer.alignment=2
    footer.add_run('Authorship Attribution | ')
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); footer._p.append(field)
    def add_inline(paragraph,text):
        # Keep editable text and explicit source URLs rather than flattening to an image.
        parts=re.split(r'(\*\*.*?\*\*|\*[^*]+\*|`.*?`|\[[^\]]+\]\([^)]+\))',text)
        for part in parts:
            if part.startswith('**'):
                run=paragraph.add_run(part[2:-2]); run.bold=True
            elif part.startswith('*'):
                run=paragraph.add_run(part[1:-1]); run.italic=True
            elif part.startswith('`'):
                run=paragraph.add_run(part[1:-1]); run.font.name='Consolas'; run.font.size=Pt(8)
            elif re.match(r'^\[[^\]]+\]\(',part):
                match=re.match(r'\[([^\]]+)\]\(([^)]+)\)',part)
                paragraph.add_run(f'{match[1]} ({match[2]})')
            else: paragraph.add_run(part)
    cover=True
    for kind,value in blocks(source):
        if kind=='pagebreak': document.add_page_break(); cover=False; continue
        if kind=='toc':
            paragraph=document.add_paragraph()
            field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'TOC \\o "1-2" \\h \\z \\u')
            paragraph._p.append(field)
            run=paragraph.add_run('Update the table of contents in Word: select all, then press F9.'); run.italic=True; run.font.size=Pt(8)
            continue
        if kind in ('h1','h2','h3'):
            paragraph=document.add_paragraph(style={'h1':'Title','h2':'Heading 1','h3':'Heading 2'}[kind])
            add_inline(paragraph,value)
            if kind=='h1': paragraph.alignment=1; paragraph.paragraph_format.space_before=Pt(90)
            continue
        if kind=='table':
            table=document.add_table(rows=1,cols=len(value[0])); table.style='Light Shading Accent 1'
            for j,cell in enumerate(value[0]): add_inline(table.rows[0].cells[j].paragraphs[0],cell)
            header=OxmlElement('w:tblHeader'); table.rows[0]._tr.get_or_add_trPr().append(header)
            for values in value[1:]:
                row=table.add_row()
                for j,cell in enumerate(values): add_inline(row.cells[j].paragraphs[0],cell)
            for row in table.rows:
                cant_split=OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cant_split)
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        paragraph.paragraph_format.space_after=Pt(2)
                        for run in paragraph.runs: run.font.name='Arial'; run.font.size=Pt(8)
            document.add_paragraph(); continue
        if kind=='image':
            caption,path=value
            document.add_picture(str(HERE/path),width=Inches(6.3))
            paragraph=document.add_paragraph(caption,style='Caption'); paragraph.paragraph_format.space_after=Pt(7)
            continue
        if kind=='code':
            paragraph=document.add_paragraph(); run=paragraph.add_run(value); run.font.name='Consolas'; run.font.size=Pt(8)
            continue
        paragraph=document.add_paragraph(style='List Bullet' if kind=='bullet' else None)
        add_inline(paragraph,value)
        if cover: paragraph.alignment=1
        if re.match(r'^Table [A-C]?\d+\.',value):
            paragraph.paragraph_format.keep_with_next=True
            for run in paragraph.runs: run.bold=True; run.font.size=Pt(8)
    document.core_properties.title='Authorship Attribution: Stylometric Features vs. Embeddings'
    document.core_properties.subject='Final university NLP research report; exploratory evidence'
    document.core_properties.author='Author details not supplied'
    settings=document.settings.element
    update=OxmlElement('w:updateFields'); update.set(qn('w:val'),'true'); settings.append(update)
    document.save(HERE/'report.docx')


def check_report(source, heading_pages):
    import fitz
    from PIL import Image as PILImage, ImageOps, ImageDraw
    document=fitz.open(HERE/'report.pdf')
    captions_fig=re.findall(r'^!\[(Figure ([0-9]+)\..*?)\]\(([^)]+)\)',source,re.M)
    assert len(captions_fig)==9
    body=re.sub(r'^!\[.*\]\(.*\)$','',source,flags=re.M)
    figure_refs=[]
    for full,number,path in captions_fig:
        assert re.search(rf'Figure {number}\b',body),number
        assert (HERE/path).is_file(),path
        figure_refs.append({'number':int(number),'caption':full,'path':path})
    table_captions=re.findall(r'^Table ([A-C]?[0-9]+)\.',source,re.M)
    for number in table_captions:
        assert len(re.findall(rf'Table {number}\b',source))>=2,number
    citation_body=source.split('## 12. References')[0]
    cited={int(x) for x in re.findall(r'\[(\d+)\]',citation_body)}
    bibliography=source.split('## 12. References')[1].split('<!-- pagebreak -->')[0]
    listed={int(x) for x in re.findall(r'^\[(\d+)\]',bibliography,re.M)}
    assert cited==listed==set(range(1,15)),(cited,listed)
    audit=[]; thumbnails=[]
    preview=QA/'previews'; preview.mkdir(exist_ok=True)
    for i,page in enumerate(document):
        text=page.get_text()
        assert '\ufffd' not in text and '\u25a0' not in text, f'Missing glyph on page {i+1}'
        assert len(text.strip())>50,f'Unexpected blank page {i+1}'
        out_of_bounds=[]
        for block in page.get_text('dict')['blocks']:
            if block['type']!=0: continue
            for line in block['lines']:
                for span in line['spans']:
                    x0,y0,x1,y1=span['bbox']
                    if min(x0,y0)<-0.5 or x1>page.rect.width+.5 or y1>page.rect.height+.5:
                        out_of_bounds.append(span['text'])
        assert not out_of_bounds,(i+1,out_of_bounds)
        pix=page.get_pixmap(matrix=fitz.Matrix(.55,.55),alpha=False)
        path=preview/f'page_{i+1:02d}.png'; pix.save(path)
        image=PILImage.open(path).convert('RGB'); image.thumbnail((238,337))
        tile=PILImage.new('RGB',(258,365),'#e2e7eb'); tile.paste(image,((258-image.width)//2,8))
        ImageDraw.Draw(tile).text((10,347),f'Page {i+1}',fill='black'); thumbnails.append(tile)
        audit.append({'page':i+1,'words':len(text.split()),'images':len(page.get_images()),'out_of_bounds':0})
    for start in range(0,len(thumbnails),12):
        subset=thumbnails[start:start+12]
        sheet=PILImage.new('RGB',(258*4,365*3),'white')
        for j,tile in enumerate(subset): sheet.paste(tile,((j%4)*258,(j//4)*365))
        sheet.save(QA/f'contact_sheet_{start//12+1:02d}.png')
    pd.DataFrame(audit).to_csv(QA/'page_layout_audit.csv',index=False)
    (QA/'heading_pages.json').write_text(json.dumps(heading_pages,indent=2)+'\n',encoding='utf-8')
    (QA/'figure_inventory.json').write_text(json.dumps(figure_refs,indent=2)+'\n',encoding='utf-8')
    appendix_start=next(page for heading,page in heading_pages.items() if heading.startswith('Appendix A'))
    text='\n'.join(p.get_text() for p in document)
    for expected in ['74.31%','68.81%','0.7292','0.6677','0.7625','1607','1105']:
        assert expected in text,expected
    return {'pdf_pages':len(document),'pages_before_appendices':appendix_start-1,
            'appendix_pages':len(document)-appendix_start+1,'word_count_pdf':len(text.split()),
            'metric_discrepancies':[],'figure_count':9,'table_count':len(table_captions),
            'bibliography_entries':len(listed),'layout_errors':0}


def main():
    # Hash every pre-existing scientific artifact; dependencies and report outputs stay separate.
    protected=[path for folder in ['notebooks','src','scripts','data','audits','results','models']
               for path in (ROOT/folder).rglob('*') if path.is_file() and '__pycache__' not in path.parts]
    before={str(path.relative_to(ROOT)):digest(path) for path in protected}
    data=verify_and_prepare(); create_figures(data); source=refresh_tables(data)
    pages=make_pdf(source); make_docx(source); quality=check_report(source,pages)
    for relative,expected in before.items():
        assert digest(ROOT/relative)==expected,f'Previous artifact changed: {relative}'
    manifest={'generated_utc':datetime.now(timezone.utc).isoformat(),'retraining_performed':False,
              'previous_artifacts_verified_unchanged':len(before),'quality':quality,
              'source_sha256':{str(path.relative_to(ROOT)):digest(path) for path in sorted(READ)},
              'protected_artifact_sha256':before,
              'report_sha256':{name:digest(HERE/name) for name in ['report.md','report.pdf','report.docx','build_report.py']}}
    (HERE/'verification.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(quality,indent=2)); print('Previous scientific artifacts unchanged:',len(before))


if __name__=='__main__':
    main()
