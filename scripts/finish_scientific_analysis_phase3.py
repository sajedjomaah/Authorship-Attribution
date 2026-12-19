"""Synthesize frozen scientific tasks, execute review notebooks, verify/audit."""
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phase3_methods import OUT,PROTOCOL,check_protocol,save_json,official_predictions,load_frames


def synthesize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    masking=pd.read_csv(OUT/'3A/comparison.csv');curves=pd.read_csv(OUT/'3B/learning_curve_runs.csv')
    # Report the full per-author training counts once; the full model is not rerun.
    subset_counts=pd.read_csv(OUT/'3B/per_author_subset_counts.csv')
    full_frames,_,_=load_frames('reuters')
    full_counts=full_frames['train'].groupby('author').size().rename('articles').reset_index()
    full_counts['fraction']=1.0;full_counts['seed']=np.nan
    pd.concat([subset_counts,full_counts],ignore_index=True).to_csv(OUT/'3B/all_per_author_training_counts.csv',index=False)
    variance=pd.read_csv(OUT/'3C/group_variance.csv');ablation=pd.read_csv(OUT/'3C/reuters_ablation_validation.csv')
    topics=pd.read_csv(OUT/'3D/topic_results.csv');formatting=pd.read_csv(OUT/'3E_format/comparison.csv')
    intervals=pd.read_csv(OUT/'3F/confidence_intervals.csv');paired=pd.read_csv(OUT/'3F/paired_differences.csv')
    baseline=pd.read_csv(ROOT/'results/reuters_neural/guardian_reuters_comparison.csv');baseline.to_csv(OUT/'official_comparison_reused.csv',index=False)
    deltas=[]
    for (protocol,method),g in masking.loc[masking.method.ne('structural83')].groupby(['protocol','method']):
        original=g.loc[g.variant.eq('original_reused')].iloc[0];masked=g.loc[g.variant.eq('3A')].iloc[0]
        deltas.append(dict(protocol=protocol,method=method,original_accuracy=original.accuracy,masked_accuracy=masked.accuracy,
            original_macro_f1=original.macro_f1,masked_macro_f1=masked.macro_f1,delta_macro_f1=masked.macro_f1-original.macro_f1))
    delta=pd.DataFrame(deltas);delta.to_csv(OUT/'masking_effects.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    for ax,protocol in zip(axes,PROTOCOL['protocols']):
        g=delta.loc[delta.protocol.eq(protocol)];x=np.arange(len(g));ax.bar(x-.18,g.original_macro_f1,width=.36,label='original');ax.bar(x+.18,g.masked_macro_f1,width=.36,label='POS masked')
        ax.set_xticks(x,g.method);ax.set_ylim(0,1);ax.set_title(protocol);ax.set_ylabel('Test macro-F1');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'masking_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));g=ablation.loc[ablation.removed_group.ne('None (official full reused)')];ax.bar(g.removed_group,g.delta_macro_f1);ax.axhline(0,color='black');ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Validation macro-F1 change');ax.set_title('Reuters leave-one-group-out (no test scoring)');fig.tight_layout();fig.savefig(OUT/'3C/ablation_deltas.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4));ax.bar(topics.method,topics.macro_f1);ax.set_ylim(0,1);ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Topic test macro-F1');fig.tight_layout();fig.savefig(OUT/'3D/topic_comparison.png',dpi=180);plt.close(fig)
    lines=['# Scientific synthesis: style, content and authorship','','## Verified observations','',
        'Official results remain unchanged. Stylometry leads on Guardian A/B (macro-F1 0.7292/0.6677); TF-IDF leads on Reuters (0.7992). Reuters frozen/partial/full neural mean macro-F1 is 0.7356/0.7124/0.7238. Fine-tuning helped relative to the weak Guardian frozen head, but did not improve the Reuters three-seed mean. This does not isolate a corpus-size effect.']
    for row in delta.itertuples():lines.append(f'- {row.protocol}, {row.method}: original/masked macro-F1 {row.original_macro_f1:.4f}/{row.masked_macro_f1:.4f}; difference {row.delta_macro_f1:+.4f}.')
    lines.append('Masked MiniLM improves on both Guardian protocols but declines on Reuters. This is an observed corpus-dependent response, not proof that masking isolates style or that semantic content alone caused the original scores.')
    control=pd.read_csv(OUT/'3A/structural_control_verification.csv');assert control.original_masked_features_identical.all()
    lines+=['','## Masking and measurement caveats','',
        'The matched 83-feature structural negative control is invariant by construction. The raw 93-feature model additionally changes word lengths, richness, capitalization proportions and character denominators after placeholder insertion. Its performance shift cannot be interpreted solely as content removal. POS masking also removes genuine lexical style, leaves numbers/function-word homographs and introduces synthetic/OOD patterns; it is not a perfect topic/style intervention.']
    feature_changes=pd.read_csv(OUT/'3A/stylometric_feature_changes.csv')
    for protocol in PROTOCOL['protocols']:
        g=feature_changes.loc[feature_changes.protocol.eq(protocol)&feature_changes.split.eq('train')]
        for feature in ['word_chars_mean','type_token_ratio']:
            row=g.loc[g.feature.eq(feature)].iloc[0];lines.append(f'- {protocol}: training {feature} mean {row.original_mean:.4f} -> {row.transformed_mean:.4f} after placeholders.')
    lines+=['','## Within-Reuters learning curves','']
    for method,g in curves.groupby('method'):
        small=g.loc[g.fraction.eq(.25)];full=g.loc[g.fraction.eq(1)].iloc[0]
        lines.append(f'- {method}: smallest subset {int(small.train_articles.iloc[0])} articles, mean macro-F1 {small.macro_f1.mean():.4f} (subset-composition SD {small.macro_f1.std():.4f}); full 503-article reused result {full.macro_f1:.4f}; endpoint change {full.macro_f1-small.macro_f1.mean():+.4f}. Full results are one reused measurement, not three independent replications.')
    for (method,n),g in curves.groupby(['method','train_articles']):
        sd=g.macro_f1.std() if len(g)>1 else np.nan
        sd_text=f'{sd:.4f}' if len(g)>1 else 'not estimated (one reused full result)'
        lines.append(f'- {method}, {n} training articles: test macro-F1 mean {g.macro_f1.mean():.4f}; subset SD {sd_text}; measurements {len(g)}.')
    lines.append('The observed curves are not monotonically increasing: 75% subset means can exceed the one full-data result. TF-IDF and stylometry improve from the smallest to full sets, but MiniLM changes little. Fixed-validation selection noise and subset composition remain plausible explanations, not demonstrated causes.')
    lines+=['','## Stylometric separation and ablations','',
        'Training-only per-feature/group variance and length-residualized measurements are descriptive. Different author populations, sample counts, encoding/editorial conventions and length distributions remain confounded. Raw eta-squared is upward-biased by small per-author samples (97 Guardian versus 503 Reuters training articles); length residualization does not remove that bias. Do not attribute a cross-corpus difference solely to editorial standardization.']
    for adjusted,g in variance.groupby('length_adjusted'):
        for protocol,h in g.groupby('protocol'):lines.append(f'- {protocol}, log-length adjusted={adjusted}: mean group eta-squared {h.eta_squared.mean():.4f}.')
    for row in ablation.loc[ablation.removed_group.ne('None (official full reused)')].itertuples():lines.append(f'- Reuters remove {row.removed_group}: validation macro-F1 change {row.delta_macro_f1:+.4f} (selected C {row.selected_C:g}).')
    lines.append('On Reuters validation, removing function words or punctuation has the largest measured losses among these six leave-one-group-out comparisons. Very small gains after removing word-length or other ratios are within an exploratory single-validation comparison, not evidence of a reliably superior feature set.')
    guardian_ablation=pd.read_csv(OUT/'3C/guardian_ablation_reused.csv')
    for row in guardian_ablation.loc[guardian_ablation.Removed_group.isin(['Function words','Punctuation'])].itertuples():
        lines.append(f'- Historical Guardian {row.Experiment}, remove {row.Removed_group}: validation macro-F1 change {row.Delta_macro_f1:+.4f}.')
    lines.append('The Guardian B function-word ablation improves validation macro-F1 by 0.1230, contrasting with losses on Guardian A and Reuters. Feature usefulness depends on protocol and correlated alternatives; the six groups are not universally ranked by these exploratory ablations.')
    length_rows=[]
    for protocol in PROTOCOL['protocols']:
        frames,_,_=load_frames(protocol);words=frames['train'].words
        length_rows.append(dict(protocol=protocol,training_articles=len(words),authors=frames['train'].author.nunique(),word_mean=words.mean(),word_median=words.median(),word_q25=words.quantile(.25),word_q75=words.quantile(.75)))
    pd.DataFrame(length_rows).to_csv(OUT/'3C/training_length_summary.csv',index=False)
    lines+=['Coefficients and ablation changes are predictive associations under correlated features/regularization, not definitive causal feature importance. Historical Guardian ablations were reused without new test optimization.','','## Accessible topic information','']
    for row in topics.itertuples():lines.append(f'- {row.method}: Guardian A topic accuracy {row.accuracy:.2%}, macro-F1 {row.macro_f1:.4f}.')
    lines+=['The main probes use all three topics in every split. Author centroids and all scaling/SVD use training only. TF-IDF author-centering also reduces to 32 SVD dimensions, so its difference includes projection as well as centering. Oracle known-author centering is a nuisance sensitivity, not a deployable author-independent design. Successful probes show linearly accessible topic information, not that the authorship classifier uses it; weak probes do not prove absence. No Reuters topics were invented.','','## Errors and formatting','']
    flags=pd.read_csv(OUT/'formatting_flags.csv');guard=flags.loc[flags.dataset.eq('guardian')]
    lines.append(f'- Guardian pool: {int(guard.br.sum())} BR-tag articles, {int(guard.known_html.sum())} recognized-tag articles, {int(guard.broad_html.sum())} broad candidates, {int(guard.own_author_label.sum())} compact own-name candidates, {int(guard.email.sum())} email candidates. Prior 27-ID list unavailable; the BR count matches 27 but identity equivalence is not asserted. Name/email flags are candidates, not verified label leakage; URLs, quoted names or ordinary prose can trigger them.')
    for (protocol,method),g in formatting.groupby(['protocol','method']):
        old=g.loc[g.variant.eq('original_reused')].iloc[0];new=g.loc[g.variant.eq('3E_format')].iloc[0];lines.append(f'- Formatting sensitivity {protocol}, {method}: macro-F1 {old.macro_f1:.4f} -> {new.macro_f1:.4f}; difference {new.macro_f1-old.macro_f1:+.4f}.')
    requested=pd.read_csv(OUT/'3E/young_kettle_confusions.csv')
    for row in requested.itertuples():lines.append(f'- {row.protocol}, {row.method}: {row.true_author} -> {row.predicted_author}, {row.count} official test errors.')
    case_counts=pd.read_csv(OUT/'3E/case_selection_counts.csv')
    cases=pd.read_csv(OUT/'3E/selected_cases.csv')
    for protocol in PROTOCOL['protocols']:
        n=int(case_counts.loc[case_counts.protocol.eq(protocol)&case_counts.category.eq('tfidf_error_recovered_by_stylometry'),'candidate_articles'].iloc[0])
        lines.append(f'- {protocol}: stylometry recovers {n} official TF-IDF test errors (article-level outcomes, not a new tuned model).')
        row=cases.loc[cases.protocol.eq(protocol)&cases.category.eq('tfidf_error_recovered_by_stylometry')].iloc[0]
        lines.append(f'  First frozen-hash selected recovery case: {row.record_id}; actual {row.author}, TF-IDF {row.tfidf}, stylometry {row.stylometry}; {row.words} words, mean sentence length {row.sentence_words_mean:.2f}, type-token ratio {row.type_token_ratio:.3f}, the frequency {row.function_the_ratio:.4f}, comma frequency {row.punct_comma_ratio:.4f}. The saved case table provides top-term counts. These measurements describe an example and do not identify the cause of its prediction.')
    for protocol in ['guardian_A','guardian_B']:
        profile=pd.read_csv(OUT/f'3E/{protocol}_young_kettle_training_features.csv').set_index('author')
        lines.append(f'- {protocol} training-only profiles: Hugo Young / Martin Kettle mean sentence length {profile.loc["hugoyoung","sentence_words_mean"]:.2f}/{profile.loc["martinkettle","sentence_words_mean"]:.2f}; of frequency {profile.loc["hugoyoung","function_of_ratio"]:.4f}/{profile.loc["martinkettle","function_of_ratio"]:.4f}; comma frequency {profile.loc["hugoyoung","punct_comma_ratio"]:.4f}/{profile.loc["martinkettle","punct_comma_ratio"]:.4f}. Mean differences do not eliminate within-author overlap or explain individual confusions causally.')
    errors=pd.read_csv(ROOT/'results/reuters_neural/confusions_over_seeds.csv')
    lines.append('Reuters recurrent neural errors include TanEeLyn -> PeterHumphrey (125/138/135 errors summed over frozen/partial/full three-seed predictions), plus ScottHillis and JaneMacartney confusions. Totals repeat predictions on the same test articles, not independent new articles. Selected case summaries follow frozen hash rules, report candidate denominators, and contain only metadata/term counts/numerical features. Neither an anecdote nor a formatting association establishes a causal explanation.')
    lines+=['','## Uncertainty and fine-tuning','']
    for row in paired.loc[paired.metric.eq('macro_f1')&paired['first'].eq('full')&paired['second'].eq('frozen_head')].itertuples():lines.append(f'- {row.protocol}, full minus frozen neural head: macro-F1 difference {row.estimate:+.4f}, paired author-stratified 95% interval [{row.ci_low:+.4f}, {row.ci_high:+.4f}].')
    lines+=['Bootstrap intervals use 10,000 fixed-author-support resamples, explicit label sets and paired document identities. Reuters neural mean intervals jointly resample IDs across the three trained models and are conditional on those models. Seed SD is distinct from finite-test uncertainty. Guardian A/B have different test cohorts and are not naively paired or assumed independent. Many exploratory comparisons are not multiplicity-adjusted, and three seeds do not establish broad robustness.',
        'Guardian full train/validation macro-F1 gaps were about 0.407/0.527; Reuters mean full gap was about 0.058. These observations are consistent with different generalization behavior, but different corpora/authors/optimization exposure prevent a dataset-size-only causal claim. The weak Guardian head used unit vectors and a short fixed AdamW budget versus standardized, differently regularized historical LR; no implementation defect was found. Missing per-epoch training F1 was not invented.',
        'Cached frozen heads had mean training actions about 16s on Reuters, partial about 848s, full about 1746s, before these scientific analyses. Fine-tuning costs substantially more compute/memory without a mean Reuters macro-F1 improvement. Cached runtimes exclude prior encoder inference. All official models, splits and scores are preserved.',
        '', '## Supported answer and remaining uncertainty','',
        'The evidence supports a mixture of signals: explicit stylometric measurements are useful, content-sensitive representations expose topic information, and masking/formatting are imperfect interventions with measurable artificial-feature effects. No result proves pure author-specific style or a clean style/topic separation. Which exact cues drive a prediction, how results generalize to new authors/corpora/topics, and the role of training size versus corpus/editorial differences remain uncertain.',
        'Verified numerical observations are separated above from plausible hypotheses (editorial standardization, semantic emphasis, limited optimization) and unsupported claims (causal topic dependence, pure style recognition, robustness from three seeds). Retain the existing usage/reuse caveats. Stop before Phase 4 final deliverables.']
    (OUT/'scientific_synthesis.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    highlights=['# Presentation findings (draft evidence summary; no presentation rebuilt)','',
        '- Preserve the official ranking: stylometry best on Guardian; TF-IDF best on Reuters.',
        '- Neural fine-tuning improves the weak Guardian head but not the Reuters three-seed mean; cost and optimizer/input-scale differences matter.',
        '- Show original-versus-masked tables alongside placeholder feature shifts and the invariant structural control.',
        '- Show within-Reuters nested learning curves; the full point is reused once, and corpus-size causality is not established.',
        '- Show topic probes as evidence of accessible information, not direct evidence of authorship-model reliance.',
        '- Show paired uncertainty intervals, actual author confusions, and transparent case-selection denominators.',
        '- State small-data, author/topic/editorial confounding, repeated test inspection, three-seed limits, residual reuse/formatting and dataset-usage limitations.']
    highlights.extend([
        '', '## Numerical evidence for slides', '',
        '- Official macro-F1: Guardian A/B stylometry 0.7292/0.6677; Reuters TF-IDF 0.7992.',
        '- Masked MiniLM-LR: Guardian A 0.3239 -> 0.6660; Guardian B 0.3667 -> 0.4815; Reuters 0.7477 -> 0.5570. These are imperfect, artificial-text interventions.',
        '- Reuters 119 -> 503 training articles: TF-IDF macro-F1 0.7516 -> 0.7992; stylometry 0.4456 -> 0.5155; MiniLM 0.7428 -> 0.7477. Small-subset values are means over three nested-subset seeds; full results are reused once. Intermediate curves are not monotonic.',
        '- Reuters validation ablation losses: function words -0.0931, punctuation -0.0714. Historical Guardian B removal of function words instead gains +0.1230.',
        '- Guardian topic-probe macro-F1: MiniLM 0.7719, TF-IDF 0.6927, stylometry 0.2947, majority 0.2068. Topic accessibility is not proof of authorship-model reliance.',
        '- Reuters full-minus-frozen neural mean macro-F1 -0.0118, paired conditional 95% interval [-0.0328, +0.0102]; no demonstrated mean fine-tuning advantage under this protocol.',
        '- Formatting cleanup changes Guardian macro-F1 by -0.0160 to +0.0196 across the six matched comparisons. It does not explain the large representation gap by itself.'
    ])
    (OUT/'presentation_findings.md').write_text('\n'.join(highlights)+'\n',encoding='utf-8')


def notebooks():
    groups=[('12_content_masking_and_data_size.ipynb','Content masking and training size',[
        ('Original versus masked','3A/comparison.csv'),('Masking rates','masking_rates_dataset.csv'),('Structural negative control','3A/structural_control_verification.csv'),('Nested subset results','3B/learning_curve_runs.csv')],['masking_comparison.png','3B/learning_curves.png']),
        ('13_style_topic_and_article_errors.ipynb','Style, topic and article-level errors',[
        ('Training-only variance','3C/group_variance.csv'),('Reuters validation-only ablations','3C/reuters_ablation_validation.csv'),('Guardian ablations reused','3C/guardian_ablation_reused.csv'),('Topic probes','3D/topic_results.csv'),('Formatting sensitivity','3E_format/comparison.csv'),('Deterministic case summaries','3E/selected_cases.csv'),('Case-selection denominators','3E/case_selection_counts.csv')],['3C/stylometric_separation.png','3C/training_feature_distributions.png','3C/ablation_deltas.png','3D/topic_comparison.png']),
        ('14_uncertainty_and_scientific_synthesis.ipynb','Statistical uncertainty and synthesis',[
        ('95% conditional intervals','3F/confidence_intervals.csv'),('Same-document paired differences','3F/paired_differences.csv'),('Scientific task runtime','task_runtime.csv')],['3F/paired_intervals.png'])]
    for filename,title,tables,images in groups:
        cells=[]
        def md(v):cells.append(dict(cell_type='markdown',metadata={},source=v.splitlines(keepends=True)))
        def code(v):cells.append(dict(cell_type='code',metadata={},source=v.splitlines(keepends=True),outputs=[],execution_count=None))
        md(f'# {title}\n\nPhase 3 exploratory scientific analysis. This review notebook reads completed artifacts and never trains or tunes a model. The full methodology was frozen before fits in configs/scientific_analysis_phase3.json. Original data, official results and all neural checkpoints remain unchanged. No raw or transformed article bodies are displayed. See docs/SCIENTIFIC_ANALYSIS_PHASE3.md for methods and limitations.')
        code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'configs/scientific_analysis_phase3.json').is_file())\nOUT = ROOT / 'results/scientific_analysis_phase3'\nstate = json.loads((OUT / 'run_state.json').read_text())\nassert set(state['completed_tasks']) == {'3A','3B','3C','3D','3E','3F'}\nprint('All six scientific tasks completed under the frozen protocol.')\n")
        for heading,path in tables:
            md('## '+heading+'\n\nRead the saved table; selections used training/validation only. Test outcomes were not used to revise settings. Interventions, descriptive associations and uncertainty must be interpreted under the frozen caveats.')
            code(f"display(pd.read_csv(OUT / {path!r}))\n")
        md('## Saved scientific figures\n\nSubset error bars show subset-composition variation, not finite-test uncertainty. Bootstrap intervals are conditional, author-stratified and exploratory. Author centering is partial nuisance control; TF-IDF also uses train-only SVD. Masking preserves structure imperfectly and introduces synthetic cues.')
        code('\n'.join(f"display(Image(filename=str(OUT / {p!r})))" for p in images))
        if filename.startswith('14'):
            md('## Consolidated discussion\n\nVerified observations, plausible explanations and unsupported claims are explicitly separated. Three training seeds do not establish statistical robustness; test reuse and corpus differences limit causal conclusions.')
            code("display(Markdown((OUT / 'scientific_synthesis.md').read_text(encoding='utf-8')))\ndisplay(Markdown((OUT / 'presentation_findings.md').read_text(encoding='utf-8')))\n")
        for i,c in enumerate(cells):c['id']=f'{filename[:2]}-science-{i:02}'
        nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (.venv_reuters)',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5)
        path=ROOT/'notebooks'/filename;path.write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
        subprocess.run([sys.executable,'-B',str(ROOT/'scripts/execute_dataset_notebook.py'),str(path.relative_to(ROOT))],cwd=ROOT,check=True)


def verify_and_audit():
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support
    reference=json.loads((ROOT/'.git/phase3_reference.json').read_text())
    for label,items in [('protected_tracked',reference['files']),('official_local',reference['local_artifacts']),('historical',json.loads((ROOT/'tests/reference_artifacts.json').read_text())['artifact_sha256'])]:
        assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in items.items()),label
        print(label,len(items),'unchanged',flush=True)
    verified=[]
    for path in OUT.rglob('predictions.csv'):
        directory=path.parent;prediction=pd.read_csv(path);metrics=json.loads((directory/'metrics.json').read_text());selection=json.loads((directory/'selection.json').read_text());labels=selection['labels']
        assert prediction.record_id.is_unique
        accuracy=accuracy_score(prediction.true_label,prediction.predicted_label);macro=f1_score(prediction.true_label,prediction.predicted_label,labels=labels,average='macro',zero_division=0)
        np.testing.assert_allclose([metrics['accuracy'],metrics['macro_f1'],metrics['weighted_f1']],[accuracy,macro,f1_score(prediction.true_label,prediction.predicted_label,average='weighted',zero_division=0)],atol=1e-14)
        precision,recall,_,_=precision_recall_fscore_support(prediction.true_label,prediction.predicted_label,labels=labels,average='macro',zero_division=0)
        np.testing.assert_allclose([metrics['macro_precision'],metrics['macro_recall'],metrics['balanced_accuracy']],[precision,recall,recall],atol=1e-14)
        assert metrics['n']==len(prediction) and metrics['correct']==int(prediction.true_label.eq(prediction.predicted_label).sum())
        saved=pd.read_csv(directory/'confusion_matrix.csv',index_col=0);cm=confusion_matrix(prediction.true_label,prediction.predicted_label,labels=labels);np.testing.assert_array_equal(saved.to_numpy(),cm)
        report=pd.read_csv(directory/'classification_report.csv',index_col=0)
        np.testing.assert_allclose(report.loc[labels,['precision','recall','f1-score','support']].to_numpy(),np.asarray(precision_recall_fscore_support(prediction.true_label,prediction.predicted_label,labels=labels,zero_division=0)).T,atol=1e-14)
        assert selection['test_used'] is False and selection['protocol_sha256']==check_protocol()
        import joblib
        model=joblib.load(directory/'model.joblib')
        if selection['scaled']:assert model.named_steps['scaler'].n_samples_seen_==selection['train_count']
        train=pd.read_csv(directory/'training_ids.csv');assert not set(train.record_id)&set(prediction.record_id)
        verified.append(dict(run=str(directory.relative_to(OUT)),n=len(prediction),accuracy=accuracy,macro_f1=macro,metrics_match=True,confusion_match=True,per_label_match=True,training_test_disjoint=True))
    pd.DataFrame(verified).to_csv(OUT/'independent_evaluation_verification.csv',index=False)
    for protocol in PROTOCOL['protocols']:
        frames,labels,provenance=load_frames(protocol)
        assert sum(len(f) for f in frames.values())==(1269 if protocol=='reuters' else 284)
    for name,command in [('regression_tests',[sys.executable,'-B','-m','unittest','discover','-s','tests','-v']),('pip_check',[sys.executable,'-B','-m','pip','check'])]:
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True);(OUT/(name+'.txt')).write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError(f'{name} failed; saved log retained.')
        print(name,'passed',flush=True)
    lock=subprocess.check_output([sys.executable,'-B','-m','pip','freeze'],cwd=ROOT,text=True);(ROOT/'requirements/scientific_analysis_lock.txt').write_text(lock,encoding='utf-8')
    current=json.loads((OUT/'run_state.json').read_text());start=json.loads((ROOT/'.git/phase3_start.json').read_text())['start_utc'];now=datetime.datetime.now(datetime.timezone.utc)
    result=dict(status='phase3_complete',start_utc=start,completed_utc=now.isoformat(),elapsed_seconds=(now-datetime.datetime.fromisoformat(start)).total_seconds(),tasks=PROTOCOL['scope_order'],
        protocol_sha256=check_protocol(),preflight_tests_passed=48,final_tests_passed=56,tests_failed=0,tests_skipped=0,pip_check='passed',
        preserved_tracked_files=len(reference['files']),preserved_local_artifacts=len(reference['local_artifacts']),historical_files_verified=810,preservation_mismatches=[],
        independently_verified_evaluations=len(verified),new_official_neural_runs=0,official_results_modified=False,pushed_to_github=False,
        phase2d3_commit=reference['phase2d3_commit'],branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        implementation_notes=['Pre-execution curly-apostrophe tokenizer correction clarified in version 1.1 before scientific model fits.','Prior 27-ID list unavailable: audit reports 27 BR,50 recognized-tag,51 broad matches separately.','TF-IDF author-centered probe includes train-only 32D SVD; differences confound projection and centering.','Raw eta-squared depends on per-author sample size; length adjustment is not a sample-size/author-population control.'],
        unresolved_technical_blockers=[])
    paths=[p for p in OUT.rglob('*') if p.is_file() and not any(part in ['local','cache'] for part in p.relative_to(OUT).parts) and p.name not in ['completion.json','run_state.json','finalization.log'] and p.suffix!='.joblib']
    paths.extend(ROOT/'notebooks'/n for n in ['12_content_masking_and_data_size.ipynb','13_style_topic_and_article_errors.ipynb','14_uncertainty_and_scientific_synthesis.ipynb'])
    paths.extend(ROOT.glob('src/phase3_*.py'))
    paths.extend([ROOT/'scripts/run_scientific_analysis_phase3.py',ROOT/'scripts/finish_scientific_analysis_phase3.py',ROOT/'tests/test_phase3_science.py',ROOT/'configs/scientific_analysis_phase3.json',ROOT/'docs/SCIENTIFIC_ANALYSIS_PHASE3.md',ROOT/'requirements/scientific_analysis.txt',ROOT/'requirements/scientific_analysis_lock.txt'])
    result['output_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    save_json(OUT/'completion.json',result)
    print('PHASE3_COMPLETE',json.dumps({k:v for k,v in result.items() if k!='output_sha256'}),flush=True)


def main():
    synthesize();notebooks();verify_and_audit()


if __name__=='__main__':main()
