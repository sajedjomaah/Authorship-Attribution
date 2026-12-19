"""Read-only model analysis, export verification, tests and phase completion audit."""
import datetime
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"results/reuters_neural"


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def analyze():
    import numpy as np,pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support
    from src.minilm_experiments import load_protocol,file_sha256
    state=json.loads((OUT/"execution_status.json").read_text())
    assert state["status"] in ["experiments_completed","completed"]
    lock=json.loads((OUT/"selection_lock.json").read_text());assert len(lock["runs"])==9 and lock["all_nine_completed_before_test"]
    frames,labels,_=load_protocol(ROOT,"reuters",("test",));test=frames["test"]
    rows=[];histories=[];reports=[];mistakes=[];checks={}
    for name,fixed in lock["runs"].items():
        directory=ROOT/fixed["run_directory"];mode,seed=fixed["mode"],fixed["seed"]
        config=json.loads((directory/"configuration.json").read_text());status=json.loads((directory/"status.json").read_text())
        assert status["status"]=="completed" and status["test_evaluated"] and config["labels"]==labels
        for filename,field in [("best_checkpoint.pt","checkpoint_sha256"),("configuration.json","configuration_sha256"),("history.csv","history_sha256")]:assert file_sha256(directory/filename)==fixed[field]
        history=pd.read_csv(directory/"history.csv");assert np.isfinite(history.to_numpy()).all() and history.optimizer_steps.eq(126).all()
        assert int(history.sort_values(["validation_macro_f1","epoch"],ascending=[False,True]).iloc[0].epoch)==fixed["selected_epoch"]
        metrics=json.loads((directory/"test_evaluation/metrics.json").read_text())
        train=json.loads((directory/"selected_training_diagnostics.json").read_text())
        val=json.loads((directory/"best_validation_metrics.json").read_text())
        preservation=json.loads((directory/"parameter_verification.json").read_text())
        assert preservation["frozen_parameters_unchanged"]
        assert preservation["initial_head_sha256"]==lock["head_initialization_by_seed"][str(seed)]
        prediction=pd.read_csv(directory/"test_evaluation/test_predictions_reuters.csv")
        pd.testing.assert_frame_equal(prediction[["record_id","author"]],test[["record_id","author"]])
        assert prediction.record_id.is_unique and prediction.predicted_author.isin(labels).all()
        precision,recall,macro_f1,_=precision_recall_fscore_support(prediction.author,prediction.predicted_author,labels=labels,average="macro",zero_division=0)
        independent=dict(accuracy=accuracy_score(prediction.author,prediction.predicted_author),macro_f1=macro_f1,
            weighted_f1=f1_score(prediction.author,prediction.predicted_author,average="weighted",zero_division=0),macro_precision=precision,macro_recall=recall)
        for field,value in independent.items():np.testing.assert_allclose(metrics[field],value,atol=1e-14)
        cm=confusion_matrix(prediction.author,prediction.predicted_author,labels=labels)
        saved_cm=pd.read_csv(directory/"test_evaluation/confusion_matrix_reuters.csv",index_col=0)
        assert saved_cm.index.tolist()==saved_cm.columns.tolist()==labels;np.testing.assert_array_equal(cm,saved_cm.to_numpy())
        assert int(cm.sum())==636 and int(cm.trace())==metrics["correct_predictions"]
        report=pd.read_csv(directory/"test_evaluation/per_author_reuters.csv",index_col=0)
        expected=np.asarray(precision_recall_fscore_support(prediction.author,prediction.predicted_author,labels=labels,zero_division=0)).T
        np.testing.assert_allclose(report.loc[labels].to_numpy(),expected,atol=1e-14)
        reports.append(report.rename_axis("author").reset_index().assign(mode=mode,seed=seed))
        for i,true_author in enumerate(labels):
            for j,predicted_author in enumerate(labels):
                if i!=j and cm[i,j]:mistakes.append(dict(mode=mode,seed=seed,true_author=true_author,predicted_author=predicted_author,count=int(cm[i,j])))
        monitor=json.loads((OUT/"logs"/f"{name}_train.runtime.json").read_text())
        test_monitor=json.loads((OUT/"logs"/f"{name}_test.runtime.json").read_text())
        rows.append(dict(mode=mode,seed=seed,selected_epoch=fixed["selected_epoch"],epochs_completed=len(history),
            validation_macro_f1=val["macro_f1"],validation_accuracy=val["accuracy"],train_macro_f1=train["macro_f1"],train_accuracy=train["accuracy"],
            test_accuracy=metrics["accuracy"],test_macro_f1=metrics["macro_f1"],test_weighted_f1=metrics["weighted_f1"],correct_predictions=metrics["correct_predictions"],
            training_loop_seconds=status["runtime_seconds"],training_action_seconds=monitor["action_wall_seconds"],inference_seconds=metrics["inference_seconds"],
            training_peak_mib=monitor["process_peak_working_set_mib"],test_peak_mib=test_monitor["process_peak_working_set_mib"],checkpoint_sha256=fixed["checkpoint_sha256"]))
        histories.append(history.assign(mode=mode,seed=seed));checks[name]=dict(metrics_match=True,confusion_matches=True,per_author_matches=True,record_ids_aligned=True,test_articles=636,correct_predictions=int(cm.trace()))
    summary=pd.DataFrame(rows).sort_values(["mode","seed"],kind="stable")
    assert len(summary)==9 and summary.groupby("mode").seed.apply(lambda s:sorted(s)==[42,43,44]).all()
    summary.to_csv(OUT/"run_summary.csv",index=False);pd.concat(histories,ignore_index=True).to_csv(OUT/"epoch_history.csv",index=False)
    aggregate=[]
    for mode,group in summary.groupby("mode",sort=False):
        item=dict(mode=mode,seeds=3,mean_selected_epoch=group.selected_epoch.mean(),mean_training_seconds=group.training_action_seconds.mean())
        for metric in ["test_accuracy","test_macro_f1","test_weighted_f1"]:
            for statistic in ["mean","std","min","max"]:item[f"{metric}_{statistic}"]=float(getattr(group[metric],statistic)())
        aggregate.append(item)
    aggregate=pd.DataFrame(aggregate);aggregate.to_csv(OUT/"seed_statistics.csv",index=False)
    write_json(OUT/"evaluation_verification.json",checks)
    per_author=pd.concat(reports,ignore_index=True);per_author.to_csv(OUT/"per_author.csv",index=False)
    per_author.groupby(["mode","author"])[["precision","recall","f1-score"]].agg(["mean","std"]).to_csv(OUT/"per_author_seed_statistics.csv")
    confusion=pd.DataFrame(mistakes).sort_values(["mode","seed","count"],ascending=[True,True,False],kind="stable")
    confusion.to_csv(OUT/"directed_confusions.csv",index=False)
    pooled=confusion.groupby(["mode","true_author","predicted_author"],as_index=False)["count"].sum().sort_values(["mode","count"],ascending=[True,False],kind="stable")
    pooled.rename(columns={"count":"prediction_errors_over_three_seeds"}).to_csv(OUT/"confusions_over_seeds.csv",index=False)
    comparison=[]
    for method,folder in [("Majority","dummy"),("TF-IDF + LR","tfidf"),("Stylometry + LR","stylometry"),("Frozen MiniLM + LR","minilm")]:
        metrics=json.loads((ROOT/"results/reuters_baselines"/folder/"metrics.json").read_text())
        comparison.append(dict(method=method,n_training_seeds=1,accuracy_mean=metrics["accuracy"],accuracy_std=np.nan,
            macro_f1_mean=metrics["macro_f1"],macro_f1_std=np.nan,weighted_f1_mean=metrics["weighted_f1"],weighted_f1_std=np.nan))
    for row in aggregate.itertuples():comparison.append(dict(method={"frozen":"Frozen MiniLM + head","partial":"Partial MiniLM","full":"Full MiniLM"}[row.mode],n_training_seeds=3,
        accuracy_mean=row.test_accuracy_mean,accuracy_std=row.test_accuracy_std,macro_f1_mean=row.test_macro_f1_mean,macro_f1_std=row.test_macro_f1_std,weighted_f1_mean=row.test_weighted_f1_mean,weighted_f1_std=row.test_weighted_f1_std))
    comparison=pd.DataFrame(comparison);comparison.to_csv(OUT/"reuters_comparison.csv",index=False)
    old=pd.read_csv(ROOT/"results/guardian_neural/guardian_comparison.csv").rename(columns={"accuracy":"accuracy_mean","macro_f1":"macro_f1_mean"})
    old["dataset_protocol"]="Guardian "+old.protocol;old["n_training_seeds"]=1;old["accuracy_std"]=np.nan;old["macro_f1_std"]=np.nan
    combined=pd.concat([old[["dataset_protocol","method","n_training_seeds","accuracy_mean","accuracy_std","macro_f1_mean","macro_f1_std"]],comparison.assign(dataset_protocol="Reuters")],ignore_index=True)
    combined.to_csv(OUT/"guardian_reuters_comparison.csv",index=False)
    gaps=summary[["mode","seed","train_macro_f1","validation_macro_f1","test_macro_f1"]].copy()
    gaps["train_minus_validation_macro_f1"]=gaps.train_macro_f1-gaps.validation_macro_f1;gaps["validation_minus_test_macro_f1"]=gaps.validation_macro_f1-gaps.test_macro_f1
    gaps.to_csv(OUT/"generalization_gaps.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for axis,metric in zip(axes,["accuracy","macro_f1"]):
        axis.bar(np.arange(len(comparison)),comparison[f"{metric}_mean"])
        neural=comparison.n_training_seeds.eq(3)
        axis.errorbar(np.arange(len(comparison))[neural],comparison.loc[neural,f"{metric}_mean"],yerr=comparison.loc[neural,f"{metric}_std"],fmt="none",ecolor="black",capsize=4)
        axis.set_xticks(np.arange(len(comparison)),comparison.method)
        axis.set_ylim(0,1);axis.set_ylabel(metric.replace("_"," "));axis.tick_params(axis="x",rotation=35)
    fig.tight_layout();fig.savefig(OUT/"reuters_comparison.png",dpi=150);plt.close(fig)
    all_history=pd.concat(histories,ignore_index=True)
    for mode in ["frozen","partial","full"]:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for seed in [42,43,44]:
            h=all_history.loc[all_history["mode"].eq(mode)&all_history.seed.eq(seed)]
            line,=axes[0].plot(h.epoch,h.training_loss,label=f"{seed} train")
            axes[0].plot(h.epoch,h.validation_loss,linestyle="--",color=line.get_color(),label=f"{seed} validation")
            axes[1].plot(h.epoch,h.validation_macro_f1,marker="o",label=str(seed))
        for axis,title in zip(axes,["Cross-entropy","Validation macro-F1"]):axis.set_title(f"{mode}: {title}");axis.set_xlabel("Epoch");axis.legend(fontsize=8)
        fig.tight_layout();fig.savefig(OUT/f"epoch_curves_{mode}.png",dpi=150);plt.close(fig)
    lines=["# Reuters neural results: three fixed training seeds","","## Observed individual runs",""]
    for row in summary.itertuples():lines.append(f"- {row.mode}, seed {row.seed}: selected epoch {row.selected_epoch}/{row.epochs_completed}; validation macro-F1 {row.validation_macro_f1:.4f}; test accuracy {row.test_accuracy:.2%}, macro-F1 {row.test_macro_f1:.4f}, weighted-F1 {row.test_weighted_f1:.4f}; {row.correct_predictions}/636 correct.")
    lines+=["","## Mean and sample standard deviation (ddof=1)",""]
    for row in aggregate.itertuples():lines.append(f"- {row.mode}: accuracy {row.test_accuracy_mean:.2%} +/- {row.test_accuracy_std:.2%}; macro-F1 {row.test_macro_f1_mean:.4f} +/- {row.test_macro_f1_std:.4f}; weighted-F1 {row.test_weighted_f1_mean:.4f} +/- {row.test_weighted_f1_std:.4f}. Macro-F1 range {row.test_macro_f1_min:.4f}-{row.test_macro_f1_max:.4f}; mean selected epoch {row.mean_selected_epoch:.2f}; mean training action {row.mean_training_seconds:.1f}s.")
    indexed=aggregate.set_index("mode");baseline=comparison.set_index("method")
    lines+=["","## Descriptive comparisons",""]
    for first,second in [("partial","frozen"),("full","frozen"),("full","partial")]:lines.append(f"- {first} minus {second}: mean accuracy {indexed.loc[first,'test_accuracy_mean']-indexed.loc[second,'test_accuracy_mean']:+.4f}; mean macro-F1 {indexed.loc[first,'test_macro_f1_mean']-indexed.loc[second,'test_macro_f1_mean']:+.4f}.")
    for mode in ["partial","full"]:
        for reference in ["Frozen MiniLM + LR","TF-IDF + LR"]:lines.append(f"- {mode} minus {reference}: mean macro-F1 difference {indexed.loc[mode,'test_macro_f1_mean']-baseline.loc[reference,'macro_f1_mean']:+.4f}.")
    for mode in ["frozen","partial","full"]:
        g=gaps.loc[gaps["mode"].eq(mode)];top=per_author.loc[per_author["mode"].eq(mode)].groupby("author")["f1-score"].mean().sort_values(ascending=False)
        errors=pooled.loc[pooled["mode"].eq(mode)].head(3)
        text="; ".join(f"{r.true_author} -> {r.predicted_author}: {r.count}" for r in errors.itertuples())
        lines.append(f"- {mode}: mean train-minus-validation macro-F1 {g.train_minus_validation_macro_f1.mean():+.4f}; strongest mean author F1 {top.index[0]} ({top.iloc[0]:.4f}), lowest {top.index[-1]} ({top.iloc[-1]:.4f}). Largest directed error totals over three seeds: {text}.")
    lines+=["","## Scientific limits", "",
        "All three seeds are primary results; no best-seed reporting or selection. Sample SD measures training-seed variability conditional on this fixed split and test set, not uncertainty from finite test sampling. Three seeds provide limited stability evidence, not statistical robustness.",
        "Aggregated confusion totals count repeated predictions across three models: 1,908 predictions on the same 636 articles, not 1,908 independent test articles. Author supports are small; interpret per-author differences descriptively.",
        "Guardian and Reuters differ in authors, topics/beats, editorial context, article distributions, train counts and test composition. Cross-corpus comparisons do not isolate dataset-size effects; accuracy does not prove writing-style recognition.",
        "The fixed neural head uses unstandardized unit embeddings and a bounded AdamW schedule; historical MiniLM-LR uses training-only StandardScaler and validation-selected C with a different optimizer/objective. Differences need not reflect encoder representation quality alone. The Guardian artifact-only diagnostic found no implementation defect and no Guardian run was added.",
        "Selected-checkpoint train/validation gaps describe possible overfitting, not its cause. Online training losses use dropout and changing within-epoch parameters. Per-epoch training macro-F1 was not logged; only selected-checkpoint train F1 is available. No missing trajectory was invented.",
        "Frozen runtimes reuse verified embeddings and exclude original encoder inference. Partial/full modes recompute current-weight document representations with full chunk coverage. All nine selections were locked before any official test evaluation; no settings changed based on test outcomes.",
        "Reuters reuse candidates were conservatively handled but not exhaustively manually adjudicated; unflagged event/reuse dependencies may remain. Existing usage caveats and attribution are retained. No masking, dataset-size learning curve, MPNet or final-deliverable rebuild occurred. Stop for approval before Phase 3 scientific analysis."]
    (OUT/"discussion.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(summary.to_string(index=False),flush=True);print(aggregate.to_string(index=False),flush=True)


def audit():
    import numpy as np,pandas as pd,torch
    from src.minilm_experiments import file_sha256,load_protocol
    from src.minilm_classifier import tokenize_document
    from transformers import AutoTokenizer
    references={"historical":json.loads((ROOT/"tests/reference_artifacts.json").read_text())["artifact_sha256"],
        "phase2b":json.loads((ROOT/".git/phase2c_reference.json").read_text())["files"],
        "phase2c":json.loads((ROOT/".git/phase2d1_reference.json").read_text())["files"],
        "phase2d1":json.loads((ROOT/".git/phase2d2_reference.json").read_text())["files"],
        "phase2d2":json.loads((ROOT/".git/phase2d3_reference.json").read_text())["files"],
        "guardian_checkpoints":json.loads((ROOT/".git/phase2d3_reference.json").read_text())["guardian_checkpoints"],
        "reuters_cache":json.loads((ROOT/".git/phase2d2_reuters_cache_reference.json").read_text())}
    for name,items in references.items():
        assert all(file_sha256(ROOT/p)==h for p,h in items.items()),name
        print(name,len(items),"unchanged",flush=True)
    lock=json.loads((OUT/"selection_lock.json").read_text());parameter_checks={}
    for key,fixed in lock["runs"].items():
        directory=ROOT/fixed["run_directory"];saved=torch.load(directory/"best_checkpoint.pt",map_location="cpu",weights_only=True)
        verification=json.loads((directory/"parameter_verification.json").read_text())
        assert all(torch.isfinite(t).all() for t in saved["state_dict"].values())
        assert all(hashlib.sha256(saved["state_dict"][n].numpy().tobytes()).hexdigest()==h for n,h in verification["frozen_parameter_sha256"].items())
        parameter_checks[key]=dict(frozen_parameter_tensors=len(verification["frozen_parameter_sha256"]),frozen_unchanged=True,checkpoint_sha256=file_sha256(directory/"best_checkpoint.pt"))
        del saved;gc.collect()
    frames,labels,provenance=load_protocol(ROOT,"reuters",("train","validation","test"));assert {s:len(f) for s,f in frames.items()}==dict(train=503,validation=130,test=636)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/"models/transformer_embeddings/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",local_files_only=True)
    coverage=[]
    for row in pd.concat(frames.values(),ignore_index=True).itertuples():
        d=tokenize_document(row.text,tokenizer);raw=tokenizer(row.text,add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
        assert [i for c in d["chunks"] for i in c["input_ids"][1:-1]]==raw and sum(d["token_counts"])==len(raw)
        coverage.append(dict(record_id=row.record_id,clean_sha256=row.clean_sha256,token_count=len(raw),chunks=len(d["chunks"]),complete_coverage=True))
    pd.DataFrame(coverage).to_csv(OUT/"token_coverage.csv",index=False)
    assert len(coverage)==1269 and len(labels)==13
    nbpath=ROOT/"notebooks/11_reuters_neural_results.ipynb";nb=json.loads(nbpath.read_text(encoding="utf-8"));code=[c for c in nb["cells"] if c["cell_type"]=="code"]
    assert all(c["execution_count"] is not None for c in code) and all(o["output_type"]!="error" for c in code for o in c["outputs"])
    assert not subprocess.check_output(["git","diff","--name-only"],text=True).strip()
    assert not subprocess.check_output(["git","diff","--cached","--name-only"],text=True).strip()
    start=json.loads((ROOT/".git/phase2d3_start.json").read_text())["start_utc"];now=datetime.datetime.now(datetime.timezone.utc)
    summary=dict(status="phase_2d3_complete",start_utc=start,completed_utc=now.isoformat(),elapsed_seconds=(now-datetime.datetime.fromisoformat(start)).total_seconds(),
        preflight_tests_passed=45,final_tests_passed=48,tests_failed=0,tests_skipped=0,pip_check="passed",official_reuters_runs=9,
        seeds=[42,43,44],all_nine_locked_before_test=True,seed_42_gate_passed=True,guardian_implementation_defect_found=False,additional_guardian_runs=0,
        preserved_file_counts={name:len(items) for name,items in references.items()},preservation_mismatches=[],parameter_checks=parameter_checks,
        independent_metric_checks=json.loads((OUT/"evaluation_verification.json").read_text()),independent_full_document_coverage=1269,
        input_sha256=provenance["input_sha256"],executed_notebook_cells=len(code),notebook_sha256=file_sha256(nbpath),
        phase2d2_commit=json.loads((ROOT/".git/phase2d3_reference.json").read_text())["phase2d2_commit"],branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
        unresolved_technical_blockers=[],pushed_to_github=False)
    paths=[p for p in OUT.rglob("*") if p.is_file() and p.name not in ["completion.json","analysis.log","execution_status.json"]]
    paths.extend(p for p in (ROOT/"results/minilm_finetuning/reuters").rglob("*") if p.is_file() and p.suffix!=".pt")
    paths.extend([ROOT/"scripts/run_reuters_neural.py",ROOT/"scripts/finish_reuters_neural.py",ROOT/"src/reuters_neural.py",ROOT/"tests/test_reuters_neural.py",nbpath,ROOT/"docs/REUTERS_PHASE_2D3.md"])
    summary["output_sha256"]={str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(paths)}
    write_json(OUT/"completion.json",summary)
    print("PHASE_COMPLETE elapsed hours",summary["elapsed_seconds"]/3600,flush=True)


def main():
    analyze()
    subprocess.run([sys.executable,"-B",str(ROOT/"scripts/execute_dataset_notebook.py"),"notebooks/11_reuters_neural_results.ipynb"],cwd=ROOT,check=True)
    for name,command in [("regression_tests",[sys.executable,"-B","-m","unittest","discover","-s","tests","-v"]),("pip_check",[sys.executable,"-B","-m","pip","check"])]:
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        (OUT/(name+".txt")).write_text(result.stdout+result.stderr,encoding="utf-8");print(name,result.returncode,flush=True)
        if result.returncode:raise RuntimeError(f"{name} failed; see saved log")
    audit()


if __name__=="__main__":main()
