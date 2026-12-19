"""Nine fixed Reuters neural runs. Seed 42 gate, all-nine lock, then testing.

No arguments prints the plan. --execute launches the authorized full phase.
Training/model functions remain the unmodified verified Phase 2C functions.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_guardian_neural import write_json, utc, tensor_sha
SUMMARY = ROOT / "results/reuters_neural"
MATRIX = [(mode, seed) for seed in [42, 43, 44] for mode in ["frozen", "partial", "full"]]
EXPECTED = {"frozen": 5005, "partial": 3553933, "full": 22570381}


def key(mode, seed):
    return f"{mode}_seed_{seed}"


def run_directory(mode, seed):
    from src.minilm_experiments import experiment_configuration
    assert (mode, seed) in MATRIX
    config, output = experiment_configuration(ROOT, "reuters", mode, seed)
    approved = dict(encoder_lr=2e-5, head_lr=.001, weight_decay=.01, max_epochs=5,
        patience=2, accumulation=4, chunk_batch_size=4, device="cpu", dtype="float32")
    assert all(config[k] == v for k,v in approved.items())
    return config, output


def training_child(mode, seed):
    import torch
    import pandas as pd
    from src.minilm_classifier import load_classifier, parameter_counts
    from src.minilm_experiments import file_sha256, load_protocol, prepare_documents, run_training
    from src.minilm_training import fit
    from src.reuters_neural import verified_reuters_embeddings
    from src.transformer_embeddings import MODEL_REVISION
    config, output = run_directory(mode, seed)
    if output.exists():
        raise FileExistsError(f"Official run already exists: {output}")
    frames, labels, provenance = load_protocol(ROOT, "reuters")
    assert [len(frames[s]) for s in ["train", "validation"]] == [503,130] and len(labels)==13
    old = json.loads((ROOT / "results/transformer_embeddings/run_status.json").read_text())
    model_directory = ROOT / "models/transformer_embeddings" / MODEL_REVISION
    assert all(file_sha256(model_directory / p)==h for p,h in old["model_artifact_sha256"].items())
    model = load_classifier(ROOT, mode, seed, config["chunk_batch_size"])
    counts = parameter_counts(model)
    assert counts["total"]==22570381 and counts["trainable"]==EXPECTED[mode]
    frozen, active = {}, {}
    for name, parameter in model.named_parameters():
        expected = name.startswith("head.") or mode=="full" or (mode=="partial" and name.startswith(("encoder.encoder.layer.4.","encoder.encoder.layer.5.")))
        assert parameter.requires_grad==expected, name
        (active if expected else frozen)[name]=tensor_sha(parameter)
    head_sha = hashlib.sha256(b"".join(t.detach().numpy().tobytes() for t in model.head.state_dict().values())).hexdigest()
    preflight = dict(mode=mode,seed=seed,verified_utc=utc(),parameter_counts=counts,initial_head_sha256=head_sha,
        labels=labels,input_sha256=provenance["input_sha256"],frozen_parameter_sha256=frozen,trainable_parameter_sha256=active,
        model_artifact_sha256=old["model_artifact_sha256"],frozen_cache=(mode=="frozen"))
    write_json(SUMMARY / "logs" / f"{key(mode,seed)}_preflight.json", preflight)
    print("PREFLIGHT",mode,seed,counts,"head",head_sha,flush=True)
    began=time.perf_counter()
    if mode=="frozen":
        cached=verified_reuters_embeddings(ROOT,pd.concat(frames.values(),ignore_index=True))
        documents={s:prepare_documents(f,model.tokenizer,labels,cached) for s,f in frames.items()}
        config.update(provenance)
        config.update(frozen_cache=True,cache_source="results/reuters_baselines/minilm/cache/document_embeddings.npz",
            model_weights_sha256=file_sha256(model_directory / "model.safetensors"),
            software_versions={p:importlib.metadata.version(p) for p in ["torch","transformers","tokenizers","safetensors","numpy","pandas","scikit-learn"]},
            python_version=platform.python_version(),platform=platform.platform(),
            source_sha256={p:file_sha256(ROOT/"src"/p) for p in ["minilm_classifier.py","minilm_training.py","minilm_experiments.py","reuters_neural.py"]})
        status,history=fit(model,documents["train"],documents["validation"],labels,config,output)
        del model,documents,cached
    else:
        del model
        gc.collect()
        status,history=run_training(ROOT,"reuters",mode,seed)
    saved=torch.load(output / "best_checkpoint.pt",map_location="cpu",weights_only=True)
    assert all(torch.isfinite(t).all() for t in saved["state_dict"].values())
    assert all(tensor_sha(saved["state_dict"][n])==h for n,h in frozen.items())
    changed=[n for n,h in active.items() if tensor_sha(saved["state_dict"][n])!=h]
    assert any(n.startswith("head.") for n in changed)
    if mode!="frozen":assert any(n.startswith("encoder.") for n in changed)
    assert history.optimizer_steps.eq(126).all()
    assert history.sort_values(["validation_macro_f1","epoch"],ascending=[False,True]).iloc[0].epoch==status["selected_epoch"]
    write_json(output / "parameter_verification.json",dict(**preflight,frozen_parameters_unchanged=True,
        frozen_parameter_tensors=len(frozen),updated_trainable_tensors=len(changed),
        selected_checkpoint_sha256=file_sha256(output/"best_checkpoint.pt"),complete_training_action_seconds=time.perf_counter()-began))
    print("TRAINING_COMPLETE",mode,seed,json.dumps(status),flush=True)


def verify_training_group(pairs):
    from src.minilm_experiments import file_sha256
    records, heads = {}, {}
    for mode,seed in pairs:
        _,output=run_directory(mode,seed)
        status=json.loads((output/"status.json").read_text())
        check=json.loads((output/"parameter_verification.json").read_text())
        assert status["status"]=="training_completed_test_not_evaluated" and not status["test_evaluated"]
        assert check["frozen_parameters_unchanged"]
        assert file_sha256(output/"best_checkpoint.pt")==status["checkpoint_sha256"]
        heads.setdefault(seed,set()).add(check["initial_head_sha256"])
        records[key(mode,seed)]=dict(mode=mode,seed=seed,run_directory=str(output.relative_to(ROOT)),
            selected_epoch=status["selected_epoch"],validation_macro_f1=status["validation_macro_f1"],
            checkpoint_sha256=status["checkpoint_sha256"],configuration_sha256=file_sha256(output/"configuration.json"),history_sha256=file_sha256(output/"history.csv"))
    assert all(len(v)==1 for v in heads.values())
    return records,{seed:next(iter(v)) for seed,v in heads.items()}


def lock_all_selections():
    records,heads=verify_training_group(MATRIX)
    assert len(records)==9 and len(set(heads.values()))==3
    path=SUMMARY/"selection_lock.json"
    if path.exists():raise FileExistsError("Nine-run lock already exists.")
    write_json(path,dict(locked_utc=utc(),all_nine_completed_before_test=True,head_initialization_by_seed=heads,runs=records))
    print("ALL_NINE_CHECKPOINTS_LOCKED",flush=True)


def test_child(mode,seed):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import f1_score,ConfusionMatrixDisplay
    from src.classification import export_evaluation
    from src.minilm_classifier import load_classifier
    from src.minilm_experiments import file_sha256,load_protocol,prepare_documents
    from src.minilm_training import restore_checkpoint,evaluate_documents
    from src.reuters_neural import verified_reuters_embeddings
    _,output=run_directory(mode,seed)
    lock=json.loads((SUMMARY/"selection_lock.json").read_text())
    assert set(lock["runs"])=={key(m,s) for m,s in MATRIX} and lock["all_nine_completed_before_test"]
    fixed=lock["runs"][key(mode,seed)]
    for filename,field in [("best_checkpoint.pt","checkpoint_sha256"),("configuration.json","configuration_sha256"),("history.csv","history_sha256")]:
        assert file_sha256(output/filename)==fixed[field]
    config=json.loads((output/"configuration.json").read_text());status=json.loads((output/"status.json").read_text())
    assert status["status"]=="training_completed_test_not_evaluated" and not status["test_evaluated"]
    for relative,digest in config["input_sha256"].items():assert file_sha256(ROOT/relative)==digest
    for name,digest in config["source_sha256"].items():assert file_sha256(ROOT/"src"/name)==digest
    began=time.perf_counter()
    frames,labels,_=load_protocol(ROOT,"reuters",("train","test"))
    assert len(frames["test"])==636 and labels==config["labels"]
    model=load_classifier(ROOT,mode,seed,config["chunk_batch_size"])
    restored=restore_checkpoint(model,output/"best_checkpoint.pt");assert restored["epoch"]==fixed["selected_epoch"]
    cache=verified_reuters_embeddings(ROOT,pd.concat(frames.values(),ignore_index=True)) if config["frozen_cache"] else None
    documents={s:prepare_documents(f,model.tokenizer,labels,cache) for s,f in frames.items()}
    tick=time.perf_counter();training,_=evaluate_documents(model,documents["train"],labels)
    write_json(output/"selected_training_diagnostics.json",dict(**training,inference_seconds=time.perf_counter()-tick,diagnostic_only=True,used_for_selection=False))
    tick=time.perf_counter();metrics,predictions=evaluate_documents(model,documents["test"],labels);inference=time.perf_counter()-tick
    metrics.update(weighted_f1=f1_score(predictions.author,predictions.predicted_author,average="weighted",zero_division=0),
        correct_predictions=int((predictions.author==predictions.predicted_author).sum()),test_articles=636,inference_seconds=inference,selected_epoch=fixed["selected_epoch"])
    evaluation=output/"test_evaluation";evaluation.mkdir(exist_ok=False)
    _,cm=export_evaluation(predictions,predictions.predicted_author,labels,evaluation,"reuters")
    fig,ax=plt.subplots(figsize=(12,10));ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,xticks_rotation=90,colorbar=False)
    fig.tight_layout();fig.savefig(evaluation/"confusion_matrix.png",dpi=150);plt.close(fig)
    metrics["complete_test_action_seconds"]=time.perf_counter()-began;write_json(evaluation/"metrics.json",metrics)
    status.update(status="completed",test_evaluated=True,test_completed_utc=utc(),inference_seconds=inference,selection_lock_sha256=file_sha256(SUMMARY/"selection_lock.json"))
    write_json(output/"status.json",status)
    print("TEST_COMPLETE",mode,seed,json.dumps(metrics),flush=True)


def monitored_child(stage,mode,seed):
    import psutil,pandas as pd
    logpath=SUMMARY/"logs"/f"{key(mode,seed)}_{stage}.log";samples=[];began=time.perf_counter()
    command=[sys.executable,"-B",str(Path(__file__).resolve()),"--stage",stage,"--mode",mode,"--seed",str(seed)]
    with logpath.open("x",encoding="utf-8") as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);watched=psutil.Process(process.pid);previous=""
        while process.poll() is None:
            try:
                candidates=[watched,*watched.children(recursive=True)];measurements=[]
                for worker in candidates:
                    try:measurements.append((worker.pid,worker.memory_info()))
                    except psutil.NoSuchProcess:pass
                if measurements:
                    pid,memory=max(measurements,key=lambda item:item[1].rss)
                    samples.append(dict(seconds=time.perf_counter()-began,worker_pid=pid,rss_mib=memory.rss/2**20,
                        peak_working_set_mib=getattr(memory,"peak_wset",memory.rss)/2**20,available_system_mib=psutil.virtual_memory().available/2**20))
            except psutil.NoSuchProcess:pass
            _,output=run_directory(mode,seed);history=output/"history.csv"
            if stage=="train" and history.exists():
                text=history.read_text()
                if len(text.splitlines())>1 and text!=previous:
                    print(mode,seed,"EPOCH",text.splitlines()[-1],flush=True);previous=text
            time.sleep(1)
        code=process.wait()
    pd.DataFrame(samples).to_csv(logpath.with_suffix(".memory.csv"),index=False)
    final=json.loads(logpath.with_suffix(".child_memory.json").read_text()) if code==0 else {}
    record=dict(mode=mode,seed=seed,stage=stage,process_exit_code=code,action_wall_seconds=time.perf_counter()-began,
        sampled_peak_rss_mib=max((s["rss_mib"] for s in samples),default=0),
        process_peak_working_set_mib=max(final.get("peak_working_set_mib",0),max((s["peak_working_set_mib"] for s in samples),default=0)),memory_sampling_seconds=1)
    write_json(logpath.with_suffix(".runtime.json"),record);print("STAGE_COMPLETE",json.dumps(record),flush=True)
    if code:raise RuntimeError(f"{stage} failed for {mode}/{seed}; logs preserved at {logpath}")


def execute():
    if (SUMMARY/"execution_status.json").exists():raise FileExistsError("Reuters phase already exists; no overwrite/restart.")
    diagnosis=json.loads((SUMMARY/"guardian_diagnostic/decision.json").read_text())
    assert not diagnosis["implementation_defect_found"] and diagnosis["proceed_with_original_reuters_configuration"]
    for mode,seed in MATRIX:
        _,output=run_directory(mode,seed)
        if output.exists():raise FileExistsError(str(output))
    (SUMMARY/"logs").mkdir(parents=True,exist_ok=True)
    write_json(SUMMARY/"execution_status.json",dict(status="training_seed_42",started_utc=utc(),matrix=[dict(mode=m,seed=s) for m,s in MATRIX]))
    try:
        for mode,seed in MATRIX[:3]:monitored_child("train",mode,seed)
        records,heads=verify_training_group(MATRIX[:3]);write_json(SUMMARY/"seed_42_gate.json",dict(verified_utc=utc(),technical_checks_passed=True,runs=records,head_initialization=heads))
        for mode,seed in MATRIX[3:]:monitored_child("train",mode,seed)
        lock_all_selections()
        for mode,seed in MATRIX:monitored_child("test",mode,seed)
        state=json.loads((SUMMARY/"execution_status.json").read_text());state.update(status="experiments_completed",experiments_completed_utc=utc(),official_runs=9)
        write_json(SUMMARY/"execution_status.json",state)
        command=[sys.executable,"-B",str(ROOT/"scripts/finish_reuters_neural.py")]
        with (SUMMARY/"analysis.log").open("x",encoding="utf-8") as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(status="completed",completed_utc=utc());write_json(SUMMARY/"execution_status.json",state)
    except Exception as error:
        state=json.loads((SUMMARY/"execution_status.json").read_text());state.update(status="failed",error=str(error),stopped_utc=utc());write_json(SUMMARY/"execution_status.json",state);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--execute",action="store_true")
    parser.add_argument("--stage",choices=["train","test"]);parser.add_argument("--mode",choices=list(EXPECTED));parser.add_argument("--seed",type=int,choices=[42,43,44])
    args=parser.parse_args()
    if args.stage:
        if (args.mode,args.seed) not in MATRIX:parser.error("Choose an approved mode and seed.")
        (training_child if args.stage=="train" else test_child)(args.mode,args.seed)
        import psutil
        memory=psutil.Process().memory_info()
        write_json(SUMMARY/"logs"/f"{key(args.mode,args.seed)}_{args.stage}.child_memory.json",dict(rss_mib=memory.rss/2**20,peak_working_set_mib=getattr(memory,"peak_wset",memory.rss)/2**20))
    elif args.execute:execute()
    else:print(json.dumps(dict(action="plan_only",matrix=MATRIX),indent=2))


if __name__=="__main__":main()
