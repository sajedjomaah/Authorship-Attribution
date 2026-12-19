"""Load the fixed prepared articles without changing texts, order, or assignments."""
import hashlib
from pathlib import Path

import pandas as pd


def load_prepared_files(pool_path, manifest_paths):
    """Read existing artifacts; missing data is an error, never regenerated."""
    for path in [pool_path, *manifest_paths.values()]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required prepared file is missing: {path}. Stop; do not regenerate.")
    pool = pd.read_json(pool_path, lines=True, encoding="utf-8")
    manifests = {name: pd.read_csv(path, keep_default_na=False)
                 for name, path in manifest_paths.items()}
    return pool, manifests


def verify_input_hashes(root, status):
    """Preserve the original upstream artifact checks, including run metadata."""
    for relative, expected in status["input_sha256"].items():
        path = Path(root) / relative.replace("\\", "/")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Prepared input differs from the reference run: {relative}")


def attach_texts(manifest, pool, experiment):
    texts = pool[["record_id", "text", "clean_sha256"]].rename(
        columns={"clean_sha256": "pool_clean_sha256"}
    )
    merged = manifest.merge(texts, on="record_id", how="left", sort=False,
                            validate="one_to_one", indicator=True)
    if len(merged) != len(manifest) or not merged["_merge"].eq("both").all():
        raise ValueError(f"Experiment {experiment}: unmatched IDs or changed row count.")
    if not merged["text"].map(lambda text: isinstance(text, str) and bool(text.strip())).all():
        raise ValueError(f"Experiment {experiment}: missing or empty article texts.")
    text_hashes = merged["text"].map(
        lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    )
    if not (text_hashes.eq(merged["clean_sha256"]).all()
            and merged["pool_clean_sha256"].eq(merged["clean_sha256"]).all()):
        raise ValueError(f"Experiment {experiment}: prepared text hash mismatch.")
    if not merged[manifest.columns].equals(manifest.reset_index(drop=True)):
        raise ValueError(f"Experiment {experiment}: manifest metadata or order changed.")
    return merged.drop(columns=["_merge", "pool_clean_sha256"])


def model_inputs(experiment):
    if experiment["author"].isna().any() or experiment["author"].eq("").any():
        raise ValueError("Missing author labels.")
    if not experiment["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Unrecognized split assignment.")
    inputs = []
    for split in ("train", "validation", "test"):
        rows = experiment.loc[experiment["split"].eq(split)]
        inputs.append((rows["text"].reset_index(drop=True),
                       rows["author"].reset_index(drop=True)))
    return inputs


def validate_experiments(experiments, labels):
    """Retain the 13-author coverage and 97/78/109 loading checks."""
    if len(labels) != 13:
        raise ValueError("Expected 13 authors.")
    for name, frame in experiments.items():
        if not frame["split"].isin(["train", "validation", "test"]).all():
            raise ValueError("Unknown split name.")
        for split in ("train", "validation", "test"):
            if sorted(frame.loc[frame["split"].eq(split), "author"].unique()) != labels:
                raise ValueError(f"Missing author coverage: {name}/{split}")
    summary = pd.DataFrame([
        {"Experiment": name, **frame["split"].value_counts().to_dict()}
        for name, frame in experiments.items()
    ]).set_index("Experiment")[["train", "validation", "test"]]
    if not summary.eq([97, 78, 109]).all().all():
        raise ValueError("Split sizes differ from the protocol.")
    return summary
