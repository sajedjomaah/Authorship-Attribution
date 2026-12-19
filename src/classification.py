"""Small shared operations for the existing Logistic Regression experiments."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def classification_metrics(truth, prediction, labels):
    """Macro averages retain all candidate authors and zero_division=0."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, labels=labels, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(truth, prediction), macro_f1=f1,
                macro_precision=precision, macro_recall=recall,
                balanced_accuracy=balanced_accuracy_score(truth, prediction))


def rank_candidates(scores, accuracy_tiebreak=True):
    """Classical phases break ties by accuracy; encoders use smaller C only."""
    columns = ["macro_f1", "accuracy", "C"] if accuracy_tiebreak else ["macro_f1", "C"]
    ascending = [False, False, True] if accuracy_tiebreak else [False, True]
    return pd.DataFrame(scores).sort_values(columns, ascending=ascending, kind="stable")


def select_scaled_logistic_regression(data, c_values, classifier_config, labels,
                                      accuracy_tiebreak=True):
    """Fit scaler/classifier on training only; select on validation only."""
    candidates, fitted = [], {}
    for c in c_values:
        model = Pipeline([("scaler", StandardScaler()),
                          ("classifier", LogisticRegression(C=c, **classifier_config))])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(*data["train"])
        predicted = model.predict(data["validation"][0])
        candidates.append({"C": c, **classification_metrics(data["validation"][1], predicted, labels)})
        fitted[c] = model
    validation = rank_candidates(candidates, accuracy_tiebreak)
    selected_c = float(validation.iloc[0]["C"])
    winner = fitted[selected_c]
    training = data["train"][0].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(winner.named_steps["scaler"].mean_, training.mean(axis=0), atol=1e-14)
    assert winner.named_steps["scaler"].n_samples_seen_ == len(training)
    return dict(pipeline=winner, selected_C=selected_c, validation=validation)


def export_evaluation(rows, predicted, labels, directory, experiment, per_author=True):
    """Write the original CSV schemas; plotting remains visible in notebooks."""
    truth = rows["author"]
    report = pd.DataFrame(classification_report(
        truth, predicted, labels=labels, output_dict=True, zero_division=0)).T
    report.to_csv(directory / f"classification_report_{experiment}.csv")
    if per_author:
        report.loc[labels, ["precision", "recall", "f1-score", "support"]].rename_axis("author").to_csv(
            directory / f"per_author_{experiment}.csv")
    predictions = rows[["record_id", "author"]].copy()
    predictions["predicted_author"] = predicted
    predictions.to_csv(directory / f"test_predictions_{experiment}.csv", index=False)
    cm = confusion_matrix(truth, predicted, labels=labels)
    pd.DataFrame(cm, index=pd.Index(labels, name="true_author"),
                 columns=pd.Index(labels, name="predicted_author")).to_csv(
                     directory / f"confusion_matrix_{experiment}.csv")
    return report, cm
