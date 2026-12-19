# Reuters baseline findings



Observed results (fixed official test set):

- TF-IDF: C=10, accuracy 80.3459%, macro-F1 0.7992, weighted-F1 0.8007, correct 511/636.

- Stylometry: C=1, accuracy 50.6289%, macro-F1 0.5155, weighted-F1 0.5164, correct 322/636.

- Frozen MiniLM: C=10, accuracy 74.6855%, macro-F1 0.7477, weighted-F1 0.7495, correct 475/636.

- Majority baseline: accuracy 7.8616%, macro-F1 0.0112.



TF-IDF has the highest observed Reuters macro-F1 among these three fixed baselines.

The Guardian/Reuters table compares different authors, corpora, article distributions and test sets. Greater Reuters training size is one possible influence, not an isolated causal explanation.

High attribution performance can reflect beat, event, named-entity, lexical, publisher or editorial associations; it does not establish author-specific writing-style recognition.

Frozen semantic embeddings may emphasize content over author cues. Chunk-mean aggregation may suppress document structure. These are hypotheses, not established causes of the observed ranking.

Per-author differences and largest directed confusions are exported for descriptive analysis only; test results were not used to revise C or features.

Reuse candidates were not exhaustively manually adjudicated. Conservative handling removes all retained flagged pairs but cannot exclude all unflagged reuse or event dependence.

Only one fixed split and seed were evaluated for each classical baseline. No neural classification/fine-tuning, MPNet, masking or learning curves were run. Existing dataset-usage caveats remain documented.

## Observed per-author differences and confusions

- tfidf: highest per-author F1 KarlPenhaul (0.9901); lowest ScottHillis (0.4124). Largest directed confusions: JaneMacartney -> ScottHillis: 21; PeterHumphrey -> TanEeLyn: 16; ScottHillis -> JaneMacartney: 15.
- stylometry: highest per-author F1 MatthewBunce (0.7963); lowest ScottHillis (0.1649). Largest directed confusions: TanEeLyn -> PeterHumphrey: 14; MureDickie -> ScottHillis: 12; ScottHillis -> MureDickie: 12.
- minilm: highest per-author F1 KarlPenhaul (1.0000); lowest ScottHillis (0.3019). Largest directed confusions: JaneMacartney -> ScottHillis: 24; PeterHumphrey -> TanEeLyn: 18; ScottHillis -> JaneMacartney: 18.

## Observed Guardian/Reuters comparison

TF-IDF test accuracy rises from 51.38% (Guardian A) / 52.29% (Guardian B) to 80.35% (Reuters). Frozen MiniLM rises from 33.94% / 38.53% to 74.69%. Stylometry falls from 74.31% / 68.81% to 50.63%. The ranking changes: stylometry leads on the two Guardian protocols, whereas TF-IDF leads on Reuters and frozen MiniLM is second. These are cross-corpus observations, not controlled estimates of the effect of training size or proof of style recognition.

## Execution recovery and timing limitation

The initial execution failed while Matplotlib tried to enable a GUI backend in the lightweight IPython runner. All three validation selections and fitted models were already saved. Recovery selected Agg, reloaded the original fitted objects and embedding cache, and reused existing TF-IDF test predictions. No baseline was retrained and no settings changed. The final notebook executed all nine code cells. Original feature/selection timings are retained; TF-IDF final evaluation timing measures recovery plotting/metric export and excludes the first prediction/failed plotting attempt. See recovery.json for source hashes and details.
