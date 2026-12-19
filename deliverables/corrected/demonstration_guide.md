> Standalone launch and missing-asset instructions: [quick-start](../../docs/REPRODUCTION.md). Saved mode is selected by default when corpus text is absent. Custom TF-IDF/stylometry inference remains live and uses the included fitted objects.

Current Guardian results use approved minimal footer removal; uncertain Catherine Bennett activity-box content remains disclosed and unchanged. Reuters experiments are unchanged.



# Local Streamlit demonstration

The demonstration is separate from the five-minute speech. Start by double-clicking `demo/Launch_Demo.cmd` from Windows Explorer. It uses the prepared `.venv_reuters` environment and opens http://127.0.0.1:8501. The server binds only to loopback; usage telemetry is disabled. Close the launcher window or press Ctrl+C to stop. No network model download, training or result rewriting occurs.

If UI dependencies are absent, follow README's one-time CPU environment and UI-overlay installation. A fresh machine also needs authorized article files and pinned model artifacts for the relevant live paths. Do not alter manifests to get the demo running.

## A short demonstration route

1. Guardian, A, Live CPU inference, Stylometry, Correct. Press Predict author. Explain the predicted author, true label, correctness and 93-feature basis. Candidate values come from the selected corrected fitted classifier; no refitting occurs in the demo.
2. Choose Difficult and predict. Explain the actual failure; do not imply that a descriptive feature proves its cause. Optional Recovered example demonstrates an official TF-IDF error recovered by stylometry.
3. Enable Compare representations. Guardian compares stylometry and frozen MiniLM-LR; Reuters compares TF-IDF, stylometry, MiniLM-LR. A selected neural configuration is included as well. Top-three values are uncalibrated LR decision values/neural logits, not comparable probabilities across models.
4. Reuters, Live, TF-IDF, Correct or Difficult. The saved fitted vectorizer and classifier run directly. Show disagreement between models.
5. Choose Frozen MiniLM-LR or a preserved neural configuration. Explain complete-document254-token chunks,384-dimensional aggregation and the 13-author output. Neural demo uses seed 42, not a selected best seed. Live verification asserts agreement with official predictions on held-out examples.
6. Try Synthetic example or Paste an article. These inputs have unknown true authors; the closed-set model still chooses one of13known authors. It does not verify identity or detect unknown authors.
7. Open Writing measurements to show sentence length, word length, type-token ratio, the frequency and comma frequency. These are measurements, not causal explanations.

Examples come from the first existing frozen-hash-selected Phase3 case in each category: all three baseline models correct; at least two wrong; TF-IDF error recovered by stylometry. Exact IDs and selection provenance are in `demo/examples.json`. They include successes and failures; they are conditional illustrations rather than a random frequency sample.

## Reliable fallback

Choose Saved-output fallback in the sidebar. This reads official held-out prediction CSVs and needs no corpus, encoder, cache or fitted binaries. Scores were not stored in those CSVs, so top-three values are unavailable and explicitly not invented. It is reproducible output review, not live inference. Current Guardian TF-IDF also supports live inference through its separately exported corrected fitted objects.

If Streamlit cannot start, double-click `demo/Fallback_Demo.cmd`. This prints saved model predictions for a difficult Guardian example. Alternatively open `demo/verification.json` and the presentation's numerical evidence tables. This terminal fallback is secondary to the interactive application.

Do not troubleshoot by retraining. If a file/hash is missing, check the prepared paths and acquisition guide. If port8501 is busy, close an older demo instance; a manual alternate port can be set in `demo/start_dashboard.py`. If prediction disagrees with official output, use fallback and inspect software/artifact versions. Never label fallback results as newly computed predictions.

No body text is exported by the dashboard download button. Locally entered text and derived scores may be retained in Streamlit's in-memory session/cache until the process stops; no public service or external text API is used. Existing dataset-use caveats apply to locally available examples.

## Verification

`python -B demo/verify_demo.py` checks existing live predictions against official outputs without fitting. `demo/verification.json` records24live checks and 54 saved-output checks, including all three neural modes on correct examples across Guardian A/B andReuters. UI and HTTP verification are recorded separately in `demo/ui_verification.json`. The tested environment is CPU-only. UI is a pinned local overlay, not a change to the frozen scientific dependency records.
