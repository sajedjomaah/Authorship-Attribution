# Current corrected Guardian benchmark and unchanged Reuters evidence

# Presentation findings (draft evidence summary; no presentation rebuilt)

- Preserve the official ranking: stylometry best on Guardian; TF-IDF best on Reuters.
- Neural fine-tuning improves the weak Guardian head but not the Reuters three-seed mean; cost and optimizer/input-scale differences matter.
- Show original-versus-masked tables alongside placeholder feature shifts and the invariant structural control.
- Show within-Reuters nested learning curves; the full point is reused once, and corpus-size causality is not established.
- Show topic probes as evidence of accessible information, not direct evidence of authorship-model reliance.
- Show paired uncertainty intervals, actual author confusions, and transparent case-selection denominators.
- State small-data, author/topic/editorial confounding, repeated test inspection, three-seed limits, residual reuse/formatting and dataset-usage limitations.

## Numerical evidence for slides

- Official macro-F1: Guardian A/B stylometry 0.7292/0.6677; Reuters TF-IDF 0.7992.
- Masked MiniLM-LR: Guardian A 0.3239 -> 0.6660; Guardian B 0.3667 -> 0.4815; Reuters 0.7477 -> 0.5570. These are imperfect, artificial-text interventions.
- Reuters 119 -> 503 training articles: TF-IDF macro-F1 0.7516 -> 0.7992; stylometry 0.4456 -> 0.5155; MiniLM 0.7428 -> 0.7477. Small-subset values are means over three nested-subset seeds; full results are reused once. Intermediate curves are not monotonic.
- Reuters validation ablation losses: function words -0.0931, punctuation -0.0714. Corrected Guardian B removal of function words instead gains +0.1230.
- Guardian topic-probe macro-F1: MiniLM 0.7719, TF-IDF 0.6927, stylometry 0.3121, majority 0.2068. Topic accessibility is not proof of authorship-model reliance.
- Reuters full-minus-frozen neural mean macro-F1 -0.0118, paired conditional 95% interval [-0.0328, +0.0102]; no demonstrated mean fine-tuning advantage under this protocol.
- Formatting cleanup changes Guardian macro-F1 by -0.0218 to +0.0196 across the six matched comparisons.
