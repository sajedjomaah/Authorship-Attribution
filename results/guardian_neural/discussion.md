# Guardian neural findings (exploratory, seed 42)



## Observed results



- Guardian A, frozen: selected epoch 3/5, validation macro-F1 0.1502; test accuracy 16.51%, macro-F1 0.1089, weighted-F1 0.1011, correct 18/109. Training loop 1.3s; test forward inference 0.08s; training peak 723.2 MiB.

- Guardian A, partial: selected epoch 5/5, validation macro-F1 0.3185; test accuracy 22.94%, macro-F1 0.1879, weighted-F1 0.1922, correct 25/109. Training loop 449.7s; test forward inference 60.32s; training peak 1193.5 MiB.

- Guardian A, full: selected epoch 5/5, validation macro-F1 0.2853; test accuracy 28.44%, macro-F1 0.2392, weighted-F1 0.2372, correct 31/109. Training loop 749.3s; test forward inference 62.28s; training peak 2345.9 MiB.

- Guardian B, frozen: selected epoch 2/4, validation macro-F1 0.1006; test accuracy 14.68%, macro-F1 0.0406, weighted-F1 0.0437, correct 16/109. Training loop 0.7s; test forward inference 0.08s; training peak 723.9 MiB.

- Guardian B, partial: selected epoch 5/5, validation macro-F1 0.2365; test accuracy 31.19%, macro-F1 0.2893, weighted-F1 0.2901, correct 34/109. Training loop 446.1s; test forward inference 57.22s; training peak 1132.1 MiB.

- Guardian B, full: selected epoch 5/5, validation macro-F1 0.2971; test accuracy 38.53%, macro-F1 0.3408, weighted-F1 0.3440, correct 42/109. Training loop 812.8s; test forward inference 60.48s; training peak 2168.5 MiB.

- Highest observed macro-F1 across the six approaches for Guardian A: Stylometry + LR (0.7292).

- Highest observed macro-F1 across the six approaches for Guardian B: Stylometry + LR (0.6677).



## Fine-tuning differences



- Guardian A, partial minus frozen: accuracy difference +0.0642; macro-F1 difference +0.0790.

- Guardian A, full minus frozen: accuracy difference +0.1193; macro-F1 difference +0.1303.

- Guardian A, full minus partial: accuracy difference +0.0550; macro-F1 difference +0.0513.

- Guardian B, partial minus frozen: accuracy difference +0.1651; macro-F1 difference +0.2487.

- Guardian B, full minus frozen: accuracy difference +0.2385; macro-F1 difference +0.3002.

- Guardian B, full minus partial: accuracy difference +0.0734; macro-F1 difference +0.0515.



## Training behavior and errors



- Guardian A, frozen: selected-checkpoint train minus validation macro-F1 +0.1236; validation minus test +0.0413.

- Guardian A, partial: selected-checkpoint train minus validation macro-F1 +0.3286; validation minus test +0.1306.

- Guardian A, full: selected-checkpoint train minus validation macro-F1 +0.4071; validation minus test +0.0461.

- Guardian B, frozen: selected-checkpoint train minus validation macro-F1 +0.0652; validation minus test +0.0600.

- Guardian B, partial: selected-checkpoint train minus validation macro-F1 +0.5128; validation minus test -0.0528.

- Guardian B, full: selected-checkpoint train minus validation macro-F1 +0.5270; validation minus test -0.0437.

- Guardian A, frozen: highest author F1 simonhoggart (0.4706); lowest georgemonbiot (0.0000); largest directed confusions: zoewilliams -> catherinebennett: 8; maryriddell -> catherinebennett: 7.

- Guardian A, partial: highest author F1 zoewilliams (0.4000); lowest jonathanfreedland (0.0000); largest directed confusions: georgemonbiot -> willhutton: 7; maryriddell -> catherinebennett: 6.

- Guardian A, full: highest author F1 zoewilliams (0.7059); lowest jonathanfreedland (0.0000); largest directed confusions: georgemonbiot -> willhutton: 8; hugoyoung -> willhutton: 6.

- Guardian B, frozen: highest author F1 jonathanfreedland (0.2687); lowest georgemonbiot (0.0000); largest directed confusions: georgemonbiot -> jonathanfreedland: 7; maryriddell -> catherinebennett: 7.

- Guardian B, partial: highest author F1 simonhoggart (0.6667); lowest royhattersley (0.0000); largest directed confusions: martinkettle -> hugoyoung: 5; maryriddell -> catherinebennett: 5.

- Guardian B, full: highest author F1 simonhoggart (0.8000); lowest maryriddell (0.0000); largest directed confusions: hugoyoung -> willhutton: 7; martinkettle -> hugoyoung: 4.



## Limits and hypotheses



Train/validation gaps may be consistent with overfitting, but small supports, different split composition and training dynamics also affect them. Online training loss includes dropout and within-epoch updates; do not equate it directly with final-model validation loss.

A/B use different test articles and topic allocations, so differences do not establish causal topic dependence. Accuracy may reflect vocabulary, beat, event, editorial or semantic signals rather than author-specific style.

Historical MiniLM Logistic Regression uses training-only standardization and validation-selected regularization. The neural head uses the fixed five-epoch AdamW budget without scaling. Their comparison does not isolate encoder representation quality or prove convergence of the neural optimizer.

Only seed 42 was evaluated. Historical Guardian test results were already observed; these extensions are exploratory, not an untouched confirmatory evaluation. No statistical-robustness claim follows.

Frozen-head runtimes reuse prior verified embeddings and exclude the original encoder inference cost. Partial/full modes retain gradients across all article chunks, increasing memory and compute. No architecture or training setting was revised after observing results.

The corpus contains 284 articles and 13 imbalanced author labels, with only 97 training articles per protocol. The existing dataset-usage caveat remains documented. No Reuters neural run, new seed, hyperparameter search, masking or dataset-size learning curve was executed.
