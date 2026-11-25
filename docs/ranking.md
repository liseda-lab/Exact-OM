# Ranking supplied candidates

`exact rank` orders the supplied targets for each query. The same source can occur in several queries with different alternatives. Scoring can reuse a pair across queries, but the ranker preserves every occurrence and every original candidate.

```sh
exact rank fit --candidates train-scored.jsonl --queries train.cands.tsv \
  --config local.yaml --model rank-model.json --confirmed-negatives
exact rank apply --candidates test-scored.jsonl --queries test.cands.tsv \
  --model rank-model.json --output rankings.tsv
```

Use `exact config profile local -o local.yaml` to obtain the linear pairwise selector configuration. The [matching workflow](pipeline.md#ranking) shows how to produce the input evidence. The [decision guide](decisions.md) describes how to add Elephant judgements before fitting and applying the ranker.

## Inputs

- **Queries.** Bio-ML TSV has `SrcEntity` and `TgtCandidates` (a list of target IRIs). TRAIN also has `TgtEntity`, the positive target. Keep original row order. The application reads only the source and the candidate list. JSON queries can instead use `qid`, `source`, `candidates` and, for TRAIN, `gold_target`.
- **Training labels.** Use `--confirmed-negatives` when the other candidates in each TRAIN pool are labelled negatives. Use source-disjoint training and reporting sets. The paper fitted each ranker on all available public training queries with five source-grouped folds. `--fold-membership` accepts an explicit JSON source-to-fold map.
- **Pair evidence.** Supply JSONL or Parquet with unique `Src/Tgt` pairs, effective `S_pair_final` (or `S_final`), channel scores and `selector_evidence_items`. TRAIN needs scored features for every pair, including exact matches. Use `dataset.filter_exact_matches: false` when preparing TRAIN. Preserve the metadata used in fitting.
- **Application anchors.** When application scoring marks hard exact matches, pass `--anchors test-native/anchors.json` to `exact rank apply`, even if the pairs appear in the score table. The sidecar identifies candidates that bypass the ranker and receive score one. The scored pairs and anchors together must cover the original pools exactly.

## Outputs and restart

`rankings.tsv` has columns `SrcEntity` and `TgtCandidates`. The latter contains the plain list of IRIs in best-first order. The companion `.scores.json` records query IDs, scores, utilities and anchors. The `.receipt.json` records hashes and counts. The writer checks query order and verifies that every output list is a permutation of its input.

Repeat the fit with the same inputs to resume completed folds. The model records its training and implementation identities. Choose a new model path when refitting after an implementation or input change. See [Bio-ML evaluation](evaluation.md) for format validation and scoring.
