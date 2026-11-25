# Evaluating an alignment or ranking

For a new dataset, fit models on training data and use a separate labelled validation set to compare configurations. Pick the evaluator that accepts the format written by the matcher.

## Score a saved alignment

Use the built-in evaluator with a scored CSV or TSV and a reference containing the corresponding source and target IRIs. For the output of the [full-alignment workflow](pipeline.md#full-alignment), pass the exported mapping table:

```sh
exact eval -a alignment/mappings.csv -f reference.tsv -o evaluation -e
```

`-e` returns a failure if the backend raises an error. `exact-eval` and `bioml-eval` are aliases of this CLI. The optional `bioml-eval` package extra adds the `bioml` backend. Use `exact eval --help` for backend-specific inputs, including the ontology files used by coherence evaluation.

## Bio-ML format checks and public validation

The full-alignment exporter writes Alignment API RDF. The Bio-ML ranker writes a TSV with one list of target IRIs per query. Use the [Bio-ML scoring kit](https://github.com/liseda-lab/OAEI-Bio-ML) to validate these submission formats and score rankings where the gold target is public. From the matching run directory:

```sh
git clone https://github.com/liseda-lab/OAEI-Bio-ML.git
KIT=OAEI-Bio-ML/scoring_kit
python3 "$KIT/validate_global.py" alignment/alignment.rdf
python3 "$KIT/validate_ranking.py" valid.cands.tsv valid-rankings.tsv
python3 "$KIT/score_local.py" valid-rankings.tsv valid.cands.tsv
```

Here `valid.cands.tsv` is the original gold-bearing validation pool and `valid-rankings.tsv` is the output of `exact rank apply` on that pool. Preserve its row order and all candidates. Validation of an RDF file checks its structure. Measuring alignment quality also requires a reference. The [organisers’ quickstart](https://bio-ml.oaei-ml.org/quickstart/) describes the available data and the organiser-side TEST evaluation.

## Interpreting the metrics

**Full alignment.** A partial reference establishes some correct correspondences and leaves other classes unassessed. For the repaired Bio-ML test reference, exact TRAIN and VALID pairs and predictions equal to flagged pairs are excluded. Partial precision counts a remaining prediction in its denominator when its **source or target** occurs in the evaluated positive reference. Recall is the fraction of those reference correspondences recovered. Partial F1 is their harmonic mean. The `partial` and `full` flags on `exact acceptance apply` select fitted operating policies. The evaluator determines which metrics are calculated for their output.

**Ranking.** A query whose gold target occurs at rank `r` contributes `1/r` to mean reciprocal rank. Hits@k is the fraction of queries whose gold target occurs among the first `k` candidates. Bio-ML reports macro scores by averaging the three ontology-pair scores with equal weight. The [benchmark results](https://bio-ml.oaei-ml.org/results/) identify the task and scoring protocol for each comparison.
