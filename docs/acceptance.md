# Selecting a full alignment

The acceptance model scores each candidate in relation to the other candidates for both endpoints. Extraction resolves competing claims on a target, producing a one-to-one alignment. Run acceptance on the **complete candidate graph for one ontology pair**. Splitting the graph changes both relative features and conflicts.

```sh
exact acceptance fit --candidates scored.jsonl --train train.tsv \
  --valid valid.tsv --output acceptance --threads 4
exact acceptance apply --candidates scored.jsonl --model acceptance \
  --policy partial --output alignment --threads 4
```

The output directory contains `mappings.csv`, `alignment.rdf` and `completion.json`. The RDF is read back to check that it contains the selected pairs.

## Training data and features

Use a scored CSV, TSV, JSONL or Parquet table. The native [matching workflow](pipeline.md#full-alignment) produces the required fields. Preserve input row order to break tied feature ranks. The reader keeps the compact scored table and its 33-feature matrix in memory.

Each pair has unique identifiers `Src` and `Tgt` and the following numeric inputs:

```text
S_base S_pair_final U s_label S_struct s_hier s_sim s_diff s_attr
cand_sim cand_sim_prob cand_share_log_ratio repair_distinctive
original_exact_anchor src_obj_ic_mean tgt_obj_ic_mean
src_hier_total_count tgt_hier_total_count src_obj_count tgt_obj_count
src_attr_count tgt_attr_count
```

`S_pair_final` includes any applied Elephant contribution. `repair_distinctive` measures evidence that distinguishes candidates for a source. `original_exact_anchor` identifies an original exact match. Both are features. Candidate scope and relative retrieval features must already reflect the eligible ontology endpoints.

Reference tables accept `Src/Tgt`, `SrcEntity/TgtEntity` or `source/target`. Supply one-to-one positive TRAIN pairs and, optionally, VALID pairs with disjoint source and target endpoints. The default classifier uses histogram gradient boosting with 80 iterations, seven leaves, depth three, learning rate 0.08 and L2 regularization 1. `--family logistic` selects logistic regression. Fold fitting excludes edges touching held-out training sources or their targets. Known-source alternatives and strong reverse contenders supply reference-relative negatives. Unlabelled background receives a weak weight of 0.02, adjusted for sampling. A missed training positive remains in the threshold-recall denominator.

## Thresholds and extraction

The fit chooses thresholds from TRAIN out-of-fold scores. The `partial` objective judges predictions that touch a covered endpoint. The `full` objective also estimates error in the unlabelled background. VALID can select an extraction method for the partial policy. Either policy generates a full-alignment RDF. See [evaluation](evaluation.md) for scoring the output.

| Method | Selection rule |
| --- | --- |
| `greedy` | Traverse edges by descending score. Try an alternative if a target is already taken. |
| `winner` | Consider only the best candidate for a source. A source that loses a target conflict stays unmatched. |
| `assignment` | Maximise total log-odds benefit over threshold using up to five alternatives per source and an unmatched option. |

## Apply a previously fitted model

Import a trusted `(scaler, estimator)` joblib tuple with the expected 33 features, training scikit-learn version, and the threshold and extraction method from its fit record:

```sh
exact acceptance import-model --model frozen-edge-model.joblib --trusted-model \
  --threshold 0.10 --mode assignment --policy partial --output frozen-acceptance
exact acceptance apply --candidates scored.jsonl --model frozen-acceptance \
  --policy partial --output alignment
```

Joblib deserialization can execute code. Only import models from a trusted source. Keep the manifest with the model. For an older calibrated rank/winner selector, use `exact acceptance import-retained --head selector.json --temperature VALUE --output retained` with its recorded temperature, followed by `exact acceptance apply-retained --candidates scored.jsonl --model retained --output alignment`. This compatibility command applies the original numeric head.

Fitting checkpoints each completed fold. Reuse the same command and files to resume, or choose a new output directory after changing the inputs or settings.
