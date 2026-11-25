# Matching workflow

Full alignment and ranking share an evidence scorer. They differ in where candidates come from and how the final decision is made. The examples below use the current directory for one ontology pair. Run the commands in the matcher environment unless a step specifies the Elephant environment. The scoring examples use an NVIDIA GPU. For CPU scoring, replace `--device cuda:0` with `--device cpu` or omit the flag. Both tasks can use native evidence alone.

## Full alignment

Use two RDF/XML ontologies and the IRI prefixes of the named classes each ontology owns. The following prefixes are for NCIT as source and DOID as target. For another pair, substitute its prefixes and ontology files. `train.tsv` and `valid.tsv` are disjoint sets of known positive equivalences. Only model fitting reads them.

```sh
exact config profile native -o native.yaml
exact score -s source.owl -t target.owl -y native.yaml -o native \
  --mode global --source-prefix 'http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#' \
  --target-prefix 'http://purl.obolibrary.org/obo/DOID_' --device cuda:0
```

The native profile retrieves up to 20 candidates per source using lexical and embedding similarity, then scores their labels and surrounding ontology evidence. Imported classes can supply context. Only eligible classes owned by the two ontologies can appear in the alignment. The scorer writes one row per surviving pair to `native/pairs.jsonl` and the eligible source IRIs to `native/sources.txt`.

Prepare the ambiguous pairs in the matcher environment. Run the second command in the [Elephant GPU environment](decisions.md#install-the-gpu-runtime), then return to the matcher environment for the third command. Both environments must see the same working directory.

```sh
exact decisions prepare --candidates native/pairs.jsonl --sources native/sources.txt \
  --output decisions --policy global
exact decisions run --plan decisions/plan.json --cache elephant.sqlite --model-dir /models/elephant-1
exact decisions apply --candidates native/pairs.jsonl --plan decisions/plan.json \
  --cache elephant.sqlite --output scored.jsonl
```

Fit the acceptance model and select a one-to-one alignment. The output includes `alignment/mappings.csv` and Alignment API RDF in `alignment/alignment.rdf`. To train a system using native evidence alone, use `native/pairs.jsonl` as the input to **both** acceptance commands.

```sh
exact acceptance fit --candidates scored.jsonl --train train.tsv --valid valid.tsv --output acceptance
exact acceptance apply --candidates scored.jsonl --model acceptance --policy partial --output alignment
```

The [acceptance guide](acceptance.md) describes what the two operating policies optimise, how extraction resolves competing targets and how to apply an existing fitted model.

## Ranking

Provide a training file with gold targets and an application file with candidate lists. The scorer calculates evidence once per distinct pair. The ranker restores the original queries, including separate occurrences of the same source.

```sh
exact config profile local -o local.yaml
exact score -s source.owl -t target.owl -y local.yaml -o train-native \
  --mode local --candidates train.cands.tsv --device cuda:0
exact score -s source.owl -t target.owl -y local.yaml -o test-native \
  --mode local --candidates test.cands.tsv --device cuda:0
```

The following commands produce native-evidence rankings on a dataset where the remaining training candidates are confirmed negatives. To use Elephant-assisted rankings, prepare one [decision plan](decisions.md#prepare-run-and-apply) per split. Use `--policy local-train` with `train-native` and `--policy local-application` with `test-native`. Apply each plan to the corresponding native rows, then pass those two scored files to the ranker in place of the native inputs.

```sh
exact rank fit --candidates train-native/pairs.jsonl --queries train.cands.tsv \
  --config local.yaml --model rank-model.json --confirmed-negatives
exact rank apply --candidates test-native/pairs.jsonl --queries test.cands.tsv \
  --model rank-model.json --output rankings.tsv
```

`rankings.tsv` contains every supplied candidate in best-first order. There is no acceptance threshold in this task. See the [ranking guide](ranking.md) for scored sidecars and exact-match handling.

## Inspect and reuse a run

[Prepare a browser bundle](local-tool.md#open-a-staged-run) to inspect a selected mapping or a ranked candidate in Exact Explain. To resume scoring or reuse evidence with another selection model, keep the [stage files and checkpoints](runs.md). The `exact align` command also supports configurable property, individual and CSV knowledge-graph matching through the [input adapters](configuration.md).
