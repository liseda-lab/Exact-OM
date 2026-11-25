# Exact Explain

Exact Explain opens a saved alignment or ranking in a local browser. **Compare** shows a source, its candidate targets and the evidence behind their scores. **Browse** follows classes through the ontology hierarchy. **Library** imports and manages portable inspection bundles. The [hosted demo](https://exact-explain.lasige.di.fc.ul.pt/) offers prepared examples. Use the local app to open your own data.

## Install Exact Explain

Use Python 3.11 or 3.12 on Linux or macOS, or in WSL2 on Windows. From the [source checkout](installation.md), activate the Python environment, install Node.js 24 with npm, then run:

```sh
python -m pip install -e '.[viz]'
python scripts/build_frontend.py
exact-inspect serve
```

From a wheel containing the built interface, install the `viz` extra and start the same server. Node.js is only required to build the frontend from source:

```sh
python -m pip install './exact_om-2.0.0-py3-none-any.whl[viz]'
exact-inspect serve
```

Open **http://127.0.0.1:8000/**. If you already have an inspection ZIP, open **Library**, select the archive, inspect its details and import it. Open the imported bundle to start comparing classes. The server listens on loopback by default. Use **Ctrl+C** to stop it, or `--port 8001` to choose a different port. Viewing a prepared bundle uses local files and needs no API key or GPU.

## Open the example alignment

Run the [small alignment example](installation.md#try-a-small-alignment) first. Stop the empty viewer if it is running, then execute the following commands from the same directory. The first indexes the two ontologies and their saved alignment. It prints the package path as JSON. The next commands read that path and open the prepared bundle.

```sh
exact-inspect prepare --source-ontology demo/mini_src.owl \
  --target-ontology demo/mini_tgt.owl --run-dir runs/demo \
  --output prepared/demo > demo-package.json
PACKAGE=$(python -c 'import json; print(json.load(open("demo-package.json"))["package"])')
exact-inspect serve --package "$PACKAGE"
```

For your own `exact align` run, substitute its two original ontology files, the run directory containing `run_manifest.json` and a fresh output path. Omit `--run-dir` to browse the two ontologies by themselves. Preparation builds searchable indexes once and reuses completed stages when the inputs match.

## Inspect a mapping

1. In **Compare**, choose a source class and select a candidate. For ranked runs, repeated queries for the same source appear as separate entries.
2. Read the two classes’ labels and descriptions, then open **Evidence** to inspect the selected ontology facts or their graph. Follow a fact back to its original axiom. Descriptions appear when the bundle contains them.
3. Use **Decision trace** and **Scores** to see the saved alignment membership or candidate rank and the pair evidence behind it. A query score represents that candidate’s position within its query. Missing evidence means the producer retained no facts for that view.
4. Use **Browse** to search either ontology and follow a class’s parents or children. A bundle with prepared inferred hierarchy information can offer more than one hierarchy view. Theme and text size are available in the header.

## Open a staged run

For the output of the [full-alignment workflow](pipeline.md#full-alignment), prepare the final decisions and native evidence together:

```sh
exact-inspect prepare --source-ontology source.owl --target-ontology target.owl \
  --native-dir native --scored-pairs scored.jsonl --decision-plan decisions/plan.json \
  --acceptance-dir alignment --model-manifest acceptance/model.json --output prepared/global
```

For a native-evidence-only run, omit both `--scored-pairs` and `--decision-plan`. To inspect candidates before acceptance, also omit `--acceptance-dir` and `--model-manifest`. If using a retained selector, pass its `retained.json` manifest.

For the native-evidence [ranking workflow](pipeline.md#ranking), use the application queries and the same model manifest passed to `exact rank apply`:

```sh
exact-inspect prepare --source-ontology source.owl --target-ontology target.owl \
  --native-dir test-native --rankings rankings.tsv --queries test.cands.tsv \
  --model-manifest rank-model.json --output prepared/ranking
```

If the ranking used Elephant, add `--scored-pairs test-scored.jsonl --decision-plan test-decisions/plan.json`. Open the package path printed by either preparation command with `exact-inspect serve --package PATH`.

Keep the following inputs together until preparation finishes:

| Stage | Required files |
| --- | --- |
| Native scoring | `identity.json`, `complete.json` and all outputs listed there, including pair evidence, source list and anchors |
| Applied decisions | Scored JSONL and its `.receipt.json`, plus `plan.json` and adjacent `requests.jsonl` |
| Acceptance | `completion.json`, `mappings.csv`, `alignment.rdf` and the matching model JSON manifest |
| Ranking | Ordered TSV, adjacent `.scores.json` and `.receipt.json`, original query file and model JSON |

Preparation checks the source and target identities and links the final selections to their evidence. A completed bundle contains the data needed by the viewer. It can be opened without the fitted weights, decision cache or source run.

## Share a bundle

With the package path from preparation, export a ZIP:

```sh
exact-inspect export --package "$PACKAGE" --output alignment-inspection.zip
```

Another installation can import `alignment-inspection.zip` in **Library**. A bundle includes ontology content, so redistribution is subject to the ontology licenses. Library imports are stored under `~/.exact-explain/library` by default. Select a different directory with `exact-inspect serve --library-dir PATH`. Review decisions and display preferences are stored in the current browser.

## Ontology imports

To include imported ontologies, map the import IRIs to local files in a JSON template. Paths are relative to the template. For example:

```json
{
  "design_revision": "example/1",
  "ontologies": [
    {
      "name": "Source",
      "root": {"path": "source.owl"},
      "scope": "closure",
      "imports": {"https://example.org/shared": {"path": "shared.owl"}}
    },
    {"name": "Target", "root": {"path": "target.owl"}}
  ],
  "run": {
    "binding": {"path": "run/run_manifest.json"},
    "source_ontology": "Source",
    "target_ontology": "Target"
  }
}
```

Run `exact-inspect prepare --template inputs.json --output prepared/example`. This uses the specified files for imports.

## Optional generated descriptions

To generate text during preparation, set template `profile` to an object with `name` and an OpenRouter `model` ID. List entities under `entities` with `id`, `ontology` (a name from the template), `iri` and `kind`. Optional `pairs` refer to entity IDs under `source` and `target`. Set `OPENROUTER_API_KEY` in the preparation environment. Enabling this option sends selected evidence to the provider and may incur charges. See the preparation report for the generation outcome. Serving the bundle reads the saved descriptions.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Frontend export missing | Run `python scripts/build_frontend.py` from the source root, or install a wheel that includes the pages. |
| Ontology or receipt mismatch | Use the ontology versions, model manifest and stage files from the same run. |
| Missing description, trace event or inferred hierarchy | Check what the run or prepared bundle contains. Use Browse for the available ontology context. |
| Archive rejected | Export the ZIP from the original prepared package. Library accepts inspection bundles with a valid manifest and checksums. |
