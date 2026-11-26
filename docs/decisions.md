# Elephant-1 decisions

EXACT-OM consults Elephant-1 when a source has several plausible matches. The model estimates the probability that two classes are equivalent from their labels and the evidence recorded for that pair. The gate and the model questions can be prepared on CPU. Only inference on new questions requires the GPU runtime.

## Install the GPU runtime

Use a separate Linux CUDA environment for inference. The model authors’ setup targets the `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` image with one NVIDIA GPU. The weights occupy about 18.8 GB before inference buffers. The paper used 32 GB GPUs. In that environment, make the EXACT-OM checkout, runs and cache available at known paths. With the Hugging Face `hf` command installed, run:

```sh
hf download baselabs/elephant-1 --revision b3f8a93462fb1051a9de031e94a7ff380e254072 \
  --local-dir /models/elephant-1
mkdir -p /opt/elephant-runtime
bash /models/elephant-1/setup.sh /opt/elephant-runtime
python -m pip install --no-deps /path/to/Exact-OM
```

Use a fresh, dedicated setup directory. The upstream script checks out and cleans its OneJev source tree before applying the snapshot patch. The [pinned snapshot](https://huggingface.co/baselabs/elephant-1/tree/b3f8a93462fb1051a9de031e94a7ff380e254072) includes the tokenizer, readout head, constraints and setup script. The adapter checks model and runtime files against the [runtime manifest](https://github.com/liseda-lab/Exact-OM/blob/656b683a0b04bce3ab770b1ca280076eb90139f2/exact/decisions/runtime.json). This pins the patched OneJev commit, PyTorch 2.8.0+cu128, Transformers 5.19.0 and the decision readout. `--no-deps` preserves that environment’s serving stack.

## Prepare, run and apply

In the matcher environment, prepare a plan from the native score table and its source list. Use the Elephant environment for the second command. Return to the matcher environment for the third.

```sh
exact decisions prepare --candidates native/pairs.jsonl --sources native/sources.txt \
  --output decisions --policy global
exact decisions run --plan decisions/plan.json --cache elephant.sqlite --model-dir /models/elephant-1
exact decisions apply --candidates native/pairs.jsonl --plan decisions/plan.json \
  --cache elephant.sqlite --output scored.jsonl --beta 0.8
```

The cache commits one answer at a time. Restart the same `run` command after an interruption, or use `--cache-only` in place of `--model-dir` to require every response to be present. Each entry identifies the prompt, model and runtime. Applying the plan preserves `S_base` for pairs without a decision. For a routed pair with uncertainty `U`:

```text
w = clip(0.8 × U, 0, 1)
S_pair_final = (1 − w) × S_base + w × P(equivalent)
```

`status.json` records new model calls. The applied rows distinguish cache reuse, attempted calls and effective score contributions. Generated descriptions in [Exact Explain](local-tool.md#optional-generated-descriptions) are a separate feature.

## Routing and exact matches

Ambiguity is one minus the clipped gap between the two highest base scores. A source with one candidate uses zero as its second score. An empty source has zero ambiguity. At a 20% budget the gate admits `ceil(0.20 × number of eligible sources)`, breaking ties by source IRI. It selects up to five candidates per admitted source by descending base score, then target IRI.

| Profile | Sources consulted | Exact matches | Input evidence |
| --- | --- | --- | --- |
| `global` | Most ambiguous 20% of scoped sources | Ordinary scored candidates | Structured pair evidence |
| `global-original` | Most ambiguous 20% of original sources | Count as score one in the gap and bypass the model | Structured pair evidence |
| `local-train` | All training sources | Count as score one in the gap and bypass the model when marked | Pair brief |
| `local-application` | Most ambiguous 20% of query sources | Count as score one in the gap and bypass the model when marked | Pair brief |

For the last three profiles, `--anchors` accepts the native anchor JSON. An anchor has unique `Src` and `Tgt` and a `Score` or `S_final` of one. Scored rows can also carry `exact_anchor: true`. The `original_exact_anchor` field used in corrected full alignment is an input feature. Use `global-original` only when the original pre-filter rows and source universe are available.

## Candidate input

For custom producers, write UTF-8 JSONL with one row per `(Src, Tgt)`, grouped by source, with finite `S_base` and `U`. List **all eligible source IRIs** in a separate text file, one per line, including sources without a candidate. Requested rows need `selected_labels` and either `llm_structured_evidence_packet` (full alignment) or `llm_evidence_packet` (ranking). The native scorer supplies these fields. An existing `decision_request` also works when its identities and payload hash match. Use the original candidate stream when applying a plan.
