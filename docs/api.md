# Python API

`AlignmentRunner` exposes the configurable `exact align` workflow to Python applications. After generating the [small example project](installation.md#try-a-small-alignment), run:

```python
from exact import AlignmentRunner

runner = AlignmentRunner(
    source_ontology_file="demo/mini_src.owl",
    target_ontology_file="demo/mini_tgt.owl",
    candidates_file="demo/mini_test.cands.tsv",
    config_file="demo/config.yaml",
    output_dir="runs/python-demo",
)
runner.run()
```

Use `help(AlignmentRunner)` for adapter options, output formats, device selection and evaluation inputs. An application can read the saved alignment or export its evidence with `exact run export`. For jobs that fit the staged acceptance or ranking models, use the [matching commands](pipeline.md). Their on-disk inputs, model bundles and checkpoints allow separate processes to share a run.
