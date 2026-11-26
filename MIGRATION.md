# Migrating from Exact v1

Existing `exact align` commands and `AlignmentRunner` applications can continue to use the configurable matching pipeline. The legacy `exact -s ... -t ... -o ...` invocation also dispatches to alignment. Shell scripts can use the process exit status to detect success.

1. Convert an unversioned configuration with `exact config migrate old.yaml -o v2.yaml` and review the report.
2. Run the converted configuration with `exact align` and a fresh output directory. Native OWL input no longer requires a JVM. Legacy JVM options are accepted with a warning.
3. Use `exact run info` to inspect the result, or [open it in Exact Explain](docs/local-tool.md). The viewer uses the saved run and the ontology versions that produced it.

To adopt the staged matcher, begin with the bundled `native` or `local` profile and follow the [matching workflow](docs/pipeline.md). Train the selection model on the relevant task. Older fitted models have their own feature and implementation requirements. See [importing a fitted model](docs/acceptance.md#apply-a-previously-fitted-model) for supported formats.
