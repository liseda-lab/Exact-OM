# Contributing to EXACT-OM

Use Python 3.11 or 3.12 and Node.js 24 for a development environment that includes the matcher and Exact Explain. From the repository root:

```sh
python -m pip install -e '.[dev,docs,reasoning,viz]'
python scripts/build_frontend.py
```

## Run the checks

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -q \
  -m 'not requires_data and not slow and not requires_llm and not requires_cuda and not requires_openrouter'
ruff check exact exact_inspect scripts
mkdocs build --strict
npm --prefix explanations_visualizer run test:unit
python -m build
python -m twine check dist/*
python scripts/check_distribution.py dist
```

Test the wheel and source distribution in fresh environments outside the checkout. Use `python scripts/smoke_installed.py --help` for the installed-command checks and `scripts/smoke_inspect_installed.py` for the packaged frontend and API. The [frontend development guide](explanations_visualizer/README.md) covers browser and importer tests.

For changes to scoring, feature order, precision, candidate membership, tie rules or acceptance, test the effect on the actual output. Preserve the separation between public training data and reporting splits and record changes to model or artifact identities. Keep private data, generated research outputs and credentials out of contributions.

## Build a distribution

Build the frontend before creating the wheel or source distribution. The build includes the Compare, Browse and Library pages under `exact_inspect/static`. Workflow templates in `scripts/workflows/` cover CI, documentation and release builds. Distribution checks verify the packaged files before publication.
