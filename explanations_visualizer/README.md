# Exact Explain frontend

The local app serves **Compare** (`/`), **Browse** (`/browse/`) and **Library** (`/library/`) from the same origin as its Python API. For installation, bundle preparation and everyday use, see the [Exact Explain guide](../docs/local-tool.md).

## Develop locally

Install the Python server with `python -m pip install -e '.[viz]'` from the repository root. With Node.js 24 and npm available, run `python scripts/build_frontend.py` once. Start `exact-inspect serve --package PATH` using a prepared package. In a second terminal, from this directory:

```sh
npm ci
npm run dev
```

The development server proxies `/api` to `http://127.0.0.1:8000`. Set `EXACT_DEV_BACKEND` to use another backend. To rebuild the pages distributed with Python, run `python scripts/build_frontend.py` from the repository root. Use `--skip-install` when dependencies already match the lockfile.

## Tests

```sh
npm run typecheck
npm run test:unit
npx playwright install chromium
npm run test:e2e
```

Browser tests use a temporary local library, ontology fixtures and a loopback service. Build the frontend first and install the Python `viz` and test dependencies. `EXACT_UI_PYTHON` selects the Python executable, `EXACT_UI_PORT` selects the service port (default 19818), and `EXACT_UI_BROWSER=chrome` selects an installed Chrome.

To test the importer with a complete staged run, execute the following from the repository root:

```sh
python -m pytest -q tests/inspect_staged_pipeline_test.py --basetemp /tmp/exact-staged-check
```

The fixture uses a small encoder and cached test decisions to produce one full alignment and one ranking. Its `staged_pipeline_paths.json` identifies the exported bundles. For each bundle, run `EXACT_UI_STAGED_ARCHIVE=/absolute/path/to/export.zip npm run test:e2e` from this directory.
