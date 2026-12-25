# Contributing

Thanks for taking a look. This is a course project, but issues and pull requests are welcome.

## Set up
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
make run      # rebuilds models, figures, tables and reports/results.json (~6 min)
make test     # unit tests (synthetic data, no download needed)
make lint     # ruff
```

## Ground rules
- **Keep it leak-free.** Every split and CV loop must group near-duplicate customers (`StratifiedGroupKFold`).
  Any preprocessing goes inside the scikit-learn `Pipeline`, never on the full data.
- **Numbers come from code.** Don't type a metric into the report or a deck by hand; put it in `reports/results.json`
  through the pipeline and read it from there.
- **Settings live in `config/config.yaml`**, including the money assumptions and the exchange rate.
- **Sensitive attributes** (gender, marital status) are for the fairness audit only, never model inputs.
- **No secrets in the repo.** The GenAI feature reads `ANTHROPIC_API_KEY` from the environment.
- Add or update a test in `tests/` for any change to `src/` or `app/`, and make sure CI is green.

## Pull requests
1. Branch from `main`, keep the change focused, and describe what changed and why.
2. Run `make lint test` before pushing.
3. Add a line to `CHANGELOG.md` under an "Unreleased" heading.

## Data licenses
The main dataset is CC BY-NC-SA 4.0 (`data/raw/LICENSE.md`): non-commercial use only, credit the author.
The Shopee Code League files are not redistributed; download them with `make shopee`.
