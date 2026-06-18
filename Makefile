PY := .venv/bin/python
SLATE := data/slates/2026-06-16.yaml

.PHONY: install test opponents probe scout report refresh prediction \
        recursive-run validate-team-context build-features clean tree

install:            ## editable install into .venv
	uv pip install --python .venv -e .

test:               ## run the test suite
	$(PY) -m pytest

opponents:          ## ingest real pool predictions -> standings + opponent priors
	$(PY) -m wcbolao opponents

probe:              ## probe the scout model is available/billable
	$(PY) -m wcbolao probe-model --model opencode-go/kimi-k2.7-code --variant high

scout:              ## run the scout stage graph (MATCH=all or a match_id)
	$(PY) -m wcbolao run --slate $(SLATE) --match $(or $(MATCH),all)

report:             ## full decision report (report.md + ablation + sensitivity)
	$(PY) -m wcbolao report

refresh:            ## update results in the CSV, then re-derive standings + report
	$(PY) -m wcbolao refresh

prediction:         ## turnkey prediction for any match: make prediction MATCH=2026-06-17-POR-DRC
	$(PY) -m wcbolao predict --match $(MATCH)

recursive-run:      ## recursive multi-model scouting: make recursive-run MATCH=2026-06-16-ARG-ALG
	$(PY) -m wcbolao recursive-run --match $(MATCH)

validate-team-context: ## validate the structured team-context dataset (cross-row id resolution)
	$(PY) -m wcbolao validate-team-context

build-features:     ## materialize the JSONL feature store under artifacts/feature_store/
	$(PY) -m wcbolao build-features

clean:              ## remove generated artifacts + caches
	rm -rf artifacts/*.png artifacts/*.csv artifacts/*.txt artifacts/runs/* \
	       .pytest_cache **/__pycache__

tree:               ## show the source layout
	@find src tests data -type f | sort
