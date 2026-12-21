.PHONY: install extract tables analysis website all validate regulation-prepare registers

PY ?= uv run python

install:
	uv sync

## Stage 1: raw responses -> markdown -> JSON (calls the OpenAI API; key in .env)
extract:
	$(PY) 1_extraction/extract.py

## Stage 2: JSON + curated inputs -> organisation and product tables
tables:
	PYTHON="$(PY)" ./run_all.sh tables

## Stage 3: profiles, adoption index, figures, tables, manuscript numbers
analysis:
	PYTHON="$(PY)" ./run_all.sh analysis

## Interactive website, written to docs/
website:
	PYTHON="$(PY)" ./run_all.sh website

all:
	PYTHON="$(PY)" ./run_all.sh all

## Extraction accuracy against the hand extractions
validate:
	$(PY) 1_extraction/validation/score_manual.py

## Curation steps that produced the hand-checked inputs in 2_tables/inputs.
## `regulation-prepare` adds blank rows for new commercial products
## (see 2_tables/guides); `regulation.py check` runs as part of `make tables`.
regulation-prepare:
	$(PY) 2_tables/regulation.py prepare

registers:
	$(PY) 2_tables/fetch_hari_registers.py
