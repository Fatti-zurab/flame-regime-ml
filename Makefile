PY := .venv/bin/python

.PHONY: all setup validate test experiments figures report slides artifact notebooks clean

all: validate test experiments figures report slides artifact

setup:
	uv venv .venv
	uv pip install --python $(PY) -r requirements.txt

validate:
	$(PY) src/validate_dataset.py

test:
	$(PY) -m pytest tests -q

experiments:
	$(PY) src/run_experiments.py

fast:
	$(PY) src/run_experiments.py --fast

figures:
	$(PY) src/make_figures.py

report:
	$(PY) src/make_report.py

slides:
	$(PY) src/make_slides.py

artifact:
	$(PY) src/make_artifact.py

notebooks:
	$(PY) src/make_notebooks.py

clean:
	rm -rf results/tables/* results/figures/* report/report.md report/slides.pptx report/artifact.html

zip:
	$(PY) src/make_package.py
