# LUCID convenience targets.  No `make`?  Run the underlying commands directly.
PY ?= python

.PHONY: test demo eval-lucid eval-random scores figures numbers paper clean

test:
	$(PY) -m pytest -q

demo:
	$(PY) demo/quickstart.py

eval-lucid:        # all 25 public games, curiosity agent (needs ARC_API_KEY)
	$(PY) experiments/run_all.py --agent lucid --budget 300 --workers 1

eval-random:
	$(PY) experiments/run_all.py --agent random --budget 200 --workers 1

scores:
	$(PY) scripts/compute_scores.py

numbers:
	$(PY) scripts/paper_numbers.py

figures:
	$(PY) scripts/make_figures.py

paper:
	cd paper && pdflatex -interaction=nonstopmode lucid.tex && bibtex lucid && \
	  pdflatex -interaction=nonstopmode lucid.tex && \
	  pdflatex -interaction=nonstopmode lucid.tex

clean:
	cd paper && rm -f *.aux *.bbl *.blg *.out *.log
