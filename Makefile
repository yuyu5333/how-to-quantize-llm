PYTHON ?= python3
GROUP ?= 4
OUTLIER ?= 8

.PHONY: run report test
run:
	$(PYTHON) -m quantlab --group-size $(GROUP) --outlier $(OUTLIER)

report:
	$(PYTHON) -m quantlab.report

test:
	$(PYTHON) -m unittest discover -s tests -v

.PHONY: formats
formats:
	$(PYTHON) -m quantlab.formats

.PHONY: synthetic
synthetic:
	$(PYTHON) -m quantlab.synthetic

.PHONY: cases
cases:
	$(PYTHON) -m quantlab.cases all --check
