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

.PHONY: lowbit
lowbit:
	$(PYTHON) -m quantlab.gguf --audit
	$(PYTHON) -m quantlab.gguf
	$(PYTHON) -m quantlab.gguf --compare Q4_0 Q4_K
	$(PYTHON) -m quantlab.gguf --timing
	$(PYTHON) -m quantlab.exl2
	$(PYTHON) -m quantlab.extreme --escapes 457 458
	$(PYTHON) -m quantlab.extreme --check
