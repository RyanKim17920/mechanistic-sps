# Golden gates (gates/run.py). Pass the venv explicitly in a checkout without .venv:
#   make check PYTHON=<path to venv>/bin/python
# The freeze-and-retrain gates use a synthetic source checkpoint by default; with the two
# trained source runs under $MSPS_OUT_ROOT/out/, `make check FRZ=real` checks those too.
PYTHON ?= $(firstword $(wildcard .venv/bin/python) python)
FRZ ?= synthetic
GPU ?= 0

.PHONY: check g2 g3 g4 g5 g7 smoke
check:
	$(PYTHON) gates/run.py all --frz-source=$(FRZ)

g2 g3 g4 g5 g7:
	$(PYTHON) gates/run.py $@ --frz-source=$(FRZ)

# A few optimizer steps of scripts/train.py for every model family, only to show that
# training runs: on CPU at reduced width (about a minute), or with GPU=1 on one GPU at the
# paper's model size.
smoke:
	$(PYTHON) scripts/smoke_train.py $(if $(filter 1,$(GPU)),--gpu)
