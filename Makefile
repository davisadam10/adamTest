VENV        := .venv
PYTHON      := $(VENV)/bin/python
PIP         := $(VENV)/bin/pip
PYTEST      := $(VENV)/bin/pytest
OCIO_SRC    := vendor/ocio
OCIO_BUILD  := vendor/ocio/build
OCIO_PREFIX := $(abspath $(VENV))
NPROC       := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: all venv ocio-build install test clean help

all: install

## Create the Python virtual environment
$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

## Build OpenColorIO from the local submodule and install Python bindings into .venv
ocio-build: $(VENV)
	@echo "==> Configuring OCIO cmake..."
	cmake -S $(OCIO_SRC) -B $(OCIO_BUILD) \
	  -DCMAKE_INSTALL_PREFIX=$(OCIO_PREFIX) \
	  -DOCIO_BUILD_PYTHON=ON \
	  -DOCIO_PYTHON_VERSION=3 \
	  -DOCIO_BUILD_TESTS=OFF \
	  -DOCIO_BUILD_APPS=OFF \
	  -DOCIO_BUILD_DOCS=OFF \
	  -DCMAKE_BUILD_TYPE=Release
	@echo "==> Building OCIO ($(NPROC) jobs)..."
	cmake --build $(OCIO_BUILD) --parallel $(NPROC)
	@echo "==> Installing OCIO to $(OCIO_PREFIX)..."
	cmake --install $(OCIO_BUILD)

## Install ocio_tensor (and dev deps) into .venv, building against local OCIO
install: $(VENV)
	$(PIP) install -e ".[dev]"

## Install including OCIO build (full setup from scratch)
install-with-ocio: ocio-build install

## Run the full test suite
test:
	$(PYTEST) tests/ -v

## Run only the parity tests (no GPU required)
test-parity:
	$(PYTEST) tests/test_analytical_ops.py tests/test_lut_ops.py -v

## Run gradient correctness tests
test-gradients:
	$(PYTEST) tests/test_gradients.py -v

## Run performance benchmarks
bench:
	$(PYTEST) tests/test_benchmarks.py --benchmark-json=bench.json -v
	@echo "Benchmark results written to bench.json"

## Remove build artifacts and venv
clean:
	rm -rf $(VENV) $(OCIO_BUILD) dist/ build/ *.egg-info
	find . -name "__pycache__" -not -path "./vendor/*" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -not -path "./vendor/*" -delete 2>/dev/null || true

help:
	@grep -E '^##' Makefile | sed 's/^## //'
