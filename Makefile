PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff

.PHONY: help verify-spec sim cad renders electronics firmware bom economics docs test test-e2e lint clean

help:
	@echo "TrotroCool-48 Build & Verification Targets:"
	@echo "  make verify-spec   Validate spec/system_params.json via Pydantic SSOT schema"
	@echo "  make sim           Run physics, thermal, airflow & electrical simulations (M2)"
	@echo "  make cad           Build parametric 3D STEP/STL/GLB, DXF & drawings (M3)"
	@echo "  make renders       Generate Blender Cycles photorealistic renders (M3)"
	@echo "  make electronics   Build KiCad 7 PCB/Gerbers, ngspice & harness (M4)"
	@echo "  make firmware      Build & test host SIL + ARM Cortex-M0+ firmware (M4)"
	@echo "  make bom           Validate master multi-SKU BOM & mass/cost rollups (M5)"
	@echo "  make economics     Run Accra unit economics & Ghana tax waiver model (M5)"
	@echo "  make docs          Compile Technical Design Document PDF (M5)"
	@echo "  make test          Run verify-spec + unit test suites (spec + available modules)"
	@echo "  make test-e2e      Run opaque-box E2E test suite in tests/e2e/ (E2E/M6)"
	@echo "  make lint          Run ruff linter across active Python packages"
	@echo "  make clean         Remove Python/test/lint/build scratch caches (keeps .venv & outputs)"

verify-spec:
	$(PYTHON) -m spec.schema

sim: verify-spec
	@if [ -f sim/run_all.py ]; then \
		$(PYTHON) -m sim.run_all; \
	else \
		echo "[stub] sim/run_all.py not yet present (scheduled for Milestone M2)."; \
	fi

cad: verify-spec
	@if [ -f cad/build_all.py ]; then \
		$(PYTHON) -m cad.build_all; \
	else \
		echo "[stub] cad/build_all.py not yet present (scheduled for Milestone M3)."; \
	fi

renders:
	@if [ -f cad/render_all.py ]; then \
		$(PYTHON) -m cad.render_all; \
	else \
		echo "[stub] cad/render_all.py not yet present (scheduled for Milestone M3)."; \
	fi

electronics: verify-spec
	@if [ -f electronics/build_all.py ]; then \
		$(PYTHON) -m electronics.build_all; \
	else \
		echo "[stub] electronics/build_all.py not yet present (scheduled for Milestone M4)."; \
	fi

firmware:
	@if [ -x firmware/build.sh ]; then \
		firmware/build.sh; \
	elif [ -f firmware/CMakeLists.txt ]; then \
		cmake -S firmware -B firmware/build-host && cmake --build firmware/build-host && ctest --test-dir firmware/build-host --output-on-failure; \
	else \
		echo "[stub] firmware/ not yet present (scheduled for Milestone M4)."; \
	fi

bom: verify-spec
	@if [ -f bom/validate_bom.py ]; then \
		$(PYTHON) -m bom.validate_bom; \
	else \
		echo "[stub] bom/validate_bom.py not yet present (scheduled for Milestone M5)."; \
	fi

economics: verify-spec
	@if [ -f economics/model.py ]; then \
		$(PYTHON) -m economics.model; \
	else \
		echo "[stub] economics/model.py not yet present (scheduled for Milestone M5)."; \
	fi

docs: verify-spec
	@if [ -f docs/build_tdd.py ]; then \
		$(PYTHON) -m docs.build_tdd; \
	else \
		echo "[stub] docs/build_tdd.py not yet present (scheduled for Milestone M5)."; \
	fi

test: verify-spec
	@dirs="spec/tests"; \
	for d in sim/tests cad/tests electronics/tests bom/tests economics/tests; do \
		if [ -d "$$d" ]; then dirs="$$dirs $$d"; fi; \
	done; \
	echo "Running pytest on: $$dirs"; \
	$(PYTEST) $$dirs

test-e2e:
	@if [ -d tests/e2e ]; then \
		$(PYTEST) tests/e2e; \
	else \
		echo "[stub] tests/e2e/ not yet present (scheduled for E2E Track)."; \
	fi

lint:
	@dirs="spec"; \
	for d in sim cad electronics bom economics docs; do \
		if [ -d "$$d" ]; then dirs="$$dirs $$d"; fi; \
	done; \
	echo "Running ruff check on: $$dirs"; \
	$(RUFF) check $$dirs

clean:
	find . -path ./.venv -prune -o -path ./web/node_modules -prune -o \
		\( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" -o -name ".mypy_cache" -o -name "*.egg-info" \) \
		-exec rm -rf {} +
	find . -path ./.venv -prune -o -path ./web/node_modules -prune -o \
		\( -name "*.pyc" -o -name "*.pyo" -o -name "*.tmp" \) \
		-exec rm -f {} +
	rm -rf build firmware/build firmware/build-host firmware/build-arm
