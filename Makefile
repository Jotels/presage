# PRESAGE developer workflow.
#
# Every target here works identically on macOS, on a normal Linux machine,
# on a remote login node opened through VS Code Remote-SSH, and on a GitHub
# Actions runner. Nothing in this file loads UMA, needs a GPU, contacts
# Hugging Face, or submits a Slurm job.
#
# NO VIRTUALENV ACTIVATION IS REQUIRED. Every project command runs through
# `uv run`, which resolves the project environment from uv.lock itself.
#
# Deliberately plain: no GNU-make-only features, so macOS's bundled make
# (3.81) and GNU make behave the same way.

UV ?= uv
PYTHON ?= python3

.PHONY: help setup doctor review lint typecheck test clean-review unhide-pth

help:
	@echo "PRESAGE developer targets"
	@echo "========================="
	@echo "  make setup       Create/update the environment from uv.lock (frozen)."
	@echo "  make doctor      Diagnose this checkout and machine. No UMA/GPU/network."
	@echo "  make review      Full pre-review workflow; writes .review/review.{json,txt}."
	@echo "  make lint        Ruff check + ruff format --check."
	@echo "  make typecheck   mypy src."
	@echo "  make test        Test suite (the opt-in UMA integration is excluded)."
	@echo "  make clean-review  Remove the .review/ report directory."
	@echo ""
	@echo "Before asking for code review, run: make review"

# The lockfile is authoritative. --frozen refuses to silently re-resolve or
# rewrite uv.lock, so an environment built here matches the one CI and the
# cluster build from the same commit.
setup:
	$(UV) sync --frozen
	@$(MAKE) --no-print-directory unhide-pth

# macOS only, and a no-op everywhere else.
#
# On affected macOS setups, .pth files created during `uv sync` can carry
# the UF_HIDDEN file flag, and CPython's site.addpackage SKIPS hidden .pth
# files. When that happens the result is an editable install that exists
# on disk but silently does not import: `uv sync` succeeds, then `import
# presage` raises ModuleNotFoundError. Clearing the flag after a sync costs
# nothing and keeps `make review` working on an affected Mac.
unhide-pth:
	@if [ "`uname -s`" = "Darwin" ] && command -v chflags > /dev/null 2>&1; then \
		chflags nohidden .venv/lib/python*/site-packages/*.pth 2> /dev/null || true; \
	fi

# Deliberately NOT run through `uv run`: doctor must stay useful on a fresh
# checkout where the environment does not exist yet, so it is a stdlib-only
# script run by whatever python3 the machine already has.
doctor:
	$(PYTHON) scripts/doctor.py

review: setup
	$(UV) run --frozen python scripts/review.py

# `make lint`, `make typecheck` and `make test` are conveniences for a tight
# edit loop. They are NOT a second review recipe: `make review` runs these
# same commands plus the campaign, Slurm and git-hygiene checks, and it is
# the single entrypoint CI uses.
lint:
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

typecheck:
	$(UV) run --frozen mypy src

test:
	$(UV) run --frozen pytest -m "not uma_integration"

clean-review:
	rm -rf .review
