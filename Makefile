.PHONY: setup build serve check evaluate verify

PYTHON = .venv/bin/python

setup: $(PYTHON)
	uv pip install --python $(PYTHON) -r requirements.txt
	pnpm --dir frontend install --frozen-lockfile

$(PYTHON):
	uv venv --python '>=3.12' .venv

build:
	$(PYTHON) -m backend build
	pnpm --dir frontend build

serve:
	$(PYTHON) -m backend serve

check:
	$(PYTHON) -m unittest -v backend.test_research
	pnpm --dir frontend lint
	pnpm --dir frontend build

evaluate:
	$(PYTHON) -m backend evaluate

verify:
	$(PYTHON) -m backend verify
