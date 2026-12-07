.PHONY: setup build serve reader check evaluate verify

PYTHON = .venv/bin/python

setup: $(PYTHON)
	uv pip install --python $(PYTHON) --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
	uv pip install --python $(PYTHON) -e '.[linguistics,tools]'
	pnpm --dir frontend install --frozen-lockfile

$(PYTHON):
	uv venv --python '>=3.12' .venv

build:
	$(PYTHON) -m sutra build
	pnpm --dir frontend build

serve:
	$(PYTHON) -m sutra serve

reader:
	with-cred -- $(PYTHON) -m api.local

check:
	$(PYTHON) -m unittest discover -s src -p 'test_*.py' -t src
	$(PYTHON) -m unittest discover -s api -p 'test_*.py' -t .
	pnpm --dir frontend lint
	pnpm --dir frontend build

evaluate:
	$(PYTHON) -m sutra evaluate

verify:
	$(PYTHON) -m sutra verify
