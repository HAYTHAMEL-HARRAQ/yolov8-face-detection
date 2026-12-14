.PHONY: install install-torch test serve bench evaluate samples docker

install:          ## runtime + test dependencies
	pip install -r requirements-dev.txt && pip install -e .

install-torch:    ## adds Ultralytics for the torch backend, export and evaluation
	pip install -r requirements-torch.txt

test:
	python -m pytest -q

serve:
	python -m facedet serve

bench:
	python scripts/benchmark.py

evaluate:         ## needs WIDER FACE under $(WIDER)
	python scripts/eval_widerface.py --root $(WIDER) --min-size 10

samples:
	python scripts/make_samples.py

docker:
	docker build -t facedet . && docker run --rm -p 8000:8000 facedet
