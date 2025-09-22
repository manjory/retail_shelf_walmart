.PHONY: venv deps data-sample data-sku run docker-build docker-run k8-deploy k8-teardown

VENV = .venv

venv:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip

deps: venv
	$(VENV)/bin/pip install -r requirements.txt

data-sample:
	python3 src/data_prep.py --create-sample

data-sku:
	python3 src/data_prep.py --download-sku110k

run:
	python3 src/app.py

docker-build:
	docker build -t shelf-caption:latest .

docker-run:
	docker run --rm -p 5000:5000 shelf-caption:latest

k8-deploy:
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/configmap.yaml -n shelf
	kubectl apply -f k8s/pvc.yaml -n shelf
	kubectl apply -f k8s/deployment.yaml -n shelf
	kubectl apply -f k8s/service.yaml -n shelf

k8-teardown:
	kubectl delete -f k8s/ -n shelf || true
