PYTHON := .venv/bin/python
PORT ?= 8897
IMAGE := forecast-lab:0.3.1

.PHONY: help install run test benchmark check pipeline mlflow docker smoke

help:
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  make %-12s %s\n", $$1, $$2}' Makefile

.venv/bin/python:
	uv venv --python "$$(cat .python-version)" .venv

install: .venv/bin/python ## Установить базовые зависимости и тесты
	uv pip install --python $(PYTHON) -r requirements/test.txt

run: ## Запустить приложение на localhost (PORT=8897)
	$(PYTHON) -m uvicorn forecast_lab.api:app --host 127.0.0.1 --port $(PORT) --no-access-log

test: ## Выполнить автоматические тесты
	$(PYTHON) -m unittest discover -s tests -v

benchmark: ## Сравнить Ridge с сезонным прогнозом и проверить порог MAE
	$(PYTHON) -m forecast_lab --models ridge --gate ridge

check: test benchmark ## Запустить тесты и проверку качества

pipeline: ## Проверить и опубликовать Ridge локально
	$(PYTHON) -m forecast_lab.pipeline --candidate ridge

mlflow: install ## Установить MLflow и открыть локальный сервер на порту 5001
	uv pip install --python $(PYTHON) -r requirements/mlflow.txt
	mkdir -p local
	.venv/bin/mlflow server --backend-store-uri sqlite:///local/tracking.db --host 127.0.0.1 --port 5001

docker: check ## Проверить проект и собрать Docker-образ
	docker build -t $(IMAGE) .

smoke: docker ## Собрать образ, проверить API и откат
	$(PYTHON) scripts/docker_smoke.py
