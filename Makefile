.PHONY: install test coverage lint typecheck run dbt docker-up docker-down lint-fix

install:
	python -m pip install -r requirements-dev.txt

test:
	python -m pytest -q

coverage:
	python -m pytest --cov=src --cov=api --cov-report=term-missing --cov-report=html

lint:
	ruff check src api tests airflow

lint-fix:
	ruff check --fix src api tests airflow

typecheck:
	mypy src api

run:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

dbt:
	cd dbt_project && dbt deps && dbt run --profiles-dir . && dbt test --profiles-dir .

docker-up:
	docker compose --env-file .env up -d --build

docker-down:
	docker compose down
