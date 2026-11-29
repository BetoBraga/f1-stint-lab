.PHONY: install lint test check report season serve docker

install:
	pip install -e ".[dev,api]"

lint:
	ruff check src tests && ruff format --check src tests && mypy src

test:
	pytest

check: lint test

report:
	stintlab analyze 2024 "Bahrain Grand Prix"
	stintlab compare 2024 "Bahrain Grand Prix" VER LEC

season:
	stintlab season 2024 "Bahrain Grand Prix" "Saudi Arabian Grand Prix" "Spanish Grand Prix" \
		"British Grand Prix" "Hungarian Grand Prix" "Italian Grand Prix" "Abu Dhabi Grand Prix"

serve:
	stintlab serve

docker:
	docker build -t stintlab . && docker run --rm -p 8000:8000 stintlab
