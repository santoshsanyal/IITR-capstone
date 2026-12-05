PY ?= python3

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/generate_data.py

run:
	streamlit run app/streamlit_app.py

test:
	LLM_MODE=offline $(PY) -m pytest -q

docker:
	docker compose up --build -d

.PHONY: install data run test docker
