PYTHON ?= python3

.PHONY: install sample train evaluate test app demo-gif

install:
	$(PYTHON) -m pip install -r requirements.txt

sample:
	$(PYTHON) -m src.data.sample_data

train:
	$(PYTHON) -m src.models.train_model

evaluate:
	$(PYTHON) -m src.evaluation.evaluate

test:
	$(PYTHON) -m pytest -q

app:
	streamlit run app/streamlit_app.py

demo-gif:
	$(PYTHON) scripts/create_demo_gif.py
