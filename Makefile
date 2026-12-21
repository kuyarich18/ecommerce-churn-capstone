.PHONY: install data shopee external run notebooks slides deck test lint app docker

install:
	pip install -r requirements.txt && pip install -e .

data:
	mkdir -p data/raw && curl -L -o data/raw/churn.zip https://www.kaggle.com/api/v1/datasets/download/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction && unzip -o data/raw/churn.zip -d data/raw/

shopee:         ## download the Shopee Code League 2020 marketing files (external check)
	mkdir -p data/external/shopee_marketing && curl -L -o data/external/shopee.zip https://www.kaggle.com/api/v1/datasets/download/ilosvigil/shopee-marketing-data && unzip -o data/external/shopee.zip -d data/external/shopee_marketing/

external:       ## external relevance check on real Shopee users (needs `make shopee`)
	python -m churn.external

run:            ## full pipeline: figures, tables, models, results.json (~6 min on 4 cores)
	python -m churn.run_pipeline

notebooks:      ## re-execute every notebook in place
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

slides:         ## technical deck: notebook -> self-contained reveal.js HTML
	jupyter nbconvert --to notebook --execute --inplace notebooks/05_technical_slides.ipynb
	jupyter nbconvert --to slides --no-input --SlidesExporter.reveal_theme=white --SlidesExporter.reveal_scroll=True notebooks/05_technical_slides.ipynb --output-dir presentations --output technical_deck
	python scripts/make_offline_slides.py presentations/technical_deck.slides.html

deck:           ## business deck (PowerPoint) from reports/results.json; needs Node 18+
	cd presentations/src && npm install && node business_deck.js

test:
	pytest -q

lint:
	ruff check src tests app scripts

app:
	uvicorn app.main:app --reload --port 8000

docker:
	docker build -t churn-api . && docker run -p 8000:8000 churn-api
