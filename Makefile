.PHONY: build up down logs recreate-index ingest

build:
	docker compose build

up:
	docker compose up

down:
	docker compose down

logs:
	docker compose logs -f

recreate-index:
	python -m scripts.recreate_index

ingest:
	python -m scripts.ingest_daz $(ARGS)

# Convenience targets for ingestion with specific parameters
ingest-sample:
	$(MAKE) ingest ARGS="--limit-roots 10 --max-total-slabs 20"

ingest-full:
	$(MAKE) ingest ARGS="--limit-roots 100 --max-total-slabs 300 --recreate-index"

ingest-no-children:
	$(MAKE) ingest ARGS="--limit-roots 100 --no-expand-children"