DATA_DIR := abstracts-embeddings/data
INDEX_DIR := abstracts-faiss/index

-include env.mk

SHELL := bash

CFLAGS ?= -O2

INDEX_FILL_TARGETS := $(addprefix $(INDEX_DIR)/, ids.parquet index.faiss ondisk.ivfdata)
INDEX_TUNE_TARGETS := $(addprefix $(INDEX_DIR)/, params.json)
INDEX_TRAIN_TARGETS := $(addprefix $(INDEX_DIR)/, empty.faiss untuned.json)

# NOTE: Need Make 4.4+ to serialize indexing, otherwise all building is serialized
.PHONY: all
.NOTPARALLEL: all
all: $(INDEX_FILL_TARGETS) $(INDEX_TUNE_TARGETS)

.PHONY: fill
fill: $(INDEX_FILL_TARGETS)

# TODO: Fix `sidecar-search` so that `-B` can go back to before the subcommand
.NOTPARALLEL: $(INDEX_FILL_TARGETS)
$(INDEX_FILL_TARGETS) &: $(DATA_DIR) $(INDEX_TRAIN_TARGETS)
	sidecar-search index fill -B $(INDEX_DIR) $(INDEXFILLFLAGS) $(DATA_DIR)

.PHONY: tune
tune: $(INDEX_TUNE_TARGETS)

.NOTPARALLEL: $(INDEX_TUNE_TARGETS)
$(INDEX_TUNE_TARGETS) &: $(INDEX_TRAIN_TARGETS) | $(DATA_DIR)
	sidecar-search index tune -B $(INDEX_DIR) $(INDEXTUNEFLAGS) $(DATA_DIR)

.PHONY: train
train: $(INDEX_TRAIN_TARGETS)

.NOTPARALLEL: $(INDEX_TRAIN_TARGETS)
$(INDEX_TRAIN_TARGETS) &: | $(DATA_DIR)
	sidecar-search index train -B $(INDEX_DIR) $(INDEXTRAINFLAGS) $(DATA_DIR)

.PHONY: dump
dump: $(DATA_DIR)

include remote_targets.mk
EQ := =
$(DATA_DIR) abstracts-embeddings/events &: $(events)
	rm -rf $(DATA_DIR) abstracts-embeddings/events
	sidecar-search dump $(DUMPFLAGS) data.sqlite $(DATA_DIR)
	cp -r events abstracts-embeddings/

.PHONY: build
build: $(events)

# in theory, wouldn't I need to handle two objects in one line here? I could probably
# update oa_jsonl to handle that?
EQ := =
events/updated_date$(EQ)% : | manifest.txt oa_jsonl data.sqlite events
	s3_base="s3://openalex/data/jsonl/works"; \
	http_base="https://openalex.s3.amazonaws.com/data/jsonl/works"; \
	grep "$(subst events/,,$@)" manifest.txt \
		| sed "s|$$s3_base|$$http_base|" \
		| xargs -I {} bash -c 'curl -s {} | mbuffer -q -t -m 4G' \
		| gunzip \
		| ./oa_jsonl \
		| sidecar-search build $(BUILDFLAGS) data.sqlite
	touch $@

oa_jsonl: oa_jsonl.c
	$(CC) $(CFLAGS) -o $@ $<

data.sqlite:
	sidecar-search init $@

events:
	mkdir events

remote_targets.mk: manifest.txt
	tmp=$$(mktemp); 						\
	echo "events = \\" > "$$tmp" && sed -E 				\
		-e 's|.*/works/(.*)/part_[0-9]+.gz|events/\1 \\|' 	\
		-e 's/=/$$(EQ)/' manifest.txt | uniq >> "$$tmp"; 	\
	if ! cmp -s "$$tmp" remote_targets.mk; then 			\
		mv "$$tmp" remote_targets.mk; 				\
	fi

# warn if the we're within a day after manifest update or 20 days out, then allow the
# user to ctrl+C within a short amount of time? Can I get the manifest time form
# HTTP headers, or will I need to bring in the pull parse pattern after all?
FORCE:
manifest.txt: FORCE
	tmp=$$(mktemp); 						\
	http_base="https://openalex.s3.amazonaws.com/data/jsonl/works"; \
	curl -s "$$http_base"/manifest.json | 				\
		jq -r .files[].url | sort > "$$tmp"; 			\
	if ! cmp -s "$$tmp" manifest.txt; then 				\
		mv "$$tmp" manifest.txt;				\
	fi

.PHONY: recover
recover:
	sidecar-search dump $(DUMPFLAGS) $(DATA_DIR) data.sqlite
	cp -r abstracts-embeddings/events ./

.PHONY: clean
clean:
	sidecar-search index clean --source $(DATA_DIR)
	rm -rf events
	rm -rf $(DATA_DIR)
	rm -rf $(INDEX_DIR)
	rm -f data.sqlite
	rm -f remote_targets.mk
	rm -f oa_jsonl
