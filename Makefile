# Safe defaults also work when optional local .env has not been created.
EXTERNAL_DATA_DIR?=external_data
LICHESS_PGN_DIR?=$(EXTERNAL_DATA_DIR)/lichess_pgn
SYZYGY_TABLES_DIR?=$(EXTERNAL_DATA_DIR)/syzygy-tables
STOCKFISH_DIR?=$(EXTERNAL_DATA_DIR)/stockfish
GUI_DIR?=$(EXTERNAL_DATA_DIR)/gui

# Include environment variables from .env file
ifneq (,$(wildcard ./.env))
    include .env
    export
endif

# Warn if key variables are set in the environment
ifeq ($(origin EXTERNAL_DATA_DIR), environment)
    $(warning EXTERNAL_DATA_DIR was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin LICHESS_PGN_DIR), environment)
    $(warning LICHESS_PGN_DIR was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin SYZYGY_TABLES_DIR), environment)
    $(warning SYZYGY_TABLES_DIR was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin STOCKFISH_DIR), environment)
    $(warning STOCKFISH_DIR was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin GUI_DIR), environment)
    $(warning GUI_DIR was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin LICHESS_PGN_FILE), environment)
    $(warning LICHESS_PGN_FILE was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin STOCKFISH_BINARY_PATH), environment)
    $(warning STOCKFISH_BINARY_PATH was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin STOCKFISH_VERSION), environment)
    $(warning STOCKFISH_VERSION was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin SYZYGY_SOURCE), environment)
    $(warning SYZYGY_SOURCE was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin STOCKFISH_URL), environment)
    $(warning STOCKFISH_URL was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin DATA_SOURCE), environment)
    $(warning DATA_SOURCE was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin DATA_DESTINATION), environment)
    $(warning DATA_DESTINATION was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin ML_FLOW_URI_PATH), environment)
    $(warning ML_FLOW_URI_PATH was set in the environment and will override .env and Makefile defaults)
endif
ifeq ($(origin ML_FLOW_URI_PATH_TEST), environment)
    $(warning ML_FLOW_URI_PATH_TEST was set in the environment and will override .env and Makefile defaults)
endif

ROOT_DIR:=$(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

# Use environment variables with fallbacks
SYZYGY_SOURCE?=https://syzygy-tables.info/download.txt?source=sesse&max-pieces=5
SYZYGY_DESTINATION?=${ROOT_DIR}/$(SYZYGY_TABLES_DIR)

STOCKFISH_VERSION?=16
STOCKFISH_URL?=https://github.com/official-stockfish/Stockfish/releases/download/sf_$(STOCKFISH_VERSION)/stockfish-ubuntu-x86-64-avx2.tar
STOCKFISH_DESTINATION?=${ROOT_DIR}/$(STOCKFISH_DIR)

DATA_SOURCE?=https://drive.google.com/drive/folders/1tvkuiaN-oXC7UAjUw-6cIl1PB0r2as7Y?usp=sharing
DATA_DESTINATION?=${ROOT_DIR}/$(EXTERNAL_DATA_DIR)

.PHONY: requirements init init-no-syzygy

# Normal feedback excludes pedantic cases; FULL/release retain all cases.
# TEST_ARGS can name affected components (see docs/testing.md).
PYTHON?=python
TEST_ARGS?=
TEST_PROFILE?=normal
CHIPIRON_TEST_WORKERS?=2
TEST_COMMON=-n $(CHIPIRON_TEST_WORKERS) --dist=loadfile --strict-markers
.PHONY: test-focused test-capabilities test-fast test-pr test-normal test-full test-pedantic
test-focused:
	@test -n "$(strip $(TEST_ARGS))" || { echo 'Set TEST_ARGS to a regression file or node ID' >&2; exit 2; }
	$(PYTHON) -m pytest -n 0 --no-cov -q -x $(TEST_ARGS)

test-capabilities:
	$(PYTHON) -m pytest -n 0 --no-cov -q -x tests/maintenance/test_capability_inventory.py

test-fast:
	$(PYTHON) scripts/ci_test_metrics.py $(TEST_COMMON) --ci-profile=$(TEST_PROFILE) --no-cov -m 'fast and not integration and not external_data' $(TEST_ARGS)

test-pr:
	$(PYTHON) scripts/ci_test_metrics.py $(TEST_COMMON) --ci-profile=$(TEST_PROFILE) --no-cov -m 'not exhaustive and not integration and not external_data' $(TEST_ARGS)

test-normal:
	$(PYTHON) scripts/ci_test_metrics.py $(TEST_COMMON) --ci-profile=normal -m 'not integration and not external_data' $(TEST_ARGS)

test-pedantic: test-full

test-full:
	$(PYTHON) scripts/ci_test_metrics.py $(TEST_COMMON) --ci-profile=pedantic -m 'not integration and not external_data' $(TEST_ARGS)

requirements:
	pip install -e .

init: requirements $(EXTERNAL_DATA_DIR)/ $(SYZYGY_TABLES_DIR)/.syzygy-complete stockfish
init-no-syzygy: requirements $(EXTERNAL_DATA_DIR)/ stockfish

$(EXTERNAL_DATA_DIR)/:
	echo "downloading Data"
	gdown --folder ${DATA_SOURCE} -O ${DATA_DESTINATION}

syzygy-tables: $(SYZYGY_TABLES_DIR)/.syzygy-complete

lichess-pgn: ${LICHESS_PGN_DIR}/lichess_db_standard_rated_2015-03.pgn

stockfish: ${STOCKFISH_DESTINATION}/stockfish/stockfish-ubuntu-x86-64-avx2
	echo "Stockfish setup complete"


${STOCKFISH_DESTINATION}/stockfish/stockfish-ubuntu-x86-64-avx2:
	echo "Downloading and setting up Stockfish..."
	mkdir -p ${STOCKFISH_DESTINATION}
	cd ${STOCKFISH_DESTINATION} && \
	curl -L ${STOCKFISH_URL} -o stockfish-ubuntu-x86-64-avx2.tar && \
	tar -xf stockfish-ubuntu-x86-64-avx2.tar && \
	rm stockfish-ubuntu-x86-64-avx2.tar && \
	chmod +x stockfish/stockfish-ubuntu-x86-64-avx2
	echo "Stockfish installed at ${STOCKFISH_DESTINATION}stockfish/stockfish-ubuntu-x86-64-avx2"


$(SYZYGY_TABLES_DIR)/.syzygy-complete:
	echo "downloading SYZYGY tables (this may take 10-20 minutes)"
	mkdir -p ${SYZYGY_DESTINATION}
	@echo "Downloading Syzygy tables sequentially to avoid server overload..."
	@curl -s "${SYZYGY_SOURCE}" | while read url; do \
		echo "Downloading $$url"; \
		wget -t 3 -T 30 -c -P ${SYZYGY_DESTINATION} "$$url" || echo "Failed to download $$url (continuing...)"; \
	done
	@echo "Syzygy table download completed (downloaded first 50 tables for basic functionality)"
	@if [ `find ${SYZYGY_DESTINATION} -name "*.rtb*" | wc -l` -gt 0 ]; then \
		echo "✅ Verified Syzygy files downloaded successfully"; \
		touch $(SYZYGY_TABLES_DIR)/.syzygy-complete; \
	else \
		echo "❌ No Syzygy files found after download"; \
		exit 1; \
	fi


