# Define the paths to the source code and build artifacts
BUILD_PATH=./build

# Define the build flags for go build
BUILD_FLAGS=-ldflags="-s -w"

# TEST_WRAP is an optional command prefix for every go test run, e.g. a scheduler or nice; empty by default.
TEST_WRAP ?=

# Define the command for running tests
TEST_CMD=$(TEST_WRAP) go test -race ./...

# Define CGO setting
CGO_ENABLED?=0

# Developer tools are pinned in tools/go.mod (mockery, air, govulncheck, protoc-gen-go) and tools/buf/go.mod (buf),
# run with `go tool`: no @latest installs. Change a version with `cd tools && go get -tool <module>@<version>`.
TOOL=GOTOOLCHAIN=local GOFLAGS=-mod=readonly go tool -modfile=$(CURDIR)/tools/go.mod
BUF=GOTOOLCHAIN=local GOFLAGS=-mod=readonly go tool -modfile=$(CURDIR)/tools/buf/go.mod buf

.PHONY: all
all: test

.PHONY: proto
proto:
	# buf finds the pinned protoc-gen-go on PATH
	cd proto && PATH="$$(dirname "$$($(TOOL) -n protoc-gen-go)"):$$PATH" $(BUF) generate

.PHONY: gen
gen:
	# Run go generate to generate any required files
	go generate ./...

.PHONY: mocks
mocks:
	$(TOOL) mockery

.PHONY: vulncheck
vulncheck:
	$(TOOL) govulncheck ./...

.PHONY: test
test:
	$(TEST_CMD)

.PHONY: test-host
test-host:
	scripts/test-host.sh

.PHONY: cover
cover:
	$(TEST_WRAP) go test -coverprofile=.coverage.tmp ./...
	cat .coverage.tmp | grep -Ev '/mock_|/.*options.go' > .coverage
	go tool cover -func=.coverage

.PHONY: watch
watch:
	$(TOOL) air --build.cmd "go build -o $(BUILD_PATH)/app" --build.bin "$(BUILD_PATH)/app" --build.exclude_dir "proto,scripts,build"

.PHONY: docs
docs:
	go run ./docs/tools/vault -docs docs -repo . gen

.PHONY: docs-check
docs-check:
	go run ./docs/tools/vault -docs docs -repo . check

.PHONY: docs-stale
docs-stale:
	go run ./docs/tools/vault -docs docs -repo . stale

.PHONY: clean
clean:
	# Remove the build artifacts
	rm -rf $(BUILD_PATH)
	rm -f .coverage .coverage.tmp

.PHONY: install-tools
install-tools:
	# Build the pinned tools now instead of on first use
	$(TOOL) -n mockery air govulncheck protoc-gen-go >/dev/null
	GOTOOLCHAIN=local GOFLAGS=-mod=readonly go tool -modfile=$(CURDIR)/tools/buf/go.mod -n buf >/dev/null

.PHONY: flash-manipulator
flash-manipulator:
	@echo "Will run: tinygo flash -target=xiao ./drivers/manipulator"
	@read -p "Flash connected XIAO? [y/N] " ans; \
	if [ "$$ans" = "y" ] || [ "$$ans" = "Y" ]; then \
		tinygo flash -target=xiao ./drivers/manipulator; \
	else \
		echo "Aborted."; \
	fi


# UnitV (M5Stack, Kendryte K210). Build from the repo root: the target's
# linker-script path is relative to the working directory (drivers/unitv/doc.go).
UNITV_PROG ?= hello
UNITV_PORT ?=
KTOOL ?= ktool.py
# -opt=2 instead of TinyGo's size default (-opt=z): YOLOX-nano on the UnitV
# runs 25.2 s instead of 32.8 s per frame with bit-identical output; every
# example still builds and the largest image grows 2.0 % (2.30 MB).
UNITV_OPT ?= 2
# The ssd example's mode, linked in as main.mode (drivers/unitv/examples/ssd):
# empty is the still-image program, camera the camera loop. The image of a
# mode is build/unitv-ssd-<mode>.bin, so it never replaces the default one.
SSD_MODE ?=
# Files an example's -gen step writes (not in the repository), by UNITV_PROG.
UNITV_GENERATED_ssd = model.kgraph input.i8 data_unitv.c
# What tells that those files are still the ones -gen wrote together, by
# UNITV_PROG (TinyGo does not notice a changed .incbin file by itself).
UNITV_CHECK_ssd = go run ./drivers/unitv/examples/ssd -check

UNITV_NAME = unitv-$(UNITV_PROG)$(if $(SSD_MODE),-$(SSD_MODE))
UNITV_LDFLAGS = $(if $(SSD_MODE), -ldflags "-X main.mode=$(SSD_MODE)")

.PHONY: unitv
unitv:
	@test -z "$(SSD_MODE)" -o "$(UNITV_PROG)" = ssd || { echo "unitv: SSD_MODE=$(SSD_MODE) applies to UNITV_PROG=ssd, not $(UNITV_PROG)."; exit 1; }
	@for f in $(UNITV_GENERATED_$(UNITV_PROG)); do \
		test -f drivers/unitv/examples/$(UNITV_PROG)/$$f || { echo "unitv: drivers/unitv/examples/$(UNITV_PROG)/$$f is missing: generate it first (drivers/unitv/examples/$(UNITV_PROG)/README.md, \"Build and run, from a fresh clone\", step 3)."; exit 1; }; \
	done
	@$(UNITV_CHECK_$(UNITV_PROG))
	@mkdir -p build
	tinygo build -target=drivers/unitv/target/unitv.json -opt=$(UNITV_OPT) -size=short$(UNITV_LDFLAGS) -o build/$(UNITV_NAME).bin ./drivers/unitv/examples/$(UNITV_PROG)

# qi8 ESP32-S3 PIE backend checks: the layer suite on the host emulation of
# the PIE kernels (test-only tag qi8pieemu), then a TinyGo S3 compile gate
# (nnbench, PIE build; -print-allocs=qi8 must print nothing).
.PHONY: qi8-pie
qi8-pie:
	$(TEST_WRAP) go test -race -tags qi8pieemu ./x/math/primitive/qi8/ ./x/math/nn/qnet/...
	@mkdir -p build
	tinygo build -target=cmd/nnbench/target/xiao-esp32s3-noradio.json -print-allocs=qi8 -o build/nnbench-s3-pie.bin ./cmd/nnbench

# The chip kernels' C requantisation (requant_c.h) on the host: built with
# cgo under UndefinedBehaviorSanitizer (test-only tag qi8ctest) and compared
# with the Go reference. Needs CGO_ENABLED=1 and a C compiler with UBSan
# (clang or gcc); it fails, rather than skipping, when the test cannot run.
.PHONY: qi8-ctest
qi8-ctest:
	@test "$$(go env CGO_ENABLED)" = 1 || { echo "qi8-ctest: cgo is off; the C requantisation test needs CGO_ENABLED=1 and a C compiler with UBSan"; exit 1; }
	@mkdir -p build
	go vet -tags qi8ctest ./x/math/primitive/qi8/
	$(TEST_WRAP) go test -count=1 -tags qi8ctest -run TestCRequantizeMatchesGo -v ./x/math/primitive/qi8/ > build/qi8-ctest.out 2>&1 || { cat build/qi8-ctest.out; exit 1; }
	@grep -E '^(--- |ok|FAIL)|cases equal' build/qi8-ctest.out
	@grep -q "cases equal" build/qi8-ctest.out || { echo "qi8-ctest: TestCRequantizeMatchesGo did not run"; exit 1; }

.PHONY: flash-unitv
flash-unitv: unitv
	@test -n "$(UNITV_PORT)" || { echo "Set UNITV_PORT to the UnitV's serial port (macOS: /dev/cu.usbserial-…)."; exit 1; }
	@echo "Will run: $(KTOOL) -p $(UNITV_PORT) -B kd233 -b 115200 -a 0 build/$(UNITV_NAME).bin"
	@read -p "Flash connected UnitV? [y/N] " ans; \
	if [ "$$ans" = "y" ] || [ "$$ans" = "Y" ]; then \
		$(KTOOL) -p $(UNITV_PORT) -B kd233 -b 115200 -a 0 build/$(UNITV_NAME).bin; \
	else \
		echo "Aborted."; \
	fi

.PHONY: help
help:
	@echo "Makefile for EasyRobot project"
	@echo ""
	@echo "Usage:"
	@echo "  make install-tools    Build the pinned development tools (tools/go.mod)"
	@echo "  make proto            Generate code from proto files (requires buf)"
	@echo "  make gen              Run go generate to generate necessary files"
	@echo "  make mocks            Update interface mocks using mockery"
	@echo "  make test             Run all tests"
	@echo "  make test-host        Run all tests; skip OpenCV packages without OpenCV; fail only on failures not in scripts/known-failures.txt"
	@echo "  make cover            Run test coverage analysis"
	@echo "  make vulncheck        Check for known vulnerabilities"
	@echo "  make watch            Watch for changes and rebuild (requires air)"
	@echo "  make docs             Regenerate vault tables, counts and docs/todo.md"
	@echo "  make docs-check       Check the vault (links, frontmatter, TODO tags, generated blocks)"
	@echo "  make docs-stale       List notes whose cited source files changed since their revision"
	@echo "  make clean            Remove build artifacts"
	@echo "  make flash-manipulator Flash drivers/manipulator to XIAO via tinygo (asks y/N)"
	@echo "  make unitv [UNITV_PROG=hello] [UNITV_OPT=2] [SSD_MODE=camera]  Build a UnitV (K210) example with tinygo into build/ (SSD_MODE: the ssd example's camera loop)"
	@echo "  make flash-unitv       Flash it with ktool (needs UNITV_PORT, KTOOL; asks y/N)"
	@echo "  make qi8-pie          Test the qi8 PIE backend on its host emulation and compile it for the S3 (tinygo)"
	@echo "  make qi8-ctest        Test the S3 kernels' C requantisation on the host against Go (cgo, UBSan)"
	@echo "  make help             Display this help message"

.DEFAULT_GOAL := help

