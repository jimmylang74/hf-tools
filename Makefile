# 顶层 Makefile：一次构建所有含 go.mod 的子目录，产物输出到根目录 bin/

ROOT_DIR   := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
BIN_DIR    := $(ROOT_DIR)/bin
GO         ?= go
GOFLAGS    ?=

# 自动发现所有包含 go.mod 的子目录（相对路径），模块名即目录名
MODULE_DIRS := $(sort $(patsubst $(ROOT_DIR)/%/,%,$(dir $(wildcard $(ROOT_DIR)/*/go.mod))))

.PHONY: all build test clean

all: build

build:
	@mkdir -p $(BIN_DIR)
	@for d in $(MODULE_DIRS); do \
		echo "==> building $$d -> bin/$$(basename $$d)"; \
		(cd $(ROOT_DIR)/$$d && $(GO) build $(GOFLAGS) -o $(BIN_DIR)/$$(basename $$d) .) || exit 1; \
	done

test:
	@for d in $(MODULE_DIRS); do \
		echo "==> testing $$d"; \
		(cd $(ROOT_DIR)/$$d && $(GO) test ./...) || exit 1; \
	done

clean:
	@echo "==> removing $(BIN_DIR)"
	@rm -rf $(BIN_DIR)