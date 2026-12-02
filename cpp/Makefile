CXX ?= g++
CXXFLAGS := -std=c++17 -O3 -march=native -fno-math-errno -Wall -Wextra -Iinclude -Isrc

BUILD_DIR := build
CLI_BIN := $(BUILD_DIR)/cabin_ecnr_pbfdaf.exe
HYBRID_BIN := $(BUILD_DIR)/cabin_ecnr.exe
TEST_BIN := $(BUILD_DIR)/test_dsp.exe
TEST_HYBRID_BIN := $(BUILD_DIR)/test_hybrid.exe

CORE_SRCS := src/pbfdaf.cpp src/pbfdkf.cpp src/erb_gru.cpp src/deep_filter.cpp src/hybrid_pipeline.cpp
CORE_HDRS := include/cabin_ecnr/config.hpp include/cabin_ecnr/fft256.hpp include/cabin_ecnr/stft.hpp include/cabin_ecnr/pbfdaf.hpp include/cabin_ecnr/pbfdkf.hpp include/cabin_ecnr/biquad.hpp include/cabin_ecnr/erb_gru.hpp include/cabin_ecnr/deep_filter.hpp include/cabin_ecnr/hybrid_pipeline.hpp

.PHONY: all clean test

all: $(CLI_BIN) $(HYBRID_BIN) $(TEST_BIN) $(TEST_HYBRID_BIN)

$(BUILD_DIR):
	@python -c "import os; os.makedirs('$(BUILD_DIR)', exist_ok=True)"

$(CLI_BIN): $(CORE_SRCS) $(CORE_HDRS) src/cabin_ecnr_cli.cpp src/wav_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_SRCS) src/cabin_ecnr_cli.cpp -o $(CLI_BIN)

$(HYBRID_BIN): $(CORE_SRCS) $(CORE_HDRS) src/cabin_ecnr_hybrid_cli.cpp src/wav_io.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_SRCS) src/cabin_ecnr_hybrid_cli.cpp -o $(HYBRID_BIN)

$(TEST_BIN): $(CORE_SRCS) $(CORE_HDRS) tests/test_dsp.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_SRCS) tests/test_dsp.cpp -o $(TEST_BIN)

$(TEST_HYBRID_BIN): $(CORE_SRCS) $(CORE_HDRS) tests/test_hybrid.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CORE_SRCS) tests/test_hybrid.cpp -o $(TEST_HYBRID_BIN)

test: $(TEST_BIN) $(TEST_HYBRID_BIN)
	$(TEST_BIN)
	$(TEST_HYBRID_BIN) ../weights/cabin_ecnr_erbgru.bin

clean:
	@python -c "import shutil; shutil.rmtree('$(BUILD_DIR)', ignore_errors=True)"
