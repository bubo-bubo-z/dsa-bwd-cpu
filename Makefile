# ================================================================
# DSA BWD CPU — Makefile
# ================================================================

CXX      = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -I./include -I./src

BUILD_DIR = build
SRC_DIR   = src
TEST_DIR  = tests

# Source files
REF_SRC    = $(SRC_DIR)/dsa_reference.cpp
USER_SRC   = $(SRC_DIR)/dsa_bwd_impl.cpp
TEST_SRC   = $(TEST_DIR)/test_dsa_bwd.cpp

# Object files
REF_OBJ    = $(BUILD_DIR)/dsa_reference.o
USER_OBJ   = $(BUILD_DIR)/dsa_bwd_impl.o
TEST_OBJ   = $(BUILD_DIR)/test_dsa_bwd.o

TARGET     = $(BUILD_DIR)/test_dsa_bwd

.PHONY: all clean test run

all: $(TARGET)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(REF_OBJ): $(REF_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(USER_OBJ): $(USER_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_OBJ): $(TEST_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(REF_OBJ) $(USER_OBJ) $(TEST_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

test: $(TARGET)
	./$(TARGET)

run: test

clean:
	rm -rf $(BUILD_DIR)
