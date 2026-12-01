# WuBu Tiling -- C11, no third-party code.
CC      ?= cc
CFLAGS  ?= -D_POSIX_C_SOURCE=200809L -std=c11 -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -Iinclude
LDLIBS  ?= -lm -fopenmp

BIN     := build
SRC     := src/wubu_tiling.c src/wubu_kernel_avx2.c
HDR     := include/wubu_tiling.h

all: $(BIN)/tile_sweep $(BIN)/test_tiling $(BIN)/rec_ab $(BIN)/micro_ab $(BIN)/thread_ab

$(BIN):
	@mkdir -p $(BIN)

$(BIN)/tile_sweep: tools/tile_sweep.c $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/tile_sweep.c $(SRC) $(LDLIBS)

$(BIN)/test_tiling: tests/test_tiling.c $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -o $@ tests/test_tiling.c $(SRC) $(LDLIBS)

$(BIN)/rec_ab: tools/rec_ab.c $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/rec_ab.c $(SRC) $(LDLIBS)

$(BIN)/micro_ab: tools/micro_ab.c $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/micro_ab.c $(SRC) $(LDLIBS)

$(BIN)/thread_ab: tools/thread_ab.c $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/thread_ab.c $(SRC) $(LDLIBS)

test: $(BIN)/test_tiling
	./$(BIN)/test_tiling

sweep: $(BIN)/tile_sweep
	./$(BIN)/tile_sweep 512

clean:
	rm -rf $(BIN)

.PHONY: all test sweep clean
