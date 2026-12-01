# WuBu Tiling -- C11, no third-party code.
CC      ?= cc
CFLAGS  ?= -D_POSIX_C_SOURCE=200809L -std=c11 -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -Iinclude
LDLIBS  ?= -lm -fopenmp

BIN     := build
SRC     := src/wubu_tiling.c src/wubu_kernel_avx2.c
HDR     := include/wubu_tiling.h

all: $(BIN)/tile_sweep $(BIN)/test_tiling $(BIN)/rec_ab $(BIN)/micro_ab $(BIN)/thread_ab $(BIN)/tile_gpu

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

# GPU tool: the C sources must be compiled by $(CC) (AVX2 intrinsics do not survive nvcc's host pass
# cleanly) and then linked with the CUDA objects. Optional: machines without nvcc still build `all`.
NVCC    ?= nvcc
NVFLAGS ?= -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iinclude

$(BIN)/wubu_tiling_c.o: src/wubu_tiling.c $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -c -o $@ src/wubu_tiling.c

$(BIN)/wubu_kernel_avx2_c.o: src/wubu_kernel_avx2.c src/wubu_internal.h $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -c -o $@ src/wubu_kernel_avx2.c

$(BIN)/tile_gpu: tools/tile_gpu.cu $(BIN)/wubu_tiling_c.o $(BIN)/wubu_kernel_avx2_c.o $(HDR) | $(BIN)
	$(NVCC) $(NVFLAGS) -Xcompiler -fopenmp -o $@ tools/tile_gpu.cu \
		$(BIN)/wubu_tiling_c.o $(BIN)/wubu_kernel_avx2_c.o -lm -lcudart

tandem: $(BIN)/tile_gpu
	./$(BIN)/tile_gpu tandem 2048

test: $(BIN)/test_tiling
	./$(BIN)/test_tiling

sweep: $(BIN)/tile_sweep
	./$(BIN)/tile_sweep 512

clean:
	rm -rf $(BIN)

.PHONY: all test sweep tandem clean
