# Compiler detection
CC ?= gcc

# Detect OS
UNAME_S := $(shell uname -s 2>/dev/null || echo Windows)

# Detect actual compiler (gcc may be aliased to clang on macOS)
CC_VERSION := $(shell $(CC) --version 2>/dev/null)
IS_CLANG := $(findstring clang,$(CC_VERSION))

# OS-specific settings
ifeq ($(UNAME_S),Darwin)
    # macOS with Homebrew - set your local paths here
    FINUFFT_INC ?= /Users/kamion/SCIENCE/FINUFFT/finufft/include
    FINUFFT_LIBDIR ?= /Users/kamion/SCIENCE/FINUFFT/finufft/lib
    FFTW_LIBDIR ?= /opt/homebrew/opt/fftw/lib
    OMP_LIBDIR ?= /opt/homebrew/opt/libomp/lib
    OMP_INC ?= /opt/homebrew/opt/libomp/include
    ifneq ($(IS_CLANG),)
        OMP_FLAG = -Xclang -fopenmp
        OMP_LIB = -L$(OMP_LIBDIR) -lomp
        OMP_INC_FLAG = -I$(OMP_INC)
    else
        OMP_FLAG = -fopenmp
        OMP_LIB = -lgomp
        OMP_INC_FLAG =
    endif
else ifeq ($(UNAME_S),Linux)
    # Linux - default system paths
    FINUFFT_INC ?= /usr/local/include
    FINUFFT_LIBDIR ?= /usr/local/lib
    FFTW_LIBDIR ?= /usr/local/lib
    OMP_FLAG = -fopenmp
    OMP_LIB = -lgomp
    OMP_INC_FLAG =
else
    # Windows (MSYS2/MinGW)
    FINUFFT_INC ?= /usr/local/include
    FINUFFT_LIBDIR ?= /usr/local/lib
    FFTW_LIBDIR ?= /usr/local/lib
    OMP_FLAG = -fopenmp
    OMP_LIB = -lgomp
    OMP_INC_FLAG =
    EXEC_EXT = .exe
endif

CFLAGS = -O3 $(OMP_FLAG) -march=native -std=c11 \
		 -I./src -I$(FINUFFT_INC) $(OMP_INC_FLAG)
LDFLAGS = -L$(FINUFFT_LIBDIR) -lfinufft -lm \
		  -L$(FFTW_LIBDIR) -lfftw3 \
		  $(OMP_LIB)

SRC = src/fresnel2d.c
OBJ = $(SRC:.c=.o)
EXEC = fresnel2d$(EXEC_EXT)

all: $(EXEC)

$(EXEC): $(OBJ)
	$(CC) -o $@ $^ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(EXEC)

run: $(EXEC)
	./$(EXEC)
