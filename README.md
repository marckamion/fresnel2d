# fresnel2d

A high-performance 2D Fresnel integral solver using FINUFFT (Flatiron Institute Non-Uniform Fast Fourier Transform) with OpenMP parallelization.  This code was developed as part of the work reported in "Fast Fourier Transform evaluation of the Fresnel integral for gravitational-wave lensing," by Nino Ephremidze, Marc Kamionkowski, and Cora Dvorkin, arXiv:2610.?????.

## Overview

This code computes the wave amplification factor F(w, y₁, y₂) for gravitational lensing using the 2D Fresnel diffraction integral:

```
F(w, y) = ∫ exp[i w (|x - y|²/2 - ψ(x))] d²x
```

where:
- `w` is the dimensionless frequency (120 values from 0.1 to 100)
- `y = (y₁, y₂)` is the 2D image-plane position
- `ψ(x)` is the lensing potential (default: cored isothermal model with quadrupole---this is given in the function psi_xy())
- Integration uses Gauss-Legendre quadrature with adaptive order (1000-10000 points per dimension)

## Features

- **Batched FINUFFT**: Vectorized computation across multiple `w` values via `finufft2d1many`
- **Adaptive quadrature**: Automatically selects GL order based on frequency
- **Memory tiling**: Splits large source grids into tiles for `n_gl > 4000`
- **Auto-tuning**: Finds optimal tile size and caches result for future runs
- **OpenMP parallelization**: Task-based parallelism across quadrature groups
- **Chunked output**: Processes `w` values in small batches to limit peak memory

## Dependencies

- **FINUFFT** (≥2.0): https://github.com/flatironinstitute/finufft
- **FFTW3**: Fast Fourier Transform library
- **OpenMP**: For parallel execution (e.g., `libomp` on macOS)
- **C compiler**: `clang` or `gcc` with C11 support

## Installation

1. **Install FINUFFT** following instructions at https://finufft.readthedocs.io

2. **Install dependencies** (macOS with Homebrew):
   ```bash
   brew install fftw libomp
   ```

3. **Clone and build**:
   ```bash
   git clone https://github.com/marckamion/fresnel2d.git
   cd fresnel2d
   make
   ```

4. **Configure paths** in `Makefile` if needed:
   - `FINUFFT_INC`: Path to FINUFFT include directory
   - `FINUFFT_LIBDIR`: Path to FINUFFT library
   - `FFTW_LIBDIR`: Path to FFTW library
   - `OMP_LIBDIR`: Path to OpenMP library

## Usage

```bash
./fresnel2d
```

**Output**: Creates `fresnel2d.out` with columns:
```
w  y1  y2  Re(F)  Im(F)
```

On first run with `n_gl > 4000`, the code auto-tunes tile size and saves to `tile_sizes.txt`. Subsequent runs use cached values.

**Expected runtime**: ~90 seconds on 12-core system (Apple Silicon M2).

## Input Data

Gauss-Legendre quadrature files are stored in `data/`:
- `gl1000`, `gl2000`, ..., `gl10000`: Two-column text files (abscissa, weight)

These can be generated using standard GL quadrature libraries.

## Visualization

The `notebooks/` directory contains a Jupyter notebook for visualization:
- `fresnel2d.ipynb`: Load output and create animations/contour plots

**Dependencies**: `numpy`, `matplotlib`, `scipy`

## File Structure

```
fresnel2d/
├── src/
│   ├── fresnel2d.c       # Main solver
├── data/
│   └── gl*               # Gauss-Legendre quadrature files
├── notebooks/
│   └── fresnel2d.ipynb   # Visualization notebook
├── Makefile
└── README.md
```

## Algorithm Details

1. **Grouping**: `w` values are grouped by required GL order (`n_gl`)
2. **Chunking**: Each group is split into chunks of 3 to limit memory
3. **Coefficient build**: Compute FINUFFT input with windowing and potential phase
4. **FINUFFT call**: Transform to get F̃(k) on uniform grid
5. **Output**: Apply phase factor and filter to `|y| ≤ y_max`
6. **Tiling** (for `n_gl > 4000`): Process sources in tiles and accumulate

## Configuration

Key parameters in `fresnel2d.c`:

```c
const double w_min = 0.1;       // Minimum frequency
const double w_max = 100.0;     // Maximum frequency
const int n_w = 120;            // Number of w values
const double y_max = 1.0;       // Image plane extent
const double eps = 1e-9;        // FINUFFT accuracy
```

Potential function `psi_xy()` can be modified for different lens models.

## Performance Notes

- **Single-threaded FINUFFT** with task-level parallelism gives best performance
- **Auto-tuned tiles** provide 20% speedup for large `n_gl`
- **Memory usage** scales as `O(n_w × n_gl²)` per chunk
- **Vectorization** enabled via `-fvectorize -march=native`

## Citation

If you use this code, please cite:
- FINUFFT: https://doi.org/10.1137/18M120885X
- Your relevant physics paper

## License

[Specify your license here, e.g., MIT, GPL-3.0]

## Author

[Your name/contact]

## Acknowledgments

This code uses the FINUFFT library developed by the Flatiron Institute.
