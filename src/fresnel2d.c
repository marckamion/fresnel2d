/*  code to calculate Fresnel integral using 2D type-1 FINUFFT for multiple w
values in batches via finufft2d1many (vectorized across w)
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <omp.h>
#include "finufft.h"

// Windows compatibility for high-resolution timing
#ifdef _WIN32
#include <windows.h>
static double get_time_sec(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER counter;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}
#else
static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}
#endif

/**
 * \brief Example lensing potential ψ(x1,x2).
 *
 * Replace this with the desired 2D potential model.
 */
static double psi_xy(double x1, double x2)
{
    double r = sqrt(x1*x1 + x2*x2);
    double xc = 0.05;
    return sqrt(r*r + xc*xc) + xc * log((2.0*xc/(sqrt(r*r+xc*xc)+xc)))
    +0.1*(x1*x1-x2*x2);//  cored isothermal sphere + quadrupole
}


/**
 * \brief Select n_gl based on w value.
 *  Returns n_gl: 
 */
static int select_n_gl(double w)
{
    if (w < 10.0) return 1000;
    if (w < 20.0) return 2000;
    if (w < 30.0) return 3000;
    if (w < 40.0) return 4000;
    if (w < 50.0) return 5000;
    if (w < 60.0) return 6000;
    if (w < 70.0) return 7000;
    if (w < 80.0) return 8000;
    if (w < 90.0) return 9000;
    return 10000;
}


/**
 * \brief Load Gauss-Legendre abscissae and weights from a file.
 * \param filename Path to the GL file (two columns: x and w).
 * \param max_count Maximum number of points to read.
 * \param absc Output array for abscissae.
 * \param wght Output array for weights.
 * \return Number of points read.
 */
int load_gl_points(const char *filename, int max_count, double *absc, double *wght);

/**
 * \brief Load cached tile sizes for each n_gl group.
 * \param filename Cache file path.
 * \param n_groups Number of groups.
 * \param n_gl_values Array of n_gl values per group.
 * \param tile_M_cache Output array of tile sizes (one per group).
 * \return Number of cache entries loaded.
 */
static int load_tile_cache(const char *filename, int n_groups, const int *n_gl_values, int64_t *tile_M_cache);

/**
 * \brief Save cached tile sizes for each n_gl group.
 * \param filename Cache file path.
 * \param n_groups Number of groups.
 * \param n_gl_values Array of n_gl values per group.
 * \param tile_M_cache Array of tile sizes (one per group).
 */
static void save_tile_cache(const char *filename, int n_groups, const int *n_gl_values, const int64_t *tile_M_cache);

/**
 * \brief Entry point: compute F(w, y1, y2) over a grid of w and y.
 *
 * Uses FINUFFT type-1 to evaluate the Fresnel integral for multiple w values,
 * batching and tiling to control memory and runtime.
 */
int main(void)
{
    double t_total_start = get_time_sec();

    // Multi-w parameters (Fresnel frequencies)
    const double w_min = 0.1;
    const double w_max = 100.0;
    const int n_w = 120;  // number of w values

    const int Ny = 150;       // base number of y1 and y2 points
    const double y_max = 1.0; // target y range

    // Create evenly-spaced w grid
    double *w_grid = (double*)malloc(sizeof(double) * n_w);
    if (!w_grid) {
        fprintf(stderr, "Memory alloc failed for w_grid\n");
        return 1;
    }
    for (int iw = 0; iw < n_w; iw++) {
        w_grid[iw] = w_min + (w_max - w_min) * ((double)iw / (double)(n_w - 1));
    }
    printf("w_grid: %.3f to %.3f, n_w = %d\n", w_grid[0], w_grid[n_w - 1], n_w);

    // Group w indices by n_gl (each group shares the same quadrature order)
    const int n_groups = 10;
    const int n_gl_values[10] = {1000,2000,3000,4000,5000,6000,7000,8000,9000,10000};
    int group_counts[10] = {0};
    for (int iw = 0; iw < n_w; iw++) {
        int n_gl = select_n_gl(w_grid[iw]);
        int g = (n_gl / 1000) - 1;
        if (g < 0) g = 0;
        if (g >= n_groups) g = n_groups - 1;
        group_counts[g]++;
    }

    int *group_indices[10] = {0};
    for (int g = 0; g < n_groups; g++) {
        if (group_counts[g] > 0) {
            group_indices[g] = (int*)malloc(sizeof(int) * group_counts[g]);
        }
    }
    int group_fill[10] = {0};
    // Cache for best tile sizes per n_gl (persisted across runs)
    int64_t tile_M_cache[10] = {0};
    const char *tile_cache_path = "tile_sizes.txt";
    int tile_cache_entries = load_tile_cache(tile_cache_path, n_groups, n_gl_values, tile_M_cache);
    if (tile_cache_entries > 0) {
        printf("Loaded %d tile cache entries from %s\n", tile_cache_entries, tile_cache_path);
        for (int g = 0; g < n_groups; g++) {
            if (n_gl_values[g] > 4000 && tile_M_cache[g] > 0) {
                printf("  cache: n_gl=%d tile_M=%lld\n", n_gl_values[g], (long long)tile_M_cache[g]);
            }
        }
    }
    for (int iw = 0; iw < n_w; iw++) {
        int n_gl = select_n_gl(w_grid[iw]);
        int g = (n_gl / 1000) - 1;
        if (g < 0) g = 0;
        if (g >= n_groups) g = n_groups - 1;
        group_indices[g][group_fill[g]++] = iw;
    }

    // Sign of exponential: +1 gives exp(+i k·x)
    int iflag = +1;

    finufft_opts opts;
    finufft_default_opts(&opts);
    // One thread per FINUFFT call; we parallelize over OpenMP tasks instead.
    opts.nthreads = 1;

    // Accuracy
    double eps = 1e-9;

    FILE *fout = fopen("fresnel2d.out", "w");
    if (fout == NULL) {
        fprintf(stderr, "Cannot open output file\n");
        return 1;
    }

    /**
     * \brief Output record for one (w, y1, y2) sample.
     */
    typedef struct {
        double w, y1, y2, re, im;
    } OutputLine;

    int error_flag = 0;
    int tile_cache_dirty = 0;
    omp_set_num_threads(12);
    omp_set_max_active_levels(2);

    #pragma omp parallel num_threads(12)
    {
        #pragma omp single
        {
            // Spawn one task per n_gl group.
            for (int g = 0; g < n_groups; g++) {
                if (group_counts[g] == 0) continue;

                #pragma omp task firstprivate(g)
                {
                    int local_error = 0;
                    #pragma omp atomic read
                    local_error = error_flag;
                    if (local_error) goto task_end;

                    int n_gl = n_gl_values[g];
                    int n_transf = group_counts[g];
                    int64_t M = (int64_t)n_gl * (int64_t)n_gl;

                    double *x_gl = NULL;
                    double *w_gl = NULL;
                    x_gl = (double*)malloc((size_t)n_gl * sizeof(double));
                    w_gl = (double*)malloc((size_t)n_gl * sizeof(double));
                    if (!x_gl || !w_gl) {
                        #pragma omp critical(stderr_write)
                        fprintf(stderr, "GL allocation failed for n_gl=%d\n", n_gl);
                        #pragma omp atomic write
                        error_flag = 1;
                        goto task_cleanup;
                    }

                    char glfilename[64];
                    snprintf(glfilename, sizeof(glfilename), "data/gl%d", n_gl);
                    int n_gl_actual = load_gl_points(glfilename, n_gl, x_gl, w_gl);
                    if (n_gl_actual != n_gl) {
                        fprintf(stderr, "Warning: requested %d GL points, got %d\n", n_gl, n_gl_actual);
                        n_gl = n_gl_actual;
                        M = (int64_t)n_gl * (int64_t)n_gl;
                    }

                    // Process w values in small batches to reduce peak memory use.
                    int max_chunk = 3; // use per-w grids (R depends on w)

                    #pragma omp taskgroup
                    {
                        for (int t0 = 0; t0 < n_transf; t0 += max_chunk) {
                            int chunk = n_transf - t0;
                            if (chunk > max_chunk) chunk = max_chunk;

                            #pragma omp task firstprivate(t0, chunk, n_gl, M)
                            {
                                double complex *c = NULL;
                                double complex *Fy = NULL;
                                OutputLine *out_buf = NULL;
                                double *x1 = NULL;
                                double *x2 = NULL;
                                double *r2 = NULL;
                                double *W  = NULL;

                                double wmaxchunk = 0.0;
                                for (int t = 0; t < chunk; t++) {
                                    int iw = group_indices[g][t0 + t];
                                    double w = w_grid[iw];
                                    if (w > wmaxchunk) wmaxchunk = w;
                                }

                                double Rmaxchunk = sqrt((double)n_gl / (2.0 * wmaxchunk));

                                int Ny_chunk = (int)ceil(2.0 * wmaxchunk * Rmaxchunk * y_max / M_PI) + 1;
                                if ((Ny_chunk & 1) == 0) Ny_chunk += 1;

                                // For large n_gl, process sources in tiles to limit memory.
                                int use_tiling = (n_gl > 4000);
                                int64_t tile_M_target = tile_M_cache[g];
                                if (use_tiling && tile_M_target <= 0) {
                                    #pragma omp critical(tile_tune)
                                    {
                                        if (tile_M_cache[g] <= 0) {
                                            // Auto-tune tile size once per n_gl (cached on disk).
                                            int64_t candidates[] = {500000, 1000000, 2000000, 4000000};
                                            int64_t best = 2000000;
                                            double best_time = 1e99;
                                            int iw_tune = group_indices[g][t0];
                                            double w_tune = w_grid[iw_tune];
                                            double Rmax_tune = sqrt((double)n_gl / (2.0 * w_tune));
                                            int Ny_tune = Ny_chunk;

                                            for (size_t ci = 0; ci < sizeof(candidates)/sizeof(candidates[0]); ci++) {
                                                int64_t Mtile = candidates[ci];
                                                if (Mtile > M) Mtile = M;
                                                if (Mtile <= 0) continue;

                                                double *x1_t = (double*)malloc((size_t)Mtile * sizeof(double));
                                                double *x2_t = (double*)malloc((size_t)Mtile * sizeof(double));
                                                double *r2_t = (double*)malloc((size_t)Mtile * sizeof(double));
                                                double *W_t  = (double*)malloc((size_t)Mtile * sizeof(double));
                                                double complex *c_t = (double complex*)malloc((size_t)Mtile * sizeof(double complex));
                                                double complex *Fy_t = (double complex*)malloc((size_t)Ny_tune * (size_t)Ny_tune * sizeof(double complex));
                                                if (!x1_t || !x2_t || !r2_t || !W_t || !c_t || !Fy_t) {
                                                    free(x1_t); free(x2_t); free(r2_t); free(W_t); free(c_t); free(Fy_t);
                                                    continue;
                                                }

                                                for (int64_t local = 0; local < Mtile; local++) {
                                                    int64_t ll = local;
                                                    int j = (int)(ll / n_gl);
                                                    int k = (int)(ll - (int64_t)j * n_gl);
                                                    double x1v = x_gl[j] * M_PI;
                                                    double x2v = x_gl[k] * M_PI;
                                                    x1_t[local] = x1v;
                                                    x2_t[local] = x2v;
                                                    r2_t[local] = x1v * x1v + x2v * x2v;
                                                    W_t[local] = w_gl[j] * w_gl[k];
                                                }

                                                double u_max_w = w_tune * Rmax_tune;
                                                double du = 0.02 * u_max_w;
                                                if (du <= 0.0) du = 1.0e-12;
                                                for (int64_t local = 0; local < Mtile; local++) {
                                                    double u_j = sqrt(r2_t[local]) * w_tune * Rmax_tune / M_PI;
                                                    double window_u = 0.5 * (1.0 - tanh((u_j - u_max_w) / du));
                                                    double x = u_j / w_tune;
                                                    double arg = x - 0.75 * Rmax_tune;
                                                    double numerator = 0.5 * (1.0 - tanh(arg));
                                                    double psi_val = psi_xy(x1_t[local] * Rmax_tune / M_PI, x2_t[local] * Rmax_tune / M_PI) * numerator;
                                                    double complex phaseA = cexp(I * w_tune * x * x / 2.0);
                                                    double complex phasePsi = cexp(-I * w_tune * psi_val);
                                                    c_t[local] = window_u * W_t[local] * phaseA * (phasePsi - 1.0) * Rmax_tune * Rmax_tune;
                                                }

                                                double t0s = get_time_sec();
                                                int ier = finufft2d1many(
                                                    1,
                                                    Mtile,
                                                    x1_t, x2_t,
                                                    c_t,
                                                    iflag,
                                                    eps,
                                                    Ny_tune, Ny_tune,
                                                    Fy_t,
                                                    &opts
                                                );
                                                double t0e = get_time_sec();

                                                if (ier == 0) {
                                                    double tsec = t0e - t0s;
                                                    if (tsec < best_time) {
                                                        best_time = tsec;
                                                        best = Mtile;
                                                    }
                                                }

                                                free(x1_t); free(x2_t); free(r2_t); free(W_t); free(c_t); free(Fy_t);
                                            }

                                            tile_M_cache[g] = best;
                                            #pragma omp critical(stdout_write)
                                            printf("auto-tune: n_gl=%d best_tile_M=%lld\n", n_gl, (long long)best);
                                            #pragma omp atomic write
                                            tile_cache_dirty = 1;
                                        }
                                    }
                                    tile_M_target = tile_M_cache[g];
                                }
                                // Each FINUFFT call returns a Ny_chunk x Ny_chunk grid per w.
                                size_t fy_size = (size_t)chunk * (size_t)Ny_chunk * (size_t)Ny_chunk;

                                if (use_tiling) {
                                    double complex *Fy_total = (double complex*)calloc(fy_size, sizeof(double complex));
                                    if (!Fy_total) {
                                        #pragma omp critical(stderr_write)
                                        fprintf(stderr, "Allocation failed for Fy_total (n_gl=%d)\n", n_gl);
                                        #pragma omp atomic write
                                        error_flag = 1;
                                        goto chunk_cleanup;
                                    }

                                    // Sweep source tiles and accumulate their contributions.
                                    for (int64_t tstart = 0; tstart < M; tstart += tile_M_target) {
                                        int64_t Mtile = M - tstart;
                                        if (Mtile > tile_M_target) Mtile = tile_M_target;

                                        x1 = (double*)malloc((size_t)Mtile * sizeof(double));
                                        x2 = (double*)malloc((size_t)Mtile * sizeof(double));
                                        r2 = (double*)malloc((size_t)Mtile * sizeof(double));
                                        W  = (double*)malloc((size_t)Mtile * sizeof(double));
                                        if (!x1 || !x2 || !r2 || !W) {
                                            #pragma omp critical(stderr_write)
                                            fprintf(stderr, "Allocation failed for tile arrays (n_gl=%d)\n", n_gl);
                                            #pragma omp atomic write
                                            error_flag = 1;
                                            goto tiling_cleanup;
                                        }

                                        for (int64_t local = 0; local < Mtile; local++) {
                                            int64_t ll = tstart + local;
                                            int j = (int)(ll / n_gl);
                                            int k = (int)(ll - (int64_t)j * n_gl);
                                            double x1v = x_gl[j] * M_PI;
                                            double x2v = x_gl[k] * M_PI;
                                            x1[local] = x1v;
                                            x2[local] = x2v;
                                            r2[local] = x1v * x1v + x2v * x2v;
                                            W[local] = w_gl[j] * w_gl[k];
                                        }

                                        c = (double complex*)malloc((size_t)Mtile * (size_t)chunk * sizeof(double complex));
                                        if (!c) {
                                            #pragma omp critical(stderr_write)
                                            fprintf(stderr, "Allocation failed for c tile (n_gl=%d)\n", n_gl);
                                            #pragma omp atomic write
                                            error_flag = 1;
                                            goto tiling_cleanup;
                                        }

                                        for (int t = 0; t < chunk; t++) {
                                            int iw = group_indices[g][t0 + t];
                                            double w = w_grid[iw];
                                            double Rmax = sqrt((double)n_gl / (2.0 * w));
                                            double u_max_w = w * Rmax;
                                            double du = 0.02 * u_max_w;
                                            if (du <= 0.0) du = 1.0e-12;
                                            for (int64_t local = 0; local < Mtile; local++) {
                                                double u_j = sqrt(r2[local]) * w * Rmax / M_PI;
                                                double window_u = 0.5 * (1.0 - tanh((u_j - u_max_w) / du));
                                                double x = u_j / w;
                                                double arg = x - 0.75 * Rmax;
                                                double numerator = 0.5 * (1.0 - tanh(arg));
                                                double psi_val = psi_xy(x1[local] * Rmax / M_PI, x2[local] * Rmax / M_PI) * numerator;
                                                double complex phaseA = cexp(I * w * x * x / 2.0);
                                                double complex phasePsi = cexp(-I * w * psi_val);
                                                c[(int64_t)t * Mtile + local] = window_u * W[local] * phaseA * (phasePsi - 1.0) * Rmax * Rmax;
                                            }
                                        }

                                        Fy = (double complex*)malloc(fy_size * sizeof(double complex));
                                        if (!Fy) {
                                            #pragma omp critical(stderr_write)
                                            fprintf(stderr, "Allocation failed for Fy tile (n_gl=%d)\n", n_gl);
                                            #pragma omp atomic write
                                            error_flag = 1;
                                            goto tiling_cleanup;
                                        }

                                        int ier_tile = finufft2d1many(
                                            chunk,
                                            Mtile,
                                            x1, x2,
                                            c,
                                            iflag,
                                            eps,
                                            Ny_chunk, Ny_chunk,
                                            Fy,
                                            &opts
                                        );
                                        if (ier_tile != 0) {
                                            #pragma omp critical(stderr_write)
                                            fprintf(stderr, "FINUFFT error code %d for n_gl=%d (tile)\n", ier_tile, n_gl);
                                            #pragma omp atomic write
                                            error_flag = 1;
                                            goto tiling_cleanup;
                                        }

                                        // Accumulate tile contribution into the full field.
                                        for (size_t ii = 0; ii < fy_size; ii++) {
                                            Fy_total[ii] += Fy[ii];
                                        }

tiling_cleanup:
                                        free(Fy);
                                        free(c);
                                        free(x1);
                                        free(x2);
                                        free(r2);
                                        free(W);
                                        Fy = NULL;
                                        c = NULL;
                                        x1 = NULL;
                                        x2 = NULL;
                                        r2 = NULL;
                                        W = NULL;
                                        if (error_flag) break;
                                    }

                                    if (!error_flag) {
                                        out_buf = (OutputLine*)malloc(fy_size * sizeof(OutputLine));
                                        if (!out_buf) {
                                            #pragma omp critical(stderr_write)
                                            fprintf(stderr, "Allocation failed for output buffer (n_gl=%d)\n", n_gl);
                                            #pragma omp atomic write
                                            error_flag = 1;
                                            free(Fy_total);
                                            goto chunk_cleanup;
                                        }

                                        size_t out_idx = 0;
                                        // Write output for each w and grid point inside |y|<=y_max.
                                        for (int t = 0; t < chunk; t++) {
                                            int iw = group_indices[g][t0 + t];
                                            double w = w_grid[iw];
                                            double Rmax1 = sqrt((double)n_gl / (2.0 * w));
                                            for (int jj = 0; jj < Ny_chunk; jj++) {
                                                for (int kk = 0; kk < Ny_chunk; kk++) {
                                                    int64_t idx = (int64_t)t * (int64_t)Ny_chunk * (int64_t)Ny_chunk + (int64_t)jj * (int64_t)Ny_chunk + (int64_t)kk;
                                                    double k1 = (double)jj - (double)(Ny_chunk / 2);
                                                    double k2 = (double)kk - (double)(Ny_chunk / 2);
                                                    double y1 = k1 * M_PI / (w * Rmax1);
                                                    double y2 = k2 * M_PI / (w * Rmax1);
                                                    if (fabs(y1) > y_max || fabs(y2) > y_max) {
                                                        continue;
                                                    }
                                                    double y = sqrt(y1*y1 + y2*y2);
                                                    double complex F = Fy_total[idx] * (w / (2.0 * I * M_PI)) * cexp(I * w * y * y / 2.0);
                                                    F += 1.0;
                                                    out_buf[out_idx++] = (OutputLine){w, y1, y2, creal(F), cimag(F)};
                                                }
                                            }
                                        }

                                        #pragma omp critical(file_write)
                                        {
                                            for (size_t i = 0; i < out_idx; i++) {
                                                fprintf(fout, "%.6e  %.6e  %.6e  %.6e  %.6e\n",
                                                        out_buf[i].w, out_buf[i].y1, out_buf[i].y2, out_buf[i].re, out_buf[i].im);
                                            }
                                        }

                                        #pragma omp critical(stdout_write)
                                             printf("n_gl=%d M=%lld n_transf=%d chunk=%d tid=%d Ny=%d coeff=%.6f s finufft=%.6f s (tiled)\n",
                                                 n_gl, (long long)M, n_transf, chunk, omp_get_thread_num(), Ny_chunk,
                                                 0.0, 0.0);

                                        free(out_buf);
                                        out_buf = NULL;
                                        free(Fy_total);
                                        Fy_total = NULL;
                                    }
                                    if (error_flag && Fy_total) {
                                        free(Fy_total);
                                        Fy_total = NULL;
                                    }
                                    Fy = NULL;
                                    c = NULL;
                                    x1 = NULL;
                                    x2 = NULL;
                                    r2 = NULL;
                                    W = NULL;
                                    goto chunk_cleanup;
                                }

                                x1 = (double*)malloc((size_t)M * sizeof(double));
                                x2 = (double*)malloc((size_t)M * sizeof(double));
                                r2 = (double*)malloc((size_t)M * sizeof(double));
                                W  = (double*)malloc((size_t)M * sizeof(double));
                                if (!x1 || !x2 || !r2 || !W) {
                                    #pragma omp critical(stderr_write)
                                    fprintf(stderr, "Allocation failed for quadrature arrays (n_gl=%d)\n", n_gl);
                                    #pragma omp atomic write
                                    error_flag = 1;
                                    goto chunk_cleanup;
                                }

                                // Build full source arrays for non-tiled path.
                                for (int j = 0; j < n_gl; j++) {
                                    for (int k = 0; k < n_gl; k++) {
                                        int64_t ll = (int64_t)j * (int64_t)n_gl + (int64_t)k;
                                        x1[ll] = x_gl[j]* M_PI;
                                        x2[ll] = x_gl[k] * M_PI;
                                        r2[ll] = x1[ll] * x1[ll] + x2[ll] * x2[ll];
                                        W[ll]  = w_gl[j] * w_gl[k];
                                    }
                                }

                                c = (double complex*)malloc((size_t)M * (size_t)chunk * sizeof(double complex));
                                if (!c) {
                                    #pragma omp critical(stderr_write)
                                    fprintf(stderr, "Allocation failed for c (n_gl=%d)\n", n_gl);
                                    #pragma omp atomic write
                                    error_flag = 1;
                                    goto chunk_cleanup;
                                }

                                double t_coeff_start = get_time_sec();
                                // Build coefficients for each w in the chunk.
                                for (int t = 0; t < chunk; t++) {
                                    int iw = group_indices[g][t0 + t];
                                    double w = w_grid[iw];
                                    double Rmax = sqrt((double)n_gl / (2.0 * w));
                                    double u_max_w = w * Rmax;
                                    double du = 0.02 * u_max_w;
                                    if (du <= 0.0) du = 1.0e-12;
                                    for (int64_t ll = 0; ll < M; ll++) {
                                        double u_j = sqrt(r2[ll]) * w * Rmax / M_PI;
                                        double window_u = 0.5 * (1.0 - tanh((u_j - u_max_w) / du));
                                        double x = u_j / w;
                                        double arg = x - 0.75 * Rmax;
                                        double numerator = 0.5 * (1.0 - tanh(arg));
                                        double psi_val = psi_xy(x1[ll]*Rmax / M_PI, x2[ll]*Rmax / M_PI) * numerator;
                                        double complex phaseA = cexp(I * w * x*x / 2.0);
                                        double complex phasePsi = cexp(-I * w * psi_val);
                                        c[(int64_t)t * M + ll] = window_u * W[ll] * phaseA * (phasePsi - 1.0)*Rmax*Rmax;    //  need factor of R^2 here for 2D integration weights
                                    }
                                }
                                double t_coeff_end = get_time_sec();
                                double elapsed_coeff = t_coeff_end - t_coeff_start;

                                Fy = (double complex*)malloc((size_t)chunk * (size_t)Ny_chunk * (size_t)Ny_chunk * sizeof(double complex));
                                if (!Fy) {
                                    #pragma omp critical(stderr_write)
                                    fprintf(stderr, "Allocation failed for Fy (n_gl=%d)\n", n_gl);
                                    #pragma omp atomic write
                                    error_flag = 1;
                                    goto chunk_cleanup;
                                }

                                double t_loc_start = get_time_sec();
                                int ier = finufft2d1many(
                                    chunk,
                                    M,
                                    x1, x2,
                                    c,
                                    iflag,
                                    eps,
                                    Ny_chunk, Ny_chunk,
                                    Fy,
                                    &opts
                                );
                                double t_loc_end = get_time_sec();
                                double elapsed_fft = t_loc_end - t_loc_start;

                                if (ier != 0) {
                                    #pragma omp critical(stderr_write)
                                    fprintf(stderr, "FINUFFT error code %d for n_gl=%d\n", ier, n_gl);
                                    goto chunk_cleanup;
                                }

                                size_t out_count = (size_t)chunk * (size_t)Ny_chunk * (size_t)Ny_chunk;
                                out_buf = (OutputLine*)malloc(out_count * sizeof(OutputLine));
                                if (!out_buf) {
                                    #pragma omp critical(stderr_write)
                                    fprintf(stderr, "Allocation failed for output buffer (n_gl=%d)\n", n_gl);
                                    #pragma omp atomic write
                                    error_flag = 1;
                                    goto chunk_cleanup;
                                }

                                size_t out_idx = 0;
                                // Write output for each w and grid point inside |y|<=y_max.
                                for (int t = 0; t < chunk; t++) {
                                    int iw = group_indices[g][t0 + t];
                                    double w = w_grid[iw];
                                    double Rmax1 = sqrt((double)n_gl / (2.0 * w));
                                    for (int jj = 0; jj < Ny_chunk; jj++) {
                                        for (int kk = 0; kk < Ny_chunk; kk++) {
                                            int64_t idx = (int64_t)t * (int64_t)Ny_chunk * (int64_t)Ny_chunk + (int64_t)jj * (int64_t)Ny_chunk + (int64_t)kk;
                                            double k1 = (double)jj - (double)(Ny_chunk / 2);
                                            double k2 = (double)kk - (double)(Ny_chunk / 2);
                                            double y1 = k1 * M_PI / (w * Rmax1);
                                            double y2 = k2 * M_PI / (w * Rmax1);
                                            if (fabs(y1) > y_max || fabs(y2) > y_max) {
                                                continue;
                                            }
                                            double y = sqrt(y1*y1 + y2*y2);
                                            double complex F = Fy[idx] * (w / (2.0 * I * M_PI)) * cexp(I * w * y * y / 2.0);
                                            F += 1.0;
                                            out_buf[out_idx++] = (OutputLine){w, y1, y2, creal(F), cimag(F)};
                                        }
                                    }
                                }

                                #pragma omp critical(file_write)
                                {
                                    for (size_t i = 0; i < out_idx; i++) {
                                        fprintf(fout, "%.6e  %.6e  %.6e  %.6e  %.6e\n",
                                                out_buf[i].w, out_buf[i].y1, out_buf[i].y2, out_buf[i].re, out_buf[i].im);
                                    }
                                }

                                    #pragma omp critical(stdout_write)
                                        printf("n_gl=%d M=%lld n_transf=%d chunk=%d tid=%d Ny=%d coeff=%.6f s finufft=%.6f s\n",
                                            n_gl, (long long)M, n_transf, chunk, omp_get_thread_num(), Ny_chunk,
                                        elapsed_coeff, elapsed_fft);

chunk_cleanup:
                                free(out_buf);
                                free(Fy);
                                free(c);
                                free(x1);
                                free(x2);
                                free(r2);
                                free(W);
                            }
                        }
                    }

task_cleanup:
                    free(x_gl);
                    free(w_gl);
task_end:
                    ;
                }
            }
        }
    }

    fclose(fout);
    printf("Output written to fresnel2d.out\n");

    // Persist tuned tile sizes so future runs skip auto-tuning.
    if (tile_cache_dirty) {
        save_tile_cache(tile_cache_path, n_groups, n_gl_values, tile_M_cache);
        printf("Tile cache saved to %s\n", tile_cache_path);
    }

    for (int g = 0; g < n_groups; g++) {
        free(group_indices[g]);
    }
    free(w_grid);

    double t_total_end = get_time_sec();
    double elapsed_total = t_total_end - t_total_start;
    printf("Total execution time: %.6f seconds\n", elapsed_total);

    return 0;
}

int load_gl_points(const char *filename, int max_count, double *absc, double *wght)
{
    FILE *f = fopen(filename, "r");
    if (!f) {
        perror(filename);
        return 0;
    }
    int count = 0;
    while (count < max_count && fscanf(f, "%lf %lf", &absc[count], &wght[count]) == 2) {
        count++;
    }
    fclose(f);
    return count;
}

static int load_tile_cache(const char *filename, int n_groups, const int *n_gl_values, int64_t *tile_M_cache)
{
    FILE *f = fopen(filename, "r");
    if (!f) return 0;
    int n_gl = 0;
    long long tile = 0;
    int count = 0;
    while (fscanf(f, "%d %lld", &n_gl, &tile) == 2) {
        for (int g = 0; g < n_groups; g++) {
            if (n_gl_values[g] == n_gl) {
                if (tile > 0) {
                    tile_M_cache[g] = (int64_t)tile;
                    count++;
                }
                break;
            }
        }
    }
    fclose(f);
    return count;
}

static void save_tile_cache(const char *filename, int n_groups, const int *n_gl_values, const int64_t *tile_M_cache)
{
    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "Warning: could not write tile cache to %s\n", filename);
        return;
    }
    for (int g = 0; g < n_groups; g++) {
        if (tile_M_cache[g] > 0) {
            fprintf(f, "%d %lld\n", n_gl_values[g], (long long)tile_M_cache[g]);
        }
    }
    fclose(f);
}