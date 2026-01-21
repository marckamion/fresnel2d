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

/* Example potential ψ(x1,x2). Replace with desired 2D potential. */
static double psi_xy(double x1, double x2)
{
    double r = sqrt(x1*x1 + x2*x2);
    double xc = 0.05;
    return sqrt(r*r + xc*xc) + xc * log((2.0*xc/(sqrt(r*r+xc*xc)+xc)));
}

/*
 * static int select_n_gl(double w)
 * {
 *     if (w < 10.0) return 1000;
 *     if (w < 20.0) return 2000;
 *     if (w < 30.0) return 3000;
 *     if (w < 40.0) return 4000;
 *     if (w < 50.0) return 5000;
 *     if (w < 60.0) return 6000;
 *     if (w < 70.0) return 7000;
 *     if (w < 80.0) return 8000;
 *     if (w < 90.0) return 9000;
 *     return 10000;
 * }
 */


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


int load_gl_points(const char *filename, int max_count, double *absc, double *wght);

int main(void)
{
    struct timespec t_total_start, t_total_end;
    clock_gettime(CLOCK_MONOTONIC, &t_total_start);

    // Multi-w parameters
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

    // Group w indices by n_gl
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
    opts.nthreads = 1; // one thread per FINUFFT call (parallelize over tasks)

    // Accuracy
    double eps = 1e-9;

    FILE *fout = fopen("fresnel2d.out", "w");
    if (fout == NULL) {
        fprintf(stderr, "Cannot open output file\n");
        return 1;
    }

    typedef struct {
        double w, y1, y2, re, im;
    } OutputLine;

    int error_flag = 0;
    omp_set_num_threads(12);
    omp_set_max_active_levels(2);

    #pragma omp parallel num_threads(12)
    {
        #pragma omp single
        {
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
                    snprintf(glfilename, sizeof(glfilename), "gl%d", n_gl);
                    int n_gl_actual = load_gl_points(glfilename, n_gl, x_gl, w_gl);
                    if (n_gl_actual != n_gl) {
                        fprintf(stderr, "Warning: requested %d GL points, got %d\n", n_gl, n_gl_actual);
                        n_gl = n_gl_actual;
                        M = (int64_t)n_gl * (int64_t)n_gl;
                    }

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

                                int use_tiling = (n_gl > 4000);
                                const int64_t tile_M_target = 2000000; // tune for cache/memory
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

                                struct timespec t_coeff_start, t_coeff_end;
                                clock_gettime(CLOCK_MONOTONIC, &t_coeff_start);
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
                                clock_gettime(CLOCK_MONOTONIC, &t_coeff_end);
                                double elapsed_coeff = (t_coeff_end.tv_sec - t_coeff_start.tv_sec) +
                                                       (t_coeff_end.tv_nsec - t_coeff_start.tv_nsec) / 1e9;

                                Fy = (double complex*)malloc((size_t)chunk * (size_t)Ny_chunk * (size_t)Ny_chunk * sizeof(double complex));
                                if (!Fy) {
                                    #pragma omp critical(stderr_write)
                                    fprintf(stderr, "Allocation failed for Fy (n_gl=%d)\n", n_gl);
                                    #pragma omp atomic write
                                    error_flag = 1;
                                    goto chunk_cleanup;
                                }

                                struct timespec t_loc_start, t_loc_end;
                                clock_gettime(CLOCK_MONOTONIC, &t_loc_start);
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
                                clock_gettime(CLOCK_MONOTONIC, &t_loc_end);
                                double elapsed_fft = (t_loc_end.tv_sec - t_loc_start.tv_sec) +
                                                     (t_loc_end.tv_nsec - t_loc_start.tv_nsec) / 1e9;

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

    for (int g = 0; g < n_groups; g++) {
        free(group_indices[g]);
    }
    free(w_grid);

    clock_gettime(CLOCK_MONOTONIC, &t_total_end);
    double elapsed_total = (t_total_end.tv_sec - t_total_start.tv_sec) +
                           (t_total_end.tv_nsec - t_total_start.tv_nsec) / 1e9;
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