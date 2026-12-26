#include <cmath>

#include <vector>
#include <algorithm>
#include <thread>

#include "Python.h"
#include "numpy/arrayobject.h"

#include "kdtree.h"
#include "geometry.h"


typedef geometry::Point<double, 3> Point;

static char module_docstring[] = "Discrete natural neighbor interpolation in 3D.";

static char griddata_docstring[] = "Calculate the natural neighbor interpolation of a dataset.";

static PyObject* cnaturalneighbor_griddata(PyObject* self, PyObject* args);

static PyMethodDef module_methods[] = {
    {"griddata", cnaturalneighbor_griddata, METH_VARARGS, griddata_docstring},
    {NULL, NULL, 0, NULL}
};

/* 
The macros below are for backward compatibility with Python 2.
Here, the functions used to creating and initializing modules
differ in both their names and their signatures.

Module initialization 
    2: init<name>, void function (does not return a value)
    3: PyInit_<name>, returns either PyObject/NULL for success/failure
Module creation
    2: Py_InitModule3, takes three input arguments
    3: PyModule_Create, takes input args in a single struct

For more, see http://python3porting.com/cextensions.html
*/
#if PY_MAJOR_VERSION >= 3
    #define MOD_ERROR_VAL NULL
    #define MOD_SUCCESS_VAL(val) val
    #define MOD_INIT(name) PyMODINIT_FUNC PyInit_##name(void)
    #define MOD_DEF(ob, name, doc, methods) \
        static struct PyModuleDef module = { \
            PyModuleDef_HEAD_INIT, name, doc, -1, methods, }; \
        ob = PyModule_Create(&module);
#else
    #define MOD_ERROR_VAL
    #define MOD_SUCCESS_VAL(val)
    #define MOD_INIT(name) PyMODINIT_FUNC init##name(void)
    #define MOD_DEF(ob, name, doc, methods) \
        ob = Py_InitModule3(name, methods, doc);
#endif

MOD_INIT(cnaturalneighbor) {
    PyObject* m;

    MOD_DEF(m, "cnaturalneighbor", module_docstring, module_methods);

    if (m == NULL) {
        return MOD_ERROR_VAL;
    }

    import_array();

    return MOD_SUCCESS_VAL(m);
}

struct VoxelNearest {
    double value;
    double distance;
    long roi_radius;
};

static void compute_nearest_slice(
        std::size_t i_begin,
        std::size_t i_end,
        std::size_t ni,
        std::size_t nj,
        std::size_t nk,
        const kdtree::kdtree<double> *tree,
        VoxelNearest *nearest_grid) {
    const long max_radius = static_cast<long>(std::max(ni, std::max(nj, nk)));
    const double max_radius_d = static_cast<double>(max_radius);
    for (std::size_t i = i_begin; i < i_end; ++i) {
        const double di = static_cast<double>(i);
        for (std::size_t j = 0; j < nj; ++j) {
            const double dj = static_cast<double>(j);
            const std::size_t row_base = nj * nk * i + nk * j;
            for (std::size_t k = 0; k < nk; ++k) {
                const auto nearest = tree->nearest_iterative(Point(di, dj, static_cast<double>(k)));
                const double r_d = std::ceil(std::sqrt(nearest.distance));
                const long radius = (r_d >= max_radius_d)
                        ? max_radius
                        : (r_d > 0.0 ? static_cast<long>(r_d) : 0L);
                nearest_grid[row_base + k] = VoxelNearest {nearest.value, nearest.distance, radius};
            }
        }
    }
}

static void scatter_region(
        long i_lo, long i_hi,
        long j_lo, long j_hi,
        long k_lo, long k_hi,
        std::size_t ni,
        std::size_t nj,
        std::size_t nk,
        const VoxelNearest *nearest_grid,
        double *interp_values_ptr,
        unsigned long *contribution_counter) {
    if (i_lo > i_hi || j_lo > j_hi || k_lo > k_hi) {
        return;
    }

    const std::size_t stride_i = nj * nk;

    for (std::size_t i = 0; i < ni; ++i) {
        const long il = static_cast<long>(i);
        for (std::size_t j = 0; j < nj; ++j) {
            const long jl = static_cast<long>(j);
            const VoxelNearest *nearest_row = nearest_grid + stride_i * i + nk * j;
            for (std::size_t k = 0; k < nk; ++k) {
                const VoxelNearest &vn = nearest_row[k];
                const long roi_radius = vn.roi_radius;

                const long i_roi_min = std::max(i_lo, il - roi_radius);
                const long i_roi_max = std::min(i_hi, il + roi_radius);
                if (i_roi_min > i_roi_max) {
                    continue;
                }

                const long j_roi_min = std::max(j_lo, jl - roi_radius);
                const long j_roi_max = std::min(j_hi, jl + roi_radius);
                if (j_roi_min > j_roi_max) {
                    continue;
                }

                const long kl = static_cast<long>(k);
                const long k_roi_min = std::max(k_lo, kl - roi_radius);
                const long k_roi_max = std::min(k_hi, kl + roi_radius);
                if (k_roi_min > k_roi_max) {
                    continue;
                }

                const double distance_sq = vn.distance;
                const double val = vn.value;
                const long d_lo = std::abs(kl - k_roi_min);
                const long d_hi = std::abs(k_roi_max - kl);
                const long k_limit = std::max(d_lo, d_hi);
                const double k_limit_sq = static_cast<double>(k_limit) * static_cast<double>(k_limit);

                for (long i_roi = i_roi_min; i_roi <= i_roi_max; ++i_roi) {
                    const double di = static_cast<double>(il - i_roi);
                    const double deltai_2 = di * di;
                    if (deltai_2 > 0.0 && deltai_2 >= distance_sq) {
                        continue;
                    }
                    const std::size_t indice_i_component = stride_i * static_cast<std::size_t>(i_roi);

                    for (long j_roi = j_roi_min; j_roi <= j_roi_max; ++j_roi) {
                        const double dj = static_cast<double>(jl - j_roi);
                        const double dist_ij = deltai_2 + dj * dj;
                        if (dist_ij > 0.0 && dist_ij >= distance_sq) {
                            continue;
                        }

                        long k_start;
                        long k_end;
                        if (dist_ij + k_limit_sq < distance_sq) {
                            k_start = k_roi_min;
                            k_end = k_roi_max;
                        } else if (dist_ij < distance_sq) {
                            const double rem = distance_sq - dist_ij;
                            long dk_max = static_cast<long>(std::sqrt(rem));
                            while (dk_max > 0 && dist_ij + static_cast<double>(dk_max) * static_cast<double>(dk_max) >= distance_sq) {
                                --dk_max;
                            }
                            while (dist_ij + static_cast<double>(dk_max + 1) * static_cast<double>(dk_max + 1) < distance_sq) {
                                ++dk_max;
                            }
                            k_start = std::max(k_roi_min, kl - dk_max);
                            k_end = std::min(k_roi_max, kl + dk_max);
                            if (k_start > k_end) {
                                continue;
                            }
                        } else if (dist_ij == 0.0) {
                            // dist_ij == 0.0 and distance_sq <= 0.0 (or NaN): only k_roi == k contributes.
                            if (kl < k_roi_min || kl > k_roi_max) {
                                continue;
                            }
                            k_start = kl;
                            k_end = kl;
                        } else {
                            continue;
                        }

                        const std::size_t row_base = indice_i_component + nk * static_cast<std::size_t>(j_roi);
                        double *val_row = interp_values_ptr + row_base;
                        unsigned long *cnt_row = contribution_counter + row_base;
                        for (long k_roi = k_start; k_roi <= k_end; ++k_roi) {
                            val_row[k_roi] += val;
                            cnt_row[k_roi] += 1;
                        }
                    }
                }
            }
        }
    }
}

void inner_loop(
        int thread_number,
        std::size_t ni,
        std::size_t nj,
        std::size_t nk,
        const VoxelNearest *nearest_grid,
        double* interp_values_ptr,
        unsigned long *contribution_counter) {
    const long i_middle = static_cast<long>(ni / 2);
    const long j_middle = static_cast<long>(nj / 2);
    const long k_middle = static_cast<long>(nk / 2);

    const long i_lo = ((thread_number >> 0) & 1) ? 0 : (i_middle + 1);
    const long i_hi = ((thread_number >> 0) & 1) ? i_middle : (static_cast<long>(ni) - 1);

    const long j_lo = ((thread_number >> 1) & 1) ? 0 : (j_middle + 1);
    const long j_hi = ((thread_number >> 1) & 1) ? j_middle : (static_cast<long>(nj) - 1);

    const long k_lo = ((thread_number >> 2) & 1) ? 0 : (k_middle + 1);
    const long k_hi = ((thread_number >> 2) & 1) ? k_middle : (static_cast<long>(nk) - 1);

    scatter_region(
            i_lo, i_hi, j_lo, j_hi, k_lo, k_hi,
            ni, nj, nk, nearest_grid, interp_values_ptr, contribution_counter);
}


static PyObject* cnaturalneighbor_griddata(PyObject* self, PyObject* args) {
    PyArrayObject *known_points_ijk, *known_values, *interp_values;

    if (!PyArg_ParseTuple(args, "O!O!O!",
                &PyArray_Type, &known_points_ijk,
                &PyArray_Type, &known_values,
                &PyArray_Type, &interp_values)) {
        return NULL;
    }

    npy_intp* known_points_ijk_dims = PyArray_DIMS(known_points_ijk);
    std::size_t num_known_points = known_points_ijk_dims[0];

    npy_intp* interp_values_shape = PyArray_DIMS(interp_values);
    std::size_t ni = interp_values_shape[0];
    std::size_t nj = interp_values_shape[1];
    std::size_t nk = interp_values_shape[2];

    double* interp_values_ptr = (double*)PyArray_GETPTR1(interp_values, 0);

    kdtree::kdtree<double> tree;
    for (std::size_t i = 0; i < num_known_points; i++) {
        Point p {
            *(double*)PyArray_GETPTR2(known_points_ijk, i, 0),
            *(double*)PyArray_GETPTR2(known_points_ijk, i, 1),
            *(double*)PyArray_GETPTR2(known_points_ijk, i, 2)
        };
        double v {*(double*)PyArray_GETPTR1(known_values, i)};
        tree.add(p, v);
    }
    tree.build();

    const std::size_t total_voxels = ni * nj * nk;
    std::vector<unsigned long> contribution_counter(total_voxels, 0);
    std::vector<VoxelNearest> nearest_grid(total_voxels);

    const std::size_t num_threads = 8;
    if (total_voxels <= 4096) {
        compute_nearest_slice(0, ni, ni, nj, nk, &tree, nearest_grid.data());
        scatter_region(
                0, static_cast<long>(ni) - 1,
                0, static_cast<long>(nj) - 1,
                0, static_cast<long>(nk) - 1,
                ni, nj, nk, nearest_grid.data(),
                interp_values_ptr, contribution_counter.data());
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        const std::size_t active_nearest_threads = std::min(num_threads, ni);
        for (std::size_t t = 0; t < active_nearest_threads; ++t) {
            const std::size_t i_begin = (ni * t) / active_nearest_threads;
            const std::size_t i_end = (ni * (t + 1)) / active_nearest_threads;
            threads.push_back(std::thread(
                    &compute_nearest_slice,
                    i_begin, i_end, ni, nj, nk, &tree, nearest_grid.data()));
        }
        for (auto& th : threads) {
            th.join();
        }

        threads.clear();
        for (std::size_t thread_number = 0; thread_number < num_threads; thread_number++) {
            threads.push_back(std::thread(&inner_loop,
                    static_cast<int>(thread_number),
                    ni,
                    nj,
                    nk,
                    nearest_grid.data(),
                    interp_values_ptr,
                    contribution_counter.data()));
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    for (std::size_t idx = 0; idx < total_voxels; ++idx) {
        if (contribution_counter[idx] != 0) {
            interp_values_ptr[idx] /= static_cast<double>(contribution_counter[idx]);
        }
    }

    Py_RETURN_NONE;
}
