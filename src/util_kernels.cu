#include "util_kernels.hpp"
#define MAX_GRID_DIM 65535
#include <type_traits> // Required for std::is_floating_point

namespace {
__global__ void scatter_row_freq_TOSI_kernel(const ComplexD *in, ComplexD *out,
                                             size_t row, size_t num_cols,
                                             size_t num_rows, size_t freq_size,
                                             double scale) {
  const size_t count = num_cols * freq_size;
  const size_t stride = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    const size_t col = i / freq_size;
    const size_t freq = i % freq_size;
    const size_t dst = (freq * num_cols + col) * num_rows + row;
    out[dst].x = scale * in[i].x;
    out[dst].y = scale * in[i].y;
  }
}
} // namespace

void UtilKernels::scatter_row_freq_TOSI(const ComplexD *in, ComplexD *out,
                                      size_t row, size_t num_cols, size_t num_rows,
                                      size_t freq_size, double scale, cudaStream_t stream) {
  const size_t count = num_cols * freq_size;
  if (count == 0) return;
  constexpr unsigned int threads = 256;
  const unsigned int blocks = std::min<size_t>((count - 1) / threads + 1, MAX_GRID_DIM);
  scatter_row_freq_TOSI_kernel<<<blocks, threads, 0, stream>>>(
      in, out, row, num_cols, num_rows, freq_size, scale);
  gpuErrchk(cudaPeekAtLastError());
}

typedef struct {
  int y, z;
} grid_factors_t;

template <typename T_complex, int TILE_SIZE, int EPT>
__global__ void swap_axes_kernel(T_complex *out, const T_complex *in, int np0,
                                 int np1, int np2, int fold_y, int fold_z) {
  // The shared memory tile now uses the templated complex type
  __shared__ T_complex tile[TILE_SIZE][TILE_SIZE + 1];

  size_t logical_block_x = blockIdx.x;
  size_t extra_y = 0, extra_z = 0;
  if (fold_y > 1) {
    extra_y = logical_block_x % fold_y;
    logical_block_x /= fold_y;
  }
  if (fold_z > 1) {
    extra_z = logical_block_x % fold_z;
    logical_block_x /= fold_z;
  }
  size_t bx = logical_block_x;
  size_t by = blockIdx.y + extra_y * gridDim.y;
  size_t bz = blockIdx.z + extra_z * gridDim.z;

  size_t lx = threadIdx.x, ly = threadIdx.y;
  size_t y = bz;

// Input: Each thread loads EPT elements along z_in
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    size_t z_in = ly + e * (TILE_SIZE / EPT) + TILE_SIZE * by;
    size_t x_in = lx + TILE_SIZE * bx;
    size_t ind_in = x_in + (y + z_in * (size_t)np1) * (size_t)np0;
    if (x_in < (size_t)np0 && z_in < (size_t)np2 && y < (size_t)np1) {
      tile[lx][ly + e * (TILE_SIZE / EPT)] = in[ind_in];
    }
  }

  __syncthreads();

// Output: Each thread writes EPT elements along x_out
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    size_t x_out = ly + e * (TILE_SIZE / EPT) + TILE_SIZE * bx;
    size_t z_out = lx + TILE_SIZE * by;
    size_t ind_out = z_out + (y + x_out * (size_t)np1) * (size_t)np2;
    if (z_out < (size_t)np2 && x_out < (size_t)np0 && y < (size_t)np1) {
      out[ind_out] = tile[ly + e * (TILE_SIZE / EPT)][lx];
    }
  }
}

//============================================================================//
//                      HOST LAUNCHER IMPLEMENTATION                          //
//============================================================================//

// This helper function does not depend on the data type and can remain
// unchanged.
static void set_grid_dims(const int *size, int d2, dim3 *block_dims,
                          dim3 *grid_dims, int elements_per_thread,
                          int tile_size, grid_factors_t *fold_factors) {
  block_dims->x = tile_size;
  block_dims->y = tile_size / elements_per_thread;
  block_dims->z = 1;

  int nblocks_x = (size[0] + tile_size - 1) / tile_size;
  if (d2 == 0)
    d2 = 1;
  int nblocks_y = (size[d2] + tile_size - 1) / tile_size;
  int nblocks_z = size[(d2 == 1) ? 2 : 1];

  int fold_y = 1, fold_z = 1;
  if (nblocks_y > MAX_GRID_DIM) {
    fold_y = (nblocks_y + MAX_GRID_DIM - 1) / MAX_GRID_DIM;
    nblocks_x *= fold_y;
    nblocks_y = MAX_GRID_DIM;
  }
  if (nblocks_z > MAX_GRID_DIM) {
    fold_z = (nblocks_z + MAX_GRID_DIM - 1) / MAX_GRID_DIM;
    nblocks_x *= fold_z;
    nblocks_z = MAX_GRID_DIM;
  }
  grid_dims->x = nblocks_x;
  grid_dims->y = nblocks_y;
  grid_dims->z = nblocks_z;

  if (fold_factors) {
    fold_factors->y = fold_y;
    fold_factors->z = fold_z;
  }
}

// The host function is now templated on T_complex
template <typename T_complex>
void UtilKernels::swap_axes_cutranspose(const T_complex *d_in, T_complex *d_out,
                                        const unsigned int num_cols,
                                        const unsigned int num_rows,
                                        const unsigned int block_size,
                                        cudaStream_t s) {
  int sz[3] = {(int)block_size, (int)num_cols, (int)num_rows};

  constexpr int EPT = 2;
  constexpr int TILE_SIZE = 32;

  dim3 block_dims, grid_dims;
  grid_factors_t fold_factors = {1, 1};

  set_grid_dims(sz, 2, &block_dims, &grid_dims, EPT, TILE_SIZE, &fold_factors);

  // The kernel call itself remains the same
  swap_axes_kernel<T_complex, TILE_SIZE, EPT><<<grid_dims, block_dims, 0, s>>>(
      d_out, d_in, sz[0], sz[1], sz[2], fold_factors.y, fold_factors.z);

  gpuErrchk(cudaPeekAtLastError());
}

// --- The explicit instantiations now match the simplified signature ---
template void
UtilKernels::swap_axes_cutranspose<ComplexF>(const ComplexF *, ComplexF *,
                                             unsigned int, unsigned int,
                                             unsigned int, cudaStream_t);

template void
UtilKernels::swap_axes_cutranspose<ComplexD>(const ComplexD *, ComplexD *,
                                             unsigned int, unsigned int,
                                             unsigned int, cudaStream_t);

//============================================================================//
//                  CASTING HELPERS (for internal kernel use)                 //
//============================================================================//

// Helper for casting primitive types (float, double)
template <typename T_in, typename T_out>
__device__ __forceinline__ void
perform_cast(const T_in &in, T_out &out,
             std::true_type /* is_floating_point */) {
  out = in;
}

// Helper for casting complex struct types
template <typename T_in, typename T_out>
__device__ __forceinline__ void
perform_cast(const T_in &in, T_out &out,
             std::false_type /* is_not_floating_point */) {
  out.x = in.x;
  out.y = in.y;
}

//============================================================================//
//            GENERIC KERNEL IMPLEMENTATIONS (Input and Output Types)         //
//============================================================================//

template <typename T_in, typename T_out>
__global__ void cast_kernel(const T_in *d_in, T_out *d_out,
                            const unsigned int size) {
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    perform_cast(d_in[idx], d_out[idx],
                 typename std::is_floating_point<T_in>::type());
  }
}

template <typename T_in, typename T_out>
__global__ void pad_vector_kernel(const T_in *d_in, T_out *d_pad,
                                  const unsigned int padded_size) {
  const size_t unpadded_size = padded_size / 2;
  const T_in *block_in_base = d_in + (size_t)blockIdx.x * unpadded_size;
  T_out *block_pad_base = d_pad + (size_t)blockIdx.x * padded_size;

  for (size_t j = threadIdx.x; j < padded_size; j += blockDim.x) {
    if (j < unpadded_size) {
      // Perform the combined copy and cast operation
      perform_cast(block_in_base[j], block_pad_base[j],
                   typename std::is_floating_point<T_in>::type());
    } else {
      // Zero out the padding using the default constructor T_out() -> 0.0 or
      // {0.0, 0.0}
      block_pad_base[j] = T_out();
    }
  }
}

template <typename T_in, typename T_out>
__global__ void unpad_vector_kernel(const T_in *d_in, T_out *d_unpad,
                                    const unsigned int padded_size) {
  const size_t unpadded_size = padded_size / 2;
  const T_in *block_in_base = d_in + (size_t)blockIdx.x * padded_size;
  T_out *block_unpad_base = d_unpad + (size_t)blockIdx.x * unpadded_size;

  for (size_t j = threadIdx.x; j < unpadded_size; j += blockDim.x) {
    // Perform the combined copy and cast operation
    perform_cast(block_in_base[j], block_unpad_base[j],
                 typename std::is_floating_point<T_in>::type());
  }
}

template <typename T_in, typename T_out>
__global__ void repad_vector_kernel(const T_in *d_in, T_out *d_out,
                                    const unsigned int padded_size) {
  const size_t unpadded_size = padded_size / 2;
  const T_in *block_in_base = d_in + (size_t)blockIdx.x * padded_size;
  T_out *block_out_base = d_out + (size_t)blockIdx.x * padded_size;

  for (size_t j = threadIdx.x; j < padded_size; j += blockDim.x) {
    if (j < unpadded_size) {
      perform_cast(block_in_base[j], block_out_base[j],
                   typename std::is_floating_point<T_in>::type());
    } else {
      block_out_base[j] = T_out();
    }
  }

  __syncthreads();

  if (threadIdx.x == 0 && (padded_size % 2 == 1)) {
    size_t nyquist_real_idx = padded_size / 2;
    if (nyquist_real_idx + 1 < padded_size) {
      block_out_base[nyquist_real_idx + 1] = T_out();
    }
  }
}

//============================================================================//
//                      HOST LAUNCHER IMPLEMENTATIONS                         //
//============================================================================//

template <typename T_in, typename T_out>
void UtilKernels::cast_vector(const T_in *const d_in, T_out *const d_out,
                              const unsigned int size, cudaStream_t s) {
  if (size == 0)
    return;
  cast_kernel<T_in, T_out>
      <<<(size + 255) / 256, 256, 0, s>>>(d_in, d_out, size);
  gpuErrchk(cudaPeekAtLastError());
}

template <typename T_in, typename T_out>
void UtilKernels::pad_vector(const T_in *const d_in, T_out *const d_pad,
                             const unsigned int num_blocks,
                             const unsigned int padded_size, cudaStream_t s) {
  if (padded_size == 0)
    return;
  pad_vector_kernel<T_in, T_out>
      <<<num_blocks, MAX_BLOCK_SIZE, 0, s>>>(d_in, d_pad, padded_size);
  gpuErrchk(cudaPeekAtLastError());
}

template <typename T_in, typename T_out>
void unpad_vector(const T_in *const d_in, T_out *const d_unpad,
                  const unsigned int num_blocks, const unsigned int padded_size,
                  cudaStream_t s) {
  if (padded_size == 0)
    return;
  unpad_vector_kernel<T_in, T_out>
      <<<num_blocks, MAX_BLOCK_SIZE, 0, s>>>(d_in, d_unpad, padded_size);
  gpuErrchk(cudaPeekAtLastError());
}

template <typename T_in, typename T_out>
void repad_vector(const T_in *const d_in, T_out *const d_repad,
                  const unsigned int num_blocks, const unsigned int padded_size,
                  cudaStream_t s) {
  if (padded_size == 0)
    return;
  repad_vector_kernel<T_in, T_out>
      <<<num_blocks, MAX_BLOCK_SIZE, 0, s>>>(d_in, d_repad, padded_size);
  gpuErrchk(cudaPeekAtLastError());
}

template <typename T_in, typename T_out>
void UtilKernels::unpad_repad_vector(const T_in *const d_in, T_out *const d_out,
                                     const unsigned int num_blocks,
                                     const unsigned int padded_size,
                                     const bool unpad, cudaStream_t s) {
  if (unpad) {
    unpad_vector<T_in, T_out>(d_in, d_out, num_blocks, padded_size, s);
  } else {
    repad_vector<T_in, T_out>(d_in, d_out, num_blocks, padded_size, s);
  }
}

__global__ void permute_kij_to_jik_kernel(const ComplexD *__restrict__ in,
                                          ComplexD *__restrict__ out, unsigned int n_k,
                                          unsigned int n_i, unsigned int n_j) {
  __shared__ ComplexD tile[32][33];
  const unsigned int k0 = blockIdx.x * 32, j0 = blockIdx.y * 32, i = blockIdx.z;
  for (unsigned int r = threadIdx.y; r < 32; r += blockDim.y) {
    const unsigned int k = k0 + r, j = j0 + threadIdx.x;
    if (k < n_k && j < n_j)
      tile[r][threadIdx.x] = in[((size_t)k * n_i + i) * n_j + j];
  }
  __syncthreads();
  for (unsigned int r = threadIdx.y; r < 32; r += blockDim.y) {
    const unsigned int j = j0 + r, k = k0 + threadIdx.x;
    if (k < n_k && j < n_j)
      out[((size_t)j * n_i + i) * n_k + k] = tile[threadIdx.x][r];
  }
}

void UtilKernels::permute_kij_to_jik(const ComplexD *d_in, ComplexD *d_out,
                                     unsigned int n_k, unsigned int n_i,
                                     unsigned int n_j, cudaStream_t s) {
  if (n_k == 0 || n_i == 0 || n_j == 0)
    return;
  dim3 grid((n_k + 31) / 32, (n_j + 31) / 32, n_i), block(32, 8);
  permute_kij_to_jik_kernel<<<grid, block, 0, s>>>(d_in, d_out, n_k, n_i, n_j);
  gpuErrchk(cudaPeekAtLastError());
}

//============================================================================//
//                      EXPLICIT TEMPLATE INSTANTIATIONS                      //
//============================================================================//

// --- cast_vector: For pure precision changes of the same type category ---
template void UtilKernels::cast_vector<float, double>(const float *, double *,
                                                      unsigned int,
                                                      cudaStream_t);
template void UtilKernels::cast_vector<double, float>(const double *, float *,
                                                      unsigned int,
                                                      cudaStream_t);
template void UtilKernels::cast_vector<ComplexF, ComplexD>(const ComplexF *,
                                                           ComplexD *,
                                                           unsigned int,
                                                           cudaStream_t);
template void UtilKernels::cast_vector<ComplexD, ComplexF>(const ComplexD *,
                                                           ComplexF *,
                                                           unsigned int,
                                                           cudaStream_t);

// --- pad_vector: For padding REAL -> REAL, with optional precision change ---
template void UtilKernels::pad_vector<float, float>(const float *, float *,
                                                    unsigned int, unsigned int,
                                                    cudaStream_t);
template void UtilKernels::pad_vector<double, double>(const double *, double *,
                                                      unsigned int,
                                                      unsigned int,
                                                      cudaStream_t);
template void UtilKernels::pad_vector<float, double>(const float *, double *,
                                                     unsigned int, unsigned int,
                                                     cudaStream_t);
template void UtilKernels::pad_vector<double, float>(const double *, float *,
                                                     unsigned int, unsigned int,
                                                     cudaStream_t);

// Unpad

template void UtilKernels::unpad_repad_vector<float, float>(
    const float *, float *, unsigned int, unsigned int, bool, cudaStream_t);
template void UtilKernels::unpad_repad_vector<double, double>(
    const double *, double *, unsigned int, unsigned int, bool, cudaStream_t);
template void UtilKernels::unpad_repad_vector<float, double>(
    const float *, double *, unsigned int, unsigned int, bool, cudaStream_t);
template void UtilKernels::unpad_repad_vector<double, float>(
    const double *, float *, unsigned int, unsigned int, bool, cudaStream_t);

// Extend vector kernels (only double for now)
// -----------------------------------------------------------------------------
//                                    KERNELS
// -----------------------------------------------------------------------------
__global__ void extend_vector_kernel(const double *d_in, double *d_out,
                                     size_t num_blocks,
                                     size_t current_block_size,
                                     size_t new_block_size) {
  for (size_t bid = blockIdx.x; bid < num_blocks; bid += gridDim.x) {
    const double *block_in_ptr = d_in + (bid * current_block_size);
    double *block_out_ptr = d_out + (bid * new_block_size);

    for (size_t i = threadIdx.x; i < new_block_size; i += blockDim.x) {
      if (i < current_block_size) {
        block_out_ptr[i] = block_in_ptr[i];
      } else {
        block_out_ptr[i] = 0.0;
      }
    }
  }
}

__global__ void shrink_vector_kernel(const double *d_in, double *d_out,
                                     size_t num_blocks,
                                     size_t current_block_size,
                                     size_t new_block_size) {
  for (size_t bid = blockIdx.x; bid < num_blocks; bid += gridDim.x) {
    const double *block_in_ptr = d_in + (bid * current_block_size);
    double *block_out_ptr = d_out + (bid * new_block_size);

    for (size_t i = threadIdx.x; i < new_block_size; i += blockDim.x) {
      block_out_ptr[i] = block_in_ptr[i];
    }
  }
}

__global__ void elementwise_multiply_kernel(const double *d_in1,
                                            const double *d_in2, double *d_out,
                                            size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = d_in1[i] * d_in2[i];
  }
}

__global__ void elementwise_divide_kernel(const double *d_in1,
                                          const double *d_in2, double *d_out,
                                          size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = d_in1[i] / d_in2[i];
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHERS
// -----------------------------------------------------------------------------
void UtilKernels::extend_vector(const double *d_in, double *d_out,
                                size_t num_blocks, size_t current_block_size,
                                size_t new_block_size, cudaStream_t s) {
  unsigned int threads_per_block = 256;
  unsigned int grid_size =
      (num_blocks > 16384) ? 16384 : (unsigned int)num_blocks;

  extend_vector_kernel<<<grid_size, threads_per_block, 0, s>>>(
      d_in, d_out, num_blocks, current_block_size, new_block_size);

  gpuErrchk(cudaPeekAtLastError());
}

void UtilKernels::shrink_vector(const double *d_in, double *d_out,
                                size_t num_blocks, size_t current_block_size,
                                size_t new_block_size, cudaStream_t s) {
  unsigned int threads_per_block = 256;
  unsigned int grid_size =
      (num_blocks > 16384) ? 16384 : (unsigned int)num_blocks;

  shrink_vector_kernel<<<grid_size, threads_per_block, 0, s>>>(
      d_in, d_out, num_blocks, current_block_size, new_block_size);

  gpuErrchk(cudaPeekAtLastError());
}

void UtilKernels::elementwise_multiply(const double *d_in1, const double *d_in2,
                                       double *d_out, size_t size,
                                       cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_multiply_kernel<<<blocks, threads_per_block, 0, s>>>(d_in1, d_in2,
                                                                   d_out, size);
}

void UtilKernels::elementwise_divide(const double *d_in1, const double *d_in2,
                                     double *d_out, size_t size,
                                     cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_divide_kernel<<<blocks, threads_per_block, 0, s>>>(d_in1, d_in2,
                                                                 d_out, size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_inverse_kernel(const double *d_in, double *d_out,
                                           size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = 1.0 / d_in[i];
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_inverse(const double *d_in, double *d_out,
                                      size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_inverse_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out,
                                                                  size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_power_kernel(const double *d_in, double *d_out,
                                         double exponent, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    // Uses the CUDA math device function pow()
    d_out[i] = pow(d_in[i], exponent);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_power(const double *d_in, double *d_out,
                                    double exponent, size_t size,
                                    cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_power_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out,
                                                                exponent, size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void add_scalar_kernel(const double *d_in, double *d_out,
                                  double scalar, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = d_in[i] + scalar;
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::add_scalar(const double *d_in, double *d_out, double scalar,
                             size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  add_scalar_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out, scalar,
                                                         size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_multiply_add_kernel(const double *d_x,
                                                const double *d_y,
                                                const double *d_z,
                                                double *d_out, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    // fma(x, y, z) computes (x * y) + z as a single hardware operation
    d_out[i] = fma(d_x[i], d_y[i], d_z[i]);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_multiply_add(const double *d_x, const double *d_y,
                                           const double *d_z, double *d_out,
                                           size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_multiply_add_kernel<<<blocks, threads_per_block, 0, s>>>(
      d_x, d_y, d_z, d_out, size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_sign_kernel(const double *d_in, double *d_out,
                                        size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    double x = d_in[i];
    d_out[i] = (x > 0.0) - (x < 0.0);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_sign(const double *d_in, double *d_out,
                                   size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_sign_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out,
                                                               size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_abs_kernel(const double *d_in, double *d_out,
                                       size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = fabs(d_in[i]);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_abs(const double *d_in, double *d_out, size_t size,
                                  cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_abs_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out,
                                                              size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_max_kernel(const double *d_in1, const double *d_in2,
                                       double *d_out, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = fmax(d_in1[i], d_in2[i]);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_max(const double *d_in1, const double *d_in2,
                                  double *d_out, size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_max_kernel<<<blocks, threads_per_block, 0, s>>>(d_in1, d_in2,
                                                              d_out, size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void elementwise_min_kernel(const double *d_in1, const double *d_in2,
                                       double *d_out, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = fmin(d_in1[i], d_in2[i]);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::elementwise_min(const double *d_in1, const double *d_in2,
                                  double *d_out, size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  elementwise_min_kernel<<<blocks, threads_per_block, 0, s>>>(d_in1, d_in2,
                                                              d_out, size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void max_scalar_kernel(const double *d_in, double *d_out,
                                  double scalar, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = fmax(d_in[i], scalar);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::max_scalar(const double *d_in, double *d_out, double scalar,
                             size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  max_scalar_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out, scalar,
                                                         size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void min_scalar_kernel(const double *d_in, double *d_out,
                                  double scalar, size_t size) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    d_out[i] = fmin(d_in[i], scalar);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::min_scalar(const double *d_in, double *d_out, double scalar,
                             size_t size, cudaStream_t s) {
  if (size == 0)
    return;

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  min_scalar_kernel<<<blocks, threads_per_block, 0, s>>>(d_in, d_out, scalar,
                                                         size);
}

namespace {
__device__ double atomicMaxDouble(double *address, double val) {
  unsigned long long int *address_as_ull =
      reinterpret_cast<unsigned long long int *>(address);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                  __double_as_longlong(fmax(val, __longlong_as_double(assumed))));
  } while (assumed != old);
  return __longlong_as_double(old);
}

__device__ double atomicMinDouble(double *address, double val) {
  unsigned long long int *address_as_ull =
      reinterpret_cast<unsigned long long int *>(address);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                  __double_as_longlong(fmin(val, __longlong_as_double(assumed))));
  } while (assumed != old);
  return __longlong_as_double(old);
}
} // namespace

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void reduce_max_kernel(const double *d_in, double *d_out,
                                  size_t size) {
  double thread_max = -INFINITY;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    thread_max = fmax(thread_max, d_in[i]);
  }

  extern __shared__ double sdata[];
  sdata[threadIdx.x] = thread_max;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sdata[threadIdx.x] = fmax(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    atomicMaxDouble(d_out, sdata[0]);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::reduce_max(const double *d_in, double *d_out, size_t size,
                             cudaStream_t s) {
  if (size == 0)
    return;

  double init = -INFINITY;
  gpuErrchk(cudaMemcpyAsync(d_out, &init, sizeof(double), cudaMemcpyHostToDevice,
                            s));

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  reduce_max_kernel<<<blocks, threads_per_block, threads_per_block * sizeof(double),
                      s>>>(d_in, d_out, size);
}

// -----------------------------------------------------------------------------
//                                    KERNEL
// -----------------------------------------------------------------------------
__global__ void reduce_min_kernel(const double *d_in, double *d_out,
                                  size_t size) {
  double thread_min = INFINITY;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)blockDim.x * gridDim.x) {
    thread_min = fmin(thread_min, d_in[i]);
  }

  extern __shared__ double sdata[];
  sdata[threadIdx.x] = thread_min;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sdata[threadIdx.x] = fmin(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    atomicMinDouble(d_out, sdata[0]);
  }
}

// -----------------------------------------------------------------------------
//                                HOST LAUNCHER
// -----------------------------------------------------------------------------
void UtilKernels::reduce_min(const double *d_in, double *d_out, size_t size,
                             cudaStream_t s) {
  if (size == 0)
    return;

  double init = INFINITY;
  gpuErrchk(cudaMemcpyAsync(d_out, &init, sizeof(double), cudaMemcpyHostToDevice,
                            s));

  unsigned int threads_per_block = 256;
  size_t blocks_calc = (size + threads_per_block - 1) / threads_per_block;
  unsigned int blocks =
      (blocks_calc > 16384) ? 16384 : (unsigned int)blocks_calc;

  reduce_min_kernel<<<blocks, threads_per_block, threads_per_block * sizeof(double),
                      s>>>(d_in, d_out, size);
}