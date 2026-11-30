#include "Vector.hpp"
#include "util_kernels.hpp"
#include <cublas_v2.h>
#include <limits>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <hdf5.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// Vector file I/O helpers (init_vec_from_file / save).
//
// A vector file holds one 1-D dataset "vec" and each rank of the vector's grid
// communicator owns one contiguous slab of it.  The ranks therefore read and
// write their slabs independently with pread()/pwrite() at the dataset's file
// offset, using a few threads per rank, instead of collective MPI-IO (which
// routes every byte through ROMIO's two-phase aggregators, even on a 1-rank
// communicator).  HDF5 (default sec2 driver) is still used for all metadata.
// Each thread moves its chunk between host and device right after reading /
// right before writing it, so the PCIe copies overlap the file I/O.
//
//  FFTMATVEC_IO_THREADS=n        threads per rank for the bulk transfer
//                                (default 8 for vectors).
//  FFTMATVEC_LOAD_TIMING=1       print phase timings (max over the grid ranks).
//  FFTMATVEC_VEC_COLLECTIVE_IO=1 use the previous collective MPI-IO code for
//                                both reading and writing.
// ---------------------------------------------------------------------------
namespace {

bool env_flag(const char *name) {
  const char *env = std::getenv(name);
  return env != nullptr && std::atoi(env) != 0;
}

int vec_io_threads() {
  // One slab per rank, so the threads all work on the same file; 8 measured
  // ~1.5x faster than 4 for a single-rank 8 GB read on Perlmutter scratch.
  int n_threads = 8;
  if (const char *env = std::getenv("FFTMATVEC_IO_THREADS")) {
    const int v = std::atoi(env);
    if (v > 0)
      n_threads = v;
  }
  return n_threads;
}

// Transfer granularity; chunk boundaries are aligned to multiples of this in
// absolute file offsets (a multiple of the Lustre stripe size), so no two
// threads touch the same stripe.
constexpr size_t kVecIoChunk = (size_t)64 << 20;

// Read (write == false) or write `bytes` bytes at file offset `file_off` of
// `fd` into/from the host buffer `buf`, with up to n_threads threads.  Short
// transfers are continued; EINTR is retried.  If d_buf is not null it is the
// device buffer matching buf: each chunk is copied to the device after it has
// been read, or from the device before it is written.  Returns an empty string
// on success, otherwise an error description.
std::string parallel_pio(int fd, char *buf, size_t bytes, size_t file_off,
                         bool write, int n_threads,
                         const std::string &filename, char *d_buf = nullptr) {
  if (bytes == 0)
    return "";
  const size_t first_chunk = file_off / kVecIoChunk;
  const size_t n_chunks = (file_off + bytes - 1) / kVecIoChunk - first_chunk + 1;
  if ((size_t)n_threads > n_chunks)
    n_threads = (int)n_chunks;

  int device = 0;
  if (d_buf != nullptr)
    gpuErrchk(cudaGetDevice(&device));

  std::string error_msg;
  bool failed = false;
#pragma omp parallel num_threads(n_threads)
  {
    // The current device is per thread.
    const cudaError_t set_err =
        (d_buf != nullptr) ? cudaSetDevice(device) : cudaSuccess;

#pragma omp for schedule(dynamic, 1)
    for (size_t k = 0; k < n_chunks; k++) {
      bool skip;
#pragma omp atomic read
      skip = failed;
      if (skip)
        continue;

      const size_t lo = std::max(file_off, (first_chunk + k) * kVecIoChunk);
      const size_t hi =
          std::min(file_off + bytes, (first_chunk + k + 1) * kVecIoChunk);
      char *p = buf + (lo - file_off);
      char *d_p = (d_buf != nullptr) ? d_buf + (lo - file_off) : nullptr;
      size_t remaining = hi - lo;
      off_t pos = (off_t)lo;
      std::string err;
      if (set_err != cudaSuccess)
        err = std::string("cudaSetDevice: ") + cudaGetErrorString(set_err);
      if (err.empty() && write && d_p != nullptr) {
        const cudaError_t e = cudaMemcpy(p, d_p, remaining, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess)
          err = std::string("cudaMemcpy D2H: ") + cudaGetErrorString(e);
      }
      while (err.empty() && remaining > 0) {
        const ssize_t got = write ? pwrite(fd, p, remaining, pos)
                                  : pread(fd, p, remaining, pos);
        if (got < 0 && errno == EINTR)
          continue;
        if (got <= 0) {
          err = std::string(write ? "short write to " : "short read from ") +
                filename +
                (got < 0 ? std::string(": ") + std::strerror(errno)
                         : std::string(write ? " (0 bytes written)"
                                             : " (unexpected EOF)"));
          break;
        }
        p += got;
        pos += got;
        remaining -= (size_t)got;
      }
      if (err.empty() && !write && d_p != nullptr) {
        const cudaError_t e = cudaMemcpy(d_p, buf + (lo - file_off), hi - lo,
                                         cudaMemcpyHostToDevice);
        if (e != cudaSuccess)
          err = std::string("cudaMemcpy H2D: ") + cudaGetErrorString(e);
      }
      if (!err.empty()) {
#pragma omp critical(fftmatvec_vec_io_error)
        {
          if (error_msg.empty())
            error_msg = err;
#pragma omp atomic write
          failed = true;
        }
      }
    }
  }
  return error_msg;
}

// Rank 0 of save(): create the file, the contiguous dataset "vec" of n doubles
// with its storage allocated up front, and the integer attributes, all through
// HDF5 with the default (sec2) driver; close it and fsync it.  On success sets
// data_offset (file offset of element 0) and file_size.
std::string create_vec_file(const std::string &filename, hsize_t n,
                            const std::vector<std::pair<std::string, int>> &attrs,
                            uint64_t &data_offset, uint64_t &file_size) {
  std::string err;
  hid_t file = -1, space = -1, dcpl = -1, dset = -1;

  file = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (file < 0)
    err = "cannot create HDF5 file " + filename;
  if (err.empty()) {
    space = H5Screate_simple(1, &n, nullptr);
    dcpl = H5Pcreate(H5P_DATASET_CREATE);
    // Allocate the data now, so that its file offset is known and the file has
    // its final size before the other ranks write into it.  (This is also what
    // parallel HDF5 does implicitly.)  The default fill settings do not write
    // the data region.
    if (space < 0 || dcpl < 0 ||
        H5Pset_alloc_time(dcpl, H5D_ALLOC_TIME_EARLY) < 0)
      err = "cannot set up dataset properties for " + filename;
  }
  if (err.empty()) {
    dset = H5Dcreate2(file, "vec", H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, dcpl,
                      H5P_DEFAULT);
    if (dset < 0)
      err = "cannot create dataset vec in " + filename;
  }
  for (size_t i = 0; err.empty() && i < attrs.size(); i++) {
    const hid_t aspace = H5Screate(H5S_SCALAR);
    const hid_t attr =
        (aspace < 0) ? -1
                     : H5Acreate2(dset, attrs[i].first.c_str(), H5T_NATIVE_INT,
                                  aspace, H5P_DEFAULT, H5P_DEFAULT);
    if (attr < 0 || H5Awrite(attr, H5T_NATIVE_INT, &attrs[i].second) < 0)
      err = "cannot write attribute " + attrs[i].first + " in " + filename;
    if (attr >= 0)
      H5Aclose(attr);
    if (aspace >= 0)
      H5Sclose(aspace);
  }
  if (err.empty()) {
    const haddr_t off = H5Dget_offset(dset);
    if (off == HADDR_UNDEF)
      err = "dataset vec in " + filename + " has no allocated storage";
    else
      data_offset = (uint64_t)off;
  }
  if (dset >= 0)
    H5Dclose(dset);
  if (dcpl >= 0)
    H5Pclose(dcpl);
  if (space >= 0)
    H5Sclose(space);
  if (file >= 0 && H5Fclose(file) < 0 && err.empty())
    err = "cannot close HDF5 file " + filename;
  if (!err.empty())
    return err;

  // Make the metadata durable and the file size visible before anyone else
  // touches the file.
  const int fd = open(filename.c_str(), O_RDWR);
  struct stat st;
  if (fd < 0)
    return "cannot reopen " + filename + ": " + std::strerror(errno);
  if (fsync(fd) != 0)
    err = "fsync failed on " + filename + ": " + std::strerror(errno);
  else if (fstat(fd, &st) != 0)
    err = "fstat failed on " + filename + ": " + std::strerror(errno);
  if (close(fd) != 0 && err.empty())
    err = "close failed on " + filename + ": " + std::strerror(errno);
  if (!err.empty())
    return err;
  file_size = (uint64_t)st.st_size;
  if (file_size < data_offset + (uint64_t)n * sizeof(double))
    return "file " + filename + " is shorter than its dataset";
  return "";
}

// Print timings (max over comm) when FFTMATVEC_LOAD_TIMING is set.  Collective
// over comm.
void report_vec_io_timing(MPI_Comm comm, const char *what,
                          const std::string &filename,
                          const std::vector<std::pair<const char *, double>> &t,
                          int n_threads) {
  std::vector<double> local(t.size()), max_t(t.size());
  for (size_t i = 0; i < t.size(); i++)
    local[i] = t[i].second;
  MPICHECK(MPI_Reduce(local.data(), max_t.data(), (int)t.size(), MPI_DOUBLE,
                      MPI_MAX, 0, comm));
  int rank;
  MPICHECK(MPI_Comm_rank(comm, &rank));
  if (rank == 0) {
    std::string line = std::string(what) + "(" + filename + "):";
    char buf[64];
    for (size_t i = 0; i < t.size(); i++) {
      snprintf(buf, sizeof(buf), " %s %.3f s%s", t[i].first, max_t[i],
               i + 1 < t.size() ? "," : "");
      line += buf;
    }
    printf("%s (max over ranks, %d I/O threads per rank)\n", line.c_str(),
           n_threads);
  }
}

} // namespace

Vector::Vector(Comm &comm, unsigned int blocks, unsigned int block_size,
               std::string row_or_col, bool global_sizes, bool SOTI_ordering)
    : comm(comm), block_size(block_size), padded_size(2 * block_size),
      row_or_col(row_or_col), SOTI_ordering(SOTI_ordering) {
  // Initialize the vector data structures. If row_or_col is "row", then the
  // vector is a row vector, otherwise it is a column vector. For row vectors,
  // initialize only on row_color == 0, and for column vectors, initialize only
  // on col_color == 0.

  if (row_or_col != "row" && row_or_col != "col") {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "row_or_col must be either 'row' or 'col'\n");
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  int comm_size =
      (row_or_col == "col") ? comm.get_proc_cols() : comm.get_proc_rows();

  if (global_sizes) {
    glob_num_blocks = blocks;
    int color =
        (row_or_col == "col") ? comm.get_col_color() : comm.get_row_color();
    num_blocks = Utils::global_to_local_size(glob_num_blocks, color, comm_size);
  } else {
    num_blocks = blocks;
    glob_num_blocks = Utils::local_to_global_size(num_blocks, comm_size);
  }

  if (on_grid()) {
    gpuErrchk(cudaMalloc((void **)&d_vec,
                         (size_t)num_blocks * block_size * sizeof(double)));
  } else {
    d_vec = nullptr;
  }
}

Vector::Vector(Vector &vec, bool deep_copy)
    : comm(vec.comm), num_blocks(vec.num_blocks),
      glob_num_blocks(vec.glob_num_blocks), padded_size(vec.padded_size),
      block_size(vec.block_size), row_or_col(vec.row_or_col),
      SOTI_ordering(vec.SOTI_ordering) {
  // Copy constructor for the Vector class. If deep_copy is true, then copy the
  // data from vec, otherwise just allocate memory.
  if (on_grid()) {
    gpuErrchk(cudaMalloc((void **)&d_vec,
                         (size_t)num_blocks * block_size * sizeof(double)));
    if (deep_copy) {
      gpuErrchk(cudaMemcpy(d_vec, vec.d_vec,
                           (size_t)num_blocks * block_size * sizeof(double),
                           cudaMemcpyDeviceToDevice));
    }
  } else {
    d_vec = nullptr;
  }
  initialized = deep_copy && vec.initialized;
}

Vector &Vector::operator=(Vector &vec) {
  if (this != &vec) {
    // 1. Check if we actually need to allocate new memory (sizes don't match)
    bool need_realloc = (this->num_blocks * this->block_size) !=
                        (vec.num_blocks * vec.block_size);

    // 2. If sizes don't match, FREE the old memory to prevent a leak
    if (need_realloc && this->d_vec != nullptr && on_grid()) {
      gpuErrchk(cudaFree(this->d_vec));
      this->d_vec = nullptr;
    }

    // 3. Copy Metadata (Comm is a reference and cannot be reseated; both
    // Vectors must already share the same Comm.)
    if (&comm != &vec.comm) {
      fprintf(stderr, "Vector assignment requires both vectors to share the same Comm.\n");
      MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
    }
    num_blocks = vec.num_blocks;
    glob_num_blocks = vec.glob_num_blocks;
    padded_size = vec.padded_size;
    block_size = vec.block_size;
    row_or_col = vec.row_or_col;
    SOTI_ordering = vec.SOTI_ordering;
    initialized = vec.initialized;

    // 4. Safely Allocate (if needed) and Copy Data
    if (on_grid()) {
      if (need_realloc) {
        gpuErrchk(cudaMalloc((void **)&d_vec,
                             (size_t)num_blocks * block_size * sizeof(double)));
      }
      gpuErrchk(cudaMemcpy(d_vec, vec.d_vec,
                           (size_t)num_blocks * block_size * sizeof(double),
                           cudaMemcpyDeviceToDevice));
    } else {
      d_vec = nullptr;
    }
  }
  return *this;
}

Vector &Vector::operator=(Vector &&vec) {
  if (this != &vec) {
    // 1. FREE our existing memory before stealing the new memory!
    if (this->d_vec != nullptr && on_grid()) {
      gpuErrchk(cudaFree(this->d_vec));
    }

    // 2. Copy metadata (Comm is a reference and cannot be reseated)
    if (&comm != &vec.comm) {
      fprintf(stderr, "Vector move-assignment requires both vectors to share the same Comm.\n");
      MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
    }
    num_blocks = vec.num_blocks;
    glob_num_blocks = vec.glob_num_blocks;
    padded_size = vec.padded_size;
    block_size = vec.block_size;
    row_or_col = vec.row_or_col;
    initialized = vec.initialized;
    SOTI_ordering = vec.SOTI_ordering;

    // 3. Steal the pointer and nullify the source
    d_vec = vec.d_vec;
    vec.d_vec = nullptr;
  }
  return *this;
}

Vector::~Vector() {
  // Free the memory allocated for the vector
  if (on_grid() && d_vec != nullptr) {
    gpuErrchk(cudaFree(d_vec));
  }
}

/*
    Initialize the vector to whatever is in d_vec. Just sets initialized to
   true.
*/

void Vector::init_vec() { initialized = true; }

void Vector::init_vec_zeros() {
  // Initialize the vector with zeros
  if (on_grid()) {
    gpuErrchk(
        cudaMemset(d_vec, 0, (size_t)num_blocks * block_size * sizeof(double)));
  }
  initialized = true;
}

void Vector::init_vec_ones() {
  // Initialize the vector with ones
  // make double array on host

  if (on_grid()) {
    double *h_vec = new double[(size_t)num_blocks * block_size];
#pragma omp parallel for
    for (size_t i = 0; i < (size_t)num_blocks * block_size; i++) {
      h_vec[i] = 1.0;
    }
    // copy to device
    gpuErrchk(cudaMemcpy(d_vec, h_vec,
                         (size_t)num_blocks * block_size * sizeof(double),
                         cudaMemcpyHostToDevice));
    delete[] h_vec;
  }
  initialized = true;
}

void Vector::init_vec_doubles() {
  // Initialize the vector with random numbers
  // make double array on host
  if (on_grid()) {
    double *h_vec = new double[(size_t)num_blocks * block_size];
#pragma omp parallel for
    for (size_t i = 0; i < (size_t)num_blocks * block_size; i++) {
      h_vec[i] = Utils::generate_double(i);
    }
    // copy to device
    gpuErrchk(cudaMemcpy(d_vec, h_vec,
                         (size_t)num_blocks * block_size * sizeof(double),
                         cudaMemcpyHostToDevice));
    delete[] h_vec;
  }
  initialized = true;
}

void Vector::init_vec_consecutive() {
  // Initialize the vector with consecutive integers (global across all
  // processes containing the vector)
  if (on_grid()) {
    double *h_vec = new double[(size_t)num_blocks * block_size];
    size_t start =
        (row_or_col == "col") ? comm.get_col_color() : comm.get_row_color();
    start *= num_blocks * block_size;
#pragma omp parallel for
    for (size_t i = 0; i < (size_t)num_blocks * block_size; i++) {
      h_vec[i] = i + start;
    }
    // copy to device
    gpuErrchk(cudaMemcpy(d_vec, h_vec,
                         (size_t)num_blocks * block_size * sizeof(double),
                         cudaMemcpyHostToDevice));
    delete[] h_vec;
  }
  initialized = true;
}
void Vector::init_vec_from_file(std::string filename, int checksum, bool QoI) {
  // Initialize the vector with the data from the file.
  if (env_flag("FFTMATVEC_VEC_COLLECTIVE_IO")) {
    init_vec_from_file_collective(filename, checksum, QoI);
    return;
  }

  // Every rank of the vector's grid communicator reads its own contiguous slab
  // of the 1-D dataset "vec" independently: attributes and layout through
  // HDF5 (default driver), the bulk data of a contiguous, unfiltered
  // little-endian double dataset with threaded pread() at its file offset.
  // Any other layout falls back to an HDF5 hyperslab read.
  if (on_grid()) {
    const double t_start = MPI_Wtime();
    const size_t start =
        (row_or_col == "col")
            ? Utils::get_start_index(glob_num_blocks, comm.get_col_color(),
                                     comm.get_proc_cols())
            : Utils::get_start_index(glob_num_blocks, comm.get_row_color(),
                                     comm.get_proc_rows());
    const size_t slab_len = (size_t)num_blocks * block_size;
    const size_t slab_first = start * block_size;
    const int n_threads = vec_io_threads();

    // Uninitialized host buffer (pread fills it; avoids touching 8 GB twice).
    std::unique_ptr<double[]> h_vec(new double[std::max<size_t>(slab_len, 1)]);
    std::string err;
    haddr_t data_offset = HADDR_UNDEF;
    bool raw_read = false;

    try {
      using namespace HighFive;
      File file(filename, File::ReadOnly);
      auto dataset = file.getDataSet("vec");
      int reindex, n_blocks, steps;
      int QoI_flag;
      char buf[512];
      buf[0] = '\0';

      if (row_or_col == "col") {
        dataset.getAttribute("n_param").read<int>(n_blocks);
        dataset.getAttribute("param_steps").read<int>(steps);
        if (checksum != 0) {
          int checksum_read;
          dataset.getAttribute("checksum").read<int>(checksum_read);
          if (checksum_read != checksum)
            snprintf(buf, sizeof(buf),
                     "Checksum mismatch in vector. Expected %d, got %d.\n",
                     checksum, checksum_read);
          this->checksum = checksum_read;
        }
      } else {
        dataset.getAttribute("n_obs").read<int>(n_blocks);
        dataset.getAttribute("obs_steps").read<int>(steps);
        if (QoI) {
          dataset.getAttribute("qoi").read<int>(QoI_flag);
          if (QoI_flag != 1)
            snprintf(buf, sizeof(buf),
                     "qoi attribute must be 1. Got qoi attribute = %d.\n",
                     QoI_flag);
        }
      }
      if (buf[0] == '\0') {
        dataset.getAttribute("reindex").read<int>(reindex);
        if ((bool)reindex != SOTI_ordering)
          snprintf(buf, sizeof(buf),
                   "reindex must match SOTI_ordering. Got reindex = %d, "
                   "SOTI_ordering = %d.\n",
                   reindex, SOTI_ordering);
        else if (n_blocks != glob_num_blocks)
          snprintf(buf, sizeof(buf),
                   "n_blocks must be equal to glob_num_blocks. Got n_blocks = "
                   "%d, glob_num_blocks = %zu.\n",
                   n_blocks, glob_num_blocks);
        else if (steps != block_size)
          snprintf(buf, sizeof(buf),
                   "steps must be equal to block_size. Got steps = %d, "
                   "block_size = %d.\n",
                   steps, block_size);
      }
      err = buf;

      if (err.empty()) {
        const hid_t dset_id = dataset.getId();
        const hid_t dcpl = H5Dget_create_plist(dset_id);
        const hid_t ftype = H5Dget_type(dset_id);
        const hid_t fspace = H5Dget_space(dset_id);
        const bool contiguous = dcpl >= 0 &&
                                H5Pget_layout(dcpl) == H5D_CONTIGUOUS &&
                                H5Pget_nfilters(dcpl) == 0;
        const bool is_le_double =
            ftype >= 0 && H5Tequal(ftype, H5T_IEEE_F64LE) > 0 &&
            H5Tequal(H5T_NATIVE_DOUBLE, H5T_IEEE_F64LE) > 0;
        hsize_t dims[1] = {0};
        const bool fits = fspace >= 0 &&
                          H5Sget_simple_extent_ndims(fspace) == 1 &&
                          H5Sget_simple_extent_dims(fspace, dims, nullptr) == 1 &&
                          dims[0] >= slab_first + slab_len;
        if (dcpl >= 0)
          H5Pclose(dcpl);
        if (ftype >= 0)
          H5Tclose(ftype);
        if (fspace >= 0)
          H5Sclose(fspace);
        if (contiguous && is_le_double && fits) {
          data_offset = H5Dget_offset(dset_id);
          raw_read = (data_offset != HADDR_UNDEF);
        }
        if (!raw_read)
          dataset.select({slab_first}, {slab_len}).read_raw(h_vec.get());
      }
    } catch (const std::exception &e) {
      err = std::string("Error reading vector from file: ") + e.what() + "\n";
    }

    if (err.empty() && raw_read && slab_len > 0) {
      const int fd = open(filename.c_str(), O_RDONLY);
      if (fd < 0) {
        err = "Error reading vector from file: cannot open " + filename + ": " +
              std::strerror(errno) + "\n";
      } else {
        err = parallel_pio(fd, reinterpret_cast<char *>(h_vec.get()),
                           slab_len * sizeof(double),
                           (size_t)data_offset + slab_first * sizeof(double),
                           false, n_threads, filename,
                           reinterpret_cast<char *>(d_vec));
        if (!err.empty())
          err = "Error reading vector from file: " + err + "\n";
        close(fd);
      }
    }

    if (!err.empty()) {
      fprintf(stderr, "[rank %d] %s", comm.get_world_rank(), err.c_str());
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    // The pread path already copied each chunk to the device.
    if (!raw_read)
      gpuErrchk(cudaMemcpy(d_vec, h_vec.get(), slab_len * sizeof(double),
                           cudaMemcpyHostToDevice));

    if (env_flag("FFTMATVEC_LOAD_TIMING")) {
      MPI_Comm grid_comm =
          (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
      report_vec_io_timing(grid_comm, "init_vec_from_file", filename,
                           {{"read+H2D", MPI_Wtime() - t_start}}, n_threads);
    }
  }
  initialized = true;

  if (comm.get_world_rank() == 0) {
    printf("Vector initialized from file: %s\n", filename.c_str());
  }
}

void Vector::init_vec_from_file_collective(std::string filename, int checksum,
                                          bool QoI) {
  // Previous implementation (FFTMATVEC_VEC_COLLECTIVE_IO=1): collective
  // MPI-IO over the grid communicator through HighFive.
  using namespace HighFive;
  if (on_grid()) {
    // read in the vector from the file
    try {
      FileAccessProps fapl;
      MPI_Comm grid_comm =
          (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
      fapl.add(MPIOFileAccess{grid_comm, MPI_INFO_NULL});
      fapl.add(MPIOCollectiveMetadata{});

      File file(filename, File::ReadOnly, fapl);
      std::vector<double> vec;

      auto xfer_props = DataTransferProps{};
      xfer_props.add(UseCollectiveIO{});

      auto dataset = file.getDataSet("vec");
      int reindex, n_blocks, steps;
      int QoI_flag;

      if (row_or_col == "col") {
        dataset.getAttribute("n_param").read<int>(n_blocks);
        dataset.getAttribute("param_steps").read<int>(steps);
        if (checksum != 0) {
          int checksum_read;
          dataset.getAttribute("checksum").read<int>(checksum_read);
          if (checksum_read != checksum) {
            if (comm.get_world_rank() == 0) {
              fprintf(stderr,
                      "Checksum mismatch in vector. Expected %d, got %d.\n",
                      checksum, checksum_read);
              MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
            }
          }
          this->checksum = checksum_read;
        }
      } else {
        dataset.getAttribute("n_obs").read<int>(n_blocks);
        dataset.getAttribute("obs_steps").read<int>(steps);
        if (QoI) {
          dataset.getAttribute("qoi").read<int>(QoI_flag);
          if (QoI_flag != 1) {
            if (comm.get_world_rank() == 0)
              fprintf(stderr,
                      "qoi attribute must be 1. Got qoi attribute = %d.\n",
                      QoI_flag);
            MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
          }
        }
      }
      dataset.getAttribute("reindex").read<int>(reindex);

      if ((bool)reindex != SOTI_ordering) {
        if (comm.get_world_rank() == 0)
          fprintf(stderr,
                  "reindex must match SOTI_ordering. Got reindex = %d, "
                  "SOTI_ordering "
                  "= %d.\n",
                  reindex, SOTI_ordering);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
      } else if (n_blocks != glob_num_blocks) {
        if (comm.get_world_rank() == 0)
          fprintf(
              stderr,
              "n_blocks must be equal to glob_num_blocks. Got n_blocks = %d, "
              "glob_num_blocks "
              "= %d.\n",
              n_blocks, glob_num_blocks);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
      } else if (steps != block_size) {
        if (comm.get_world_rank() == 0)
          fprintf(stderr,
                  "steps must be equal to block_size. Got steps = %d, "
                  "block_size = %d.\n",
                  steps, block_size);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
      }

      size_t start =
          (row_or_col == "col")
              ? Utils::get_start_index(glob_num_blocks, comm.get_col_color(),
                                       comm.get_proc_cols())
              : Utils::get_start_index(glob_num_blocks, comm.get_row_color(),
                                       comm.get_proc_rows());

      dataset.select({start * block_size}, {(size_t)num_blocks * block_size})
          .read(vec, xfer_props);
      Utils::check_collective_io(xfer_props);
      // copy to device
      gpuErrchk(cudaMemcpy(d_vec, vec.data(),
                           (size_t)num_blocks * block_size * sizeof(double),
                           cudaMemcpyHostToDevice));
    } catch (const std::exception &e) {
      if (comm.get_world_rank() == 0)
        fprintf(stderr, "Error reading vector from file: %s\n", e.what());
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
  }
  initialized = true;

  if (comm.get_world_rank() == 0) {
    printf("Vector initialized from file: %s\n", filename.c_str());
  }
}

void Vector::print(std::string name) {
  // Print the vector to stdout

  double *h_vec;
  if (on_grid()) {
    h_vec = new double[(size_t)num_blocks * block_size];
    gpuErrchk(cudaMemcpy(h_vec, d_vec,
                         (size_t)num_blocks * block_size * sizeof(double),
                         cudaMemcpyDeviceToHost));
  }

  int rank = comm.get_world_rank();
  int group_rank =
      (row_or_col == "col") ? comm.get_col_color() : comm.get_row_color();
  if (group_rank == 0 && on_grid())
    printf("Vector %s: \n", name.c_str());
  int num_ranks =
      (row_or_col == "col") ? comm.get_proc_cols() : comm.get_proc_rows();
  for (int r = 0; r < num_ranks; r++) {
    if (group_rank == r && on_grid()) {
      printf("Group Rank %d: \n", group_rank);
      for (size_t i = 0; i < num_blocks; i++) {
        for (size_t j = 0; j < block_size; j++) {
          printf("block: %d, t: %d, val: %f\n", i, j,
                 h_vec[i * block_size + j]);
        }
        printf("\n");
      }
      printf("\n");
    }

    MPICHECK(MPI_Barrier(comm.get_global_comm()));
  }

  if (on_grid())
    delete[] h_vec;
}

double Vector::norm(int order, std::string name) {
  // Compute the norm of the vector
  // order is the order of the norm (e.g., "2" for the 2-norm)
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }
  double norm, global_norm = 0.0;
  if (on_grid()) {
    norm = 0.0;
    // use cuBLAS to compute the norm
    cublasHandle_t cublasHandle = comm.get_cublasHandle();
    MPI_Comm grid_comm =
        (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();

    switch (order) {
    case 1:
#if !INDICES_64_BIT
      cublasSafeCall(cublasDasum(cublasHandle, (size_t)num_blocks * block_size,
                                 d_vec, 1, &norm));
#else
      cublasSafeCall(cublasDasum_64(
          cublasHandle, (size_t)num_blocks * block_size, d_vec, 1, &norm));
#endif
      MPICHECK(MPI_Allreduce(&norm, &global_norm, 1, MPI_DOUBLE, MPI_SUM,
                             grid_comm));

      break;
    case 2:
#if !INDICES_64_BIT
      cublasSafeCall(cublasDnrm2(cublasHandle, (size_t)num_blocks * block_size,
                                 d_vec, 1, &norm));
#else
      cublasSafeCall(cublasDnrm2_64(
          cublasHandle, (size_t)num_blocks * block_size, d_vec, 1, &norm));
#endif
      norm = norm * norm;
      MPICHECK(MPI_Allreduce(&norm, &global_norm, 1, MPI_DOUBLE, MPI_SUM,
                             grid_comm));
      global_norm = std::sqrt(global_norm);
      break;
    case -1:
#if !INDICES_64_BIT
      int max_index;
      cublasSafeCall(cublasIdamax(cublasHandle, (size_t)num_blocks * block_size,
                                  d_vec, 1, &max_index));
      cublasSafeCall(cublasGetVector(1, sizeof(double), d_vec + max_index - 1,
                                     1, &norm, 1));
      // take absolute value of max element
      norm = std::abs(norm);
#else
      size_t max_index;
      cublasSafeCall(cublasIdamax_64(
          cublasHandle, (size_t)num_blocks * block_size, d_vec, 1, &max_index));
      cublasSafeCall(cublasGetVector_64(1, sizeof(double),
                                        d_vec + max_index - 1, 1, &norm, 1));
#endif
      MPICHECK(MPI_Allreduce(&norm, &global_norm, 1, MPI_DOUBLE, MPI_MAX,
                             grid_comm));

      break;
    default:
      if (comm.get_world_rank() == 0)
        fprintf(stderr, "Invalid vector norm order: %d\n", order);
      MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
    }
  }

  if (!name.empty() && comm.get_world_rank() == 0) {
    std::string norm_type = (order == -1) ? "INF" : std::to_string(order);
    printf("||%s||_%s = %E\n", name.c_str(), norm_type.c_str(), global_norm);
  }

  return global_norm; // only rank 0 has the global norm
}

void Vector::scale(double alpha) {
  // Scale the vector by alpha
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (on_grid()) {
    // use cuBLAS to scale the vector
    cublasHandle_t cublasHandle = comm.get_cublasHandle();
#if !INDICES_64_BIT
    cublasSafeCall(cublasDscal(cublasHandle, (size_t)num_blocks * block_size,
                               &alpha, d_vec, 1));
#else
    cublasSafeCall(cublasDscal_64(cublasHandle, (size_t)num_blocks * block_size,
                                  &alpha, d_vec, 1));
#endif
  }
}

Vector Vector::wscale(double alpha) {
  // Copy vector and scale by alpha
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  Vector w(*this, true);
  w.init_vec();
  w.scale(alpha);

  return w;
}

void Vector::axpy(double alpha, Vector &x) {
  // Compute y = alpha * x + y
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (!x.is_initialized()) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector x (to be added) not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (on_grid()) {
    // use cuBLAS to compute the axpy operation
    cublasHandle_t cublasHandle = comm.get_cublasHandle();
#if !INDICES_64_BIT
    cublasSafeCall(cublasDaxpy(cublasHandle, (size_t)num_blocks * block_size,
                               &alpha, x.get_d_vec(), 1, d_vec, 1));
#else
    cublasSafeCall(cublasDaxpy_64(cublasHandle, (size_t)num_blocks * block_size,
                                  &alpha, x.get_d_vec(), 1, d_vec, 1));
#endif
  }
}

Vector Vector::waxpy(double alpha, Vector &x) {
  // Compute w = alpha * x + y
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (!x.is_initialized()) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector x (to be added) not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  Vector w(*this, true);
  w.init_vec();
  w.axpy(alpha, x);

  return w;
}

void Vector::axpby(double alpha, double beta, Vector &x) {
  scale(beta);
  axpy(alpha, x);
}

Vector Vector::waxpby(double alpha, double beta, Vector &x) {
  Vector w(*this, true);
  w.init_vec();
  w.axpby(alpha, beta, x);

  return w;
}

double Vector::dot(Vector &x) {
  // Compute the dot product of the vector with x
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (!x.is_initialized()) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector x (to be dotted) not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  double dot, global_dot = 0.0;
  if (on_grid()) {
    dot = 0.0;
    // use cuBLAS to compute the dot product
    cublasHandle_t cublasHandle = comm.get_cublasHandle();
#if !INDICES_64_BIT
    cublasSafeCall(cublasDdot(cublasHandle, (size_t)num_blocks * block_size,
                              d_vec, 1, x.get_d_vec(), 1, &dot));
#else
    cublasSafeCall(cublasDdot_64(cublasHandle, (size_t)num_blocks * block_size,
                                 d_vec, 1, x.get_d_vec(), 1, &dot));
#endif

    // use MPI to compute the global dot product

    MPI_Comm grid_comm =
        (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
    MPICHECK(
        MPI_Allreduce(&dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, grid_comm));
  }

  return global_dot; // only rank 0 has the global dot product
}

void Vector::save(std::string filename, bool QoI) {
  // Save the vector to an HDF5 file (dataset "vec" plus integer attributes).
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (env_flag("FFTMATVEC_VEC_COLLECTIVE_IO")) {
    save_collective(filename, QoI);
    return;
  }

  // Rank 0 of the grid communicator creates the file, the dataset (storage
  // allocated at creation) and all attributes through HDF5 with the default
  // driver, closes and fsyncs it, and broadcasts the data offset.  Then every
  // rank copies its slab to the host and pwrite()s it, chunk by chunk with a
  // few threads, and fsyncs.  The result has
  // the same dataset, shape, type, attributes and values as the collective
  // version.  Collective over the grid communicator, as before.
  if (on_grid()) {
    const double t_start = MPI_Wtime();
    MPI_Comm grid_comm =
        (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
    int grid_rank;
    MPICHECK(MPI_Comm_rank(grid_comm, &grid_rank));

    const size_t start =
        (row_or_col == "col")
            ? Utils::get_start_index(glob_num_blocks, comm.get_col_color(),
                                     comm.get_proc_cols())
            : Utils::get_start_index(glob_num_blocks, comm.get_row_color(),
                                     comm.get_proc_rows());
    const size_t slab_len = (size_t)num_blocks * block_size;
    const size_t slab_first = start * block_size;
    const hsize_t glob_len = (hsize_t)glob_num_blocks * block_size;
    const int n_threads = vec_io_threads();

    // Host staging buffer (uninitialized); filled chunk by chunk from the
    // device by the writer threads.
    std::unique_ptr<double[]> h_vec(new double[std::max<size_t>(slab_len, 1)]);

    // [0] status (0 = ok), [1] data offset, [2] file size
    uint64_t info[3] = {0, 0, 0};
    std::string err;
    if (grid_rank == 0) {
      std::vector<std::pair<std::string, int>> attrs;
      if (row_or_col == "col") {
        attrs.push_back({"n_param", (int)glob_num_blocks});
        attrs.push_back({"param_steps", (int)block_size});
        if (checksum != 0)
          attrs.push_back({"checksum", checksum});
      } else {
        if (QoI)
          attrs.push_back({"qoi", 1});
        attrs.push_back({"n_obs", (int)glob_num_blocks});
        attrs.push_back({"obs_steps", (int)block_size});
      }
      attrs.push_back({"reindex", (int)SOTI_ordering});
      err = create_vec_file(filename, glob_len, attrs, info[1], info[2]);
      if (!err.empty()) {
        // Tell the other ranks before aborting, so nobody writes into a
        // half-created file.
        info[0] = 1;
      }
    }
    MPICHECK(MPI_Bcast(info, 3, MPI_UINT64_T, 0, grid_comm));
    if (info[0] != 0) {
      if (grid_rank == 0)
        fprintf(stderr, "[rank %d] Error saving vector to file: %s\n",
                comm.get_world_rank(), err.c_str());
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    const double t_create_end = MPI_Wtime();

    // Every rank (re)opens the file by name now that rank 0 has closed it and
    // checks that it sees the full, allocated size before writing.
    if (slab_len > 0) {
      const int fd = open(filename.c_str(), O_WRONLY);
      if (fd < 0) {
        err = std::string("cannot open ") + filename + ": " +
              std::strerror(errno);
      } else {
        struct stat st;
        if (fstat(fd, &st) != 0)
          err = "fstat failed on " + filename + ": " + std::strerror(errno);
        else if ((uint64_t)st.st_size != info[2])
          err = "unexpected size of " + filename + ": " +
                std::to_string((long long)st.st_size) + " bytes, expected " +
                std::to_string((unsigned long long)info[2]);
        if (err.empty())
          err = parallel_pio(fd, reinterpret_cast<char *>(h_vec.get()),
                             slab_len * sizeof(double),
                             (size_t)info[1] + slab_first * sizeof(double),
                             true, n_threads, filename,
                             reinterpret_cast<char *>(d_vec));
        if (err.empty() && fsync(fd) != 0)
          err = "fsync failed on " + filename + ": " + std::strerror(errno);
        if (close(fd) != 0 && err.empty())
          err = "close failed on " + filename + ": " + std::strerror(errno);
      }
    }
    if (!err.empty()) {
      fprintf(stderr, "[rank %d] Error saving vector to file: %s\n",
              comm.get_world_rank(), err.c_str());
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    // The file is complete once every rank has written and synced its slab.
    MPICHECK(MPI_Barrier(grid_comm));

    if (env_flag("FFTMATVEC_LOAD_TIMING"))
      report_vec_io_timing(grid_comm, "save", filename,
                           {{"create", t_create_end - t_start},
                            {"D2H+write+sync", MPI_Wtime() - t_create_end}},
                           n_threads);

    if (comm.get_world_rank() == 0)
      printf("Saved vector to %s\n", filename.c_str());
  }
}

void Vector::save_collective(std::string filename, bool QoI) {
  // Previous implementation (FFTMATVEC_VEC_COLLECTIVE_IO=1): collective
  // MPI-IO over the grid communicator through HighFive.
  using namespace HighFive;
  // use collective I/O to write the vector to a file
  if (on_grid()) {
    try {
      FileAccessProps fapl;
      MPI_Comm grid_comm =
          (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
      fapl.add(MPIOFileAccess{grid_comm, MPI_INFO_NULL});
      fapl.add(MPIOCollectiveMetadata{});

      File file(filename, File::Overwrite, fapl);
      std::vector<double> vec((size_t)num_blocks * block_size);

      // copy to host
      gpuErrchk(cudaMemcpy(vec.data(), d_vec,
                           (size_t)num_blocks * block_size * sizeof(double),
                           cudaMemcpyDeviceToHost));

      auto xfer_props = DataTransferProps{};
      xfer_props.add(UseCollectiveIO{});

      size_t start =
          (row_or_col == "col")
              ? Utils::get_start_index(glob_num_blocks, comm.get_col_color(),
                                       comm.get_proc_cols())
              : Utils::get_start_index(glob_num_blocks, comm.get_row_color(),
                                       comm.get_proc_rows());

      std::vector<size_t> dims = {(size_t)glob_num_blocks * block_size};

      DataSet dataset = file.createDataSet<double>("vec", DataSpace(dims));
      dataset.select({start * block_size}, {(size_t)num_blocks * block_size})
          .write(vec, xfer_props);
      Utils::check_collective_io(xfer_props);

      if (row_or_col == "col") {
        dataset.createAttribute<int>("n_param", glob_num_blocks);
        dataset.createAttribute<int>("param_steps", block_size);
        if (checksum != 0)
          dataset.createAttribute<int>("checksum", checksum);
      } else {
        if (QoI)
          dataset.createAttribute<int>("qoi", 1);

        dataset.createAttribute<int>("n_obs", glob_num_blocks);
        dataset.createAttribute<int>("obs_steps", block_size);
      }
      dataset.createAttribute<int>("reindex", (int)SOTI_ordering);

      file.flush();

      if (comm.get_world_rank() == 0)
        printf("Saved vector to %s\n", filename.c_str());
    } catch (const std::exception &e) {
      if (comm.get_world_rank() == 0)
        fprintf(stderr, "Error saving vector to file: %s\n", e.what());
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
  }
}

void Vector::set_d_vec(double *vec) {
  if (on_grid()) {
    // get pointer attribute to check if it is a device pointer
    cudaPointerAttributes attributes;
    gpuErrchk(cudaPointerGetAttributes(&attributes, vec));
    if (attributes.type != cudaMemoryTypeDevice) {
      fprintf(stderr, "vec must be a device pointer.\n");
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    d_vec = vec;
  }
}

void Vector::copy_to(Vector &x) {
  // Copy this vector to x
  // If the vector is not initialized, print an error message and abort the
  // program.

  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (!x.is_initialized()) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector x (to be copied) not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  if (on_grid()) {
    // copy the data from x
    double *d_vec2 = x.get_d_vec();
    gpuErrchk(cudaMemcpy(d_vec2, d_vec,
                         (size_t)num_blocks * block_size * sizeof(double),
                         cudaMemcpyDeviceToDevice));
    x.set_d_vec(d_vec2);
  }
}

Vector Vector::extend(int new_block_size) {
  if (new_block_size < block_size) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "New block size must be greater than or equal to current "
                      "block size.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  } else if (new_block_size == block_size) {
    // return copy using copy constructor
    return Vector(*this, true);
  }
  Vector new_vec(comm, glob_num_blocks, new_block_size, row_or_col, true);
  new_vec.init_vec();
  double *d_vec2 = new_vec.get_d_vec();
  if (on_grid()) {
    UtilKernels::extend_vector(d_vec, d_vec2, num_blocks, block_size,
                               new_block_size, 0);
  }
  return new_vec;
}

Vector Vector::shrink(int new_block_size) {
  if (new_block_size > block_size) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "New block size must be less than or equal to current "
                      "block size.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  } else if (new_block_size == block_size) {
    // return copy using copy constructor
    return Vector(*this, true);
  }
  Vector new_vec(comm, glob_num_blocks, new_block_size, row_or_col, true);
  new_vec.init_vec();
  double *d_vec2 = new_vec.get_d_vec();
  if (on_grid()) {
    UtilKernels::shrink_vector(d_vec, d_vec2, num_blocks, block_size,
                               new_block_size, 0);
  }
  return new_vec;
}

void Vector::extend(Vector &out) {
  // 1. Check dimensions
  if (out.get_num_blocks() != num_blocks) {
    // Handle error: mismatched number of blocks
    fprintf(stderr, "Error: extend destination has different num_blocks\n");
    return;
  }
  if (out.get_block_size() <= block_size) {
    fprintf(stderr, "Error: extend destination block size must be larger\n");
    return;
  }

  // 2. Launch Kernel
  if (on_grid()) {
    UtilKernels::extend_vector(d_vec, out.get_d_vec(), num_blocks, block_size,
                               out.get_block_size(), nullptr);
  }
}

void Vector::shrink(Vector &out) {
  // 1. Check dimensions
  if (out.get_num_blocks() != num_blocks) {
    fprintf(stderr, "Error: shrink destination has different num_blocks\n");
    return;
  }
  if (out.get_block_size() >= block_size) {
    fprintf(stderr, "Error: shrink destination block size must be smaller\n");
    return;
  }

  // 2. Launch Kernel
  if (on_grid()) {
    UtilKernels::shrink_vector(d_vec, out.get_d_vec(), num_blocks, block_size,
                               out.get_block_size(), nullptr);
  }
}

// -----------------------------------------------------------------------------
//                                    RESIZE
// -----------------------------------------------------------------------------

void Vector::resize(Vector &out) {
  if (out.get_num_blocks() != num_blocks) {
    fprintf(stderr, "Error: resize destination has different num_blocks\n");
    return;
  }

  int my_bs = block_size;
  int out_bs = out.get_block_size();

  if (out_bs > my_bs) {
    this->extend(out);
  } else if (out_bs < my_bs) {
    this->shrink(out);
  } else {
    // Sizes are equal, just copy
    this->copy_to(out);
  }
}

// The "return-by-value" version of resize
Vector Vector::resize(int new_block_size) {
  // Create new vector with correct dimensions
  Vector out(comm, num_blocks, new_block_size, row_or_col);

  // Call the void version to fill it
  this->resize(out);

  return out;
}

// -----------------------------------------------------------------------------
//                     ELEMENT-WISE MULTIPLY / DIVIDE
// -----------------------------------------------------------------------------

Vector Vector::elementwise_multiply(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr, "Error: Vector dimensions must match for elementwise "
                      "multiplication.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_multiply(d_vec, other.get_d_vec(),
                                      result.get_d_vec(), total_size, nullptr);
  }
  return result;
}

void Vector::elementwise_multiply_inplace(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr, "Error: Vector dimensions must match for elementwise "
                      "multiplication.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_multiply(d_vec, other.get_d_vec(), d_vec,
                                      total_size, nullptr);
  }
}

Vector Vector::elementwise_divide(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(
          stderr,
          "Error: Vector dimensions must match for elementwise division.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_divide(d_vec, other.get_d_vec(),
                                    result.get_d_vec(), total_size, nullptr);
  }
  return result;
}

void Vector::elementwise_divide_inplace(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(
          stderr,
          "Error: Vector dimensions must match for elementwise division.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_divide(d_vec, other.get_d_vec(), d_vec, total_size,
                                    nullptr);
  }
}

// -----------------------------------------------------------------------------
//                            ELEMENT-WISE INVERSE
// -----------------------------------------------------------------------------

Vector Vector::elementwise_inverse() {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_inverse(d_vec, result.get_d_vec(), total_size,
                                     nullptr);
  }
  return result;
}

void Vector::elementwise_inverse_inplace() {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_inverse(d_vec, d_vec, total_size, nullptr);
  }
}

// -----------------------------------------------------------------------------
//                            ELEMENT-WISE POWER
// -----------------------------------------------------------------------------

Vector Vector::pow(double exponent) {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_power(d_vec, result.get_d_vec(), exponent,
                                   total_size, nullptr);
  }
  return result;
}

void Vector::pow_inplace(double exponent) {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_power(d_vec, d_vec, exponent, total_size, nullptr);
  }
}

// -----------------------------------------------------------------------------
//                            SCALAR ADDITION
// -----------------------------------------------------------------------------

Vector Vector::add_scalar(double scalar) {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::add_scalar(d_vec, result.get_d_vec(), scalar, total_size,
                            nullptr);
  }
  return result;
}

void Vector::add_scalar_inplace(double scalar) {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::add_scalar(d_vec, d_vec, scalar, total_size, nullptr);
  }
}

// -----------------------------------------------------------------------------
//                     ELEMENT-WISE MULTIPLY-ADD (FMA)
// -----------------------------------------------------------------------------

Vector Vector::elementwise_multiply_add(Vector &y, Vector &z) {
  if (num_blocks != y.get_num_blocks() || block_size != y.get_block_size() ||
      num_blocks != z.get_num_blocks() || block_size != z.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr, "Error: Vector dimensions must match for elementwise "
                      "multiply-add.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_multiply_add(d_vec, y.get_d_vec(), z.get_d_vec(),
                                          result.get_d_vec(), total_size,
                                          nullptr);
  }
  return result;
}

void Vector::elementwise_multiply_add_inplace(Vector &y, Vector &z) {
  if (num_blocks != y.get_num_blocks() || block_size != y.get_block_size() ||
      num_blocks != z.get_num_blocks() || block_size != z.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr, "Error: Vector dimensions must match for elementwise "
                      "multiply-add.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_multiply_add(d_vec, y.get_d_vec(), z.get_d_vec(),
                                          d_vec, total_size, nullptr);
  }
}

// -----------------------------------------------------------------------------
//                     ELEMENT-WISE SIGN / ABS / MAX / MIN
// -----------------------------------------------------------------------------

Vector Vector::elementwise_sign() {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_sign(d_vec, result.get_d_vec(), total_size, nullptr);
  }
  return result;
}

void Vector::elementwise_sign_inplace() {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_sign(d_vec, d_vec, total_size, nullptr);
  }
}

Vector Vector::elementwise_abs() {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_abs(d_vec, result.get_d_vec(), total_size, nullptr);
  }
  return result;
}

void Vector::elementwise_abs_inplace() {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_abs(d_vec, d_vec, total_size, nullptr);
  }
}

Vector Vector::elementwise_max(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr,
              "Error: Vector dimensions must match for elementwise max.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_max(d_vec, other.get_d_vec(), result.get_d_vec(),
                                 total_size, nullptr);
  }
  return result;
}

void Vector::elementwise_max_inplace(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr,
              "Error: Vector dimensions must match for elementwise max.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_max(d_vec, other.get_d_vec(), d_vec, total_size,
                                 nullptr);
  }
}

Vector Vector::elementwise_min(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr,
              "Error: Vector dimensions must match for elementwise min.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_min(d_vec, other.get_d_vec(), result.get_d_vec(),
                                 total_size, nullptr);
  }
  return result;
}

void Vector::elementwise_min_inplace(Vector &other) {
  if (num_blocks != other.get_num_blocks() ||
      block_size != other.get_block_size()) {
    if (comm.get_world_rank() == 0) {
      fprintf(stderr,
              "Error: Vector dimensions must match for elementwise min.\n");
    }
    MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
  }

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::elementwise_min(d_vec, other.get_d_vec(), d_vec, total_size,
                                 nullptr);
  }
}

Vector Vector::max_scalar(double scalar) {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::max_scalar(d_vec, result.get_d_vec(), scalar, total_size,
                            nullptr);
  }
  return result;
}

void Vector::max_scalar_inplace(double scalar) {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::max_scalar(d_vec, d_vec, scalar, total_size, nullptr);
  }
}

Vector Vector::min_scalar(double scalar) {
  Vector result(*this, false);
  result.init_vec();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::min_scalar(d_vec, result.get_d_vec(), scalar, total_size,
                            nullptr);
  }
  return result;
}

void Vector::min_scalar_inplace(double scalar) {
  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    UtilKernels::min_scalar(d_vec, d_vec, scalar, total_size, nullptr);
  }
}

double Vector::global_max() {
  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  double local_max = -std::numeric_limits<double>::infinity();
  double global_max = -std::numeric_limits<double>::infinity();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    if (total_size > 0) {
      double *d_result = nullptr;
      gpuErrchk(cudaMalloc(&d_result, sizeof(double)));
      UtilKernels::reduce_max(d_vec, d_result, total_size, nullptr);
      gpuErrchk(cudaMemcpy(&local_max, d_result, sizeof(double),
                           cudaMemcpyDeviceToHost));
      gpuErrchk(cudaFree(d_result));
    }
    MPI_Comm grid_comm =
        (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
    MPICHECK(MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX,
                           grid_comm));
  }

  return global_max;
}

double Vector::global_min() {
  if (!initialized) {
    if (comm.get_world_rank() == 0)
      fprintf(stderr, "Vector not initialized.\n");
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
  }

  double local_min = std::numeric_limits<double>::infinity();
  double global_min = std::numeric_limits<double>::infinity();

  if (on_grid()) {
    size_t total_size = (size_t)num_blocks * block_size;
    if (total_size > 0) {
      double *d_result = nullptr;
      gpuErrchk(cudaMalloc(&d_result, sizeof(double)));
      UtilKernels::reduce_min(d_vec, d_result, total_size, nullptr);
      gpuErrchk(cudaMemcpy(&local_min, d_result, sizeof(double),
                           cudaMemcpyDeviceToHost));
      gpuErrchk(cudaFree(d_result));
    }
    MPI_Comm grid_comm =
        (row_or_col == "col") ? comm.get_row_comm() : comm.get_col_comm();
    MPICHECK(MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE, MPI_MIN,
                           grid_comm));
  }

  return global_min;
}