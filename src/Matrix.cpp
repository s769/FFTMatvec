

#include "Matrix.hpp"
#include "util_kernels.hpp"
#include <cublas_v2.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <hdf5.h>
#include <unistd.h>

#if TIME_MPI
enum_array<ProfilerTimesFull, profiler_t, 3> t_list;
enum_array<ProfilerTimes, profiler_t, 10> t_list_f;
enum_array<ProfilerTimes, profiler_t, 10> t_list_fs;
#endif

cufftType_t get_cufft_type(Precision p, bool forward)
{
    switch (p)
    {
    case Precision::SINGLE:
        return (forward) ? TypeTraits<Precision::SINGLE>::cufft_fwd_type : TypeTraits<Precision::SINGLE>::cufft_inv_type;
    case Precision::DOUBLE:
        return (forward) ? TypeTraits<Precision::DOUBLE>::cufft_fwd_type : TypeTraits<Precision::DOUBLE>::cufft_inv_type;
    default:
        fprintf(stderr, "Invalid precision.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
}

void Matrix::initialize(
    unsigned int cols, unsigned int rows, unsigned int block_size, bool global_sizes)
{
    if (global_sizes)
    {
        glob_num_cols = cols;
        glob_num_rows = rows;
        num_cols = Utils::global_to_local_size(
            glob_num_cols, comm.get_col_color(), comm.get_proc_cols());
        num_rows = Utils::global_to_local_size(
            glob_num_rows, comm.get_row_color(), comm.get_proc_rows());
    }
    else
    {
        num_cols = cols;
        num_rows = rows;
        glob_num_cols = Utils::local_to_global_size(num_cols, comm.get_proc_cols());
        glob_num_rows = Utils::local_to_global_size(num_rows, comm.get_proc_rows());
    }

    fft_int_t n[1] = {(fft_int_t)padded_size};
    int rank = 1;

    fft_int_t idist = padded_size;
    fft_int_t odist = (padded_size / 2 + 1);

    fft_int_t inembed[] = {0};
    fft_int_t onembed[] = {0};

    fft_int_t istride = 1;
    fft_int_t ostride = 1;

    cufftType_t fwd_type = get_cufft_type(p_config.fft, true);
    cufftType_t inv_type = get_cufft_type(p_config.ifft, false);

#if !INDICES_64_BIT
    cufftSafeCall(cufftPlanMany(&(forward_plan), rank, n, inembed, istride, idist, onembed, ostride,
                                odist, fwd_type, num_cols));
    cufftSafeCall(cufftPlanMany(&(inverse_plan), rank, n, onembed, ostride, odist, inembed, istride,
                                idist, inv_type, num_rows));
#else
    size_t ws = 0;
    cufftSafeCall(cufftCreate(&(forward_plan)));
    cufftSafeCall(cufftMakePlanMany64(forward_plan, rank, n, inembed, istride, idist, onembed,
                                      ostride, odist, fwd_type, num_cols, &ws));
    cufftSafeCall(cufftCreate(&(inverse_plan)));
    cufftSafeCall(cufftMakePlanMany64(inverse_plan, rank, n, onembed, ostride, odist, inembed,
                                      istride, idist, inv_type, num_rows, &ws));
#endif

    cudaStream_t s = comm.get_stream();

    cufftSafeCall(cufftSetStream(forward_plan, s));
    cufftSafeCall(cufftSetStream(inverse_plan, s));
    gpuErrchk(cudaMalloc((void **)&(col_vec_pad), (size_t)num_cols * padded_size * sizeof(double)));
    gpuErrchk(cudaMalloc(
        (void **)&(col_vec_freq), sizeof(ComplexD) * (size_t)(padded_size / 2 + 1) * num_cols));

    gpuErrchk(cudaMalloc(
        (void **)&(col_vec_freq_TOSI), sizeof(ComplexD) * (size_t)(padded_size / 2 + 1) * num_cols));
    gpuErrchk(cudaMalloc(
        (void **)&(row_vec_freq_TOSI), (size_t)sizeof(ComplexD) * (padded_size / 2 + 1) * num_rows));

    gpuErrchk(cudaMalloc(
        (void **)&(row_vec_freq), (size_t)sizeof(ComplexD) * (padded_size / 2 + 1) * num_rows));
    gpuErrchk(cudaMalloc((void **)&(row_vec_pad),
                         (size_t)sizeof(double) * padded_size * num_rows));

#if !INDICES_64_BIT
    cufftSafeCall(cufftPlanMany(&(forward_plan_conj), rank, n, inembed, istride, idist, onembed,
                                ostride, odist, fwd_type, num_rows));
    cufftSafeCall(cufftPlanMany(&(inverse_plan_conj), rank, n, onembed, ostride, odist, inembed,
                                istride, idist, inv_type, num_cols));
#else
    cufftSafeCall(cufftCreate(&(forward_plan_conj)));
    cufftSafeCall(cufftMakePlanMany64(forward_plan_conj, rank, n, inembed, istride, idist, onembed,
                                      ostride, odist, fwd_type, num_rows, &ws));
    cufftSafeCall(cufftCreate(&(inverse_plan_conj)));
    cufftSafeCall(cufftMakePlanMany64(inverse_plan_conj, rank, n, onembed, ostride, odist, inembed,
                                      istride, idist, inv_type, num_cols, &ws));
#endif
    cufftSafeCall(cufftSetStream(forward_plan_conj, s));
    cufftSafeCall(cufftSetStream(inverse_plan_conj, s));

    int max_block_len = (num_cols > num_rows) ? num_cols : num_rows;

    gpuErrchk(cudaMalloc((void **)&(res_pad), sizeof(double) * (size_t)padded_size * max_block_len));
    gpuErrchk(cudaMalloc((void **)&(res_unpad), sizeof(double) * (size_t)padded_size / 2 * max_block_len));

    gpuErrchk(
        cudaMalloc((void **)&(col_vec_unpad), (size_t)num_cols * padded_size / 2 * sizeof(double)));

    gpuErrchk(
        cudaMalloc((void **)&(row_vec_unpad), sizeof(double) * (size_t)padded_size / 2 * num_rows));

    if (p_config.broadcast_and_pad == Precision::SINGLE || p_config.unpad_and_reduce == Precision::SINGLE || p_config.fft == Precision::SINGLE || p_config.ifft == Precision::SINGLE)
    {
        gpuErrchk(cudaMalloc((void **)&(col_vec_unpad_F), (size_t)num_cols * padded_size / 2 * sizeof(float)));
        gpuErrchk(cudaMalloc((void **)&(row_vec_unpad_F), sizeof(float) * (size_t)padded_size / 2 * num_rows));
        gpuErrchk(cudaMalloc((void **)&(col_vec_pad_F), (size_t)num_cols * padded_size * sizeof(float)));
        gpuErrchk(cudaMalloc((void **)&(row_vec_pad_F), (size_t)sizeof(float) * padded_size * num_rows));
        gpuErrchk(cudaMalloc((void **)&(res_pad_F), sizeof(float) * (size_t)padded_size * max_block_len));
        gpuErrchk(cudaMalloc((void **)&(res_unpad_F), sizeof(float) * (size_t)padded_size / 2 * max_block_len));
    }
    if (p_config.sbgemv == Precision::SINGLE || p_config.fft == Precision::SINGLE || p_config.ifft == Precision::SINGLE)
    {
        gpuErrchk(cudaMalloc((void **)&(col_vec_freq_F), sizeof(ComplexF) * (size_t)(padded_size / 2 + 1) * num_cols));
        gpuErrchk(cudaMalloc((void **)&(row_vec_freq_F), sizeof(ComplexF) * (size_t)(padded_size / 2 + 1) * num_rows));
        gpuErrchk(cudaMalloc((void **)&(col_vec_freq_TOSI_F), sizeof(ComplexF) * (size_t)(padded_size / 2 + 1) * num_cols));
        gpuErrchk(cudaMalloc((void **)&(row_vec_freq_TOSI_F), (size_t)sizeof(ComplexF) * (padded_size / 2 + 1) * num_rows));
    }
}

Matrix::Matrix(Comm &comm, unsigned int cols, unsigned int rows, unsigned int block_size,
               bool global_sizes, bool QoI, const MatvecPrecisionConfig &p_config)
    : comm(comm), block_size(block_size), padded_size(2 * block_size), is_QoI(QoI), p_config(p_config)
{
    // Initialize the matrix data structures
    initialize(cols, rows, block_size, global_sizes);
}

Matrix::Matrix(Comm &comm, std::string path, std::string aux_path, bool QoI, const MatvecPrecisionConfig &p_config)
    : comm(comm), is_QoI(QoI), p_config(p_config)
{
    if (aux_path != "" && path == "")
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Primary matrix path must be provided when aux_path is provided.\n");
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    std::string meta_filename = path + "/binary/meta_adj";

    std::string prefix = read_meta(meta_filename, QoI, false);
    initialize(glob_num_cols, glob_num_rows, block_size, true);
    init_mat_from_file(path + "/binary/" + prefix);
    if (comm.get_world_rank() == 0)
        printf("Initialized matrix from %s\n", path.c_str());

    if (aux_path != "")
    {
        std::string aux_meta_filename = aux_path + "/binary/meta_adj";
        std::string aux_prefix = read_meta(aux_meta_filename, QoI, true);
        init_mat_from_file(aux_path + "/binary/" + aux_prefix, true);
        int tmp_checksum = checksum;
        if (comm.get_world_rank() == 0)
            printf("Initialized aux matrix from %s\n", aux_path.c_str());
        if (tmp_checksum != checksum)
        {
            if (comm.get_world_rank() == 0)
                fprintf(stderr, "Checksums do not match for primary and aux matrices. Got primary "
                                "checksum = %d, aux checksum = %d\n",
                        tmp_checksum, checksum);
            MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
        }
    }
}

Matrix::~Matrix()
{
    cufftSafeCall(cufftDestroy(forward_plan));
    cufftSafeCall(cufftDestroy(inverse_plan));
    gpuErrchk(cudaFree(col_vec_pad));
    gpuErrchk(cudaFree(col_vec_freq));
    gpuErrchk(cudaFree(col_vec_freq_TOSI));
    gpuErrchk(cudaFree(row_vec_freq_TOSI));
    gpuErrchk(cudaFree(row_vec_freq));
    gpuErrchk(cudaFree(row_vec_pad));

    cufftSafeCall(cufftDestroy(forward_plan_conj));
    cufftSafeCall(cufftDestroy(inverse_plan_conj));

    gpuErrchk(cudaFree(col_vec_unpad));

    gpuErrchk(cudaFree(row_vec_unpad));
    gpuErrchk(cudaFree(res_pad));
    gpuErrchk(cudaFree(res_unpad));

    if (initialized)
        gpuErrchk(cudaFree(mat_freq_TOSI));
    if (has_mat_freq_TOSI_aux && initialized)
        gpuErrchk(cudaFree(mat_freq_TOSI_aux));

    if (p_config.sbgemv == Precision::SINGLE)
    {
        if (initialized)
            gpuErrchk(cudaFree(mat_freq_TOSI_F));
        if (has_mat_freq_TOSI_aux && initialized)
            gpuErrchk(cudaFree(mat_freq_TOSI_aux_F));
    }

    if (p_config.broadcast_and_pad == Precision::SINGLE || p_config.fft == Precision::SINGLE || p_config.ifft == Precision::SINGLE || p_config.unpad_and_reduce == Precision::SINGLE)
    {
        gpuErrchk(cudaFree(col_vec_unpad_F));
        gpuErrchk(cudaFree(row_vec_unpad_F));
        gpuErrchk(cudaFree(col_vec_pad_F));
        gpuErrchk(cudaFree(row_vec_pad_F));
        gpuErrchk(cudaFree(res_pad_F));
        gpuErrchk(cudaFree(res_unpad_F));
    }

    if (p_config.fft == Precision::SINGLE || p_config.ifft == Precision::SINGLE || p_config.sbgemv == Precision::SINGLE)
    {
        gpuErrchk(cudaFree(col_vec_freq_F));
        gpuErrchk(cudaFree(row_vec_freq_F));
        gpuErrchk(cudaFree(col_vec_freq_TOSI_F));
        gpuErrchk(cudaFree(row_vec_freq_TOSI_F));
    }
}

void Matrix::init_mat_ones(bool aux_mat)
{
    if (aux_mat && !initialized)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Primary matrix not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    double *h_mat = new double[(size_t)padded_size * num_cols * num_rows];
#pragma omp parallel for collapse(3)
    for (size_t i = 0; i < num_rows; i++)
    {
        for (size_t j = 0; j < num_cols; j++)
        {
            for (size_t k = 0; k < padded_size; k++)
            {
                // set to 1 if k < padded_size / 2, 0 otherwise.
                h_mat[(size_t)i * num_cols * padded_size + (size_t)j * padded_size + k] = (k < padded_size / 2) ? 1.0 : 0.0;
            }
        }
    }

    cublasHandle_t cublasHandle = comm.get_cublasHandle();
    if (aux_mat)
    {
        Matrix::setup_matvec(
            &mat_freq_TOSI_aux, h_mat);
        has_mat_freq_TOSI_aux = true;
        if (p_config.sbgemv == Precision::SINGLE)
            setup_mat_freq_TOSI_F(&mat_freq_TOSI_aux_F, mat_freq_TOSI_aux);
    }
    else
    {
        Matrix::setup_matvec(&mat_freq_TOSI, h_mat);
        if (p_config.sbgemv == Precision::SINGLE)
            setup_mat_freq_TOSI_F(&mat_freq_TOSI_F, mat_freq_TOSI);
        initialized = true;
    }
    delete[] h_mat;
}

void Matrix::init_mat_doubles(bool aux_mat)
{
    if (aux_mat && !initialized)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Primary matrix not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    double *h_mat = new double[(size_t)padded_size * num_cols * num_rows];
    std::uniform_real_distribution<double> dist(0.0, 1.0);
#pragma omp parallel for collapse(3)
    for (size_t i = 0; i < num_rows; i++)
    {
        for (size_t j = 0; j < num_cols; j++)
        {
            for (size_t k = 0; k < padded_size; k++)
            {
                size_t index = (size_t)i * num_cols * padded_size + (size_t)j * padded_size + k;
                h_mat[index] = (k < padded_size / 2) ? Utils::generate_double(index) : 0.0;
            }
        }
    }

    cublasHandle_t cublasHandle = comm.get_cublasHandle();
    if (aux_mat)
    {
        Matrix::setup_matvec(
            &mat_freq_TOSI_aux, h_mat);
        has_mat_freq_TOSI_aux = true;
        if (p_config.sbgemv == Precision::SINGLE)
            setup_mat_freq_TOSI_F(&mat_freq_TOSI_aux_F, mat_freq_TOSI_aux);
    }
    else
    {
        Matrix::setup_matvec(&mat_freq_TOSI, h_mat);
        if (p_config.sbgemv == Precision::SINGLE)
            setup_mat_freq_TOSI_F(&mat_freq_TOSI_F, mat_freq_TOSI);
        initialized = true;
    }
    delete[] h_mat;
} 

std::string Matrix::read_meta(std::string meta_filename, bool QoI, bool aux_mat)
{
    if (aux_mat && !initialized)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Primary matrix not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }

    std::ifstream infile(meta_filename);
    std::string line;
    int count = 0;
    std::string ext, prefix;
    int reverse_dof, reindexed, g_num_rows, g_num_cols, block_sz, is_p2q;
    while (std::getline(infile, line))
    {
        switch (count)
        {
        case 0:
            g_num_rows = std::stoi(line);
            break;
        case 1:
            g_num_cols = std::stoi(line);
            break;
        case 2:
            block_sz = std::stoi(line);
            break;
        case 3:
            prefix = line;
            break;
        case 4:
            ext = line;
            break;
        case 5:
            reindexed = std::stoi(line);
            break;
        case 6:
            is_p2q = std::stoi(line);
            break;
        case 7:
            reverse_dof = std::stoi(line);
            break;
        case 8:
            checksum = std::stoi(line);
        default:
            break;
        }
        count++;
    }
    if (!reverse_dof)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "reverse_dof must be true. Got reverse_dof = %d.\n", reverse_dof);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    else if (!reindexed)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "reindex must be true. Got reindex = %d.\n", reindexed);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    else if (ext != ".h5")
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "File extension must be .h5. Got %s.\n", ext.c_str());
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    else if (is_p2q != QoI)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr,
                    "Mat type p2o/p2q must match meta file. Got type = %d, meta file type = %d.\n", QoI,
                    is_p2q);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    infile.close();

    if (aux_mat)
    {
        if (g_num_cols != glob_num_cols)
        {
            if (comm.get_world_rank() == 0)
                fprintf(stderr,
                        "p2o-aux global number of columns must match p2o global number of columns. Got "
                        "p2o-aux "
                        "global cols = %d, p2o global cols = %d.\n",
                        g_num_cols, glob_num_cols);
            MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
        }
        else if (g_num_rows != glob_num_rows)
        {
            if (comm.get_world_rank() == 0)
                fprintf(stderr,
                        "p2o-aux global number of rows must match p2o global number of rows. Got "
                        "p2o-aux "
                        "global rows = %d, p2o global rows = %d.\n",
                        g_num_rows, glob_num_rows);
            MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
        }
        else if (block_sz != block_size)
        {
            if (comm.get_world_rank() == 0)
                fprintf(stderr,
                        "p2o-aux block size must match p2o block size. Got p2o-aux block size = %d, "
                        "p2o "
                        "block "
                        "size = %d.\n",
                        block_sz, block_size);
            MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
        }
    }

    if (QoI != is_QoI)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr,
                    "Primary matrix QoI type must match requested type. Got primary matrix QoI type = "
                    "%d, "
                    "requested type = %d.\n",
                    is_QoI, QoI);
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }

    if (!aux_mat)
    {
        glob_num_cols = g_num_cols;
        glob_num_rows = g_num_rows;
        block_size = block_sz;
        padded_size = 2 * block_size;
    }
    return prefix;
}

void Matrix::init_mat_from_file(std::string dirname, bool aux_mat)
{
    if (aux_mat && !initialized)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Primary matrix not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    const double t_load_start = MPI_Wtime();
    double *h_mat = new double[(size_t)padded_size * num_cols * num_rows];

    // Every rank needs the same contiguous range of every one of its row
    // files: elements [col_start * block_size, (col_start + num_cols) * block_size)
    // of the 1-D dataset "vec".  The ranks therefore read their own slabs
    // independently, without MPI-IO.  (The previous implementation read the
    // files one after another with collective MPI-IO over the row
    // communicator; ROMIO's two-phase I/O then funnelled each multi-GB file
    // through a handful of aggregator ranks (cb_nodes = stripe count), so the
    // whole job read at the speed of ~8 client streams.)
    //
    //  * Files are visited in a rank-dependent rotated order, so at any moment
    //    the ranks of a row group read different files, i.e. different OSTs.
    //  * Each rank reads several files concurrently with a small thread team
    //    (FFTMATVEC_IO_THREADS, default 4).  HDF5 is not thread-safe, so file
    //    metadata and attribute checks go through HDF5 one thread at a time;
    //    the bulk data of a contiguous, unfiltered little-endian double dataset
    //    is then read with pread() at the dataset's file offset.  Any other
    //    layout falls back to an HDF5 hyperslab read.
    const size_t row_start =
        Utils::get_start_index(glob_num_rows, comm.get_row_color(), comm.get_proc_rows());
    const size_t col_start =
        Utils::get_start_index(glob_num_cols, comm.get_col_color(), comm.get_proc_cols());
    const size_t slab_len = (size_t)num_cols * block_size;
    const size_t slab_first = col_start * block_size;
    const size_t row_len = (size_t)num_cols * padded_size;

    const size_t n_files = num_rows;
    const size_t rotation =
        (n_files > 0) ? ((size_t)comm.get_col_color() * n_files) / comm.get_proc_cols() : 0;

    int n_threads = 4;
    if (const char *env = std::getenv("FFTMATVEC_IO_THREADS"))
    {
        const int v = std::atoi(env);
        if (v > 0)
            n_threads = v;
    }
    if ((size_t)n_threads > n_files)
        n_threads = (n_files > 0) ? (int)n_files : 1;

    std::string error_msg;
    bool failed = false;

#pragma omp parallel num_threads(n_threads)
    {
        std::vector<double> vec(slab_len);

#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < n_files; i++)
        {
            bool skip;
#pragma omp atomic read
            skip = failed;
            if (skip)
                continue;

            const size_t r = (rotation + i) % n_files;
            const std::string vec_filename = dirname + Utils::zero_pad(r + row_start, 6) + ".h5";
            std::string err;
            haddr_t data_offset = HADDR_UNDEF;
            bool raw_read = false;

#pragma omp critical(fftmatvec_hdf5)
            {
                try
                {
                    using namespace HighFive;
                    File file(vec_filename, File::ReadOnly);
                    auto dataset = file.getDataSet("vec");

                    int reindex, n_blocks, steps;
                    dataset.getAttribute("reindex").read<int>(reindex);
                    dataset.getAttribute("n_param").read<int>(n_blocks);
                    dataset.getAttribute("param_steps").read<int>(steps);
                    char buf[512];
                    buf[0] = '\0';
                    if (checksum != 0)
                    {
                        int checksum_read;
                        dataset.getAttribute("checksum").read<int>(checksum_read);
                        if (checksum_read != checksum)
                            snprintf(buf, sizeof(buf),
                                     "Checksum mismatch in matrix row %zu. Expected %d, got %d.\n",
                                     r + row_start, checksum, checksum_read);
                    }
                    if (buf[0] != '\0')
                    {
                        // checksum mismatch already recorded
                    }
                    else if (!reindex)
                        snprintf(buf, sizeof(buf), "reindex must be true. Got reindex = %d.\n",
                                 reindex);
                    else if (steps != block_size)
                        snprintf(buf, sizeof(buf),
                                 "steps must be equal to block_size. Got steps = %d, block_size "
                                 "= %d.\n",
                                 steps, block_size);
                    else if (n_blocks != glob_num_cols)
                        snprintf(buf, sizeof(buf),
                                 "n_blocks must be equal to glob_num_cols. Got n_blocks = %d, "
                                 "glob_num_cols = %d.\n",
                                 n_blocks, glob_num_cols);
                    err = buf;

                    if (err.empty())
                    {
                        const hid_t dset_id = dataset.getId();
                        const hid_t dcpl = H5Dget_create_plist(dset_id);
                        const hid_t ftype = H5Dget_type(dset_id);
                        const hid_t fspace = H5Dget_space(dset_id);
                        const bool contiguous = dcpl >= 0 && H5Pget_layout(dcpl) == H5D_CONTIGUOUS &&
                                                H5Pget_nfilters(dcpl) == 0;
                        const bool is_le_double = ftype >= 0 && H5Tequal(ftype, H5T_IEEE_F64LE) > 0 &&
                                                  H5Tequal(H5T_NATIVE_DOUBLE, H5T_IEEE_F64LE) > 0;
                        hsize_t dims[1] = {0};
                        const bool fits = fspace >= 0 && H5Sget_simple_extent_ndims(fspace) == 1 &&
                                          H5Sget_simple_extent_dims(fspace, dims, nullptr) == 1 &&
                                          dims[0] >= slab_first + slab_len;
                        if (dcpl >= 0)
                            H5Pclose(dcpl);
                        if (ftype >= 0)
                            H5Tclose(ftype);
                        if (fspace >= 0)
                            H5Sclose(fspace);
                        if (contiguous && is_le_double && fits)
                        {
                            data_offset = H5Dget_offset(dset_id);
                            raw_read = (data_offset != HADDR_UNDEF);
                        }
                        if (!raw_read)
                            dataset.select({slab_first}, {slab_len}).read_raw(vec.data());
                    }
                }
                catch (const std::exception &e)
                {
                    err = std::string("Error reading matrix from file: ") + e.what() + "\n";
                }
            }

            if (err.empty() && raw_read)
            {
                const int fd = open(vec_filename.c_str(), O_RDONLY);
                if (fd < 0)
                {
                    err = "Error reading matrix from file: cannot open " + vec_filename + ": " +
                          std::strerror(errno) + "\n";
                }
                else
                {
                    char *dst = reinterpret_cast<char *>(vec.data());
                    size_t remaining = slab_len * sizeof(double);
                    off_t pos = (off_t)(data_offset + slab_first * sizeof(double));
                    while (remaining > 0)
                    {
                        const ssize_t got = pread(fd, dst, remaining, pos);
                        if (got < 0 && errno == EINTR)
                            continue;
                        if (got <= 0)
                        {
                            err = "Error reading matrix from file: short read from " +
                                  vec_filename + (got < 0 ? std::string(": ") + std::strerror(errno)
                                                          : std::string(" (unexpected EOF)")) +
                                  "\n";
                            break;
                        }
                        dst += got;
                        pos += got;
                        remaining -= (size_t)got;
                    }
                    close(fd);
                }
            }

            if (!err.empty())
            {
#pragma omp critical(fftmatvec_load_error)
                {
                    if (error_msg.empty())
                        error_msg = err;
#pragma omp atomic write
                    failed = true;
                }
                continue;
            }

            double *dst_row = h_mat + r * row_len;
            for (size_t c = 0; c < num_cols; c++)
            {
                std::memcpy(dst_row + c * padded_size, vec.data() + c * block_size,
                            sizeof(double) * block_size);
                std::memset(dst_row + c * padded_size + block_size, 0,
                            sizeof(double) * (padded_size - block_size));
            }
        }
    }

    if (failed)
    {
        fprintf(stderr, "[rank %d] %s", comm.get_world_rank(), error_msg.c_str());
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
    const double t_read_end = MPI_Wtime();

    if (aux_mat)
    {
        Matrix::setup_matvec(
            &mat_freq_TOSI_aux, h_mat);
        has_mat_freq_TOSI_aux = true;
        if (p_config.sbgemv == Precision::SINGLE)
            setup_mat_freq_TOSI_F(&mat_freq_TOSI_aux_F, mat_freq_TOSI_aux);
    }
    else
    {
        Matrix::setup_matvec(&mat_freq_TOSI, h_mat);
        initialized = true;
        if (p_config.sbgemv == Precision::SINGLE)
            setup_mat_freq_TOSI_F(&mat_freq_TOSI_F, mat_freq_TOSI);
    }

    delete[] h_mat;

    if (const char *env = std::getenv("FFTMATVEC_LOAD_TIMING"))
    {
        if (std::atoi(env) != 0)
        {
            // Collective over the global communicator; only enabled on request.
            double local[2] = {t_read_end - t_load_start, MPI_Wtime() - t_read_end};
            double max_t[2];
            MPICHECK(MPI_Reduce(local, max_t, 2, MPI_DOUBLE, MPI_MAX, 0, comm.get_global_comm()));
            if (comm.get_world_rank() == 0)
                printf("init_mat_from_file(%s): read %.3f s, GPU setup %.3f s (max over ranks, "
                       "%d I/O threads per rank)\n",
                       dirname.c_str(), max_t[0], max_t[1], n_threads);
        }
    }
}

void Matrix::matvec(Vector &x, Vector &y, bool use_aux_mat, bool full)
{
    check_matvec(x, y, false, full, use_aux_mat);

    MatvecConfig config;
    config.use_aux_mat = use_aux_mat;
    config.full = full;
    config.transpose = false;


    double *in_vec, *out_vec;

    int in_color = comm.get_row_color();
    int out_color = (full) ? comm.get_row_color() : comm.get_col_color();

    if (in_color == 0)
        in_vec = x.get_d_vec();
    else
        in_vec = col_vec_unpad;

    if (out_color == 0)
        out_vec = y.get_d_vec();
    else
        out_vec = (full) ? col_vec_unpad : row_vec_unpad;

    compute_matvec(out_vec, in_vec, config);

    if (out_color == 0)
        y.set_d_vec(out_vec);
    gpuErrchk(cudaStreamSynchronize(comm.get_stream()));
}

void Matrix::transpose_matvec(Vector &x, Vector &y, bool use_aux_mat, bool full)
{
    check_matvec(x, y, true, full, use_aux_mat);

    MatvecConfig config;
    config.use_aux_mat = use_aux_mat;
    config.full = full;
    config.transpose = true;

    double *in_vec, *out_vec;

    int in_color = comm.get_col_color();
    int out_color = (full) ? comm.get_col_color() : comm.get_row_color();

    if (in_color == 0)
        in_vec = x.get_d_vec();
    else
        in_vec = row_vec_unpad;

    if (out_color == 0)
        out_vec = y.get_d_vec();
    else
        out_vec = (full) ? row_vec_unpad : col_vec_unpad;

    compute_matvec(out_vec, in_vec, config);

    if (out_color == 0)
        y.set_d_vec(out_vec);
    gpuErrchk(cudaStreamSynchronize(comm.get_stream()));
}

Vector Matrix::get_vec(std::string input_or_output)
{
    if (input_or_output == "input")
    {
        return Vector(comm, glob_num_cols, block_size, "col", true);
    }
    else if (input_or_output == "output")
    {
        return Vector(comm, glob_num_rows, block_size, "row", true);
    }
    else
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Invalid input_or_output descriptor: %s\n", input_or_output.c_str());
        MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
        exit(1);
    }
}

void Matrix::check_matvec(Vector &x, Vector &y, bool transpose, bool full, bool use_aux_mat)
{

    if (!initialized)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Matrix not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (!x.is_initialized())
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Vector x not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (!y.is_initialized())
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Vector y not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (!x.is_SOTI_ordered())
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Vector x must be in SOTI ordering.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (!y.is_SOTI_ordered())
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Vector y must be in SOTI ordering.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (use_aux_mat && !has_mat_freq_TOSI_aux)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr, "Auxiliary matrix not initialized.\n");
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (x.get_block_size() != block_size)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr,
                    "Block size of x must match block size of matrix. Got x block size = %d, "
                    "matrix block size = %d.\n",
                    x.get_block_size(), block_size);
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (y.get_block_size() != block_size)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr,
                    "Block size of y must match block size of matrix. Got y block size = %d, "
                    "matrix block size = %d.\n",
                    y.get_block_size(), block_size);
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    int in_size, out_size;
    if (full)
    {
        in_size = (transpose) ? num_rows : num_cols;
        out_size = (transpose) ? num_rows : num_cols;
    }
    else
    {
        in_size = (transpose) ? num_rows : num_cols;
        out_size = (transpose) ? num_cols : num_rows;
    }

    if (x.get_num_blocks() != in_size)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr,
                    "Number of blocks in x must match input size of matrix. Got x num blocks = %d, "
                    "matrix "
                    "input size = %d.\n",
                    x.get_num_blocks(), in_size);
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
    else if (y.get_num_blocks() != out_size)
    {
        if (comm.get_world_rank() == 0)
            fprintf(stderr,
                    "Number of blocks in y must match output size of matrix. Got y num blocks = "
                    "%d, "
                    "matrix "
                    "output size = %d.\n",
                    y.get_num_blocks(), out_size);
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, 1));
        exit(1);
    }
}

void Matrix::setup_matvec(ComplexD **mat_freq_TOSI, const double *const h_mat)
{
#if ROW_SETUP
    const size_t freq_size = padded_size / 2 + 1;
    const size_t row_size = (size_t)num_cols * padded_size;
    const size_t row_freq_size = (size_t)num_cols * freq_size;
    const cudaStream_t stream = comm.get_stream();

    // Matrix coefficients are transformed in double precision, even when
    // the execution FFT uses single precision and needs a separate plan.
    cufftHandle row_plan = forward_plan;
    const bool owns_plan = p_config.fft != Precision::DOUBLE;
    if (owns_plan)
    {
        fft_int_t n[] = {(fft_int_t)padded_size};
        fft_int_t embed[] = {0};
#if !INDICES_64_BIT
        cufftSafeCall(cufftPlanMany(&row_plan, 1, n, embed, 1, padded_size,
                                  embed, 1, freq_size, CUFFT_D2Z, num_cols));
#else
        size_t workspace = 0;
        cufftSafeCall(cufftCreate(&row_plan));
        cufftSafeCall(cufftMakePlanMany64(row_plan, 1, n, embed, 1, padded_size,
                                        embed, 1, freq_size, CUFFT_D2Z, num_cols, &workspace));
#endif
    }
    cufftSafeCall(cufftSetStream(row_plan, stream));

    double *row;
    ComplexD *row_freq;
    gpuErrchk(cudaMalloc((void **)mat_freq_TOSI, row_freq_size * num_rows * sizeof(ComplexD)));
    gpuErrchk(cudaMalloc((void **)&row, row_size * sizeof(double)));
    gpuErrchk(cudaMalloc((void **)&row_freq, row_freq_size * sizeof(ComplexD)));
    for (size_t r = 0; r < num_rows; ++r)
    {
        gpuErrchk(cudaMemcpyAsync(row, h_mat + r * row_size, row_size * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));
        cufftSafeCall(cufftExecD2Z(row_plan, row, row_freq));
        // Write directly to [frequency][column][row], avoiding a second
        // full-size matrix for the final transpose and scaling pass.
        UtilKernels::scatter_row_freq_TOSI(row_freq, *mat_freq_TOSI, r, num_cols,
                                         num_rows, freq_size, 1.0 / padded_size, stream);
    }
    // The caller may release h_mat immediately; also finish before freeing scratch.
    gpuErrchk(cudaStreamSynchronize(stream));
    gpuErrchk(cudaFree(row_freq));
    gpuErrchk(cudaFree(row));
    if (owns_plan)
        cufftSafeCall(cufftDestroy(row_plan));
#else
    cublasHandle_t cublasHandle = comm.get_cublasHandle();
    double *d_mat;
    cufftHandle forward_plan_mat;
    const size_t mat_len = (size_t)padded_size * num_cols * num_rows * sizeof(double);

    fft_int_t n[1] = {(fft_int_t)padded_size};
    int rank = 1;

    fft_int_t idist = padded_size;
    fft_int_t odist = (padded_size / 2 + 1);

    fft_int_t inembed[] = {0};
    fft_int_t onembed[] = {0};

    fft_int_t istride = 1;
    fft_int_t ostride = 1;

#if !INDICES_64_BIT
    cufftSafeCall(cufftPlanMany(&forward_plan_mat, rank, n, inembed, istride, idist, onembed,
                                ostride, odist, CUFFT_D2Z, (size_t)num_cols * num_rows));
#else
    size_t ws = 0;
    cufftSafeCall(cufftCreate(&forward_plan_mat));
    cufftSafeCall(cufftMakePlanMany64(forward_plan_mat, rank, n, inembed, istride, idist, onembed,
                                      ostride, odist, CUFFT_D2Z, (size_t)num_cols * num_rows, &ws));
#endif
    gpuErrchk(cudaMalloc((void **)&d_mat, mat_len));
    gpuErrchk(cudaMemcpy(d_mat, h_mat, mat_len, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMalloc((void **)mat_freq_TOSI,
                         (size_t)(padded_size / 2 + 1) * num_cols * num_rows * sizeof(ComplexD)));

    cufftSafeCall(cufftExecD2Z(forward_plan_mat, d_mat, *mat_freq_TOSI));
    cufftSafeCall(cufftDestroy(forward_plan_mat));

    gpuErrchk(cudaFree(d_mat));

    double scale = 1.0 / padded_size;

    cublasSafeCall(cublasZdscal_64(cublasHandle, (size_t)(padded_size / 2 + 1) * num_cols * num_rows,
                                &scale, *mat_freq_TOSI, 1));

    ComplexD *d_mat_freq_trans;
    gpuErrchk(cudaMalloc((void **)&d_mat_freq_trans,
                         sizeof(ComplexD) * (size_t)(padded_size / 2 + 1) * num_cols * num_rows));
    if (num_cols > 1 && num_rows > 1)
    {
        Utils::swap_axes(
            Precision::DOUBLE, *mat_freq_TOSI, d_mat_freq_trans, num_cols, num_rows, (padded_size / 2 + 1));
    }
    else
    {
        cuDoubleComplex aa({1, 0});
        cuDoubleComplex bb({0, 0});
        if (num_rows == 1)
        {
#if !INDICES_64_BIT
            cublasSafeCall(cublasZgeam(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, num_cols,
                                       (padded_size / 2 + 1), &aa, *mat_freq_TOSI, (padded_size / 2 + 1), &bb, NULL,
                                       num_cols, d_mat_freq_trans, num_cols));
#else
            cublasSafeCall(cublasZgeam_64(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, num_cols,
                                          (padded_size / 2 + 1), &aa, *mat_freq_TOSI, (padded_size / 2 + 1), &bb, NULL,
                                          num_cols, d_mat_freq_trans, num_cols));
#endif
        }
        else
        {
#if !INDICES_64_BIT
            cublasSafeCall(cublasZgeam(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, num_rows,
                                       (padded_size / 2 + 1), &aa, *mat_freq_TOSI, (padded_size / 2 + 1), &bb, NULL,
                                       num_rows, d_mat_freq_trans, num_rows));
#else
            cublasSafeCall(cublasZgeam_64(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N, num_rows,
                                          (padded_size / 2 + 1), &aa, *mat_freq_TOSI, (padded_size / 2 + 1), &bb, NULL,
                                          num_rows, d_mat_freq_trans, num_rows));
#endif
        }
    }

    gpuErrchk(cudaFree(*mat_freq_TOSI));
    *mat_freq_TOSI = d_mat_freq_trans;
#endif
}

void Matrix::setup_mat_freq_TOSI_F(ComplexF **mat_freq_TOSI_F, const ComplexD *const mat_freq_TOSI)
{
    gpuErrchk(cudaMalloc((void **)mat_freq_TOSI_F, sizeof(ComplexF) * (size_t)(padded_size / 2 + 1) * num_cols * num_rows));
    UtilKernels::cast_vector(mat_freq_TOSI, *mat_freq_TOSI_F, (size_t)(padded_size / 2 + 1) * num_cols * num_rows, comm.get_stream());
}

std::string get_prec_string(Precision p)
{
    switch (p)
    {
    case Precision::SINGLE:
        return "single";
    case Precision::DOUBLE:
        return "double";
    default:
        return "unknown";
    }
}

void Matrix::compute_matvec(double *out_vec, double *in_vec, const MatvecConfig &config)
{
    bool full = config.full;
    bool conjugate = config.transpose;
    bool use_aux_mat = config.use_aux_mat;
    unsigned int vec_in_len = (conjugate) ? num_rows : num_cols;
    unsigned int vec_out_len = (conjugate) ? num_cols : num_rows;

    // set buffers and plans based on config
    double *in_vec_pad, *out_vec_pad;
    ComplexD *in_vec_freq, *out_vec_freq, *in_vec_freq_TOSI, *out_vec_freq_TOSI;
    cufftHandle fwd_plan, inv_plan, fwd_plan_conj, inv_plan_conj;
    ComplexD *mat_freq_TOSI1, *mat_freq_TOSI2;

    float *in_vec_pad_F, *out_vec_pad_F, *in_vec_F, *out_vec_F;
    ComplexF *in_vec_freq_F, *out_vec_freq_F, *in_vec_freq_TOSI_F, *out_vec_freq_TOSI_F;
    ComplexF *mat_freq_TOSI1_F, *mat_freq_TOSI2_F;
    if (conjugate)
    {
        in_vec_pad = row_vec_pad;
        out_vec_pad = col_vec_pad;
        in_vec_freq = row_vec_freq;
        out_vec_freq = col_vec_freq;
        in_vec_freq_TOSI = row_vec_freq_TOSI;
        out_vec_freq_TOSI = col_vec_freq_TOSI;
        fwd_plan = forward_plan_conj;
        inv_plan = inverse_plan_conj;
        fwd_plan_conj = forward_plan;
        inv_plan_conj = inverse_plan;

        in_vec_F = row_vec_unpad_F;
        out_vec_F = (full) ? row_vec_unpad_F : col_vec_unpad_F;
        in_vec_pad_F = row_vec_pad_F;
        out_vec_pad_F = col_vec_pad_F;
        in_vec_freq_F = row_vec_freq_F;
        out_vec_freq_F = col_vec_freq_F;
        in_vec_freq_TOSI_F = row_vec_freq_TOSI_F;
        out_vec_freq_TOSI_F = col_vec_freq_TOSI_F;
    }
    else
    {
        in_vec_pad = col_vec_pad;
        out_vec_pad = row_vec_pad;
        in_vec_freq = col_vec_freq;
        out_vec_freq = row_vec_freq;
        in_vec_freq_TOSI = col_vec_freq_TOSI;
        out_vec_freq_TOSI = row_vec_freq_TOSI;
        fwd_plan = forward_plan;
        inv_plan = inverse_plan;
        fwd_plan_conj = forward_plan_conj;
        inv_plan_conj = inverse_plan_conj;

        in_vec_F = col_vec_unpad_F;
        out_vec_F = (full) ? col_vec_unpad_F : row_vec_unpad_F;
        in_vec_pad_F = col_vec_pad_F;
        out_vec_pad_F = row_vec_pad_F;
        in_vec_freq_F = col_vec_freq_F;
        out_vec_freq_F = row_vec_freq_F;
        in_vec_freq_TOSI_F = col_vec_freq_TOSI_F;
        out_vec_freq_TOSI_F = row_vec_freq_TOSI_F;
    }

    if (full && use_aux_mat)
    {
        if (conjugate)
        {
            mat_freq_TOSI1 = (mat_freq_TOSI_aux) ? mat_freq_TOSI_aux : mat_freq_TOSI;
            mat_freq_TOSI2 = mat_freq_TOSI;

            mat_freq_TOSI1_F = (mat_freq_TOSI_aux_F) ? mat_freq_TOSI_aux_F : mat_freq_TOSI_F;
            mat_freq_TOSI2_F = mat_freq_TOSI_F;
        }
        else
        {
            mat_freq_TOSI1 = mat_freq_TOSI;
            mat_freq_TOSI2 = (mat_freq_TOSI_aux) ? mat_freq_TOSI_aux : mat_freq_TOSI;

            mat_freq_TOSI1_F = mat_freq_TOSI_F;
            mat_freq_TOSI2_F = (mat_freq_TOSI_aux_F) ? mat_freq_TOSI_aux_F : mat_freq_TOSI_F;
        }
    }
    else if (use_aux_mat)
    {
        mat_freq_TOSI1 = mat_freq_TOSI_aux;
        mat_freq_TOSI2 = mat_freq_TOSI_aux; 

        mat_freq_TOSI1_F = mat_freq_TOSI_aux_F;
        mat_freq_TOSI2_F = mat_freq_TOSI_aux_F;
    }
    else
    {
        mat_freq_TOSI1 = mat_freq_TOSI;
        mat_freq_TOSI2 = mat_freq_TOSI;

        mat_freq_TOSI1_F = mat_freq_TOSI_F;
        mat_freq_TOSI2_F = mat_freq_TOSI_F;
    }
 
    double *res_vec = (full) ? res_unpad : out_vec;

    float *res_vec_F = (full) ? res_unpad_F : out_vec_F;

    int device = comm.get_device();
    ncclComm_t comm1 = (conjugate) ? comm.get_gpu_row_comm() : comm.get_gpu_col_comm();
    ncclComm_t comm2 = (conjugate) ? comm.get_gpu_col_comm() : comm.get_gpu_row_comm();
    // Trivial communicators (size == 1) are no-ops for broadcast/reduce/allreduce.
    const int comm1_size =
        (conjugate) ? comm.get_gpu_row_comm_size() : comm.get_gpu_col_comm_size();
    const int comm2_size =
        (conjugate) ? comm.get_gpu_col_comm_size() : comm.get_gpu_row_comm_size();
    cudaStream_t s = comm.get_stream();
    cublasHandle_t cublasHandle = comm.get_cublasHandle();

    Precision current_precision = Precision::DOUBLE;

#if TIME_MPI
    // For full (FG*/GF*) matvecs, half-1 and half-2 use separate timer lists so
    // stage timings are not overwritten. Non-full uses a single list.
    enum_array<ProfilerTimes, profiler_t, 10> *tl =
        (conjugate) ? &t_list_fs : &t_list_f;
    enum_array<ProfilerTimes, profiler_t, 10> *tl2 =
        (conjugate) ? &t_list_f : &t_list_fs;
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    (*tl)[ProfilerTimes::TOT].start();
#endif

#if TIME_MPI
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    (*tl)[ProfilerTimes::BROADCAST].start();
#endif

    if (p_config.broadcast_and_pad == Precision::SINGLE && current_precision == Precision::DOUBLE)
    {
        UtilKernels::cast_vector(in_vec, in_vec_F, vec_in_len * padded_size / 2, s);
        if (comm1_size > 1)
        {
            NCCLCHECK(ncclBroadcast((const void *)in_vec_F, (void *)in_vec_F,
                                    (size_t)vec_in_len * padded_size / 2, ncclFloat, 0, comm1, s));
        }
        current_precision = Precision::SINGLE;
    }
    else
    {
        if (comm1_size > 1)
        {
            NCCLCHECK(ncclBroadcast((const void *)in_vec, (void *)in_vec,
                                    (size_t)vec_in_len * padded_size / 2, ncclDouble, 0, comm1, s));
        }
    }

#if TIME_MPI
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::BROADCAST].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::PAD].start();
#endif
    if (current_precision == Precision::SINGLE)
        UtilKernels::pad_vector(in_vec_F, in_vec_pad_F, vec_in_len, padded_size, s);
    else if (p_config.fft == Precision::SINGLE)
    {
        UtilKernels::pad_vector(in_vec, in_vec_pad_F, vec_in_len, padded_size, s);
        current_precision = Precision::SINGLE;
    }
    else
        UtilKernels::pad_vector(in_vec, in_vec_pad, vec_in_len, padded_size, s);

#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::PAD].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::FFT].start();
#endif
    if (current_precision == Precision::SINGLE && p_config.fft == Precision::SINGLE)
    {
        cufftSafeCall(cufftExecR2C(fwd_plan, in_vec_pad_F, in_vec_freq_F));
    }
    else if (current_precision == Precision::DOUBLE && p_config.fft == Precision::SINGLE)
    {
        UtilKernels::cast_vector(in_vec_pad, in_vec_pad_F, vec_in_len * padded_size, s);
        cufftSafeCall(cufftExecR2C(fwd_plan, in_vec_pad_F, in_vec_freq_F));
        current_precision = Precision::SINGLE;
    }
    else if (current_precision == Precision::SINGLE && p_config.fft == Precision::DOUBLE)
    {
        UtilKernels::cast_vector(in_vec_pad_F, in_vec_pad, vec_in_len * padded_size, s);
        cufftSafeCall(cufftExecD2Z(fwd_plan, in_vec_pad, in_vec_freq));
        current_precision = Precision::DOUBLE;
    }
    else
    {
        cufftSafeCall(cufftExecD2Z(fwd_plan, in_vec_pad, in_vec_freq));
    }

#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::FFT].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::TRANS1].start();
#endif

    if (current_precision == Precision::SINGLE)
        Utils::transpose_2d(Precision::SINGLE, in_vec_freq_F, in_vec_freq_TOSI_F, (padded_size / 2 + 1), vec_in_len, cublasHandle, s);
    else if (p_config.sbgemv == Precision::SINGLE)
    {
        UtilKernels::cast_vector(in_vec_freq, in_vec_freq_F, vec_in_len * (padded_size / 2 + 1), s);
        Utils::transpose_2d(Precision::SINGLE, in_vec_freq_F, in_vec_freq_TOSI_F, (padded_size / 2 + 1), vec_in_len, cublasHandle, s);
        current_precision = Precision::SINGLE;
    }
    else
        Utils::transpose_2d(Precision::DOUBLE, in_vec_freq, in_vec_freq_TOSI, (padded_size / 2 + 1), vec_in_len, cublasHandle, s);

#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::TRANS1].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::SBGEMV].start();
#endif
    if (current_precision == Precision::SINGLE && p_config.sbgemv == Precision::SINGLE)
    {
        Utils::sbgemv(Precision::SINGLE, mat_freq_TOSI1_F, in_vec_freq_TOSI_F, out_vec_freq_TOSI_F, num_rows, num_cols, (padded_size / 2 + 1), conjugate, cublasHandle, s);
    }
    else if (current_precision == Precision::DOUBLE && p_config.sbgemv == Precision::SINGLE)
    {
        UtilKernels::cast_vector(in_vec_freq_TOSI, in_vec_freq_TOSI_F, vec_in_len * (padded_size / 2 + 1), s);
        Utils::sbgemv(Precision::SINGLE, mat_freq_TOSI1_F, in_vec_freq_TOSI_F, out_vec_freq_TOSI_F, num_rows, num_cols, (padded_size / 2 + 1), conjugate, cublasHandle, s);
        current_precision = Precision::SINGLE;
    }
    else if (current_precision == Precision::SINGLE && p_config.sbgemv == Precision::DOUBLE)
    {
        UtilKernels::cast_vector(in_vec_freq_TOSI_F, in_vec_freq_TOSI, vec_in_len * (padded_size / 2 + 1), s);
        Utils::sbgemv(Precision::DOUBLE, mat_freq_TOSI1, in_vec_freq_TOSI, out_vec_freq_TOSI, num_rows, num_cols, (padded_size / 2 + 1), conjugate, cublasHandle, s);
        current_precision = Precision::DOUBLE;
    }
    else
    {
        Utils::sbgemv(Precision::DOUBLE, mat_freq_TOSI1, in_vec_freq_TOSI, out_vec_freq_TOSI, num_rows, num_cols, (padded_size / 2 + 1), conjugate, cublasHandle, s);
    }

#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::SBGEMV].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::TRANS2].start();
#endif
    if (current_precision == Precision::SINGLE)
        Utils::transpose_2d(Precision::SINGLE, out_vec_freq_TOSI_F, out_vec_freq_F, vec_out_len, (padded_size / 2 + 1), cublasHandle, s);
    else if (p_config.ifft == Precision::SINGLE)
    {
        UtilKernels::cast_vector(out_vec_freq_TOSI, out_vec_freq_TOSI_F, vec_out_len * (padded_size / 2 + 1), s);
        Utils::transpose_2d(Precision::SINGLE, out_vec_freq_TOSI_F, out_vec_freq_F, vec_out_len, (padded_size / 2 + 1), cublasHandle, s);
        current_precision = Precision::SINGLE;
    }
    else
        Utils::transpose_2d(Precision::DOUBLE, out_vec_freq_TOSI, out_vec_freq, vec_out_len, (padded_size / 2 + 1), cublasHandle, s);

#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::TRANS2].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::IFFT].start();
#endif
    if (current_precision == Precision::SINGLE && p_config.ifft == Precision::SINGLE)
    {
        cufftSafeCall(cufftExecC2R(inv_plan, out_vec_freq_F, out_vec_pad_F));
    }
    else if (current_precision == Precision::DOUBLE && p_config.ifft == Precision::SINGLE)
    {
        UtilKernels::cast_vector(out_vec_freq, out_vec_freq_F, vec_out_len * (padded_size / 2 + 1), s);
        cufftSafeCall(cufftExecC2R(inv_plan, out_vec_freq_F, out_vec_pad_F));
        current_precision = Precision::SINGLE;
    }
    else if (current_precision == Precision::SINGLE && p_config.ifft == Precision::DOUBLE)
    {
        UtilKernels::cast_vector(out_vec_freq_F, out_vec_freq, vec_out_len * (padded_size / 2 + 1), s);
        cufftSafeCall(cufftExecZ2D(inv_plan, out_vec_freq, out_vec_pad));
        current_precision = Precision::DOUBLE;
    }
    else
        cufftSafeCall(cufftExecZ2D(inv_plan, out_vec_freq, out_vec_pad));

#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::IFFT].stop();
#endif

#if TIME_MPI
    (*tl)[ProfilerTimes::UNPAD].start();
#endif
    if (current_precision == Precision::SINGLE)
        UtilKernels::unpad_repad_vector(out_vec_pad_F, res_vec_F, vec_out_len, padded_size, true, s);
    else if (p_config.unpad_and_reduce == Precision::SINGLE)
    {
        UtilKernels::unpad_repad_vector(out_vec_pad, res_vec_F, vec_out_len, padded_size, true, s);
        current_precision = Precision::SINGLE;
    }
    else
    {
        UtilKernels::unpad_repad_vector(out_vec_pad, res_vec, vec_out_len, padded_size, true, s);
    }


#if TIME_MPI
    gpuErrchk(cudaDeviceSynchronize());
    (*tl)[ProfilerTimes::UNPAD].stop();
#endif

    if (!full)
    {
#if TIME_MPI
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl)[ProfilerTimes::NCCLC].start();
#endif
        if (current_precision == Precision::SINGLE && p_config.unpad_and_reduce == Precision::SINGLE)
        {
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)res_vec_F, (void *)res_vec_F,
                                     (size_t)vec_out_len * padded_size / 2, ncclFloat, ncclSum, 0, comm2, s));
            }
        }
        else if (current_precision == Precision::DOUBLE && p_config.unpad_and_reduce == Precision::SINGLE)
        {
            UtilKernels::cast_vector(res_vec, res_vec_F, vec_out_len * padded_size / 2, s);
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)res_vec_F, (void *)res_vec_F,
                                     (size_t)vec_out_len * padded_size / 2, ncclFloat, ncclSum, 0, comm2, s));
            }
            current_precision = Precision::SINGLE;
        }
        else if (current_precision == Precision::SINGLE && p_config.unpad_and_reduce == Precision::DOUBLE)
        {
            UtilKernels::cast_vector(res_vec_F, res_vec, vec_out_len * padded_size / 2, s);
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)res_vec, (void *)res_vec,
                                     (size_t)vec_out_len * padded_size / 2, ncclDouble, ncclSum, 0, comm2, s));
            }
            current_precision = Precision::DOUBLE;
        }
        else
        {
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)res_vec, (void *)res_vec,
                                     (size_t)vec_out_len * padded_size / 2, ncclDouble, ncclSum, 0, comm2, s));
            }
        }

        if (current_precision == Precision::SINGLE)
        {
            UtilKernels::cast_vector(res_vec_F, res_vec, vec_out_len * padded_size / 2, s);
            current_precision = Precision::DOUBLE;
        }

#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl)[ProfilerTimes::NCCLC].stop();
        (*tl)[ProfilerTimes::TOT].stop();
#endif
    }

    else
    {

#if TIME_MPI
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl)[ProfilerTimes::NCCLC].start();
#endif
        if (current_precision == Precision::SINGLE && p_config.unpad_and_reduce == Precision::SINGLE)
        {
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclAllReduce((const void *)res_vec_F, (void *)res_vec_F,
                                        (size_t)vec_out_len * padded_size / 2, ncclFloat, ncclSum, comm2, s));
            }
        }
        else if (current_precision == Precision::DOUBLE && p_config.unpad_and_reduce == Precision::SINGLE)
        {
            UtilKernels::cast_vector(res_vec, res_vec_F, vec_out_len * padded_size /2, s);
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclAllReduce((const void *)res_vec_F, (void *)res_vec_F,
                                        (size_t)vec_out_len * padded_size / 2, ncclFloat, ncclSum, comm2, s));
            }
            current_precision = Precision::SINGLE;
        }
        else if (current_precision == Precision::SINGLE && p_config.unpad_and_reduce == Precision::DOUBLE)
        {
            UtilKernels::cast_vector(res_vec_F, res_vec, vec_out_len * padded_size /2, s);
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclAllReduce((const void *)res_vec, (void *)res_vec,
                                        (size_t)vec_out_len * padded_size / 2, ncclDouble, ncclSum, comm2, s));
            }
            current_precision = Precision::DOUBLE;
        }
        else
        {
            if (comm2_size > 1)
            {
                NCCLCHECK(ncclAllReduce((const void *)res_vec, (void *)res_vec,
                                        (size_t)vec_out_len * padded_size / 2, ncclDouble, ncclSum, comm2, s));
            }
        }

#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl)[ProfilerTimes::NCCLC].stop();
        (*tl)[ProfilerTimes::TOT].stop();
#endif

#if TIME_MPI
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl2)[ProfilerTimes::TOT].start();
#endif

#if TIME_MPI
        (*tl2)[ProfilerTimes::FFT].start();
#endif
        if (current_precision == Precision::SINGLE)
            UtilKernels::pad_vector(res_vec_F, res_pad_F, vec_out_len, padded_size, s);
        else if (p_config.fft == Precision::SINGLE)
        {
            UtilKernels::pad_vector(res_vec, res_pad_F, vec_out_len, padded_size, s);
            current_precision = Precision::SINGLE;
        }
        else
            UtilKernels::pad_vector(res_vec, res_pad, vec_out_len, padded_size, s);

        if (current_precision == Precision::SINGLE && p_config.fft == Precision::SINGLE)
        {
            cufftSafeCall(cufftExecR2C(fwd_plan_conj, res_pad_F, out_vec_freq_F));
        }
        else if (current_precision == Precision::DOUBLE && p_config.fft == Precision::SINGLE)
        {
            UtilKernels::cast_vector(res_pad, res_pad_F, vec_out_len * padded_size, s);
            cufftSafeCall(cufftExecR2C(fwd_plan_conj, res_pad_F, out_vec_freq_F));
            current_precision = Precision::SINGLE;
        }
        else if (current_precision == Precision::SINGLE && p_config.fft == Precision::DOUBLE)
        {
            UtilKernels::cast_vector(res_pad_F, res_pad, vec_out_len * padded_size, s);
            cufftSafeCall(cufftExecD2Z(fwd_plan_conj, res_pad, out_vec_freq));
            current_precision = Precision::DOUBLE;
        }
        else
            cufftSafeCall(cufftExecD2Z(fwd_plan_conj, res_pad, out_vec_freq));
#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        (*tl2)[ProfilerTimes::FFT].stop();
#endif

#if TIME_MPI
        (*tl2)[ProfilerTimes::TRANS1].start();
#endif
        if (current_precision == Precision::SINGLE)
            Utils::transpose_2d(Precision::SINGLE, out_vec_freq_F, out_vec_freq_TOSI_F, (padded_size / 2 + 1), vec_out_len, cublasHandle, s);
        else if (p_config.sbgemv == Precision::SINGLE)
        {
            UtilKernels::cast_vector(out_vec_freq, out_vec_freq_F, vec_out_len * (padded_size / 2 + 1), s);
            Utils::transpose_2d(Precision::SINGLE, out_vec_freq_F, out_vec_freq_TOSI_F, (padded_size / 2 + 1), vec_out_len, cublasHandle, s);
            current_precision = Precision::SINGLE;
        }
        else
            Utils::transpose_2d(Precision::DOUBLE, out_vec_freq, out_vec_freq_TOSI, (padded_size / 2 + 1), vec_out_len, cublasHandle, s);
#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        (*tl2)[ProfilerTimes::TRANS1].stop();
#endif

#if TIME_MPI
        (*tl2)[ProfilerTimes::SBGEMV].start();
#endif
        if (current_precision == Precision::SINGLE && p_config.sbgemv == Precision::SINGLE)
        {
            Utils::sbgemv(Precision::SINGLE, mat_freq_TOSI2_F, out_vec_freq_TOSI_F, in_vec_freq_TOSI_F, num_rows, num_cols, (padded_size / 2 + 1), !(conjugate), cublasHandle, s);
        }
        else if (current_precision == Precision::DOUBLE && p_config.sbgemv == Precision::SINGLE)
        {
            UtilKernels::cast_vector(out_vec_freq_TOSI, out_vec_freq_TOSI_F, vec_out_len * (padded_size / 2 + 1), s);
            Utils::sbgemv(Precision::SINGLE, mat_freq_TOSI2_F, out_vec_freq_TOSI_F, in_vec_freq_TOSI_F, num_rows, num_cols, (padded_size / 2 + 1), !(conjugate), cublasHandle, s);
            current_precision = Precision::SINGLE;
        }
        else if (current_precision == Precision::SINGLE && p_config.sbgemv == Precision::DOUBLE)
        {
            UtilKernels::cast_vector(out_vec_freq_TOSI_F, out_vec_freq_TOSI, vec_out_len * (padded_size / 2 + 1), s);
            Utils::sbgemv(Precision::DOUBLE, mat_freq_TOSI2, out_vec_freq_TOSI, in_vec_freq_TOSI, num_rows, num_cols, (padded_size / 2 + 1), !(conjugate), cublasHandle, s);
            current_precision = Precision::DOUBLE;
        }
        else
            Utils::sbgemv(Precision::DOUBLE, mat_freq_TOSI2, out_vec_freq_TOSI, in_vec_freq_TOSI, num_rows, num_cols, (padded_size / 2 + 1), !(conjugate), cublasHandle, s);
#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        (*tl2)[ProfilerTimes::SBGEMV].stop();
#endif

#if TIME_MPI
        (*tl2)[ProfilerTimes::TRANS2].start();
#endif
        if (current_precision == Precision::SINGLE)
            Utils::transpose_2d(Precision::SINGLE, in_vec_freq_TOSI_F, in_vec_freq_F, vec_in_len, (padded_size / 2 + 1), cublasHandle, s);
        else if (p_config.ifft == Precision::SINGLE)
        {
            UtilKernels::cast_vector(in_vec_freq_TOSI, in_vec_freq_TOSI_F, vec_in_len * (padded_size / 2 + 1), s);
            Utils::transpose_2d(Precision::SINGLE, in_vec_freq_TOSI_F, in_vec_freq_F, vec_in_len, (padded_size / 2 + 1), cublasHandle, s);
            current_precision = Precision::SINGLE;
        }
        else
            Utils::transpose_2d(Precision::DOUBLE, in_vec_freq_TOSI, in_vec_freq, vec_in_len, (padded_size / 2 + 1), cublasHandle, s);
#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        (*tl2)[ProfilerTimes::TRANS2].stop();
#endif

#if TIME_MPI
        (*tl2)[ProfilerTimes::IFFT].start();
#endif
        if (current_precision == Precision::SINGLE && p_config.ifft == Precision::SINGLE)
        {
            cufftSafeCall(cufftExecC2R(inv_plan_conj, in_vec_freq_F, in_vec_pad_F));
        }
        else if (current_precision == Precision::DOUBLE && p_config.ifft == Precision::SINGLE)
        {
            UtilKernels::cast_vector(in_vec_freq, in_vec_freq_F, vec_in_len * (padded_size / 2 + 1), s);
            cufftSafeCall(cufftExecC2R(inv_plan_conj, in_vec_freq_F, in_vec_pad_F));
            current_precision = Precision::SINGLE;
        }
        else if (current_precision == Precision::SINGLE && p_config.ifft == Precision::DOUBLE)
        {
            UtilKernels::cast_vector(in_vec_freq_F, in_vec_freq, vec_in_len * (padded_size / 2 + 1), s);
            cufftSafeCall(cufftExecZ2D(inv_plan_conj, in_vec_freq, in_vec_pad));
            current_precision = Precision::DOUBLE;
        }
        else
            cufftSafeCall(cufftExecZ2D(inv_plan_conj, in_vec_freq, in_vec_pad));
#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        (*tl2)[ProfilerTimes::IFFT].stop();
#endif

#if TIME_MPI
        (*tl2)[ProfilerTimes::UNPAD].start();
#endif
        if (current_precision == Precision::SINGLE)
            UtilKernels::unpad_repad_vector(in_vec_pad_F, out_vec_F, vec_in_len, padded_size, true, s);
        else if (p_config.unpad_and_reduce == Precision::SINGLE)
        {
            UtilKernels::unpad_repad_vector(in_vec_pad, out_vec_F, vec_in_len, padded_size, true, s);
            current_precision = Precision::SINGLE;
        }
        else
            UtilKernels::unpad_repad_vector(in_vec_pad, out_vec, vec_in_len, padded_size, true, s);
#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        (*tl2)[ProfilerTimes::UNPAD].stop();
#endif

#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl2)[ProfilerTimes::NCCLC].start();
#endif
        if (current_precision == Precision::SINGLE && p_config.unpad_and_reduce == Precision::SINGLE)
        {
            if (comm1_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)out_vec_F, (void *)out_vec_F,
                                     (size_t)vec_in_len * padded_size / 2, ncclFloat, ncclSum, 0, comm1, s));
            }
        }
        else if (current_precision == Precision::DOUBLE && p_config.unpad_and_reduce == Precision::SINGLE)
        {
            UtilKernels::cast_vector(out_vec, out_vec_F, vec_in_len * padded_size / 2, s);
            if (comm1_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)out_vec_F, (void *)out_vec_F,
                                     (size_t)vec_in_len * padded_size / 2, ncclFloat, ncclSum, 0, comm1, s));
            }
            current_precision = Precision::SINGLE;
        }
        else if (current_precision == Precision::SINGLE && p_config.unpad_and_reduce == Precision::DOUBLE)
        {
            UtilKernels::cast_vector(out_vec_F, out_vec, vec_in_len * padded_size / 2, s);
            if (comm1_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)out_vec, (void *)out_vec,
                                     (size_t)vec_in_len * padded_size / 2, ncclDouble, ncclSum, 0, comm1, s));
            }
            current_precision = Precision::DOUBLE;
        }
        else
        {
            if (comm1_size > 1)
            {
                NCCLCHECK(ncclReduce((const void *)out_vec, (void *)out_vec,
                                     (size_t)vec_in_len * padded_size / 2, ncclDouble, ncclSum, 0, comm1, s));
            }
        }
        if (current_precision == Precision::SINGLE)
        {
            UtilKernels::cast_vector(out_vec_F, out_vec, vec_in_len * padded_size / 2, s);
            current_precision = Precision::DOUBLE;
        }

#if TIME_MPI
        gpuErrchk(cudaDeviceSynchronize());
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        (*tl2)[ProfilerTimes::NCCLC].stop();
        (*tl2)[ProfilerTimes::TOT].stop();
#endif
    }
}
