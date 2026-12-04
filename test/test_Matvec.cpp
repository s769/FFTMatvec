#include "Matrix.hpp"
#include "Vector.hpp"
#include "gtest-mpi-listener.hpp"
#include "shared.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

int proc_rows, proc_cols;


class MatvecTest : public ::testing::Test {
protected:
    static Comm* comm;
    static void SetUpTestSuite()
    {
        if (comm == nullptr) {
            comm = new Comm(MPI_COMM_WORLD, proc_rows, proc_cols);
        }
    }
    static void TearDownTestSuite()
    {
        if (comm != nullptr) {
            delete comm;
            comm = nullptr;
        }
    }

    static std::string dirname(const std::string& fname)
    {
        size_t pos = fname.find_last_of("\\/");
        return (std::string::npos == pos) ? "" : fname.substr(0, pos);
    }
};

Comm* MatvecTest::comm = nullptr;

TEST_F(MatvecTest, FmDTest)
{
    std::string path = dirname(__FILE__) + "/data/";
    Matrix F = Matrix(*comm, path + "test_mat/");
    Vector m = F.get_vec("input");
    m.init_vec_from_file(path + "test_param_vec_SOTI.h5");
    Vector d = F.get_vec("output");
    d.init_vec_from_file(path + "test_obs_vec_SOTI.h5");
    Vector d2 = Vector(d, false);
    d2.init_vec();
    F.matvec(m, d2);
    d2 -= d;
    double norm = d2.norm();
    double norm_true = d.norm();
    double rel_err;
    if (comm->get_world_rank() == 0)
    {
        rel_err = norm / norm_true;
        ASSERT_LT(rel_err, 1e-6);
    }

}

// matmat / transpose_matmat on nrhs packed vectors against nrhs matvecs.
static void check_matmat(Comm& comm, bool transpose, bool full, bool use_aux, int nrhs,
    bool per_rhs_gemv)
{
    if (per_rhs_gemv)
        setenv("FFTMATVEC_MATMAT_EXACT", "1", 1);
    else
        unsetenv("FFTMATVEC_MATMAT_EXACT");
    const int glob_cols = 6 * comm.get_proc_cols(), glob_rows = 3 * comm.get_proc_rows();
    const int block_size = 7;
    Matrix F(comm, glob_cols, glob_rows, block_size, true);
    F.init_mat_doubles();
    F.init_mat_ones(true);

    std::string in_type = transpose ? "output" : "input";
    std::string out_type = full ? in_type : (transpose ? "input" : "output");
    Vector x = F.get_vec(in_type);
    Vector y = F.get_vec(out_type);
    x.init_vec();
    y.init_vec();
    const size_t in_len = (size_t)x.get_num_blocks() * block_size;
    const size_t out_len = (size_t)y.get_num_blocks() * block_size;

    double *d_X = nullptr, *d_Y = nullptr;
    std::vector<double> h_X(in_len * nrhs), h_ref(out_len * nrhs), h_Y(out_len * nrhs);
    // Same data on all ranks that hold the same slab of x (as after the broadcast).
    const int slab = transpose ? comm.get_row_color() : comm.get_col_color();
    for (size_t i = 0; i < h_X.size(); i++)
        h_X[i] = Utils::generate_double(1000003ULL * slab + i) - 1.5;
    double* d_X_all = nullptr; // the input on every rank (input_on_all_ranks)
    gpuErrchk(cudaMalloc(&d_X_all, h_X.size() * sizeof(double)));
    gpuErrchk(cudaMemcpy(d_X_all, h_X.data(), h_X.size() * sizeof(double), cudaMemcpyHostToDevice));
    if (x.on_grid()) {
        gpuErrchk(cudaMalloc(&d_X, h_X.size() * sizeof(double)));
        gpuErrchk(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(double), cudaMemcpyHostToDevice));
    }
    if (y.on_grid())
        gpuErrchk(cudaMalloc(&d_Y, h_Y.size() * sizeof(double)));

    for (int j = 0; j < nrhs; j++) {
        if (x.on_grid())
            gpuErrchk(cudaMemcpy(x.get_d_vec(), d_X + j * in_len, in_len * sizeof(double),
                cudaMemcpyDeviceToDevice));
        if (transpose)
            F.transpose_matvec(x, y, use_aux, full);
        else
            F.matvec(x, y, use_aux, full);
        if (y.on_grid())
            gpuErrchk(cudaMemcpy(h_ref.data() + j * out_len, y.get_d_vec(),
                out_len * sizeof(double), cudaMemcpyDeviceToHost));
    }
    std::vector<double> h_Y_all(h_Y.size());
    if (transpose)
        F.transpose_matmat(d_X_all, d_Y, nrhs, use_aux, full, true, true);
    else
        F.matmat(d_X_all, d_Y, nrhs, use_aux, full, true, true);
    if (y.on_grid())
        gpuErrchk(cudaMemcpy(h_Y_all.data(), d_Y, h_Y.size() * sizeof(double), cudaMemcpyDeviceToHost));
    if (transpose)
        F.transpose_matmat(d_X, d_Y, nrhs, use_aux, full);
    else
        F.matmat(d_X, d_Y, nrhs, use_aux, full);
    gpuErrchk(cudaFree(d_X_all));
    if (y.on_grid()) {
        gpuErrchk(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(double), cudaMemcpyDeviceToHost));
        ASSERT_EQ(h_Y_all, h_Y) << "input_on_all_ranks differs";
        // Input untouched
        std::vector<double> h_X2(h_X.size());
        if (x.on_grid()) {
            gpuErrchk(cudaMemcpy(h_X2.data(), d_X, h_X.size() * sizeof(double), cudaMemcpyDeviceToHost));
            ASSERT_EQ(h_X2, h_X);
        }
        double num = 0, den = 0;
        for (size_t i = 0; i < h_Y.size(); i++) {
            num += (h_Y[i] - h_ref[i]) * (h_Y[i] - h_ref[i]);
            den += h_ref[i] * h_ref[i];
        }
        const char* bf = std::getenv("FFTMATVEC_MATMAT_BATCHED_FFT");
        const bool batched_fft = bf && std::string(bf) == "1";
        if ((per_rhs_gemv || nrhs == 1) && !batched_fft)
            ASSERT_EQ(h_Y, h_ref) << "transpose " << transpose << " full " << full << " aux " << use_aux;
        else
            ASSERT_LT(std::sqrt(num / den), 1e-13) << "transpose " << transpose << " full " << full;
    }
    if (d_X) gpuErrchk(cudaFree(d_X));
    if (d_Y) gpuErrchk(cudaFree(d_Y));
    unsetenv("FFTMATVEC_MATMAT_EXACT");
}

TEST_F(MatvecTest, MatmatMatchesMatvec)
{
    for (int t = 0; t < 2; t++)
        for (int f = 0; f < 2; f++)
            for (int a = 0; a < 2; a++) {
                check_matmat(*comm, t, f, a, 1, false);
                check_matmat(*comm, t, f, a, 4, true);
                check_matmat(*comm, t, f, a, 5, false);
                setenv("FFTMATVEC_MATMAT_BATCHED_FFT", "1", 1);
                check_matmat(*comm, t, f, a, 3, false);
                unsetenv("FFTMATVEC_MATMAT_BATCHED_FFT");
            }
}

TEST_F(MatvecTest, MatmatPlansAndBufferGrowth)
{
    // Different nrhs on one Matrix (cached batched plans, growing buffers and cuFFT work
    // area) stay consistent.
    setenv("FFTMATVEC_MATMAT_BATCHED_FFT", "1", 1);
    Matrix F(*comm, 4 * comm->get_proc_cols(), 2 * comm->get_proc_rows(), 5, true);
    F.init_mat_doubles();
    Vector x = F.get_vec("output");
    Vector y = F.get_vec("output");
    x.init_vec();
    y.init_vec();
    const size_t len = (size_t)x.get_num_blocks() * 5;
    double *d_X = nullptr, *d_Y = nullptr;
    std::vector<double> h_X(len * 6);
    for (size_t i = 0; i < h_X.size(); i++)
        h_X[i] = Utils::generate_double(i + 77);
    if (x.on_grid()) {
        gpuErrchk(cudaMalloc(&d_X, h_X.size() * sizeof(double)));
        gpuErrchk(cudaMalloc(&d_Y, h_X.size() * sizeof(double)));
        gpuErrchk(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(double), cudaMemcpyHostToDevice));
    }
    std::vector<double> a(len * 2), b(len * 2);
    F.transpose_matmat(d_X, d_Y, 2, false, true);
    if (x.on_grid())
        gpuErrchk(cudaMemcpy(a.data(), d_Y, a.size() * sizeof(double), cudaMemcpyDeviceToHost));
    F.transpose_matmat(d_X, d_Y, 6, false, true);
    F.transpose_matmat(d_X, d_Y, 2, false, true);
    if (x.on_grid()) {
        gpuErrchk(cudaMemcpy(b.data(), d_Y, b.size() * sizeof(double), cudaMemcpyDeviceToHost));
        ASSERT_EQ(a, b);
    }
    ASSERT_GE(F.matmat_max_nrhs(4), 1);
    unsetenv("FFTMATVEC_MATMAT_BATCHED_FFT");
    if (d_X) gpuErrchk(cudaFree(d_X));
    if (d_Y) gpuErrchk(cudaFree(d_Y));
}


TEST_F(MatvecTest, SharedAuxMatchesSeparateCopy)
{
    // aux path == primary path: the device copy is shared (FFTMATVEC_SHARE_AUX=0 loads it
    // twice); products must be bit-identical.
    std::string path = dirname(__FILE__) + "/data/test_mat/";
    Matrix A(*comm, path, path);
    setenv("FFTMATVEC_SHARE_AUX", "0", 1);
    Matrix B(*comm, path, path);
    unsetenv("FFTMATVEC_SHARE_AUX");
    ASSERT_EQ(A.get_mat_freq_TOSI_aux(), A.get_mat_freq_TOSI());
    ASSERT_NE(B.get_mat_freq_TOSI_aux(), B.get_mat_freq_TOSI());
    for (int t = 0; t < 2; t++) {
        Vector x = A.get_vec(t ? "output" : "input");
        x.init_vec_doubles();
        Vector y1 = A.get_vec(t ? "output" : "input");
        Vector y2 = A.get_vec(t ? "output" : "input");
        y1.init_vec();
        y2.init_vec();
        if (t) {
            A.transpose_matvec(x, y1, true, true);
            B.transpose_matvec(x, y2, true, true);
        } else {
            A.matvec(x, y1, true, true);
            B.matvec(x, y2, true, true);
        }
        if (y1.on_grid()) {
            const size_t n = (size_t)y1.get_num_blocks() * y1.get_block_size();
            std::vector<double> a(n), b(n);
            gpuErrchk(cudaMemcpy(a.data(), y1.get_d_vec(), n * sizeof(double), cudaMemcpyDeviceToHost));
            gpuErrchk(cudaMemcpy(b.data(), y2.get_d_vec(), n * sizeof(double), cudaMemcpyDeviceToHost));
            ASSERT_EQ(a, b);
        }
    }
}


TEST_F(MatvecTest, MatmatAsyncPipelineMatchesSync)
{
    // Back-to-back sync=false calls (overlapped reductions) on alternating and on reused
    // output buffers give the same results as synchronous calls.
    for (int full = 0; full < 2; full++) {
        Matrix F(*comm, 4 * comm->get_proc_cols(), 3 * comm->get_proc_rows(), 6, true);
        F.init_mat_doubles();
        Vector x = F.get_vec("output");
        Vector y = F.get_vec(full ? "output" : "input");
        x.init_vec();
        y.init_vec();
        const int nrhs = 3, calls = 5;
        const size_t in_len = (size_t)x.get_num_blocks() * 6, out_len = (size_t)y.get_num_blocks() * 6;
        double *d_X = nullptr, *d_Y[3] = { nullptr, nullptr, nullptr };
        std::vector<double> h_X(in_len * nrhs * calls);
        for (size_t i = 0; i < h_X.size(); i++)
            h_X[i] = Utils::generate_double(i + 999) - 1.0;
        if (x.on_grid()) {
            gpuErrchk(cudaMalloc(&d_X, h_X.size() * sizeof(double)));
            gpuErrchk(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
        if (y.on_grid())
            for (int k = 0; k < 3; k++)
                gpuErrchk(cudaMalloc(&d_Y[k], out_len * nrhs * calls * sizeof(double)));
        // reference: synchronous calls into d_Y[0]
        for (int c = 0; c < calls; c++)
            F.transpose_matmat(d_X ? d_X + c * in_len * nrhs : nullptr,
                d_Y[0] ? d_Y[0] + c * out_len * nrhs : nullptr, nrhs, false, full, true);
        // asynchronous into distinct slices of d_Y[1]
        for (int c = 0; c < calls; c++)
            F.transpose_matmat(d_X ? d_X + c * in_len * nrhs : nullptr,
                d_Y[1] ? d_Y[1] + c * out_len * nrhs : nullptr, nrhs, false, full, false);
        gpuErrchk(cudaEventSynchronize(F.matmat_done_event()));
        // asynchronous, all into the same buffer: last result wins
        for (int c = 0; c < calls; c++)
            F.transpose_matmat(d_X ? d_X + c * in_len * nrhs : nullptr, d_Y[2], nrhs, false, full, false);
        gpuErrchk(cudaEventSynchronize(F.matmat_done_event()));
        gpuErrchk(cudaDeviceSynchronize());
        if (y.on_grid()) {
            std::vector<double> a(out_len * nrhs * calls), b(a.size()), c(out_len * nrhs);
            gpuErrchk(cudaMemcpy(a.data(), d_Y[0], a.size() * sizeof(double), cudaMemcpyDeviceToHost));
            gpuErrchk(cudaMemcpy(b.data(), d_Y[1], b.size() * sizeof(double), cudaMemcpyDeviceToHost));
            gpuErrchk(cudaMemcpy(c.data(), d_Y[2], c.size() * sizeof(double), cudaMemcpyDeviceToHost));
            ASSERT_EQ(a, b);
            ASSERT_TRUE(std::equal(c.begin(), c.end(), a.end() - c.size()));
        }
        if (d_X) gpuErrchk(cudaFree(d_X));
        for (int k = 0; k < 3; k++)
            if (d_Y[k]) gpuErrchk(cudaFree(d_Y[k]));
    }
}


TEST_F(MatvecTest, SharedMatmatBuffersMatchOwnBuffers)
{
    // Two matrices of different shapes sharing matmat buffers (one grows them in the middle)
    // give the same results as with their own buffers.
    const int nrhs = 3;
    auto run = [&](bool share, std::vector<double>& res) {
        Matrix A(*comm, 4 * comm->get_proc_cols(), 2 * comm->get_proc_rows(), 6, true);
        Matrix B(*comm, 4 * comm->get_proc_cols(), 5 * comm->get_proc_rows(), 6, true);
        A.init_mat_doubles();
        B.init_mat_ones();
        if (share)
            B.share_matmat_buffers(A);
        Vector qa = A.get_vec("output"), m = A.get_vec("input"), db = B.get_vec("output");
        qa.init_vec();
        m.init_vec();
        db.init_vec();
        const size_t qa_len = (size_t)qa.get_num_blocks() * 6, m_len = (size_t)m.get_num_blocks() * 6,
                     db_len = (size_t)db.get_num_blocks() * 6;
        std::vector<double> h_in(qa_len * nrhs);
        for (size_t i = 0; i < h_in.size(); i++)
            h_in[i] = Utils::generate_double(i + 31 * comm->get_row_color()) - 1.0;
        double *d_in, *d_m, *d_out;
        gpuErrchk(cudaMalloc(&d_in, h_in.size() * sizeof(double)));
        gpuErrchk(cudaMalloc(&d_m, m_len * nrhs * sizeof(double)));
        gpuErrchk(cudaMalloc(&d_out, db_len * nrhs * sizeof(double)));
        gpuErrchk(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(double), cudaMemcpyHostToDevice));
        for (int rep = 0; rep < 2; rep++) {
            // A^* (replicated input) then B (B's row side is larger: grows the shared buffers)
            A.transpose_matmat(d_in, d_m, nrhs, false, false, false, true);
            // sync=false: A's final reduction into d_m may still run on A's internal stream
            gpuErrchk(cudaStreamWaitEvent(comm->get_stream(), A.matmat_done_event(), 0));
            B.matmat(d_m, d_out, nrhs, false, false, true);
        }
        res.assign(db_len * nrhs, 0.0);
        if (db.on_grid())
            gpuErrchk(cudaMemcpy(res.data(), d_out, res.size() * sizeof(double), cudaMemcpyDeviceToHost));
        gpuErrchk(cudaFree(d_in));
        gpuErrchk(cudaFree(d_m));
        gpuErrchk(cudaFree(d_out));
    };
    std::vector<double> own, shared;
    run(false, own);
    run(true, shared);
    ASSERT_EQ(own, shared);
}


int main(int argc, char** argv)
{
    // Filter out Google Test arguments
    ::testing::InitGoogleTest(&argc, argv);

    // Initialize MPI
    MPI_Init(&argc, &argv);

    // Add object that will finalize MPI on exit; Google Test owns this pointer
    ::testing::AddGlobalTestEnvironment(new GTestMPIListener::MPIEnvironment);

    // Get the event listener list.
    ::testing::TestEventListeners& listeners = ::testing::UnitTest::GetInstance()->listeners();

    // Remove default listener: the default printer and the default XML printer
    ::testing::TestEventListener* l = listeners.Release(listeners.default_result_printer());

    // Adds MPI listener; Google Test owns this pointer
    listeners.Append(new GTestMPIListener::MPIWrapperPrinter(l, MPI_COMM_WORLD));
    // Run tests, then clean up and exit. RUN_ALL_TESTS() returns 0 if all tests
    // pass and 1 if some test fails.

    int world_size;
    MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size));
    proc_cols = sqrt(world_size);
    proc_rows = world_size / proc_cols;
    if (proc_rows > proc_cols) {
        int temp = proc_cols;
        proc_cols = proc_rows;
        proc_rows = temp;
    }
    int result = RUN_ALL_TESTS();

    return result; // Run tests, then clean up and exit
}