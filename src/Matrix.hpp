/**
 * @file Matrix.hpp
 * @brief This file contains the declaration of the Matrix class.
 */

#ifndef __MATRIX_HPP__
#define __MATRIX_HPP__

#include "Comm.hpp"
#include "Vector.hpp"
#include "shared.hpp"
#include "precision.hpp"
#include <map>
#include <memory>

class Vector; // forward declaration

/**
 * @struct MatvecConfig
 * @brief Represents the configuration for matrix-vector operations.
 * @var MatvecConfig::transpose
 * Flag indicating if the matvec is a transpose matvec.
 * @var MatvecConfig::full
 * Flag indicating if the matvec is with a full matrix (F*F) or just F.
 * @var MatvecConfig::use_aux_mat
 * Flag indicating if the auxiliary matrix G is used for the matvec.
 */
struct MatvecConfig
{
    bool transpose = false;   /**< Flag indicating if the matvec is a transpose matvec. */
    bool full = false;        /**< Flag indicating if the matvec is with a full matrix. */
    bool use_aux_mat = false; /**< Flag indicating if the auxiliary matrix G is used for the matvec. */
};

/**
 * @class Matrix
 * @brief Represents a matrix and provides matrix operations.
 */
class Matrix
{

private:
    MatvecPrecisionConfig p_config;          /**< The precision configuration for matrix-vector operations. */
    ComplexD *mat_freq_TOSI = nullptr;       /**< Pointer to the matrix frequency in TOSI format. */
    ComplexD *mat_freq_TOSI_aux = nullptr;   /**< Pointer to the other matrix frequency in TOSI format. */
    ComplexF *mat_freq_TOSI_F = nullptr;     /**< Pointer to the matrix frequency in TOSI format (float). */
    ComplexF *mat_freq_TOSI_aux_F = nullptr; /**< Pointer to the other matrix frequency in TOSI format (float). */
    unsigned int padded_size;                /**< The padded block size of the matrix. */
    unsigned int block_size;                 /**< The unpadded block size of the matrix. */
    unsigned int num_cols;                   /**< The number of columns in the matrix. */
    unsigned int num_rows;                   /**< The number of rows in the matrix. */
    size_t glob_num_cols;                    /**< The global number of columns in the matrix. */
    size_t glob_num_rows;                    /**< The global number of rows in the matrix. */
    double *col_vec_unpad = nullptr;         /**< Pointer to the unpadded column vector. */
    double *col_vec_pad = nullptr;           /**< Pointer to the padded column vector. */
    double *row_vec_pad = nullptr;           /**< Pointer to the padded row vector. */
    double *row_vec_unpad = nullptr;         /**< Pointer to the unpadded row vector. */
    double *res_pad = nullptr;               /**< Pointer to the padded result vector. */
    double *res_unpad = nullptr;             /**< Pointer to the unpadded result vector. */
    float *res_pad_F = nullptr;              /**< Pointer to the padded result vector (float). */
    float *res_unpad_F = nullptr;            /**< Pointer to the unpadded result vector (float). */
    float *col_vec_unpad_F = nullptr;        /**< Pointer to the unpadded column vector (float). */
    float *col_vec_pad_F = nullptr;          /**< Pointer to the padded column vector (float). */
    float *row_vec_pad_F = nullptr;          /**< Pointer to the padded row vector (float). */
    float *row_vec_unpad_F = nullptr;        /**< Pointer to the unpadded row vector (float). */
    ComplexD *col_vec_freq = nullptr;        /**< Pointer to the column vector frequency. */
    ComplexD *row_vec_freq = nullptr;        /**< Pointer to the row vector frequency. */
    ComplexD *col_vec_freq_TOSI = nullptr;   /**< Pointer to the column vector frequency in TOSI format. */
    ComplexD *row_vec_freq_TOSI = nullptr;   /**< Pointer to the row vector frequency in TOSI format. */
    ComplexF *col_vec_freq_F = nullptr;      /**< Pointer to the column vector frequency (float). */
    ComplexF *row_vec_freq_F = nullptr;      /**< Pointer to the row vector frequency (float). */
    ComplexF *col_vec_freq_TOSI_F = nullptr; /**< Pointer to the column vector frequency in TOSI format (float). */
    ComplexF *row_vec_freq_TOSI_F = nullptr; /**< Pointer to the row vector frequency in TOSI format (float). */
    cufftHandle forward_plan;                /**< The forward plan for FFT. */
    cufftHandle inverse_plan;                /**< The inverse plan for FFT. */
    cufftHandle forward_plan_conj;           /**< The forward plan for conjugate FFT. */
    cufftHandle inverse_plan_conj;           /**< The inverse plan for conjugate FFT. */
    bool initialized = false;                /**< Flag indicating if the matrix is initialized. */
    bool has_mat_freq_TOSI_aux = false;      /**< Flag indicating if the other matrix frequency in TOSI format exists. */
    bool is_QoI = false;                     /**< Flag indicating if the matrix is the p2q map. */
    bool aux_shared = false;                 /**< The aux matrix aliases the primary matrix (same path). */
    int checksum = 0;                        /**< Checksum for the matrix. */
    /**
     * @brief Reads the meta file to get the matrix dimensions.
     * @param meta_filename The name of the meta file.
     * @param QoI Flag indicating if the matrix is the p2q map instead of the p2o map.
     * @param aux_mat Flag indicating if the matrix to be initialized is the auxiliary matrix. The
     * primary matrix must be initialized first.
     * @return The prefix path to the adjoint vectors.
     */
    std::string read_meta(std::string meta_filename, bool QoI = false, bool aux_mat = false);

    /**
     * @brief Checks for errors before performing matrix-vector multiplication.
     * @param transpose Flag indicating if the matvec is a transpose matvec.
     * @param full Flag indicating if the matvec is with a full matrix.
     * @param use_aux_mat Flag indicating if the auxiliary matrix G is used for the matvec.
     */
    void check_matvec(Vector &x, Vector &y, bool transpose, bool full, bool use_aux_mat);

    /*
     * @brief Initializes the matrix (usued by the constructors).
     * @param cols The number of columns in the matrix (local or global based on value of
     * global_sizes).
     * @param rows The number of rows in the matrix (local or global based on value of
     * global_sizes).
     * @param block_size The block size of the matrix without padding.
     * @param global_sizes Flag indicating whether the sizes are global.
     */
    void initialize(
        unsigned int cols, unsigned int rows, unsigned int block_size, bool global_sizes);

    /**
     * @brief Set up the matrix and perform necessary initialization for matrix-vector operations.
     *
     * This function sets up the matrix and performs necessary initialization for matrix-vector
     * operations.
     *
     * @param mat_freq_TOSI Pointer to pointer to the matrix in device memory.
     * @param h_mat Pointer to the matrix in host memory.
     */
    void setup_matvec(ComplexD **mat_freq_TOSI, const double *const h_mat);

    /**
     * @brief Casts mat_freq_TOSI to float. Allocates memory for mat_freq_TOSI_F.
     *
     * @param mat_freq_TOSI_F Pointer to the matrix in device memory (float).
     * @param mat_freq_TOSI Pointer to the matrix in device memory.
     */
    void setup_mat_freq_TOSI_F(ComplexF **mat_freq_TOSI_F, const ComplexD *const mat_freq_TOSI);

    /**
     * @brief Main function for matrix-vector multiplication.
     *
     * @param out_vec The output vector.
     * @param in_vec The input vector.
     * @param config The configuration for the matvec.
     *
     * */
    void compute_matvec(double *out_vec, double *in_vec, const MatvecConfig &config);

    /** FFT plans of the multi-RHS (matmat) path for one number of right-hand sides. */
    struct MatmatPlans
    {
        cufftHandle fwd_col, inv_col, fwd_row, inv_row;
    };
    std::map<int, MatmatPlans> mm_plans; /**< Batched FFT plans, keyed by nrhs. */
    int mm_capacity = 0;                 /**< nrhs the matmat buffers are sized for. */
    int mm_unpad_capacity = 0;           /**< nrhs the (lazily allocated) unpadded buffers hold. */
    double *mm_col_unpad = nullptr;      /**< [nrhs][num_cols][block_size] (only if needed) */
    double *mm_row_unpad = nullptr;      /**< [nrhs][num_rows][block_size] (only if needed) */
    // The padded real arrays and the TOSI (frequency-major) arrays of one side are never
    // live at the same time, so they share one allocation (pad = (double *)tosi).
    double *mm_col_pad = nullptr;        /**< [nrhs][num_cols][padded_size] */
    double *mm_row_pad = nullptr;        /**< [nrhs][num_rows][padded_size] */
    ComplexD *mm_col_freq = nullptr, *mm_col_tosi = nullptr;
    ComplexD *mm_row_freq = nullptr, *mm_row_tosi = nullptr;
    void reserve_matmat_unpad(int nrhs);
    /** Device buffers of the matmat path; may be shared by several matrices (one stream). */
    struct MatmatWorkspace
    {
        void *buf[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        size_t bytes[6] = {0, 0, 0, 0, 0, 0};
        ~MatmatWorkspace()
        {
            for (void *p : buf)
                cudaFree(p);
        }
    };
    std::shared_ptr<MatmatWorkspace> mm_ws;
    void grow_workspace(int slot, size_t bytes);
    void bind_workspace();
    void *mm_fft_work = nullptr;  /**< cuFFT work area shared by all matmat plans. */
    size_t mm_fft_work_size = 0;
    void free_matmat_resources();
    void reserve_matmat_buffers(int nrhs);
    const MatmatPlans &get_matmat_plans(int nrhs);
    // Overlap of the final reduction with the next application: the
    // reduction runs on its own stream over a duplicate NCCL communicator, so that the
    // next call's broadcast and compute do not queue behind it.
    ncclComm_t mm_red_row = nullptr, mm_red_col = nullptr; /**< duplicates for the reduction */
    cudaStream_t mm_comm_stream = nullptr;
    cudaEvent_t mm_ev_main = nullptr, mm_ev_done = nullptr;
    bool mm_reduce_pending = false;
    double *mm_out_unpad = nullptr; /**< reduction buffer of ranks without caller output */
    size_t mm_out_capacity = 0;     /**< doubles */
    ncclComm_t matmat_reduce_comm(bool row);
    void compute_matmat(double *out, const double *in, int nrhs, const MatvecConfig &config,
                        bool overlap, bool skip_broadcast);
    void apply_matmat(const double *d_in, double *d_out, int nrhs, bool transpose,
                      bool use_aux_mat, bool full, bool sync, bool input_on_all_ranks);

public:
    Comm &comm; /**< Reference to the communication object. */
    /**
     * @brief Constructs a Matrix object.
     * @param comm The communication object (passed as reference).
     * @param cols The number of columns in the matrix (local or global based on value of
     * global_sizes).
     * @param rows The number of rows in the matrix (local or global based on value of
     * global_sizes).
     * @param block_size The block size of the matrix without padding.
     * @param global_sizes Flag indicating whether the sizes are global.
     * @param QoI Flag indicating if the matrix is the p2q map instead of the p2o map.
     * @param p_config The precision configuration for matrix-vector operations.
     */
    Matrix(Comm &comm, unsigned int cols, unsigned int rows, unsigned int block_size,
           bool global_sizes = false, bool QoI = false, const MatvecPrecisionConfig &p_config = MatvecPrecisionConfig());

    /**
     * @brief Constructs a Matrix object from a meta file.
     * @param comm The communication object (passed as reference).
     * @param path Path to the directory containing the matrix data.
     * @param aux_path Path to the directory containing the auxiliary matrix data. Cannot be
     * nonempty if path is empty.
     * @param QoI Flag indicating if the matrix is the p2q map instead of the p2o map.
     * @param p_config The precision configuration for matrix-vector operations.
     *
     */
    Matrix(Comm &comm, std::string path, std::string aux_path = "", bool QoI = false,
           const MatvecPrecisionConfig &p_config = MatvecPrecisionConfig());

    /**
     * @brief Destroys the Matrix object. Frees the memory allocated for the matrix data.
     */
    ~Matrix();

    /**
     * @brief Initializes the matrix from a file.
     * @param dirname The path to the directory containing the adjoint vectors.
     * @param aux_mat Flag indicating if the matrix to be initialized is the auxiliary matrix. The
     * primary matrix must be initialized first.
     */
    void init_mat_from_file(std::string dirname, bool aux_mat = false);

    /**
     * @brief Initializes the matrix with ones.
     * @param aux_mat Flag indicating if the matrix to be initialized is the auxiliary matrix. The
     * primary matrix must be initialized first.
     */
    void init_mat_ones(bool aux_mat = false);

    /**
     * @brief Initializes the matrix with double precision floating point numbers (used for precision testing).
     * @param aux_mat Flag indicating if the matrix to be initialized is the auxiliary matrix. The
     */
    void init_mat_doubles(bool aux_mat = false);

    /**
     * @brief Performs matrix-vector multiplication.
     * @param x The input vector.
     * @param y The output vector.
     * @param use_aux_mat Flag indicating if the auxiliary matrix G is used for the matvec.
     * @param full Flag indicating if the matvec is with the full matrix F*F or just F.
     */
    void matvec(Vector &x, Vector &y, bool use_aux_mat = false, bool full = false);

    /**
     * @brief Performs conjugate transpose matrix-vector multiplication.
     * @param x The input vector.
     * @param y The output vector.
     * @param use_aux_mat Flag indicating if the auxiliary matrix G is used for the matvec.
     * @param full Flag indicating if the matvec is with the full matrix FF* or just F*.
     */
    void transpose_matvec(Vector &x, Vector &y, bool use_aux_mat = false, bool full = false);

    /**
     * @brief Applies the matrix to nrhs vectors at once: Y = F X (or F^* F X / G F X with
     * full / use_aux_mat, as in matvec). One broadcast, one batched FFT per stage, one
     * strided-batched ZGEMM per frequency stack and one reduction serve all right-hand sides.
     *
     * Layout: right-hand-side major. On ranks where a Vector of the input (output) type is
     * on the grid, d_in (d_out) points to nrhs local vectors stored back to back, i.e.
     * [nrhs][local_num_blocks][block_size] (vector j starts at j * local length). On the
     * other ranks the pointer is ignored (may be nullptr). d_in is not modified.
     *
     * nrhs == 1 runs exactly the matvec arithmetic. For nrhs > 1 the per-frequency products
     * use ZGEMM instead of ZGEMV and the reductions carry all right-hand sides in one NCCL
     * call, so results agree with nrhs matvecs to rounding (relative differences of a few
     * 1e-15), not bitwise. FFTMATVEC_MATMAT_EXACT=1 uses one ZGEMV and one reduction per
     * right-hand side instead (bit-identical to matvec, about as slow as nrhs matvecs).
     * The FFTs run the matvec's own plans once per right-hand side (identical results);
     * FFTMATVEC_MATMAT_BATCHED_FFT=1 uses one batched plan per stage instead (more memory).
     * Only the all-double precision configuration is batched; other configurations run nrhs
     * matvec pipelines.
     *
     * @param sync If true (default) the call returns after the result is complete; if
     * false the work is only enqueued: on comm.get_stream(), except the final reduction,
     * which runs on an internal stream over a duplicate communicator so that it overlaps
     * the next call; matmat_done_event() marks completion (FFTMATVEC_MATMAT_OVERLAP=0 keeps
     * the reduction on comm.get_stream()). The decision must be the same on all ranks.
     * With sync == false the caller must wait on matmat_done_event() (cudaStreamWaitEvent
     * or cudaEventSynchronize) before anything reads d_out, on ANY stream including
     * comm.get_stream(), e.g. before passing d_out as the input of another matrix's
     * matmat. Only a later call on the same matrix waits for it automatically, and only
     * before that call writes its own output.
     */
    void matmat(const double *d_in, double *d_out, int nrhs, bool use_aux_mat = false,
                bool full = false, bool sync = true, bool input_on_all_ranks = false);

    /**
     * @brief Conjugate-transpose counterpart of matmat (layout as in matmat).
     * @param input_on_all_ranks (both functions) If true, every rank passes the same input
     * in d_in (e.g. unit vectors each rank generates itself) and the input broadcast is
     * skipped; results are identical.
     */
    void transpose_matmat(const double *d_in, double *d_out, int nrhs, bool use_aux_mat = false,
                          bool full = false, bool sync = true, bool input_on_all_ranks = false);

    /**
     * @brief Device bytes the matmat path needs per right-hand side (buffers plus an
     * estimate of the cuFFT work area).
     */
    size_t matmat_bytes_per_rhs() const;

    /**
     * @brief Largest nrhs (<= requested) whose matmat buffers fit in the currently free
     * device memory, keeping `reserve_bytes` free. Collective over the global
     * communicator (returns the minimum over ranks); at least 1.
     */
    int matmat_max_nrhs(int requested, size_t reserve_bytes = (size_t)1 << 30);

    /**
     * @brief Event recorded when the last matmat / transpose_matmat result is complete.
     * With sync == false the final reduction may still run on a separate stream after the
     * call's work on comm.get_stream(); wait on this event (cudaStreamWaitEvent) before
     * reading the result on any stream, comm.get_stream() included: work queued later on
     * comm.get_stream() is not ordered after the reduction. FFTMATVEC_MATMAT_OVERLAP=0 keeps
     * everything on comm.get_stream().
     */
    cudaEvent_t matmat_done_event() { return mm_ev_done; }

    /**
     * @brief Use the same matmat work buffers as `other` (which must use the same Comm, so
     * the two matrices' calls are ordered on one stream). The buffers grow to the larger
     * need of the two; e.g. G F_q^* products then need about half the memory per
     * right-hand side. Results are unchanged.
     */
    void share_matmat_buffers(Matrix &other);

    /** @brief Allocate the matmat buffers and plans for nrhs right-hand sides now. */
    void reserve_matmat(int nrhs);

    /**
     * @brief Get an input or output vector compatible with the matrix.
     * @param input_or_output The string "input" or "output". In the expression y = Fx, y is the
     * output, and x is the input. x will have size glob_num_cols * block_size, and y will have size
     * glob_num_rows * block_size.
     * @return The input or output vector.
     */
    Vector get_vec(std::string input_or_output);

    // Getters
    double *get_col_vec_unpad()
    {
        return col_vec_unpad;
    } /**< Returns the unpadded column vector. */
    double *get_col_vec_pad() { return col_vec_pad; }     /**< Returns the padded column vector. */
    double *get_row_vec_pad() { return row_vec_pad; }     /**< Returns the padded row vector. */
    double *get_row_vec_unpad() { return row_vec_unpad; } /**< Returns the unpadded row vector. */
    double *get_res_pad() { return res_pad; }             /**< Returns the padded result vector. */
    ComplexD *get_col_vec_freq()
    {
        return col_vec_freq;
    } /**< Returns the column vector frequency. */
    ComplexD *get_row_vec_freq() { return row_vec_freq; } /**< Returns the row vector frequency. */
    ComplexD *get_col_vec_freq_TOSI()
    {
        return col_vec_freq_TOSI;
    } /**< Returns the column vector frequency in TOSI format. */
    ComplexD *get_row_vec_freq_TOSI()
    {
        return row_vec_freq_TOSI;
    } /**< Returns the row vector frequency in TOSI format. */
    ComplexD *get_mat_freq_TOSI()
    {
        return mat_freq_TOSI;
    } /**< Returns the matrix frequency in TOSI format. */
    ComplexD *get_mat_freq_TOSI_aux()
    {
        return mat_freq_TOSI_aux;
    } /**< Returns the other matrix frequency in TOSI format. */
    cufftHandle get_forward_plan()
    {
        return forward_plan;
    } /**< Returns the forward plan for FFT. */
    cufftHandle get_inverse_plan()
    {
        return inverse_plan;
    } /**< Returns the inverse plan for FFT. */
    cufftHandle get_forward_plan_conj()
    {
        return forward_plan_conj;
    } /**< Returns the forward plan for conjugate FFT. */
    cufftHandle get_inverse_plan_conj()
    {
        return inverse_plan_conj;
    } /**< Returns the inverse plan for conjugate FFT. */
    unsigned int get_num_cols()
    {
        return num_cols;
    } /**< Returns the number of columns in the matrix. */
    unsigned int get_num_rows()
    {
        return num_rows;
    } /**< Returns the number of rows in the matrix. */
    unsigned int get_glob_num_cols()
    {
        return glob_num_cols;
    } /**< Returns the global number of columns in the matrix. */
    unsigned int get_glob_num_rows()
    {
        return glob_num_rows;
    } /**< Returns the global number of rows in the matrix. */
    unsigned int get_padded_size()
    {
        return padded_size;
    } /**< Returns the padded block size of the matrix. */
    unsigned int get_block_size()
    {
        return block_size;
    } /**< Returns the unpadded block size of the matrix. */
    bool is_initialized()
    {
        return initialized;
    } /**< Returns true if the matrix is initialized, false otherwise. */
    bool has_aux_mat()
    {
        return has_mat_freq_TOSI_aux;
    } /**< Returns true if the other matrix frequency in TOSI format exists (and is initialized),
         false otherwise. */
    bool is_p2q_mat()
    {
        return is_QoI;
    } /**< Returns true if the matrix is the p2q map, false otherwise. */
    int get_checksum() { return checksum; } /**< Returns the checksum for the matrix. */

    float *get_col_vec_unpad_F()
    {
        return col_vec_unpad_F;
    } /**< Returns the unpadded column vector (float). */
    float *get_col_vec_pad_F() { return col_vec_pad_F; }     /**< Returns the padded column vector (float). */
    float *get_row_vec_pad_F() { return row_vec_pad_F; }     /**< Returns the padded row vector (float). */
    float *get_row_vec_unpad_F() { return row_vec_unpad_F; } /**< Returns the unpadded row vector (float). */

    ComplexF *get_col_vec_freq_F()
    {
        return col_vec_freq_F;
    } /**< Returns the column vector frequency (float). */
    ComplexF *get_row_vec_freq_F() { return row_vec_freq_F; } /**< Returns the row vector frequency (float). */
    ComplexF *get_col_vec_freq_TOSI_F()
    {
        return col_vec_freq_TOSI_F;
    } /**< Returns the column vector frequency in TOSI format (float). */
    ComplexF *get_row_vec_freq_TOSI_F()
    {
        return row_vec_freq_TOSI_F;
    } /**< Returns the row vector frequency in TOSI format (float). */
    ComplexF *get_mat_freq_TOSI_F()
    {
        return mat_freq_TOSI_F;
    } /**< Returns the matrix frequency in TOSI format (float). */
    ComplexF *get_mat_freq_TOSI_aux_F()
    {
        return mat_freq_TOSI_aux_F;
    } /**< Returns the other matrix frequency in TOSI format (float). */
    MatvecPrecisionConfig get_precision_config()
    {
        return p_config;
    } /**< Returns the precision configuration for matrix-vector operations. */
};

#endif // __MATRIX_HPP__