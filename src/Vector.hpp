/**
 * @file Vector.hpp
 * @brief Header file for the Vector class.
 */

#ifndef __VECTOR_HPP__
#define __VECTOR_HPP__

#include "Comm.hpp"
#include "shared.hpp"

class Matrix; // forward declaration

/**
 * @class Vector
 * @brief Represents a vector.
 */
class Vector {
private:
  unsigned int num_blocks;  /**< Number of blocks. */
  size_t glob_num_blocks;   /**< Global number of blocks. */
  unsigned int padded_size; /**< Size of each block with padding. */
  unsigned int block_size;  /**< Size of each block without padding. */
  bool SOTI_ordering;     /**< Flag indicating whether to use SOTI ordering. */
  double *d_vec;          /**< Pointer to the vector data. */
  std::string row_or_col; /**< Indicates whether the vector is row or column. */
  bool initialized =
      false;        /**< Flag indicating if the vector is initialized. */
  int checksum = 0; /**< Checksum for the vector. */

  // void to_TOSI_local(); /**< Reorder the vector to TOSI ordering (locally).
  // */ void to_SOTI_local(); /**< Reorder the vector to SOTI ordering
  // (locally). */

  // void switch_ordering(); /**< Switch the ordering of the vector. */

  /** Collective MPI-IO versions of init_vec_from_file() / save(), used when
   * FFTMATVEC_VEC_COLLECTIVE_IO=1. */
  void init_vec_from_file_collective(std::string filename, int checksum,
                                     bool QoI);
  void save_collective(std::string filename, bool QoI);

public:
  Comm &comm; /**< Reference to the communication object. */
  /**
   * @brief Constructor for the Vector class.
   * @param comm The Comm object (passed as reference).
   * @param blocks The number of blocks (local or global based on value of
   * global_sizes).
   * @param block_size The size of each block without padding.
   * @param row_or_col Indicates whether the vector is row or column.
   * @param global_sizes Flag indicating whether the sizes are global.
   * @param SOTI_ordering Flag indicating whether to use SOTI ordering.
   */
  Vector(Comm &comm, unsigned int blocks, unsigned int block_size,
         std::string row_or_col, bool global_sizes = false,
         bool SOTI_ordering = true);

  /**
   * @brief Copy constructor for the Vector class.
   * @param vec The Vector object to be copied.
   * @param deep_copy Flag indicating whether to perform a deep copy.
   */
  Vector(Vector &vec, bool deep_copy);

  /**
   * @brief Copy constructor for the Vector class.
   * @param vec The Vector object to be copied.
   *
   */
  Vector(Vector &vec) : Vector(vec, true) {} // default to deep copy

  /**
   * @brief Move constructor for the Vector class.
   * @param vec The Vector object to be moved.
   *
   */
  Vector(Vector &&vec) noexcept
      : comm(vec.comm), num_blocks(vec.num_blocks),
        glob_num_blocks(vec.glob_num_blocks), padded_size(vec.padded_size),
        block_size(vec.block_size), d_vec(vec.d_vec),
        row_or_col(vec.row_or_col), initialized(vec.initialized),
        SOTI_ordering(vec.SOTI_ordering) {
    vec.d_vec = nullptr;
  }

  /**
   * @brief Copy assignment operator for the Vector class.
   * @param vec The Vector object to be copied.
   * @return The copied Vector object.
   */
  Vector &operator=(Vector &vec);

  /**
   * @brief Move assignment operator for the Vector class.
   * @param vec The Vector object to be moved.
   * @return The moved Vector object.
   */
  Vector &operator=(Vector &&vec);

  /**
   * @brief Addition operator for the Vector class.
   * @param x The Vector object to be added.
   * @return The sum of the two vectors.
   */
  Vector operator+(Vector &x) { return waxpy(1.0, x); }

  /**
   * @brief Subtraction operator for the Vector class.
   * @param x The Vector object to be subtracted.
   * @return The difference of the two vectors.
   */
  Vector operator-(Vector &x) { return waxpy(-1.0, x); }

  /**
   * @brief Scalar multiplication operator for the Vector class.
   * @param alpha The constant by which to scale the vector.
   * @return The scaled vector.
   *
   */
  Vector operator*(double alpha) { return wscale(alpha); }
  friend Vector operator*(double alpha, Vector &x) { return x.wscale(alpha); }

  /**
   * @brief Scalar division operator for the Vector class.
   * @param alpha The constant by which to divide the vector.
   * @return The scaled vector.
   *
   */
  Vector operator/(double alpha) { return wscale(1.0 / alpha); }

  /**
   * @brief Additive assignment operator for the Vector class.
   * @param x The Vector object to be added.
   * @return The sum of the two vectors.
   */
  Vector &operator+=(Vector &x) {
    this->axpy(1.0, x);
    return *this;
  }

  /**
   * @brief Subtractive assignment operator for the Vector class.
   * @param x The Vector object to be subtracted.
   * @return The difference of the two vectors.
   */
  Vector &operator-=(Vector &x) {
    this->axpy(-1.0, x);
    return *this;
  }

  /**
   * @brief Scalar Multiplicative assignment operator for the Vector class.
   * @param alpha The constant by which to scale the vector.
   * @return The scaled vector.
   */
  Vector &operator*=(double alpha) {
    this->scale(alpha);
    return *this;
  }

  /**
   * @brief Scalar Division assignment operator for the Vector class.
   * @param alpha The constant by which to divide the vector.
   * @return The scaled vector.
   */
  Vector &operator/=(double alpha) {
    this->scale(1.0 / alpha);
    return *this;
  }

  /**
   * @brief Computes the element-wise product of this vector and another.
   * @param other The vector to multiply with.
   * @return A new vector containing the element-wise product.
   */
  Vector elementwise_multiply(Vector &other);

  /**
   * @brief Performs an in-place element-wise multiplication with another
   * vector.
   * @param other The vector to multiply with.
   */
  void elementwise_multiply_inplace(Vector &other);

  /**
   * @brief Computes the element-wise division of this vector by another.
   * @param other The vector to divide by.
   * @return A new vector containing the element-wise quotient.
   */
  Vector elementwise_divide(Vector &other);

  /**
   * @brief Performs an in-place element-wise division by another vector.
   * @param other The vector to divide by.
   */
  void elementwise_divide_inplace(Vector &other);

  /**
   * @brief Computes the element-wise power (x_i ^ p) of this vector.
   * @param exponent The power to raise the elements to.
   * @return A new vector containing the powered elements.
   */
  Vector pow(double exponent);

  /**
   * @brief Performs an in-place element-wise power operation (x_i = x_i ^ p).
   * @param exponent The power to raise the elements to.
   */
  void pow_inplace(double exponent);

  /**
   * @brief Adds a scalar to each element of this vector.
   * @param scalar The scalar value to add.
   * @return A new vector containing the shifted elements.
   */
  Vector add_scalar(double scalar);

  /**
   * @brief Performs an in-place scalar addition (x_i = x_i + scalar).
   * @param scalar The scalar value to add.
   */
  void add_scalar_inplace(double scalar);

  /**
   * @brief Computes the fused element-wise multiply-add: this_i * y_i + z_i.
   * @param y The vector to multiply with.
   * @param z The vector to add.
   * @return A new vector containing the result.
   */
  Vector elementwise_multiply_add(Vector &y, Vector &z);

  /**
   * @brief Performs an in-place fused element-wise multiply-add: this_i =
   * this_i * y_i + z_i.
   * @param y The vector to multiply with.
   * @param z The vector to add.
   */
  void elementwise_multiply_add_inplace(Vector &y, Vector &z);

  /**
   * @brief Computes the element-wise sign of this vector.
   * @return A new vector containing sign(d_in[i]) in {-1, 0, 1}.
   */
  Vector elementwise_sign();

  /**
   * @brief Performs an in-place element-wise sign operation.
   */
  void elementwise_sign_inplace();

  /**
   * @brief Computes the element-wise absolute value of this vector.
   * @return A new vector containing |x_i|.
   */
  Vector elementwise_abs();

  /**
   * @brief Performs an in-place element-wise absolute value operation.
   */
  void elementwise_abs_inplace();

  /**
   * @brief Computes the element-wise maximum of this vector and another.
   * @param other The vector to compare against.
   * @return A new vector containing max(x_i, y_i).
   */
  Vector elementwise_max(Vector &other);

  /**
   * @brief Performs an in-place element-wise maximum with another vector.
   * @param other The vector to compare against.
   */
  void elementwise_max_inplace(Vector &other);

  /**
   * @brief Computes the element-wise minimum of this vector and another.
   * @param other The vector to compare against.
   * @return A new vector containing min(x_i, y_i).
   */
  Vector elementwise_min(Vector &other);

  /**
   * @brief Performs an in-place element-wise minimum with another vector.
   * @param other The vector to compare against.
   */
  void elementwise_min_inplace(Vector &other);

  /**
   * @brief Computes the element-wise maximum of this vector and a scalar.
   * @param scalar The scalar value broadcast to each element.
   * @return A new vector containing max(x_i, scalar).
   */
  Vector max_scalar(double scalar);

  /**
   * @brief Performs an in-place element-wise maximum with a scalar.
   * @param scalar The scalar value broadcast to each element.
   */
  void max_scalar_inplace(double scalar);

  /**
   * @brief Computes the element-wise minimum of this vector and a scalar.
   * @param scalar The scalar value broadcast to each element.
   * @return A new vector containing min(x_i, scalar).
   */
  Vector min_scalar(double scalar);

  /**
   * @brief Performs an in-place element-wise minimum with a scalar.
   * @param scalar The scalar value broadcast to each element.
   */
  void min_scalar_inplace(double scalar);

  /**
   * @brief Computes the global maximum element across the distributed vector.
   * @return The maximum value over all local and remote elements.
   */
  double global_max();

  /**
   * @brief Computes the global minimum element across the distributed vector.
   * @return The minimum value over all local and remote elements.
   */
  double global_min();

  /**
   * @brief Scalar addition operator (Vector + scalar).
   */
  Vector operator+(double scalar) { return add_scalar(scalar); }

  /**
   * @brief Scalar addition operator (scalar + Vector).
   */
  friend Vector operator+(double scalar, Vector &v) {
    return v.add_scalar(scalar);
  }
  friend Vector operator+(double scalar, Vector &&v) {
    return v.add_scalar(scalar);
  } // R-value overload

  /**
   * @brief Scalar subtraction operator (Vector - scalar).
   */
  Vector operator-(double scalar) { return add_scalar(-scalar); }

  /**
   * @brief Scalar subtraction operator (scalar - Vector).
   * Calculates: scalar - x_i
   */
  friend Vector operator-(double scalar, Vector &v) {
    Vector res = v * -1.0;
    res.add_scalar_inplace(scalar);
    return res;
  }
  friend Vector operator-(double scalar, Vector &&v) {
    Vector res = v * -1.0;
    res.add_scalar_inplace(scalar);
    return res;
  }

  /**
   * @brief In-place scalar addition operator (Vector += scalar).
   */
  Vector &operator+=(double scalar) {
    this->add_scalar_inplace(scalar);
    return *this;
  }

  /**
   * @brief In-place scalar subtraction operator (Vector -= scalar).
   */
  Vector &operator-=(double scalar) {
    this->add_scalar_inplace(-scalar);
    return *this;
  }

  /**
   * @brief Element-wise multiplication operator for the Vector class.
   * @param other The Vector object to multiply with.
   * @return A new vector containing the element-wise product.
   */
  Vector operator*(Vector &other) { return elementwise_multiply(other); }

  /**
   * @brief Element-wise division operator for the Vector class.
   * @param other The Vector object to divide by.
   * @return A new vector containing the element-wise quotient.
   */
  Vector operator/(Vector &other) { return elementwise_divide(other); }

  /**
   * @brief Element-wise multiplicative assignment operator for the Vector
   * class.
   * @param other The Vector object to multiply with.
   * @return The modified vector.
   */
  Vector &operator*=(Vector &other) {
    this->elementwise_multiply_inplace(other);
    return *this;
  }

  /**
   * @brief Element-wise division assignment operator for the Vector class.
   * @param other The Vector object to divide by.
   * @return The modified vector.
   */
  Vector &operator/=(Vector &other) {
    this->elementwise_divide_inplace(other);
    return *this;
  }

  /**
   * @brief R-value overload to allow chaining (e.g., y * (1.0 / x))
   */
  Vector operator*(Vector &&other) { return elementwise_multiply(other); }

  /**
   * @brief R-value overload to allow chaining (e.g., y / (1.0 / x))
   */
  Vector operator/(Vector &&other) { return elementwise_divide(other); }

  /**
   * @brief R-value overload to allow chaining (e.g., 1.0 / (x * y))
   */
  friend Vector operator/(double numerator, Vector &&v) {
    Vector res = v.elementwise_inverse();
    if (numerator != 1.0) {
      res *= numerator;
    }
    return res;
  }

  /**
   * @brief Computes the element-wise inverse (1.0 / x_i) of this vector.
   * @return A new vector containing the inverted elements.
   */
  Vector elementwise_inverse();

  /**
   * @brief Performs an in-place element-wise inversion (x_i = 1.0 / x_i).
   */
  void elementwise_inverse_inplace();

  /**
   * @brief Allows the syntax: Vector y = 1.0 / x;
   * @param numerator The scalar numerator (typically 1.0).
   * @param v The Vector object to invert.
   * @return A new vector containing (numerator / v_i).
   */
  friend Vector operator/(double numerator, Vector &v) {
    Vector res = v.elementwise_inverse();
    if (numerator != 1.0) {
      res *= numerator; // Scale if they did something like 5.0 / x
    }
    return res;
  }

  /**
   * @brief Destructor for the Vector class. Frees the memory allocated for the
   * vector data.
   */
  ~Vector();

  /**
   * @brief Initializes the vector.
   */
  void init_vec();

  /**
   * @brief Initializes the vector with all ones.
   */
  void init_vec_ones();

  /**
   * @brief Initializes the vector with all zeros.
   */
  void init_vec_zeros();

  /**
   * @brief Initializes the vector with double precision floating point numbers
   * (used for precision testing).
   */
  void init_vec_doubles();

  /**
   * @brief Initializes the vector with consecutive integers.
   */
  void init_vec_consecutive();

  /**
   * @brief Initializes the vector from a file.
   *
   * Each rank reads its own slab independently (pread at the dataset offset,
   * FFTMATVEC_IO_THREADS threads, default 8); FFTMATVEC_VEC_COLLECTIVE_IO=1
   * selects the previous collective MPI-IO reader. Collective over the
   * vector's grid communicator.
   * @param filename The name of the file.
   * @param checksum Checksum for the vector (if applicable).
   * @param QoI Flag indicating whether the vector is a quantity of interest or
   * regular observation (if applicable).
   */
  void init_vec_from_file(std::string filename, int checksum = 0,
                          bool QoI = false);

  /**
   * @brief Checks if the calling process has the vector data.
   * @return True if the calling process has the vector data, false otherwise.
   */
  bool on_grid() {
    if (row_or_col == "col") {
      return comm.get_row_color() == 0;
    } else if (row_or_col == "row") {
      return comm.get_col_color() == 0;
    } else {
      if (comm.get_world_rank() == 0)
        fprintf(stderr, "Invalid grid descriptor: %s\n", row_or_col.c_str());
      MPICHECK(MPI_Abort(comm.get_global_comm(), 1));
    }
  }

  /**
   * @brief Prints the vector.
   * @param name The name of the vector.
   */
  void print(std::string name = "");

  /**
   * @brief Computes the norm of the vector.
   * @param order The order of the norm (e.g., "2" for the 2-norm, "1" for the
   * 1-norm, "-1" for the infinity norm).
   * @param name The name of the vector. Prints the norm if name is not empty.
   * @return The norm of the vector. All ranks have the global norm.
   */
  double norm(int order = 2, std::string name = "");

  /**
   * @brief Scales the vector by a constant (in-place).
   * @param alpha The constant by which to scale the vector.
   */
  void scale(double alpha);

  /**
   * @brief Scales the vector by a constant (out-of-place).
   * @param alpha The constant by which to scale the vector.
   * @return The scaled vector.
   */
  Vector wscale(double alpha);

  /**
   * @brief Computes the operation y = alpha * x + y.
   * @param alpha The constant by which to scale the vector x.
   * @param x The vector to be added.
   */

  void axpy(double alpha, Vector &x);

  /**
   * @brief Computes the operation w = alpha * x + y.
   * @param alpha The constant by which to scale the vector x.
   * @param x The vector to be added.
   */
  Vector waxpy(double alpha, Vector &x);

  /**
   * @brief Computes the operation y = alpha * x + beta * y.
   * @param alpha The constant by which to scale the vector x.
   * @param beta The constant by which to scale the vector y.
   * @param x The vector to be added.
   */
  void axpby(double alpha, double beta, Vector &x);

  /**
   * @brief Computes the operation w = alpha * x + beta * y.
   * @param alpha The constant by which to scale the vector x.
   * @param beta The constant by which to scale the vector y.
   * @param x The vector to be added.
   */
  Vector waxpby(double alpha, double beta, Vector &x);

  /**
   * @brief Computes the dot product of the vector with another vector.
   * @param x The vector with which to compute the dot product.
   * @return The dot product of the two vectors. All ranks have the global dot
   * product.
   */
  double dot(Vector &x);

  /**
   * @brief Saves the vector to a file (HDF5 format).
   *
   * The first rank of the grid communicator creates the file, dataset and
   * attributes; every rank then writes its slab with pwrite and fsyncs
   * (FFTMATVEC_IO_THREADS threads, default 8). FFTMATVEC_VEC_COLLECTIVE_IO=1
   * selects the previous collective MPI-IO writer. Collective over the
   * vector's grid communicator; the file is complete when the call returns.
   * @param filename The name of the file.
   * @param QoI Flag indicating whether the vector is a quantity of interest
   * vector.
   */
  void save(std::string filename, bool QoI = false);

  /**
   * @brief Copies a vector to another vector.
   * @param x The vector to be copied to.
   */
  void copy_to(Vector &x);

  /**
   * @brief Extends the vector to a new block size.
   * @param new_block_size The new block size.
   * @return The extended vector.
   */
  Vector extend(int new_block_size);

  /**
   * @brief Extends the vector to a new block size.
   * @param out The vector to be extended.
   */
  void extend(Vector &out);

  /**
   * @brief Shrinks the vector to a new block size.
   * @param new_block_size The new block size.
   * @return The shrunken vector.
   */
  Vector shrink(int new_block_size);

  /**
   * @brief Shrinks the vector to a new block size.
   * @param out The vector to be shrunken.
   */
  void shrink(Vector &out);

  /**
   * @brief Resizes the vector to a new block size.
   * @param new_block_size The new block size.
   * @return The resized vector.
   */
  Vector resize(int new_block_size);

  /**
   * @brief Resizes the vector to a new block size.
   * @param out The vector to be resized.
   */
  void resize(Vector &out);

  // /**
  //  * @brief Converts from SOTI to TOSI ordering.
  //  */
  // void to_TOSI();

  // /**
  //  * @brief Converts from TOSI to SOTI ordering.
  //  */
  // void to_SOTI();

  // Getters

  /**
   * @brief Gets the pointer to the vector data.
   * @return The pointer to the vector data.
   */
  double *get_d_vec() { return d_vec; }

  /**
   * @brief Gets the number of blocks.
   * @return The number of blocks.
   */
  unsigned int get_num_blocks() { return num_blocks; }

  /**
   * @brief Gets the global number of blocks.
   * @return The global number of blocks.
   */
  unsigned int get_glob_num_blocks() { return glob_num_blocks; }

  /**
   * @brief Gets the size of each block with padding.
   * @return The size of each block with padding.
   */
  unsigned int get_padded_size() { return padded_size; }

  /**
   * @brief Gets the size of each block without padding.
   * @return The size of each block without padding.
   */
  unsigned int get_block_size() { return block_size; }

  /**
   * @brief Gets the row or column descriptor.
   * @return The row or column descriptor.
   */
  std::string get_row_or_col() { return row_or_col; }

  /**
   * @brief Checks if the vector data is initialized.
   * @return True if the vector data is initialized, false otherwise.
   */
  bool is_initialized() { return initialized; }

  /**
   * @brief Checks if the vector is using SOTI ordering.
   * @return True if the vector is using SOTI ordering, false otherwise.
   */
  bool is_SOTI_ordered() { return SOTI_ordering; }

  int get_checksum() {
    return checksum;
  } /**< Returns the checksum for the vector. */

  // Setters

  /**
   * @brief Sets the pointer to the vector data.
   * @param vec The pointer to the vector data. Must be allocated on the GPU.
   */
  void set_d_vec(double *vec);

  void set_checksum(int checksum) {
    this->checksum = checksum;
  } /**< Sets the checksum for the vector. */
};

#endif // __VECTOR_HPP__