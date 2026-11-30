#include "Comm.hpp"
#include "Vector.hpp"
#include "gtest-mpi-listener.hpp"
#include "shared.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

int proc_rows, proc_cols;
int NUM_BLOCKS = 3, BLOCK_SIZE = 4;

class VectorTest : public ::testing::Test {
protected:
  static Comm *comm;
  static void SetUpTestSuite() {
    if (comm == nullptr) {
      comm = new Comm(MPI_COMM_WORLD, proc_rows, proc_cols);
    }
  }
  static void TearDownTestSuite() {
    if (comm != nullptr) {
      delete comm;
      comm = nullptr;
    }
  }

  static std::string dirname(const std::string &fname) {
    size_t pos = fname.find_last_of("\\/");
    return (std::string::npos == pos) ? "" : fname.substr(0, pos);
  }
};

Comm *VectorTest::comm = nullptr;

TEST_F(VectorTest, ConstructorTestCol) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  ASSERT_EQ(x.get_num_blocks(), NUM_BLOCKS);
  ASSERT_EQ(x.get_block_size(), BLOCK_SIZE);
  ASSERT_EQ(x.get_padded_size(), 2 * BLOCK_SIZE);
  ASSERT_EQ(x.get_glob_num_blocks(), NUM_BLOCKS * proc_cols);
  ASSERT_EQ(x.get_row_or_col(), "col");
  ASSERT_EQ(x.is_SOTI_ordered(), true);
  ASSERT_EQ(x.is_initialized(), false);
  ASSERT_EQ(x.on_grid(), (x.get_row_or_col() == "col")
                             ? (comm->get_row_color() == 0)
                             : (comm->get_col_color() == 0));
  if (x.on_grid()) {
    ASSERT_NE(x.get_d_vec(), nullptr);
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, ConstructorTestRow) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "row");
  ASSERT_EQ(x.get_num_blocks(), NUM_BLOCKS);
  ASSERT_EQ(x.get_block_size(), BLOCK_SIZE);
  ASSERT_EQ(x.get_padded_size(), 2 * BLOCK_SIZE);
  ASSERT_EQ(x.get_glob_num_blocks(), NUM_BLOCKS * proc_rows);
  ASSERT_EQ(x.get_row_or_col(), "row");
  ASSERT_EQ(x.is_SOTI_ordered(), true);
  ASSERT_EQ(x.is_initialized(), false);
  ASSERT_EQ(x.on_grid(), (x.get_row_or_col() == "col")
                             ? (comm->get_row_color() == 0)
                             : (comm->get_col_color() == 0));
  if (x.on_grid()) {
    ASSERT_NE(x.get_d_vec(), nullptr);
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, ConstructorTestGlobal) {
  size_t glob_num_blocks = NUM_BLOCKS * proc_cols;
  Vector x = Vector(*comm, glob_num_blocks, BLOCK_SIZE, "col", true);
  ASSERT_EQ(x.get_block_size(), BLOCK_SIZE);
  ASSERT_EQ(x.get_padded_size(), 2 * BLOCK_SIZE);
  ASSERT_EQ(x.get_glob_num_blocks(), glob_num_blocks);
  ASSERT_EQ(x.get_row_or_col(), "col");
  ASSERT_EQ(x.is_SOTI_ordered(), true);
  ASSERT_EQ(x.is_initialized(), false);
  ASSERT_EQ(x.on_grid(), (x.get_row_or_col() == "col")
                             ? (comm->get_row_color() == 0)
                             : (comm->get_col_color() == 0));
  if (x.on_grid()) {
    ASSERT_NE(x.get_d_vec(), nullptr);
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, InitializeZeros) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_zeros();
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 0);
    }
    delete[] h_vec;
  }
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "row");
  y.init_vec_zeros();
  if (y.on_grid()) {
    double *h_vec = new double[(size_t)y.get_num_blocks() * y.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * y.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < y.get_num_blocks() * y.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, Initialize) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec();
  ASSERT_EQ(x.is_initialized(), true);
}

TEST_F(VectorTest, InitializeOnes) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 1.0);
    }
    delete[] h_vec;
  }
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "row");
  y.init_vec_ones();
  if (y.on_grid()) {
    double *h_vec = new double[(size_t)y.get_num_blocks() * y.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * y.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < y.get_num_blocks() * y.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 1.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, InitializeConsecutive) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_consecutive();
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    size_t start = (x.get_row_or_col() == "col") ? comm->get_col_color()
                                                 : comm->get_row_color();
    start *= x.get_num_blocks() * x.get_block_size();
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], start + i);
    }
    delete[] h_vec;
  }
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "row");
  y.init_vec_consecutive();
  if (y.on_grid()) {
    double *h_vec = new double[(size_t)y.get_num_blocks() * y.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * y.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    size_t start = (y.get_row_or_col() == "col") ? comm->get_col_color()
                                                 : comm->get_row_color();
    start *= y.get_num_blocks() * y.get_block_size();
    for (size_t i = 0; i < y.get_num_blocks() * y.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], start + i);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, Copy) {

  Vector xx = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector x = Vector(xx, false);
  ASSERT_EQ(x.get_num_blocks(), x.get_num_blocks());
  ASSERT_EQ(x.get_block_size(), x.get_block_size());
  ASSERT_EQ(x.get_padded_size(), x.get_padded_size());
  ASSERT_EQ(x.get_glob_num_blocks(), x.get_glob_num_blocks());
  ASSERT_EQ(x.get_row_or_col(), x.get_row_or_col());
  ASSERT_EQ(x.is_SOTI_ordered(), x.is_SOTI_ordered());
  ASSERT_EQ(x.is_initialized(), false);
  if (x.on_grid()) {
    ASSERT_NE(x.get_d_vec(), nullptr);
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, DeepCopy) {

  Vector xx = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  xx.init_vec_ones();
  Vector x = Vector(xx);
  ASSERT_EQ(x.get_num_blocks(), x.get_num_blocks());
  ASSERT_EQ(x.get_block_size(), x.get_block_size());
  ASSERT_EQ(x.get_padded_size(), x.get_padded_size());
  ASSERT_EQ(x.get_glob_num_blocks(), x.get_glob_num_blocks());
  ASSERT_EQ(x.get_row_or_col(), x.get_row_or_col());
  ASSERT_EQ(x.is_SOTI_ordered(), x.is_SOTI_ordered());
  ASSERT_EQ(x.is_initialized(), true);
  if (x.on_grid()) {
    double *h_vec_1 =
        new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_1, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    double *h_vec_2 =
        new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_2, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec_1[i], h_vec_2[i]);
    }
    delete[] h_vec_1;
    delete[] h_vec_2;
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, Move) {

  Vector xx = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  size_t glob_num_blocks = xx.get_glob_num_blocks();
  int block_size = xx.get_block_size();
  int padded_size = xx.get_padded_size();
  int num_blocks = xx.get_num_blocks();
  std::string row_or_col = xx.get_row_or_col();
  bool SOTI_ordered = xx.is_SOTI_ordered();
  bool initialized = xx.is_initialized();
  double *h_vec_1;
  if (xx.on_grid()) {
    h_vec_1 = new double[(size_t)xx.get_num_blocks() * xx.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_1, xx.get_d_vec(),
                         (size_t)xx.get_num_blocks() * xx.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
  }
  Vector x = std::move(xx);
  ASSERT_EQ(x.get_num_blocks(), num_blocks);
  ASSERT_EQ(x.get_block_size(), block_size);
  ASSERT_EQ(x.get_padded_size(), padded_size);
  ASSERT_EQ(x.get_glob_num_blocks(), glob_num_blocks);
  ASSERT_EQ(x.get_row_or_col(), row_or_col);
  ASSERT_EQ(x.is_SOTI_ordered(), SOTI_ordered);
  ASSERT_EQ(x.is_initialized(), initialized);
  if (x.on_grid()) {
    double *h_vec_2 =
        new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_2, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec_1[i], h_vec_2[i]);
    }
    delete[] h_vec_2;
    delete[] h_vec_1;
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, Assignment) {

  Vector xx = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  size_t glob_num_blocks = xx.get_glob_num_blocks();
  int block_size = xx.get_block_size();
  int padded_size = xx.get_padded_size();
  int num_blocks = xx.get_num_blocks();
  std::string row_or_col = xx.get_row_or_col();
  bool SOTI_ordered = xx.is_SOTI_ordered();
  bool initialized = xx.is_initialized();
  double *h_vec_1;
  if (xx.on_grid()) {
    h_vec_1 = new double[(size_t)xx.get_num_blocks() * xx.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_1, xx.get_d_vec(),
                         (size_t)xx.get_num_blocks() * xx.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
  }
  Vector x = xx;
  ASSERT_EQ(x.get_num_blocks(), num_blocks);
  ASSERT_EQ(x.get_block_size(), block_size);
  ASSERT_EQ(x.get_padded_size(), padded_size);
  ASSERT_EQ(x.get_glob_num_blocks(), glob_num_blocks);
  ASSERT_EQ(x.get_row_or_col(), row_or_col);
  ASSERT_EQ(x.is_SOTI_ordered(), SOTI_ordered);
  ASSERT_EQ(x.is_initialized(), initialized);
  if (x.on_grid()) {
    double *h_vec_2 =
        new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_2, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec_1[i], h_vec_2[i]);
    }
    delete[] h_vec_2;
    delete[] h_vec_1;
  } else {
    ASSERT_EQ(x.get_d_vec(), nullptr);
  }
}

TEST_F(VectorTest, AXPY) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  x.axpy(2.0, y);
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 3.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, WAXPY) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  Vector z = x.waxpy(2.0, y);
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 3.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, AXPBY) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  x.axpby(2.0, 3.0, y);
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 5.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, WAXPBY) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  Vector z = x.waxpby(2.0, 3.0, y);
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 5.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, Scale) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(2.0);
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, WScale) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  Vector z = x.wscale(2.0);
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, Dot) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  double dot = x.dot(y);
  if (comm->get_world_rank() == 0) {
    ASSERT_EQ(dot, x.get_glob_num_blocks() * x.get_block_size());
  }
}

TEST_F(VectorTest, Norm2) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  double norm = x.norm();
  if (comm->get_world_rank() == 0) {
    ASSERT_EQ(norm, sqrt(x.get_glob_num_blocks() * x.get_block_size()));
  }
}

TEST_F(VectorTest, Norm1) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  double norm = x.norm(1);
  if (comm->get_world_rank() == 0) {
    ASSERT_EQ(norm, x.get_glob_num_blocks() * x.get_block_size());
  }
}

TEST_F(VectorTest, NormInf) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  double norm = x.norm(-1);
  if (comm->get_world_rank() == 0) {
    ASSERT_EQ(norm, 1.0);
  }
}

TEST_F(VectorTest, PlusOperator) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  Vector z = x + y;
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, MinusOperator) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  Vector z = x - y;
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 0.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarMult) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  Vector z = 2.0 * x;
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }

  x.init_vec_ones();
  Vector z2 = x * 2.0;
  if (z2.on_grid()) {
    double *h_vec =
        new double[(size_t)z2.get_num_blocks() * z2.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z2.get_d_vec(),
                         (size_t)z2.get_num_blocks() * z2.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z2.get_num_blocks() * z2.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarDiv) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  Vector z = x / 2.0;
  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < z.get_num_blocks() * z.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 0.5);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, PlusEqual) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  x += y;
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, MinusEqual) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  y.init_vec_ones();
  x -= y;
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 0.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarMultEqual) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x *= 2.0;
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 2.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarDivEqual) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x /= 2.0;
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 0.5);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, SetDVec) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
  for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
    h_vec[i] = i;
  }
  double *d_vec;
  gpuErrchk(cudaMalloc(&d_vec, (size_t)x.get_num_blocks() * x.get_block_size() *
                                   sizeof(double)));
  gpuErrchk(cudaMemcpy(d_vec, h_vec,
                       (size_t)x.get_num_blocks() * x.get_block_size() *
                           sizeof(double),
                       cudaMemcpyHostToDevice));
  x.set_d_vec(d_vec);

  if (x.on_grid()) {
    double *h_vec_2 =
        new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec_2, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], h_vec_2[i]);
    }
    delete[] h_vec_2;
  }
}

TEST_F(VectorTest, CopyToVector) {

  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  y.init_vec();
  x.copy_to(y);
  if (y.on_grid()) {
    double *h_vec = new double[(size_t)y.get_num_blocks() * y.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * y.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < y.get_num_blocks() * y.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], 1.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ReadFromFile) {
  std::string filename_param =
      dirname(__FILE__) + "/data/test_param_vec_SOTI.h5";
  Vector x = Vector(*comm, 289, 10, "col", true);
  x.init_vec_from_file(filename_param);
  double norm = x.norm();
  if (comm->get_world_rank() == 0) {
    ASSERT_NEAR(norm, 0.0009506339491893347, 1e-10);
  }
  std::string filename_obs = dirname(__FILE__) + "/data/test_obs_vec_SOTI.h5";
  Vector y = Vector(*comm, 15, 10, "row", true);
  y.init_vec_from_file(filename_obs);
  double norm2 = y.norm();
  if (comm->get_world_rank() == 0) {
    ASSERT_NEAR(norm2, 0.0004194688794230295, 1e-10);
  }
  std::string filename_qoi = dirname(__FILE__) + "/data/test_qoi_vec_SOTI.h5";
  Vector z = Vector(*comm, 15, 10, "row", true);
  z.init_vec_from_file(filename_qoi, 0, true);
  double norm3 = z.norm();
  if (comm->get_world_rank() == 0) {
    ASSERT_NEAR(norm3, 0.0004194688794230295, 1e-10);
  }
}

TEST_F(VectorTest, WriteToFile) {
  std::string filename = dirname(__FILE__) + "/data/test_vec.h5";
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_consecutive();
  x.save(filename);
  Vector x2 = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x2.init_vec_from_file(filename);
  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    double *h_vec2 =
        new double[(size_t)x2.get_num_blocks() * x2.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec2, x2.get_d_vec(),
                         (size_t)x2.get_num_blocks() * x2.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x.get_num_blocks() * x.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], h_vec2[i]);
    }
    delete[] h_vec;
    delete[] h_vec2;
  }

  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "row");
  y.init_vec_consecutive();
  y.save(filename);
  Vector y2 = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "row");
  y2.init_vec_from_file(filename);
  if (y.on_grid()) {
    double *h_vec = new double[(size_t)y.get_num_blocks() * y.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * y.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    double *h_vec2 =
        new double[(size_t)y2.get_num_blocks() * y2.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec2, y2.get_d_vec(),
                         (size_t)y2.get_num_blocks() * y2.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < y.get_num_blocks() * y.get_block_size(); i++) {
      ASSERT_EQ(h_vec[i], h_vec2[i]);
    }
    delete[] h_vec;
    delete[] h_vec2;
  }
}

// ---- Vector file I/O: independent pread/pwrite path vs collective MPI-IO ----

static void set_vec_collective_io(bool on) {
  if (on)
    setenv("FFTMATVEC_VEC_COLLECTIVE_IO", "1", 1);
  else
    unsetenv("FFTMATVEC_VEC_COLLECTIVE_IO");
}

// Host copy of the local part of v (empty off the grid).
static std::vector<double> host_copy(Vector &v) {
  std::vector<double> h;
  if (v.on_grid()) {
    h.resize((size_t)v.get_num_blocks() * v.get_block_size());
    gpuErrchk(cudaMemcpy(h.data(), v.get_d_vec(), h.size() * sizeof(double),
                         cudaMemcpyDeviceToHost));
  }
  return h;
}

// Fill v with values that depend on the global index (so misplaced slabs are
// detected) and use all mantissa bits.
static void fill_global_pattern(Vector &v, Comm &comm) {
  if (v.on_grid()) {
    const bool col = v.get_row_or_col() == "col";
    const size_t start = Utils::get_start_index(
        v.get_glob_num_blocks(), col ? comm.get_col_color() : comm.get_row_color(),
        col ? comm.get_proc_cols() : comm.get_proc_rows());
    std::vector<double> h((size_t)v.get_num_blocks() * v.get_block_size());
    for (size_t i = 0; i < h.size(); i++) {
      const double g = (double)(start * v.get_block_size() + i);
      h[i] = std::sin(0.37 * g + 0.1) * (1.0 + 1e-3 * g) / 3.0;
    }
    gpuErrchk(cudaMemcpy(v.get_d_vec(), h.data(), h.size() * sizeof(double),
                         cudaMemcpyHostToDevice));
  }
  v.init_vec();
}

// Rank 0: the two files must hold the same dataset "vec" (shape, type, data)
// and the same attributes (names, types, shapes, values).
static void expect_same_vec_file(const std::string &a, const std::string &b) {
  using namespace HighFive;
  File fa(a, File::ReadOnly), fb(b, File::ReadOnly);
  ASSERT_EQ(fa.listObjectNames(), fb.listObjectNames());
  auto da = fa.getDataSet("vec"), db = fb.getDataSet("vec");
  ASSERT_EQ(da.getDimensions(), db.getDimensions());
  ASSERT_GT(H5Tequal(da.getDataType().getId(), db.getDataType().getId()), 0);
  std::vector<double> va, vb;
  da.read(va);
  db.read(vb);
  ASSERT_EQ(va.size(), vb.size());
  ASSERT_EQ(0, std::memcmp(va.data(), vb.data(), va.size() * sizeof(double)));
  auto na = da.listAttributeNames(), nb = db.listAttributeNames();
  std::sort(na.begin(), na.end());
  std::sort(nb.begin(), nb.end());
  ASSERT_EQ(na, nb);
  for (const auto &n : na) {
    auto aa = da.getAttribute(n), ab = db.getAttribute(n);
    ASSERT_GT(H5Tequal(aa.getDataType().getId(), ab.getDataType().getId()), 0)
        << n;
    ASSERT_EQ(aa.getSpace().getDimensions(), ab.getSpace().getDimensions())
        << n;
    long long xa, xb;
    aa.read(xa);
    ab.read(xb);
    ASSERT_EQ(xa, xb) << n;
  }
}

TEST_F(VectorTest, WriteToFileMatchesCollective) {
  // Uneven slabs for "col" (289 blocks over proc_cols ranks).
  const std::string fnew = "test_vec_io_new.h5", fold = "test_vec_io_old.h5";
  for (std::string rc : {"col", "row"}) {
    for (bool soti : {true, false}) {
      const int nb = (rc == "col") ? 289 : 15;
      const int bs = 10;
      const bool qoi = (rc == "row") && soti;
      const int cs = (rc == "col") ? 12443 : 0;
      Vector x(*comm, nb, bs, rc, true, soti);
      fill_global_pattern(x, *comm);
      if (cs != 0)
        x.set_checksum(cs);

      set_vec_collective_io(false);
      x.save(fnew, qoi);
      set_vec_collective_io(true);
      x.save(fold, qoi);
      set_vec_collective_io(false);
      MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
      if (comm->get_world_rank() == 0)
        expect_same_vec_file(fold, fnew);

      const std::vector<double> ref = host_copy(x);
      for (const std::string &f : {fnew, fold}) {
        for (bool coll : {false, true}) {
          Vector y(*comm, nb, bs, rc, true, soti);
          set_vec_collective_io(coll);
          y.init_vec_from_file(f, cs, qoi);
          set_vec_collective_io(false);
          const std::vector<double> got = host_copy(y);
          ASSERT_EQ(got.size(), ref.size());
          ASSERT_EQ(0, std::memcmp(got.data(), ref.data(),
                                   ref.size() * sizeof(double)))
              << rc << " soti=" << soti << " file=" << f << " coll=" << coll;
          if (y.on_grid() && cs != 0)
            ASSERT_EQ(y.get_checksum(), cs);
        }
      }
      MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }
  }
}

TEST_F(VectorTest, ReadFromChunkedFileFallback) {
  // A chunked dataset cannot be read with pread at one offset; the reader
  // must fall back to an HDF5 hyperslab read and give the same data.
  const std::string fname = "test_vec_io_chunked.h5";
  const int nb = 37, bs = 6;
  const size_t n = (size_t)nb * bs;
  std::vector<double> all(n);
  for (size_t i = 0; i < n; i++)
    all[i] = std::cos(0.11 * i) / 7.0;
  if (comm->get_world_rank() == 0) {
    using namespace HighFive;
    File file(fname, File::Overwrite);
    DataSetCreateProps props;
    props.add(Chunking(std::vector<hsize_t>{50}));
    auto ds = file.createDataSet<double>("vec", DataSpace({n}), props);
    ds.write(all);
    ds.createAttribute<int>("n_param", nb);
    ds.createAttribute<int>("param_steps", bs);
    ds.createAttribute<int>("reindex", 1);
  }
  MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
  Vector y(*comm, nb, bs, "col", true, true);
  y.init_vec_from_file(fname);
  const std::vector<double> got = host_copy(y);
  if (y.on_grid()) {
    const size_t start = Utils::get_start_index(nb, comm->get_col_color(),
                                                comm->get_proc_cols());
    ASSERT_EQ(0, std::memcmp(got.data(), all.data() + start * bs,
                             got.size() * sizeof(double)));
  }
}

TEST_F(VectorTest, Checksum) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.set_checksum(10);
  if (comm->get_world_rank() == 0) {
    ASSERT_EQ(x.get_checksum(), 10);
  }
}

TEST_F(VectorTest, Extend) {
  int current_bs = BLOCK_SIZE; // 4
  int new_bs = 10;             // Extend to 10

  // Test for 'col' vector
  Vector x = Vector(*comm, NUM_BLOCKS, current_bs, "col");
  x.init_vec_consecutive(); // Fill with 0, 1, 2, ...

  Vector y = x.extend(new_bs);

  // Verify Metadata
  ASSERT_EQ(y.get_block_size(), new_bs);
  ASSERT_EQ(y.get_num_blocks(), NUM_BLOCKS);

  // Verify Data
  if (x.on_grid()) {
    // Get original data to compare against
    double *h_x = new double[(size_t)x.get_num_blocks() * current_bs];
    gpuErrchk(
        cudaMemcpy(h_x, x.get_d_vec(),
                   (size_t)x.get_num_blocks() * current_bs * sizeof(double),
                   cudaMemcpyDeviceToHost));

    // Get new extended data
    double *h_y = new double[(size_t)y.get_num_blocks() * new_bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * new_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (int b = 0; b < NUM_BLOCKS; ++b) {
      for (int i = 0; i < new_bs; ++i) {
        size_t idx_y = (size_t)b * new_bs + i;

        if (i < current_bs) {
          // Should match original data
          size_t idx_x = (size_t)b * current_bs + i;
          ASSERT_EQ(h_y[idx_y], h_x[idx_x])
              << "Mismatch at block " << b << " index " << i;
        } else {
          // Should be zero padded
          ASSERT_EQ(h_y[idx_y], 0.0)
              << "Padding failure at block " << b << " index " << i;
        }
      }
    }
    delete[] h_x;
    delete[] h_y;
  }
}

TEST_F(VectorTest, Shrink) {
  int current_bs = BLOCK_SIZE; // 4
  int new_bs = 2;              // Shrink to 2

  // Test for 'col' vector
  Vector x = Vector(*comm, NUM_BLOCKS, current_bs, "col");
  x.init_vec_consecutive();

  Vector y = x.shrink(new_bs);

  // Verify Metadata
  ASSERT_EQ(y.get_block_size(), new_bs);
  ASSERT_EQ(y.get_num_blocks(), NUM_BLOCKS);

  // Verify Data
  if (x.on_grid()) {
    // Get original data
    double *h_x = new double[(size_t)x.get_num_blocks() * current_bs];
    gpuErrchk(
        cudaMemcpy(h_x, x.get_d_vec(),
                   (size_t)x.get_num_blocks() * current_bs * sizeof(double),
                   cudaMemcpyDeviceToHost));

    // Get shrunk data
    double *h_y = new double[(size_t)y.get_num_blocks() * new_bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * new_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (int b = 0; b < NUM_BLOCKS; ++b) {
      for (int i = 0; i < new_bs; ++i) {
        size_t idx_y = (size_t)b * new_bs + i;
        size_t idx_x = (size_t)b * current_bs + i;

        // The data in the shrunk vector should match the
        // first 'new_bs' elements of the original vector blocks
        ASSERT_EQ(h_y[idx_y], h_x[idx_x])
            << "Mismatch at block " << b << " index " << i;
      }
    }
    delete[] h_x;
    delete[] h_y;
  }
}

TEST_F(VectorTest, ExtendAndShrinkRoundTrip) {
  // A quick consistency check: Extend -> Shrink back to original size
  // should result in the original vector (because we pad with zeros,
  // we don't destroy the original data structure, and shrinking removes the
  // zeros).

  int original_bs = BLOCK_SIZE;
  int large_bs = BLOCK_SIZE * 2;

  Vector x = Vector(*comm, NUM_BLOCKS, original_bs, "col");
  x.init_vec_consecutive();

  Vector extended = x.extend(large_bs);
  Vector restored = extended.shrink(original_bs);

  if (x.on_grid()) {
    double *h_x = new double[(size_t)x.get_num_blocks() * original_bs];
    gpuErrchk(
        cudaMemcpy(h_x, x.get_d_vec(),
                   (size_t)x.get_num_blocks() * original_bs * sizeof(double),
                   cudaMemcpyDeviceToHost));

    double *h_restored =
        new double[(size_t)restored.get_num_blocks() * original_bs];
    gpuErrchk(cudaMemcpy(h_restored, restored.get_d_vec(),
                         (size_t)restored.get_num_blocks() * original_bs *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < x.get_num_blocks() * original_bs; i++) {
      ASSERT_EQ(h_x[i], h_restored[i]);
    }

    delete[] h_x;
    delete[] h_restored;
  }
}

//============================================================================//
//                       IN-PLACE EXTEND / SHRINK TESTS                       //
//============================================================================//

TEST_F(VectorTest, ExtendInPlace) {
  int small_bs = BLOCK_SIZE;
  int large_bs = BLOCK_SIZE * 2;

  Vector x = Vector(*comm, NUM_BLOCKS, small_bs, "col");
  Vector y =
      Vector(*comm, NUM_BLOCKS, large_bs, "col"); // Pre-allocated destination

  x.init_vec_consecutive();

  // Perform in-place extend
  x.extend(y);

  if (x.on_grid()) {
    double *h_x = new double[(size_t)x.get_num_blocks() * small_bs];
    gpuErrchk(cudaMemcpy(h_x, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * small_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    double *h_y = new double[(size_t)y.get_num_blocks() * large_bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * large_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (int b = 0; b < NUM_BLOCKS; ++b) {
      for (int i = 0; i < large_bs; ++i) {
        size_t idx_y = (size_t)b * large_bs + i;
        if (i < small_bs) {
          size_t idx_x = (size_t)b * small_bs + i;
          ASSERT_EQ(h_y[idx_y], h_x[idx_x]);
        } else {
          ASSERT_EQ(h_y[idx_y], 0.0);
        }
      }
    }
    delete[] h_x;
    delete[] h_y;
  }
}

TEST_F(VectorTest, ShrinkInPlace) {
  int large_bs = BLOCK_SIZE * 2;
  int small_bs = BLOCK_SIZE;

  Vector x = Vector(*comm, NUM_BLOCKS, large_bs, "col");
  Vector y =
      Vector(*comm, NUM_BLOCKS, small_bs, "col"); // Pre-allocated destination

  x.init_vec_consecutive();

  // Perform in-place shrink
  x.shrink(y);

  if (x.on_grid()) {
    double *h_x = new double[(size_t)x.get_num_blocks() * large_bs];
    gpuErrchk(cudaMemcpy(h_x, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * large_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    double *h_y = new double[(size_t)y.get_num_blocks() * small_bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * small_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (int b = 0; b < NUM_BLOCKS; ++b) {
      for (int i = 0; i < small_bs; ++i) {
        size_t idx_y = (size_t)b * small_bs + i;
        size_t idx_x = (size_t)b * large_bs + i;
        ASSERT_EQ(h_y[idx_y], h_x[idx_x]);
      }
    }
    delete[] h_x;
    delete[] h_y;
  }
}

//============================================================================//
//                             RESIZE WRAPPER TESTS                           //
//============================================================================//

TEST_F(VectorTest, ResizeWrapperExpand) {
  // Test that calling resize() with a larger vector triggers extend logic
  int small_bs = 4;
  int large_bs = 8;

  Vector x = Vector(*comm, NUM_BLOCKS, small_bs, "col");
  x.init_vec_ones(); // All 1.0

  // 1. Test "Return By Value" Resize
  Vector y = x.resize(large_bs);

  ASSERT_EQ(y.get_block_size(), large_bs);

  if (x.on_grid()) {
    double *h_y = new double[(size_t)y.get_num_blocks() * large_bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * large_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    // Check first block: first 4 should be 1.0, next 4 should be 0.0
    for (int i = 0; i < 4; ++i)
      ASSERT_EQ(h_y[i], 1.0);
    for (int i = 4; i < 8; ++i)
      ASSERT_EQ(h_y[i], 0.0);

    delete[] h_y;
  }
}

TEST_F(VectorTest, ResizeWrapperShrink) {
  // Test that calling resize() with a smaller vector triggers shrink logic
  int large_bs = 8;
  int small_bs = 4;

  Vector x = Vector(*comm, NUM_BLOCKS, large_bs, "col");
  x.init_vec_consecutive();

  // 2. Test "In-Place" Resize (passing pre-allocated vector)
  Vector y = Vector(*comm, NUM_BLOCKS, small_bs, "col");
  x.resize(y);

  if (x.on_grid()) {
    double *h_x = new double[(size_t)x.get_num_blocks() * large_bs];
    gpuErrchk(cudaMemcpy(h_x, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * large_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    double *h_y = new double[(size_t)y.get_num_blocks() * small_bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * small_bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    // Data should match exactly for the first small_bs elements
    for (int i = 0; i < NUM_BLOCKS * small_bs; ++i) {
      // We have to map linear index i back to block structure to verify against
      // X correctly, but since shrink is linear truncation of blocks, and we
      // use consecutive initialization... Block 0: x[0..3] == y[0..3] Block 1:
      // x[8..11] == y[4..7]  <-- The indices shift!

      int b = i / small_bs;
      int offset = i % small_bs;

      size_t idx_x = (size_t)b * large_bs + offset;
      ASSERT_EQ(h_y[i], h_x[idx_x]);
    }

    delete[] h_x;
    delete[] h_y;
  }
}

TEST_F(VectorTest, ResizeWrapperCopy) {
  // Test that calling resize() with SAME size triggers copy
  int bs = 4;
  Vector x = Vector(*comm, NUM_BLOCKS, bs, "col");
  x.init_vec_consecutive();

  Vector y = Vector(*comm, NUM_BLOCKS, bs, "col");
  y.init_vec_zeros();

  // Resize into y (sizes match, so it should copy)
  x.resize(y);

  if (x.on_grid()) {
    double *h_x = new double[(size_t)x.get_num_blocks() * bs];
    gpuErrchk(cudaMemcpy(h_x, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    double *h_y = new double[(size_t)y.get_num_blocks() * bs];
    gpuErrchk(cudaMemcpy(h_y, y.get_d_vec(),
                         (size_t)y.get_num_blocks() * bs * sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (int i = 0; i < NUM_BLOCKS * bs; ++i) {
      ASSERT_EQ(h_x[i], h_y[i]);
    }
    delete[] h_x;
    delete[] h_y;
  }
}

//============================================================================//
//                     VECTOR ELEMENT-WISE MATH TESTS                         //
//============================================================================//

TEST_F(VectorTest, ElementwiseMultiplyMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(2.0); // x is all 2.0
  y.scale(3.0); // y is all 3.0

  // Explicit Method Return-by-Value
  Vector z = x.elementwise_multiply(y);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 6.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMultiplyInplaceMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(4.0);
  y.scale(5.0);

  // Explicit In-place Method
  x.elementwise_multiply_inplace(y);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 20.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseDivideMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(10.0);
  y.scale(2.0);

  // Explicit Method Return-by-Value
  Vector z = x.elementwise_divide(y);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 5.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseDivideInplaceMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(12.0);
  y.scale(3.0);

  // Explicit In-place Method
  x.elementwise_divide_inplace(y);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 4.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMultiplyOperator) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(2.0);
  y.scale(7.0);

  // Test operator*
  Vector z = x * y;

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 14.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseDivideOperator) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(15.0);
  y.scale(3.0);

  // Test operator/
  Vector z = x / y;

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 5.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMultiplyEqualOperator) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(8.0);
  y.scale(2.0);

  // Test operator*=
  x *= y;

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 16.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseDivideEqualOperator) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(20.0);
  y.scale(4.0);

  // Test operator/=
  x /= y;

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 5.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseInverseMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(5.0); // x is all 5.0

  // Explicit out-of-place method
  Vector z = x.elementwise_inverse();

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 0.2); // 1.0 / 5.0
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseInverseInplaceMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(8.0); // x is all 8.0

  // Explicit in-place method
  x.elementwise_inverse_inplace();

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 0.125); // 1.0 / 8.0
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseInverseOperator) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(10.0); // x is all 10.0

  // Test the friend operator (1.0 / Vector)
  Vector z = 1.0 / x;

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 0.1); // 1.0 / 10.0
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseCombinedFormulas) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();

  x.scale(2.0); // x is all 2.0
  y.scale(4.0); // y is all 4.0

  // Test 1: Temporary on the Right -> y * (1.0 / x)
  // Evaluates to: 4.0 * (1.0 / 2.0) = 2.0
  Vector z1 = y * (1.0 / x);

  // Test 2: Temporary on both sides -> (1.0 / x) * (1.0 / y)
  // Evaluates to: (1.0 / 2.0) * (1.0 / 4.0) = 0.125
  Vector z2 = (1.0 / x) * (1.0 / y);

  // Test 3: Temporary inside friend -> 1.0 / (x * y)
  // Evaluates to: 1.0 / (2.0 * 4.0) = 0.125
  Vector z3 = 1.0 / (x * y);

  if (z1.on_grid()) {
    double *h_vec1 =
        new double[(size_t)z1.get_num_blocks() * z1.get_block_size()];
    double *h_vec2 =
        new double[(size_t)z2.get_num_blocks() * z2.get_block_size()];
    double *h_vec3 =
        new double[(size_t)z3.get_num_blocks() * z3.get_block_size()];

    size_t bytes =
        (size_t)z1.get_num_blocks() * z1.get_block_size() * sizeof(double);

    gpuErrchk(
        cudaMemcpy(h_vec1, z1.get_d_vec(), bytes, cudaMemcpyDeviceToHost));
    gpuErrchk(
        cudaMemcpy(h_vec2, z2.get_d_vec(), bytes, cudaMemcpyDeviceToHost));
    gpuErrchk(
        cudaMemcpy(h_vec3, z3.get_d_vec(), bytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z1.get_num_blocks() * z1.get_block_size();
         i++) {
      ASSERT_EQ(h_vec1[i], 2.0);
      ASSERT_EQ(h_vec2[i], 0.125);
      ASSERT_EQ(h_vec3[i], 0.125);
    }
    delete[] h_vec1;
    delete[] h_vec2;
    delete[] h_vec3;
  }
}

TEST_F(VectorTest, ElementwisePowMethodFractional) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(16.0); // x is all 16.0

  // Explicit out-of-place method: square root
  Vector z = x.pow(0.5);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 4.0); // 16.0 ^ 0.5 = 4.0
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwisePowMethodNegative) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(10.0); // x is all 10.0

  // Explicit out-of-place method: inverse
  Vector z = x.pow(-1.0);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 0.1); // 10.0 ^ -1.0 = 0.1
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwisePowInplaceMethodVarious) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  // Part 1: Cube
  x.init_vec_ones();
  x.scale(5.0); // x is all 5.0
  x.pow_inplace(3.0);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 125.0); // 5.0 ^ 3.0 = 125.0
    }
    delete[] h_vec;
  }

  // Part 2: Negative Fractional (-0.5) applied to the 125.0
  // 125.0 ^ (-1/3) = 1/5 = 0.2
  x.pow_inplace(-1.0 / 3.0);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      // Because -1/3 is a floating point representation, use ASSERT_NEAR for
      // tolerance
      ASSERT_NEAR(h_vec[i], 0.2, 1e-12);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarAddMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(2.0); // x is all 2.0

  // Explicit out-of-place method
  Vector z = x.add_scalar(5.0);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 7.0); // 2.0 + 5.0
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarAddInplaceMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(10.0); // x is all 10.0

  // Explicit in-place method with negative number (subtraction)
  x.add_scalar_inplace(-4.0);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 6.0); // 10.0 - 4.0
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ScalarOperators) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones(); // x is all 1.0

  // Test 1: Vector + scalar
  Vector z1 = x + 3.0; // Expected: 4.0

  // Test 2: scalar + Vector
  Vector z2 = 5.0 + x; // Expected: 6.0

  // Test 3: Vector - scalar
  Vector z3 = x - 0.5; // Expected: 0.5

  // Test 4: scalar - Vector
  Vector z4 = 10.0 - x; // Expected: 9.0

  // Test 5: Vector += scalar
  x += 7.0; // x is now 8.0

  if (z1.on_grid()) {
    size_t elements = (size_t)x.get_num_blocks() * x.get_block_size();
    size_t bytes = elements * sizeof(double);

    double *h_z1 = new double[elements];
    double *h_z2 = new double[elements];
    double *h_z3 = new double[elements];
    double *h_z4 = new double[elements];
    double *h_x = new double[elements];

    gpuErrchk(cudaMemcpy(h_z1, z1.get_d_vec(), bytes, cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_z2, z2.get_d_vec(), bytes, cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_z3, z3.get_d_vec(), bytes, cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_z4, z4.get_d_vec(), bytes, cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_x, x.get_d_vec(), bytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < elements; i++) {
      ASSERT_EQ(h_z1[i], 4.0);
      ASSERT_EQ(h_z2[i], 6.0);
      ASSERT_EQ(h_z3[i], 0.5);
      ASSERT_EQ(h_z4[i], 9.0);
      ASSERT_EQ(h_x[i], 8.0);
    }

    delete[] h_z1;
    delete[] h_z2;
    delete[] h_z3;
    delete[] h_z4;
    delete[] h_x;
  }
}

TEST_F(VectorTest, ElementwiseMultiplyAddMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector z = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  z.init_vec_ones();

  x.scale(4.0);  // x is 4.0
  y.scale(5.0);  // y is 5.0
  z.scale(10.0); // z is 10.0

  // Explicit out-of-place method: x * y + z = 4*5 + 10 = 30
  Vector res = x.elementwise_multiply_add(y, z);

  if (res.on_grid()) {
    double *h_vec =
        new double[(size_t)res.get_num_blocks() * res.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, res.get_d_vec(),
                         (size_t)res.get_num_blocks() * res.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)res.get_num_blocks() * res.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 30.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMultiplyAddInplaceMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector z = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  z.init_vec_ones();

  x.scale(2.0); // x is 2.0
  y.scale(6.0); // y is 6.0
  z.scale(8.0); // z is 8.0

  // Explicit in-place method: x = x * y + z = 2*6 + 8 = 20
  x.elementwise_multiply_add_inplace(y, z);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 20.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseSignMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(-3.0);

  Vector z = x.elementwise_sign();

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], -1.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseAbsMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(-4.0);

  Vector z = x.elementwise_abs();

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 4.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMaxScalarMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(-2.0);

  Vector z = x.max_scalar(0.0);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 0.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMaxVectorMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(2.0);
  y.scale(5.0);

  Vector z = x.elementwise_max(y);

  if (z.on_grid()) {
    double *h_vec = new double[(size_t)z.get_num_blocks() * z.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, z.get_d_vec(),
                         (size_t)z.get_num_blocks() * z.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)z.get_num_blocks() * z.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 5.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, ElementwiseMinInplaceMethod) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  Vector y = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");

  x.init_vec_ones();
  y.init_vec_ones();
  x.scale(7.0);
  y.scale(3.0);

  x.elementwise_min_inplace(y);

  if (x.on_grid()) {
    double *h_vec = new double[(size_t)x.get_num_blocks() * x.get_block_size()];
    gpuErrchk(cudaMemcpy(h_vec, x.get_d_vec(),
                         (size_t)x.get_num_blocks() * x.get_block_size() *
                             sizeof(double),
                         cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < (size_t)x.get_num_blocks() * x.get_block_size();
         i++) {
      ASSERT_EQ(h_vec[i], 3.0);
    }
    delete[] h_vec;
  }
}

TEST_F(VectorTest, GlobalMaxMin) {
  Vector x = Vector(*comm, NUM_BLOCKS, BLOCK_SIZE, "col");
  x.init_vec_ones();
  x.scale(2.0);

  double gmax = x.global_max();
  double gmin = x.global_min();

  if (comm->get_world_rank() == 0) {
    ASSERT_EQ(gmax, 2.0);
    ASSERT_EQ(gmin, 2.0);
  }
}

int main(int argc, char **argv) {
  // Filter out Google Test arguments
  ::testing::InitGoogleTest(&argc, argv);

  // Initialize MPI
  MPI_Init(&argc, &argv);

  // Add object that will finalize MPI on exit; Google Test owns this pointer
  ::testing::AddGlobalTestEnvironment(new GTestMPIListener::MPIEnvironment);

  // Get the event listener list.
  ::testing::TestEventListeners &listeners =
      ::testing::UnitTest::GetInstance()->listeners();

  // Remove default listener: the default printer and the default XML printer
  ::testing::TestEventListener *l =
      listeners.Release(listeners.default_result_printer());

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
