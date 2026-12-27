/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include "baspacho/baspacho/CoalescedBlockMatrix.h"
#include "baspacho/baspacho/EliminationTree.h"
#include "baspacho/baspacho/Solver.h"
#include "baspacho/baspacho/SparseStructure.h"
#include "baspacho/baspacho/Utils.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;
using namespace ::testing;

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

template <typename T>
struct Epsilon;
template <>
struct Epsilon<double> {
  static constexpr double value = 1e-10;
  static constexpr double value2 = 1e-8;
};
template <>
struct Epsilon<float> {
  static constexpr float value = 1e-5;
  static constexpr float value2 = 5e-5;
};

template <typename T>
void testCoalescedFactor(OpsPtr&& ops) {
  vector<set<int64_t>> colBlocks{{0, 3, 5}, {1}, {2, 4}, {3}, {4}, {5}};
  SparseStructure ss = columnsToCscStruct(colBlocks).transpose().addFullEliminationFill();
  vector<int64_t> spanStart{0, 2, 5, 7, 10, 12, 15};
  vector<int64_t> lumpToSpan{0, 2, 4, 6};
  SparseStructure groupedSs = columnsToCscStruct(joinColums(csrStructToColumns(ss), lumpToSpan));
  CoalescedBlockMatrixSkel factorSkel(spanStart, lumpToSpan, groupedSs.ptrs, groupedSs.inds);

  vector<T> data(factorSkel.dataSize());
  iota(data.begin(), data.end(), 13);
  factorSkel.damp(data, T(5), T(50));

  Matrix<T> verifyMat = factorSkel.densify(data);
  Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

  Solver solver(std::move(factorSkel), {}, {}, std::move(ops));
  solver.factor(data.data());
  Matrix<T> computedMat = solver.skel().densify(data);

  ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
              0, Epsilon<T>::value);
}

TEST(Factor, CoalescedFactor_Blas_double) { testCoalescedFactor<double>(fastOps()); }

TEST(Factor, CoalescedFactor_Ref_double) { testCoalescedFactor<double>(simpleOps()); }

TEST(Factor, CoalescedFactor_Blas_float) { testCoalescedFactor<float>(fastOps()); }

TEST(Factor, CoalescedFactor_Ref_float) { testCoalescedFactor<float>(simpleOps()); }

template <typename T>
void testCoalescedFactor_Many(const std::function<OpsPtr()>& genOps) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.037, 57 + i);
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();

    vector<int64_t> permutation = ss.fillReducingPermutation();
    vector<int64_t> invPerm = inversePermutation(permutation);
    SparseStructure sortedSs = ss.symmetricPermutation(invPerm, false);

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ false);
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    Solver solver(std::move(factorSkel), {}, {}, genOps());
    solver.factor(data.data());
    Matrix<T> computedMat = solver.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
                0, Epsilon<T>::value2);
  }
}

TEST(Factor, CoalescedFactor_Many_Blas_double) {
  testCoalescedFactor_Many<double>([] { return fastOps(); });
}

TEST(Factor, CoalescedFactor_Many_Ref_double) {
  testCoalescedFactor_Many<double>([] { return simpleOps(); });
}

TEST(Factor, CoalescedFactor_Many_Blas_float) {
  testCoalescedFactor_Many<float>([] { return fastOps(); });
}

TEST(Factor, CoalescedFactor_Many_Ref_float) {
  testCoalescedFactor_Many<float>([] { return simpleOps(); });
}

// this value must match the value in EliminationTree.cpp - so that the no-cross
// barriers are placed without preventing the sparse elimination from happening
static constexpr int64_t minNumSparseElimNodes = 50;

template <typename T>
void testSparseElim_Many(const std::function<OpsPtr()>& genOps) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.03, 57 + i);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    SparseStructure sortedSs = columnsToCscStruct(colBlocks).transpose();

    // test no-cross barrier - make sure the elim set is still present
    int64_t nocross = (7 * i) % (110 - minNumSparseElimNodes) + minNumSparseElimNodes + 1;

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ true, {nocross});
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);
    ASSERT_EQ(factorSkel.spanOffsetInLump[nocross], 0);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    ASSERT_GE(et.sparseElimRanges.size(), 2);
    int64_t largestIndep = et.sparseElimRanges[1];
    Solver solver(std::move(factorSkel), std::move(et.sparseElimRanges), {}, genOps());
    NumericCtxPtr<T> numCtx = solver.internalSymbolicContext().createNumericCtx<T>(0, nullptr);
    numCtx->doElimination(solver.internalGetElimCtx(0), data.data(), 0, largestIndep);
    Matrix<T> computedMat = solver.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>())
                    .leftCols(largestIndep)
                    .norm(),
                0, Epsilon<T>::value);
  }
}

TEST(Factor, SparseElim_Many_Blas_double) {
  testSparseElim_Many<double>([] { return fastOps(); });
}

TEST(Factor, SparseElim_Many_Ref_double) {
  testSparseElim_Many<double>([] { return simpleOps(); });
}

TEST(Factor, SparseElim_Many_Blas_float) {
  testSparseElim_Many<float>([] { return fastOps(); });
}

TEST(Factor, SparseElim_Many_Ref_float) {
  testSparseElim_Many<float>([] { return simpleOps(); });
}

template <typename T>
void testSparseElimAndFactor_Many(const std::function<OpsPtr()>& genOps) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.03, 57 + i);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    SparseStructure sortedSs = columnsToCscStruct(colBlocks).transpose();

    // test no-cross barrier - make sure the elim set is still present
    int64_t nocross = (7 * i) % (110 - minNumSparseElimNodes) + minNumSparseElimNodes + 1;

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ true, {nocross});
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);
    ASSERT_EQ(factorSkel.spanOffsetInLump[nocross], 0);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    ASSERT_GE(et.sparseElimRanges.size(), 2);
    Solver solver(std::move(factorSkel), std::move(et.sparseElimRanges), {}, genOps());
    solver.factor(data.data());
    Matrix<T> computedMat = solver.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
                0, Epsilon<T>::value2);
  }
}

TEST(Factor, SparseElimAndFactor_Many_Blas_double) {
  testSparseElimAndFactor_Many<double>([] { return fastOps(); });
}

TEST(Factor, SparseElimAndFactor_Many_Ref_double) {
  testSparseElimAndFactor_Many<double>([] { return simpleOps(); });
}

TEST(Factor, SparseElimAndFactor_Many_Blas_float) {
  testSparseElimAndFactor_Many<float>([] { return fastOps(); });
}

TEST(Factor, SparseElimAndFactor_Many_Ref_float) {
  testSparseElimAndFactor_Many<float>([] { return simpleOps(); });
}

template <typename T>
void testVerySparseElimAndLargeBlocks(const std::function<OpsPtr()>& genOps) {
  // Very sparse Schur set triggering eliminateVerySparseRowChain (colLump.size() <= 3 * numRows)
  {
    int64_t numSchur = 120;
    int64_t numBase = 60;
    vector<set<int64_t>> colBlocks(numSchur + numBase);
    for (int64_t i = 0; i < numSchur + numBase; i++) {
      colBlocks[i].insert(i);
    }
    for (int64_t i = 0; i < numSchur; i++) {
      // Connect each Schur node to 1 or 2 base nodes so average degree <= 3
      colBlocks[i].insert(numSchur + (i % numBase));
      if (i % 3 == 0) {
        colBlocks[i].insert(numSchur + ((i + 7) % numBase));
      }
    }
    for (int64_t i = 0; i < numBase - 1; i++) {
      colBlocks[numSchur + i].insert(numSchur + i + 1);
      if (i + 5 < numBase) {
        colBlocks[numSchur + i].insert(numSchur + i + 5);
      }
    }
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();
    vector<int64_t> paramSize(numSchur + numBase);
    const int64_t sizes[] = {1, 2, 3, 4, 5, 6, 7};
    for (int64_t i = 0; i < numSchur + numBase; i++) {
      paramSize[i] = sizes[i % 7];
    }

    auto solver =
        createSolver({.findSparseEliminationRanges = true, .numThreads = 1, .backend = BackendFast},
                     paramSize, ss, {0, numSchur});
    // Also test with the requested Ops backend directly using the generated skeleton
    CoalescedBlockMatrixSkel skelCopy = solver->skel();
    std::vector<int64_t> elimRanges = solver->sparseEliminationRanges();
    ASSERT_GE(elimRanges.size(), 2);

    vector<T> data = randomData<T>(skelCopy.dataSize(), -1.0, 1.0, 123);
    skelCopy.damp(data, T(0.0), T(skelCopy.order() * 2.0));

    Matrix<T> verifyMat = skelCopy.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    Solver s(std::move(skelCopy), std::move(elimRanges), {}, genOps());
    s.factor(data.data());
    Matrix<T> computedMat = s.skel().densify(data);

    ASSERT_NEAR(Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm(),
                0, Epsilon<T>::value2);
  }

  // Mixed small and large block sizes (>16) plus wide supernode (>64 block cols in assemble)
  {
    auto colBlocks = randomCols(140, 0.08, 77);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 55);
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();
    vector<int64_t> paramSize(140);
    const int64_t sizes[] = {1, 2, 3, 4, 5, 6, 16, 19};
    for (int64_t i = 0; i < 140; i++) {
      paramSize[i] = sizes[i % 8];
    }

    auto baseSolver = createSolver(
        {.findSparseEliminationRanges = false, .numThreads = 1, .backend = BackendFast}, paramSize,
        ss, {0, 55});
    CoalescedBlockMatrixSkel skelCopy = baseSolver->skel();
    std::vector<int64_t> elimRanges = baseSolver->sparseEliminationRanges();

    vector<T> data = randomData<T>(skelCopy.dataSize(), -1.0, 1.0, 321);
    skelCopy.damp(data, T(0.0), T(skelCopy.order() * 2.5));

    Matrix<T> verifyMat = skelCopy.densify(data);
    Eigen::LLT<Eigen::Ref<Matrix<T>>> llt(verifyMat);

    Solver s(std::move(skelCopy), std::move(elimRanges), {}, genOps());
    s.factor(data.data());
    Matrix<T> computedMat = s.skel().densify(data);

    ASSERT_NEAR(
        Matrix<T>((verifyMat - computedMat).template triangularView<Eigen::Lower>()).norm() /
            Matrix<T>(verifyMat.template triangularView<Eigen::Lower>()).norm(),
        0, Epsilon<T>::value2);
  }
}

TEST(Factor, VerySparseAndEdgeBlockSizes_Blas1T_double) {
  testVerySparseElimAndLargeBlocks<double>([] { return fastOps(1); });
}

TEST(Factor, VerySparseAndEdgeBlockSizes_Blas4T_double) {
  testVerySparseElimAndLargeBlocks<double>([] { return fastOps(4); });
}

TEST(Factor, VerySparseAndEdgeBlockSizes_Blas1T_float) {
  testVerySparseElimAndLargeBlocks<float>([] { return fastOps(1); });
}

TEST(Factor, VerySparseAndEdgeBlockSizes_Ref_double) {
  testVerySparseElimAndLargeBlocks<double>([] { return simpleOps(); });
}
