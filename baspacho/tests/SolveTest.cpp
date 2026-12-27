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
  static constexpr float value2 = 4e-5;
};

template <typename T>
void testSolveL(OpsPtr&& ops, int nRHS = 1) {
  vector<set<int64_t>> colBlocks{{0, 3, 5}, {1}, {2, 4}, {3}, {4}, {5}};
  SparseStructure ss = columnsToCscStruct(colBlocks).transpose().addFullEliminationFill();
  vector<int64_t> spanStart{0, 2, 5, 7, 10, 12, 15};
  vector<int64_t> lumpToSpan{0, 2, 4, 6};
  SparseStructure groupedSs = columnsToCscStruct(joinColums(csrStructToColumns(ss), lumpToSpan));
  CoalescedBlockMatrixSkel skel(spanStart, lumpToSpan, groupedSs.ptrs, groupedSs.inds);
  int64_t order = skel.order();

  vector<T> data(skel.dataSize());
  iota(data.begin(), data.end(), 13);
  skel.damp(data, T(5), T(50));

  vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37);
  vector<T> rhsVerif(order * nRHS);
  Matrix<T> verifyMat = skel.densify(data);
  Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) =
      verifyMat.template triangularView<Eigen::Lower>().solve(
          Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS));

  Solver solver(std::move(skel), {}, {}, std::move(ops));
  solver.solveL(data.data(), rhsData.data(), order, nRHS);

  ASSERT_NEAR((Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) -
               Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS))
                  .norm(),
              0, Epsilon<T>::value);
}

TEST(Solve, SolveL_Blas_double) { testSolveL<double>(fastOps(), 5); }

TEST(Solve, SolveL_Ref_double) { testSolveL<double>(simpleOps(), 5); }

TEST(Solve, SolveL_Blas_float) { testSolveL<float>(fastOps(), 5); }

TEST(Solve, SolveL_Ref_float) { testSolveL<float>(simpleOps(), 5); }

template <typename T>
void testSolveLt(OpsPtr&& ops, int nRHS = 1) {
  vector<set<int64_t>> colBlocks{{0, 3, 5}, {1}, {2, 4}, {3}, {4}, {5}};
  SparseStructure ss = columnsToCscStruct(colBlocks).transpose().addFullEliminationFill();
  vector<int64_t> spanStart{0, 2, 5, 7, 10, 12, 15};
  vector<int64_t> lumpToSpan{0, 2, 4, 6};
  SparseStructure groupedSs = columnsToCscStruct(joinColums(csrStructToColumns(ss), lumpToSpan));
  CoalescedBlockMatrixSkel skel(spanStart, lumpToSpan, groupedSs.ptrs, groupedSs.inds);
  int64_t order = skel.order();

  vector<T> data(skel.dataSize());
  iota(data.begin(), data.end(), 13);
  skel.damp(data, T(5), T(50));

  vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37);
  vector<T> rhsVerif(order * nRHS);
  Matrix<T> verifyMat = skel.densify(data);
  Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) =
      verifyMat.template triangularView<Eigen::Lower>().adjoint().solve(
          Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS));

  Solver solver(std::move(skel), {}, {}, std::move(ops));
  solver.solveLt(data.data(), rhsData.data(), order, nRHS);

  ASSERT_NEAR((Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) -
               Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS))
                  .norm(),
              0, Epsilon<T>::value);
}

TEST(Solve, SolveLt_Blas_double) { testSolveLt<double>(fastOps(), 5); }

TEST(Solve, SolveLt_Ref_double) { testSolveLt<double>(simpleOps(), 5); }

TEST(Solve, SolveLt_Blas_float) { testSolveLt<float>(fastOps(), 5); }

TEST(Solve, SolveLt_Ref_float) { testSolveLt<float>(simpleOps(), 5); }

template <typename T>
void testSolveLt_SparseElimAndFactor_Many(const std::function<OpsPtr()>& genOps, int nRHS) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.03, 57 + i);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();

    vector<int64_t> permutation = ss.fillReducingPermutation();
    vector<int64_t> invPerm = inversePermutation(permutation);
    SparseStructure sortedSs = ss;

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47 + i);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ true);
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    int64_t order = factorSkel.order();
    vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37 + i);
    vector<T> rhsVerif(order * nRHS);
    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) =
        verifyMat.template triangularView<Eigen::Lower>().adjoint().solve(
            Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS));

    ASSERT_GE(et.sparseElimRanges.size(), 2);
    Solver solver(std::move(factorSkel), std::move(et.sparseElimRanges), {}, genOps());
    solver.solveLt(data.data(), rhsData.data(), order, nRHS);

    ASSERT_NEAR((Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) -
                 Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS))
                    .norm(),
                0, Epsilon<T>::value);
  }
}

TEST(Solve, SolveLt_SparseElimAndFactor_Many_Blas_double) {
  testSolveLt_SparseElimAndFactor_Many<double>([] { return fastOps(); }, 5);
}

TEST(Solve, SolveLt_SparseElimAndFactor_Many_Ref_double) {
  testSolveLt_SparseElimAndFactor_Many<double>([] { return simpleOps(); }, 5);
}

TEST(Solve, SolveLt_SparseElimAndFactor_Many_Blas_float) {
  testSolveLt_SparseElimAndFactor_Many<float>([] { return fastOps(); }, 5);
}

TEST(Solve, SolveLt_SparseElimAndFactor_Many_Ref_float) {
  testSolveLt_SparseElimAndFactor_Many<float>([] { return simpleOps(); }, 5);
}

template <typename T>
void testSolveL_SparseElimAndFactor_Many(const std::function<OpsPtr()>& genOps, int nRHS) {
  for (int i = 0; i < 20; i++) {
    auto colBlocks = randomCols(115, 0.03, 57 + i);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 60);
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();

    vector<int64_t> permutation = ss.fillReducingPermutation();
    vector<int64_t> invPerm = inversePermutation(permutation);
    SparseStructure sortedSs = ss;

    vector<int64_t> paramSize = randomVec(sortedSs.ptrs.size() - 1, 2, 5, 47 + i);
    EliminationTree et(paramSize, sortedSs);
    et.buildTree();
    et.processTree(/* compute sparse elim ranges = */ true);
    et.computeAggregateStruct();

    CoalescedBlockMatrixSkel factorSkel(et.computeSpanStart(), et.lumpToSpan, et.colStart,
                                        et.rowParam);

    vector<T> data = randomData<T>(factorSkel.dataSize(), -1.0, 1.0, 9 + i);
    factorSkel.damp(data, T(0.0), T(factorSkel.order() * 1.5));

    int64_t order = factorSkel.order();
    vector<T> rhsData = randomData<T>(order * nRHS, -1.0, 1.0, 37 + i);
    vector<T> rhsVerif(order * nRHS);
    Matrix<T> verifyMat = factorSkel.densify(data);
    Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) =
        verifyMat.template triangularView<Eigen::Lower>().solve(
            Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS));

    ASSERT_GE(et.sparseElimRanges.size(), 2);
    Solver solver(std::move(factorSkel), std::move(et.sparseElimRanges), {}, genOps());
    solver.solveL(data.data(), rhsData.data(), order, nRHS);

    ASSERT_NEAR((Eigen::Map<Matrix<T>>(rhsVerif.data(), order, nRHS) -
                 Eigen::Map<Matrix<T>>(rhsData.data(), order, nRHS))
                    .norm(),
                0, Epsilon<T>::value);
  }
}

TEST(Solve, SolveL_SparseElimAndFactor_Many_Blas_double) {
  testSolveL_SparseElimAndFactor_Many<double>([] { return fastOps(); }, 5);
}

TEST(Solve, SolveL_SparseElimAndFactor_Many_Ref_double) {
  testSolveL_SparseElimAndFactor_Many<double>([] { return simpleOps(); }, 5);
}

TEST(Solve, SolveL_SparseElimAndFactor_Many_Blas_float) {
  testSolveL_SparseElimAndFactor_Many<float>([] { return fastOps(); }, 5);
}

TEST(Solve, SolveL_SparseElimAndFactor_Many_Ref_float) {
  testSolveL_SparseElimAndFactor_Many<float>([] { return simpleOps(); }, 5);
}

template <typename T>
void testSolveEdgeCases(const std::function<OpsPtr()>& genOps) {
  // Sparse elim + supernodal with mixed small/large spans, multiple nRHS, non-unit stride
  {
    auto colBlocks = randomCols(120, 0.04, 91);
    colBlocks = makeIndependentElimSet(colBlocks, 0, 55);
    SparseStructure ss = columnsToCscStruct(colBlocks).transpose();
    vector<int64_t> paramSize(120);
    const int64_t sizes[] = {1, 2, 3, 4, 6, 16, 18, 34};
    for (int64_t i = 0; i < 120; i++) {
      paramSize[i] = sizes[i % 8];
    }

    auto baseSolver = createSolver(
        {.findSparseEliminationRanges = false, .numThreads = 1, .backend = BackendFast}, paramSize,
        ss, {0, 55});
    CoalescedBlockMatrixSkel skelCopy = baseSolver->skel();
    std::vector<int64_t> elimRanges = baseSolver->sparseEliminationRanges();

    vector<T> data = randomData<T>(skelCopy.dataSize(), -1.0, 1.0, 88);
    skelCopy.damp(data, T(0.0), T(skelCopy.order() * 2.5));
    Matrix<T> origMat = skelCopy.densify(data, /* fillUpperHalf = */ true);

    Solver solver(std::move(skelCopy), std::move(elimRanges), {}, genOps());
    int64_t order = solver.order();

    // Test addMvFrom (exercises symm + gemv + gemvT + assembleVec + assembleVecT)
    for (int nRHS : {1, 4, 10}) {
      int64_t stride = order + 7;
      vector<T> inData = randomData<T>(stride * nRHS, -1.0, 1.0, 100 + nRHS);
      vector<T> outData = randomData<T>(stride * nRHS, -1.0, 1.0, 200 + nRHS);
      vector<T> refOutData = outData;
      T alpha(2.25);
      for (int c = 0; c < nRHS; c++) {
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(refOutData.data() + c * stride, order) +=
            alpha * origMat *
            Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>(inData.data() + c * stride,
                                                                  order);
      }
      solver.addMvFrom(data.data(), 0, inData.data(), stride, outData.data(), stride, nRHS, alpha);
      for (int c = 0; c < nRHS; c++) {
        auto got =
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(outData.data() + c * stride, order);
        auto ref =
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(refOutData.data() + c * stride, order);
        ASSERT_NEAR((got - ref).norm() / ref.norm(), 0, Epsilon<T>::value2);
      }
    }

    // Factor and test full solve across nRHS = {1, 2, 4, 10} and non-unit stride
    solver.factor(data.data());
    Eigen::LLT<Matrix<T>> llt(origMat);

    for (int nRHS : {1, 2, 4, 10}) {
      int64_t stride = order + 5;
      vector<T> rhsBuf = randomData<T>(stride * nRHS, -1.0, 1.0, 300 + nRHS);
      vector<T> origRhs = rhsBuf;
      solver.solve(data.data(), rhsBuf.data(), stride, nRHS);
      for (int c = 0; c < nRHS; c++) {
        auto got =
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(rhsBuf.data() + c * stride, order);
        auto b = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>(origRhs.data() + c * stride,
                                                                       order);
        Eigen::Matrix<T, Eigen::Dynamic, 1> ref = llt.solve(b);
        ASSERT_NEAR((got - ref).norm() / ref.norm(), 0, Epsilon<T>::value2);
      }
    }
  }

  // Fragmented ops (AddFillNone, nRHS=1) covering small (1,3,6) and large (18) spans
  {
    auto colBlocks = randomCols(80, 0.06, 42);
    SparseStructure ss = columnsToCscStruct(colBlocks);
    vector<int64_t> paramSize(80);
    const int64_t sizes[] = {1, 2, 3, 6, 18};
    for (int64_t i = 0; i < 80; i++) {
      paramSize[i] = sizes[i % 5];
    }
    vector<int64_t> spanStart = paramSize;
    spanStart.push_back(0);
    cumSumVec(spanStart);
    vector<int64_t> lumpToSpan(81);
    std::iota(lumpToSpan.begin(), lumpToSpan.end(), 0);
    CoalescedBlockMatrixSkel skel(spanStart, lumpToSpan, ss.ptrs, ss.inds);

    vector<T> data = randomData<T>(skel.dataSize(), -1.0, 1.0, 55);
    skel.damp(data, T(0.0), T(skel.order() * 2.0));
    Matrix<T> denseL = skel.densify(data, false);
    Matrix<T> denseSym = skel.densify(data, true);
    int64_t order = skel.order();

    Solver solver(std::move(skel), {}, {}, genOps());

    using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    vector<T> x = randomData<T>(order, -1.0, 1.0, 56);
    vector<T> y = randomData<T>(order, -1.0, 1.0, 57);
    vector<T> yRef = y;
    T alpha(1.75);
    Eigen::Map<Vec>(yRef.data(), order) +=
        alpha * denseSym * Eigen::Map<const Vec>(x.data(), order);
    solver.addMvFrom(data.data(), 0, x.data(), order, y.data(), order, 1, alpha);
    ASSERT_NEAR((Eigen::Map<Vec>(y.data(), order) - Eigen::Map<Vec>(yRef.data(), order)).norm() /
                    Eigen::Map<Vec>(yRef.data(), order).norm(),
                0, Epsilon<T>::value2);

    vector<T> vL = x;
    Vec vLRef = denseL.template triangularView<Eigen::Lower>().solve(
        Eigen::Map<const Vec>(x.data(), order));
    solver.solveL(data.data(), vL.data(), order, 1);
    ASSERT_NEAR((Eigen::Map<Vec>(vL.data(), order) - vLRef).norm() / vLRef.norm(), 0,
                Epsilon<T>::value2);

    vector<T> vLt = x;
    Vec vLtRef = denseL.template triangularView<Eigen::Lower>().adjoint().solve(
        Eigen::Map<const Vec>(x.data(), order));
    solver.solveLt(data.data(), vLt.data(), order, 1);
    ASSERT_NEAR((Eigen::Map<Vec>(vLt.data(), order) - vLtRef).norm() / vLtRef.norm(), 0,
                Epsilon<T>::value2);
  }
}

TEST(Solve, EdgeCases_Blas1T_double) {
  testSolveEdgeCases<double>([] { return fastOps(1); });
}

TEST(Solve, EdgeCases_Blas4T_double) {
  testSolveEdgeCases<double>([] { return fastOps(4); });
}

TEST(Solve, EdgeCases_Blas1T_float) {
  testSolveEdgeCases<float>([] { return fastOps(1); });
}

TEST(Solve, EdgeCases_Ref_double) {
  testSolveEdgeCases<double>([] { return simpleOps(); });
}
