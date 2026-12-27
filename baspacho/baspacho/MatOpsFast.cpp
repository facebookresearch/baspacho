/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <alloca.h>
#include <dispenso/parallel_for.h>
#include <chrono>
#include "baspacho/baspacho/DebugMacros.h"
#include "baspacho/baspacho/MatOpsCpuBase.h"
#include "baspacho/baspacho/Utils.h"

#ifdef BASPACHO_USE_BLAS
#ifdef BASPACHO_USE_MKL
#include "mkl.h"
#define BLAS_INT MKL_INT
#define BASPACHO_USE_TRSM_WORAROUND 0
#else
#include "baspacho/baspacho/BlasDefs.h"
#define BASPACHO_USE_TRSM_WORAROUND 1
#endif
#endif  // BASPACHO_USE_BLAS

namespace BaSpaCho {

using namespace std;
using hrc = chrono::high_resolution_clock;
using tdelta = chrono::duration<double>;

struct BlasSymbolicCtx : CpuBaseSymbolicCtx {
  BlasSymbolicCtx(const CoalescedBlockMatrixSkel& skel, int numThreads)
      : CpuBaseSymbolicCtx(skel),
        useThreads(numThreads > 1),
        threadPool(useThreads ? numThreads : 0) {}

  virtual NumericCtxBase* createNumericCtxForType(std::type_index tIdx, int64_t tempBufSize,
                                                  int batchSize) override;

  virtual SolveCtxBase* createSolveCtxForType(std::type_index tIdx, int nRHS,
                                              int batchSize) override;

  bool useThreads;
  mutable dispenso::ThreadPool threadPool;
};

// Blas ops aiming at high performance using BLAS/LAPACK
struct BlasOps : Ops {
  explicit BlasOps(int numThreads) : numThreads(numThreads) {}
  virtual SymbolicCtxPtr createSymbolicCtx(const CoalescedBlockMatrixSkel& skel,
                                           const std::vector<int64_t>& /* permutation */) override {
    // todo: use settings
    return SymbolicCtxPtr(new BlasSymbolicCtx(skel, numThreads));
  }
  int numThreads;
};

template <typename T>
struct BlasNumericCtx : CpuBaseNumericCtx<T> {
  BlasNumericCtx(const BlasSymbolicCtx& sym, int64_t bufSize, int64_t numSpans)
      : CpuBaseNumericCtx<T>(sym, bufSize, numSpans), sym(sym) {}

  virtual void pseudoFactorSpans(T* data, int64_t spanBegin, int64_t spanEnd) override {
    auto timer = sym.pseudoFactorStat.instance();
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t s = spanBegin; s < spanEnd; s++) {
        factorSpan(skel, data, s);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(spanBegin, spanEnd, 1L),
                             [&](int64_t sBegin, int64_t sEnd) {
                               for (int64_t s = sBegin; s < sEnd; s++) {
                                 factorSpan(skel, data, s);
                               }
                             });
    }
  }

  virtual void doElimination(const SymElimCtx& elimData, T* data, int64_t lumpsBegin,
                             int64_t lumpsEnd) override {
    const CpuBaseSymElimCtx* pElim = dynamic_cast<const CpuBaseSymElimCtx*>(&elimData);
    BASPACHO_CHECK_NOTNULL(pElim);
    const CpuBaseSymElimCtx& elim = *pElim;
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    auto timer = elim.elimStat.instance();

    if (!sym.useThreads) {
      for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
        factorLump(skel, data, l);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 5L),
                             [&](int64_t lBegin, int64_t lEnd) {
                               for (int64_t l = lBegin; l < lEnd; l++) {
                                 factorLump(skel, data, l);
                               }
                             });
    }

    int64_t numElimRows = elim.rowPtr.size() - 1;
    if (elim.colLump.size() > 3 * (elim.rowPtr.size() - 1)) {
      int64_t numSpans = skel.spanStart.size() - 1;
      if (!sym.useThreads) {
        if ((int64_t)spanToChainOffset.size() < numSpans) {
          spanToChainOffset.resize(numSpans);
        }
        int64_t lastTargetLump = -1;
        for (int64_t sRel = 0L; sRel < numElimRows; sRel++) {
          eliminateRowChain(elim, skel, data, sRel, spanToChainOffset, lastTargetLump);
        }
      } else {
        struct ElimContext {
          std::vector<int64_t> spanToChainOffset;
          int64_t lastTargetLump = -1;
          explicit ElimContext(int64_t numSpans) : spanToChainOffset(numSpans) {}
        };
        vector<ElimContext> contexts;
        dispenso::TaskSet taskSet(sym.threadPool);
        dispenso::parallel_for(
            taskSet, contexts, [=]() -> ElimContext { return ElimContext(numSpans); },
            dispenso::makeChunkedRange(0L, numElimRows, 5L),
            [&](ElimContext& ctx, int64_t sBegin, int64_t sEnd) {
              for (int64_t sRel = sBegin; sRel < sEnd; sRel++) {
                eliminateRowChain(elim, skel, data, sRel, ctx.spanToChainOffset,
                                  ctx.lastTargetLump);
              }
            });
      }
    } else {
      if (!sym.useThreads) {
        vector<T> reusableTmpBuf;
        for (int64_t sRel = 0L; sRel < numElimRows; sRel++) {
          eliminateVerySparseRowChain(elim, skel, data, sRel, reusableTmpBuf);
        }
      } else {
        dispenso::TaskSet taskSet(sym.threadPool);
        vector<vector<T>> contexts;
        dispenso::parallel_for(
            taskSet, contexts, [=]() -> vector<T> { return vector<T>(); },
            dispenso::makeChunkedRange(0L, numElimRows, 5L),
            [&](vector<T>& reusableTmpBuf, int64_t sBegin, int64_t sEnd) {
              for (int64_t sRel = sBegin; sRel < sEnd; sRel++) {
                eliminateVerySparseRowChain(elim, skel, data, sRel, reusableTmpBuf);
              }
            });
      }
    }
  }

#ifdef BASPACHO_USE_BLAS
  virtual void potrf(int64_t n, T* data, int64_t offA) override;

  virtual void trsm(int64_t n, int64_t k, T* data, int64_t offA, int64_t offB) override;

  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const T* data,
                            int64_t offset) override;
#endif  // BASPACHO_USE_BLAS

  virtual void prepareAssemble(int64_t targetLump) override {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    for (int64_t i = skel.chainColPtr[targetLump], iEnd = skel.chainColPtr[targetLump + 1];
         i < iEnd; i++) {
      spanToChainOffset[skel.chainRowSpan[i]] = skel.chainData[i];
    }
  }

  virtual void assemble(T* data, int64_t rectRowBegin,
                        int64_t dstStride,  //
                        int64_t srcColDataOffset, int64_t srcRectWidth, int64_t numBlockRows,
                        int64_t numBlockCols) override {
    auto timer = sym.asmblStat.instance(sizeof(T), numBlockRows, numBlockCols);
    if (numBlockRows <= 0 || numBlockCols <= 0) {
      return;
    }
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + srcColDataOffset;
    const int64_t* pToSpan = skel.chainRowSpan.data() + srcColDataOffset;
    const int64_t* pSpanToChainOffset = spanToChainOffset.data();
    const int64_t* pSpanOffsetInLump = skel.spanOffsetInLump.data();
    const T* matRectPtr = tempBuffer.data();

    AsmblColRun stackRuns[64];
    std::vector<AsmblColRun> heapRuns;
    AsmblColRun* colRuns = stackRuns;
    if (numBlockCols > 64) {
      heapRuns.resize(numBlockCols);
      colRuns = heapRuns.data();
    }
    int64_t numRuns = buildAssembleColRuns(chainRowsTillEnd, pToSpan, pSpanOffsetInLump,
                                           rectRowBegin, numBlockCols, colRuns);

    if (!sym.useThreads || numBlockRows < 8 || numBlockRows * srcRectWidth < 2048) {
      assembleRowRange(data, matRectPtr, rectRowBegin, dstStride, srcRectWidth, chainRowsTillEnd,
                       pToSpan, pSpanToChainOffset, colRuns, numRuns, numBlockCols, 0,
                       numBlockRows);
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(0L, numBlockRows, 8L),
                             [&](int64_t rFrom, int64_t rTo) {
                               assembleRowRange(data, matRectPtr, rectRowBegin, dstStride,
                                                srcRectWidth, chainRowsTillEnd, pToSpan,
                                                pSpanToChainOffset, colRuns, numRuns, numBlockCols,
                                                rFrom, rTo);
                             });
    }
  }

  using CpuBaseNumericCtx<T>::factorLump;
  using CpuBaseNumericCtx<T>::factorSpan;
  using CpuBaseNumericCtx<T>::eliminateRowChain;
  using CpuBaseNumericCtx<T>::eliminateVerySparseRowChain;
  using CpuBaseNumericCtx<T>::stridedMatSub;
  using CpuBaseNumericCtx<T>::buildAssembleColRuns;
  using CpuBaseNumericCtx<T>::assembleRowRange;

  using CpuBaseNumericCtx<T>::tempBuffer;
  using CpuBaseNumericCtx<T>::spanToChainOffset;

  const BlasSymbolicCtx& sym;
};

#ifdef BASPACHO_USE_BLAS
template <>
void BlasNumericCtx<double>::potrf(int64_t n, double* data, int64_t offA) {
  auto timer = sym.potrfStat.instance(sizeof(double), n);
  sym.potrfBiggestN = std::max(sym.potrfBiggestN, n);

  LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', n, data + offA, n);
}

template <>
void BlasNumericCtx<float>::potrf(int64_t n, float* data, int64_t offA) {
  auto timer = sym.potrfStat.instance(sizeof(float), n);
  sym.potrfBiggestN = std::max(sym.potrfBiggestN, n);

  LAPACKE_spotrf(LAPACK_COL_MAJOR, 'U', n, data + offA, n);
}

template <>
void BlasNumericCtx<double>::trsm(int64_t n, int64_t k, double* data, int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance(sizeof(double), n, k);

  // TSRM should be fast but appears very slow in OpenBLAS
  static constexpr bool slowTrsmWorkaround = BASPACHO_USE_TRSM_WORAROUND;
  if (slowTrsmWorkaround) {
    using MatCMajD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    // col-major's upper = (row-major's lower).transpose()
    Eigen::Map<const MatCMajD> matA(data + offA, n, n);
    if (!sym.useThreads || k <= 16) {
      Eigen::Map<MatRMaj<double>> matB(data + offB, k, n);
      matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(matB);
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(
          taskSet, dispenso::makeChunkedRange(0L, k, 16L), [&](int64_t k1, int64_t k2) {
            Eigen::Map<MatRMaj<double>> matB(data + offB + n * k1, k2 - k1, n);
            matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(
                matB);
          });
    }
    return;
  }

  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, k, 1.0,
              data + offA, n, data + offB, n);
}

template <>
void BlasNumericCtx<float>::trsm(int64_t n, int64_t k, float* data, int64_t offA, int64_t offB) {
  auto timer = sym.trsmStat.instance(sizeof(float), n, k);

  // TSRM should be fast but appears very slow in OpenBLAS
  static constexpr bool slowTrsmWorkaround = BASPACHO_USE_TRSM_WORAROUND;
  if (slowTrsmWorkaround) {
    using MatCMajD = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    // col-major's upper = (row-major's lower).transpose()
    Eigen::Map<const MatCMajD> matA(data + offA, n, n);
    if (!sym.useThreads || k <= 16) {
      Eigen::Map<MatRMaj<float>> matB(data + offB, k, n);
      matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(matB);
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(
          taskSet, dispenso::makeChunkedRange(0L, k, 16L), [&](int64_t k1, int64_t k2) {
            Eigen::Map<MatRMaj<float>> matB(data + offB + n * k1, k2 - k1, n);
            matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(
                matB);
          });
    }
    return;
  }

  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, k, 1.0,
              data + offA, n, data + offB, n);
}

template <>
void BlasNumericCtx<double>::saveSyrkGemm(int64_t m, int64_t n, int64_t k, const double* data,
                                          int64_t offset) {
  auto timer = sym.sygeStat.instance(sizeof(double), m, n, k);
  BASPACHO_CHECK_LE(m * n, (int64_t)tempBuffer.size());

  // in some cases it could be faster with syrk+gemm
  // as it saves some computation, not the case in practice
  bool doSyrk = (m == n) || (m + n + k > 150);
  bool doGemm = !(doSyrk && m == n);

  if (doSyrk) {
    cblas_dsyrk(CblasColMajor, CblasUpper, CblasConjTrans, m, k, 1.0, data + offset, k, 0.0,
                tempBuffer.data(), m);
    sym.syrkCalls++;
  }

  if (doGemm) {
    int64_t gemmStart = doSyrk ? m : 0;
    int64_t gemmInOffset = doSyrk ? m * k : 0;
    int64_t gemmOutOffset = doSyrk ? m * m : 0;
    cblas_dgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m, n - gemmStart, k, 1.0,
                data + offset, k, data + offset + gemmInOffset, k, 0.0,
                tempBuffer.data() + gemmOutOffset, m);
    sym.gemmCalls++;
  }
}

template <>
void BlasNumericCtx<float>::saveSyrkGemm(int64_t m, int64_t n, int64_t k, const float* data,
                                         int64_t offset) {
  auto timer = sym.sygeStat.instance(sizeof(float), m, n, k);
  BASPACHO_CHECK_LE(m * n, (int64_t)tempBuffer.size());

  // in some cases it could be faster with syrk+gemm
  // as it saves some computation, not the case in practice
  bool doSyrk = (m == n) || (m + n + k > 150);
  bool doGemm = !(doSyrk && m == n);

  if (doSyrk) {
    cblas_ssyrk(CblasColMajor, CblasUpper, CblasConjTrans, m, k, 1.0, data + offset, k, 0.0,
                tempBuffer.data(), m);
    sym.syrkCalls++;
  }

  if (doGemm) {
    int64_t gemmStart = doSyrk ? m : 0;
    int64_t gemmInOffset = doSyrk ? m * k : 0;
    int64_t gemmOutOffset = doSyrk ? m * m : 0;
    cblas_sgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m, n - gemmStart, k, 1.0,
                data + offset, k, data + offset + gemmInOffset, k, 0.0,
                tempBuffer.data() + gemmOutOffset, m);
    sym.gemmCalls++;
  }
}
#endif  // BASPACHO_USE_BLAS

using OuterStride = Eigen::OuterStride<>;
template <typename T>
using OuterStridedMatM =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>, 0, OuterStride>;
template <typename T>
using OuterStridedCMajMatM =
    Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0, OuterStride>;
template <typename T>
using OuterStridedCMajMatK =
    Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>, 0,
               OuterStride>;

template <typename T>
struct BlasSolveCtx : CpuBaseSolveCtx<T> {
  BlasSolveCtx(const BlasSymbolicCtx& sym, int nRHS) : CpuBaseSolveCtx<T>(sym, nRHS), sym(sym) {}
  virtual ~BlasSolveCtx() override {}

  virtual void sparseElimSolveL(const SymElimCtx& elimData, const T* data, int64_t lumpsBegin,
                                int64_t lumpsEnd, T* C, int64_t ldc) override {
    auto timer = sym.solveSparseLStat.instance();
    const CpuBaseSymElimCtx* pElim = dynamic_cast<const CpuBaseSymElimCtx*>(&elimData);
    BASPACHO_CHECK_NOTNULL(pElim);
    const CpuBaseSymElimCtx& elim = *pElim;
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t lump = lumpsBegin; lump < lumpsEnd; lump++) {
        int64_t lumpStart = skel.lumpStart[lump];
        int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
        int64_t colStart = skel.chainColPtr[lump];
        int64_t diagDataPtr = skel.chainData[colStart];
        smallSolveL(data + diagDataPtr, lumpSize, C + lumpStart, ldc, nRHS);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 16L),
                             [&](int64_t lBegin, int64_t lEnd) {
                               for (int64_t lump = lBegin; lump < lEnd; lump++) {
                                 int64_t lumpStart = skel.lumpStart[lump];
                                 int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
                                 int64_t colStart = skel.chainColPtr[lump];
                                 int64_t diagDataPtr = skel.chainData[colStart];
                                 smallSolveL(data + diagDataPtr, lumpSize, C + lumpStart, ldc,
                                             nRHS);
                               }
                             });
    }

    int64_t numElimRows = elim.rowPtr.size() - 1;
    if (!sym.useThreads) {
      for (int64_t sRel = 0L; sRel < numElimRows; sRel++) {
        sparseElimSolveLRow(elim, skel, data, sRel, C, ldc, nRHS);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(0L, numElimRows, 5L),
                             [&, this](int64_t sBegin, int64_t sEnd) {
                               for (int64_t sRel = sBegin; sRel < sEnd; sRel++) {
                                 sparseElimSolveLRow(elim, skel, data, sRel, C, ldc, nRHS);
                               }
                             });
    }
  }

  virtual void sparseElimSolveLt(const SymElimCtx& /* elimData */, const T* data,
                                 int64_t lumpsBegin, int64_t lumpsEnd, T* C, int64_t ldc) override {
    auto timer = sym.solveSparseLtStat.instance();
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t lump = lumpsBegin; lump < lumpsEnd; lump++) {
        sparseElimSolveLtLump(skel, data, lump, C, ldc, nRHS);
      }
    } else {
      dispenso::TaskSet taskSet(sym.threadPool);
      dispenso::parallel_for(taskSet, dispenso::makeChunkedRange(lumpsBegin, lumpsEnd, 16L),
                             [&](int64_t lBegin, int64_t lEnd) {
                               for (int64_t lump = lBegin; lump < lEnd; lump++) {
                                 sparseElimSolveLtLump(skel, data, lump, C, ldc, nRHS);
                               }
                             });
    }
  }

#ifdef BASPACHO_USE_BLAS
  virtual void symm(const T* data, int64_t offset, int64_t n, const T* C, int64_t offC, int64_t ldc,
                    T* D, int64_t ldd, T alpha) override;

  virtual void solveL(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                      int64_t ldc) override;

  virtual void gemv(const T* data, int64_t offM, int64_t nRows, int64_t nCols, const T* A,
                    int64_t offA, int64_t lda, T alpha) override;
#endif  // BASPACHO_USE_BLAS

  virtual void assembleVec(int64_t chainColPtr, int64_t numColItems, T* C, int64_t ldc) override {
    auto timer = sym.solveAssVStat.instance();
    if (numColItems <= 0) {
      return;
    }
    const T* __restrict__ A = tmpBuf.data();
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + chainColPtr;
    const int64_t* toSpan = skel.chainRowSpan.data() + chainColPtr;
    int64_t startRow = chainRowsTillEnd[-1];
    int64_t nRows = chainRowsTillEnd[numColItems - 1] - startRow;
    if (nRHS == 1) {
      for (int64_t i = 0; i < numColItems; i++) {
        int64_t rowOffset = chainRowsTillEnd[i - 1] - startRow;
        int64_t span = toSpan[i];
        int64_t spanStart = skel.spanStart[span];
        int64_t spanSize = skel.spanStart[span + 1] - spanStart;
        T* __restrict__ dst = C + spanStart;
        const T* __restrict__ src = A + rowOffset;
        for (int64_t j = 0; j < spanSize; j++) {
          dst[j] += src[j];
        }
      }
      return;
    }
    for (int64_t r = 0; r < nRHS; r++) {
      T* __restrict__ colC = C + r * ldc;
      const T* __restrict__ colA = A + r * nRows;
      for (int64_t i = 0; i < numColItems; i++) {
        int64_t rowOffset = chainRowsTillEnd[i - 1] - startRow;
        int64_t span = toSpan[i];
        int64_t spanStart = skel.spanStart[span];
        int64_t spanSize = skel.spanStart[span + 1] - spanStart;
        T* __restrict__ dst = colC + spanStart;
        const T* __restrict__ src = colA + rowOffset;
        for (int64_t j = 0; j < spanSize; j++) {
          dst[j] += src[j];
        }
      }
    }
  }

#ifdef BASPACHO_USE_BLAS
  virtual void solveLt(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                       int64_t ldc) override;

  virtual void gemvT(const T* data, int64_t offM, int64_t nRows, int64_t nCols, T* A, int64_t offA,
                     int64_t lda, T alpha) override;
#endif

  virtual void assembleVecT(const T* C, int64_t ldc, /* int64_t nRHS, T* A, */
                            int64_t chainColPtr, int64_t numColItems) override {
    auto timer = sym.solveAssVTStat.instance();
    if (numColItems <= 0) {
      return;
    }
    const CoalescedBlockMatrixSkel& skel = sym.skel;
    const int64_t* chainRowsTillEnd = skel.chainRowsTillEnd.data() + chainColPtr;
    const int64_t* toSpan = skel.chainRowSpan.data() + chainColPtr;
    int64_t startRow = chainRowsTillEnd[-1];
    int64_t nRows = chainRowsTillEnd[numColItems - 1] - startRow;
    if ((int64_t)tmpBuf.size() < nRows * nRHS) {
      tmpBuf.resize(nRows * nRHS);
    }
    T* __restrict__ A = tmpBuf.data();
    if (nRHS == 1) {
      for (int64_t i = 0; i < numColItems; i++) {
        int64_t rowOffset = chainRowsTillEnd[i - 1] - startRow;
        int64_t span = toSpan[i];
        int64_t spanStart = skel.spanStart[span];
        int64_t spanSize = skel.spanStart[span + 1] - spanStart;
        std::memcpy(A + rowOffset, C + spanStart, spanSize * sizeof(T));
      }
      return;
    }
    for (int64_t r = 0; r < nRHS; r++) {
      const T* __restrict__ colC = C + r * ldc;
      T* __restrict__ colA = A + r * nRows;
      for (int64_t i = 0; i < numColItems; i++) {
        int64_t rowOffset = chainRowsTillEnd[i - 1] - startRow;
        int64_t span = toSpan[i];
        int64_t spanStart = skel.spanStart[span];
        int64_t spanSize = skel.spanStart[span + 1] - spanStart;
        std::memcpy(colA + rowOffset, colC + spanStart, spanSize * sizeof(T));
      }
    }
  }

  virtual bool hasFragmentedOps() override { return true; }

  virtual void fragmentedMV(const T* data, const T* x, int64_t spanBegin, int64_t spanEnd, T* y,
                            T alpha) override {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t s = spanBegin; s < spanEnd; s++) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];

        if (sSize <= kSmallSolveMax) {
          T xScaled[kSmallSolveMax];
          T yAcc[kSmallSolveMax];
          const T* xS = x + sBegin;
          for (int64_t j = 0; j < sSize; j++) {
            xScaled[j] = xS[j] * alpha;
            yAcc[j] = 0;
          }

          // diagonal (lower + strictly lower transpose)
          const T* __restrict__ dPtr = data + skel.chainData[cPtr];
          for (int64_t i = 0; i < sSize; i++, dPtr += sSize) {
            const T xi = xScaled[i];
            T sum = dPtr[i] * xi;
            for (int64_t j = 0; j < i; j++) {
              const T dij = dPtr[j];
              sum += dij * xScaled[j];
              yAcc[j] += dij * xi;
            }
            yAcc[i] += sum;
          }

          // blocks below diag: fuse block^T * (xR*alpha) and block * (xS*alpha) in one read
          for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
            int64_t r = skel.chainRowSpan[p];
            int64_t rBegin = skel.spanStart[r];
            int64_t rSize = skel.spanStart[r + 1] - rBegin;
            const T* __restrict__ bPtr = data + skel.chainData[p];
            const T* xR = x + rBegin;
            T* yR = y + rBegin;

            if (sSize == 3) {
              const T xs0 = xScaled[0], xs1 = xScaled[1], xs2 = xScaled[2];
              T ya0 = yAcc[0], ya1 = yAcc[1], ya2 = yAcc[2];
              for (int64_t i = 0; i < rSize; i++, bPtr += 3) {
                const T xr = xR[i] * alpha;
                const T b0 = bPtr[0], b1 = bPtr[1], b2 = bPtr[2];
                yR[i] += b0 * xs0 + b1 * xs1 + b2 * xs2;
                ya0 += b0 * xr;
                ya1 += b1 * xr;
                ya2 += b2 * xr;
              }
              yAcc[0] = ya0;
              yAcc[1] = ya1;
              yAcc[2] = ya2;
            } else {
              for (int64_t i = 0; i < rSize; i++, bPtr += sSize) {
                const T xr = xR[i] * alpha;
                T yr = 0;
                for (int64_t j = 0; j < sSize; j++) {
                  const T bij = bPtr[j];
                  yr += bij * xScaled[j];
                  yAcc[j] += bij * xr;
                }
                yR[i] += yr;
              }
            }
          }

          T* yS = y + sBegin;
          for (int64_t j = 0; j < sSize; j++) {
            yS[j] += yAcc[j];
          }
          continue;
        }

        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVecS(y + sBegin, sSize);
        Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVecS(x + sBegin, sSize);

        // diagonal
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dBlock(
            data + skel.chainData[cPtr], sSize, sSize);
        outVecS.noalias() += alpha * (dBlock.template selfadjointView<Eigen::Lower>() * inVecS);

        // blocks below diag
        for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
          int64_t r = skel.chainRowSpan[p];
          int64_t rBegin = skel.spanStart[r];
          int64_t rSize = skel.spanStart[r + 1] - rBegin;
          int64_t offset = skel.chainData[p];
          Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVecR(x + rBegin, rSize);
          Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> block(
              data + offset, sSize, rSize);  // swapped
          outVecS.noalias() += alpha * (block * inVecR);

          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVecR(y + rBegin, rSize);
          outVecR.noalias() += alpha * (block.transpose() * inVecS);
        }
      }
      return;
    }

    dispenso::TaskSet taskSet(sym.threadPool);
    dispenso::parallel_for(
        taskSet, dispenso::makeChunkedRange(spanBegin, spanEnd, 8L),
        [&](int64_t rangeBegin, int64_t rangeEnd) {
          BASPACHO_CHECK_LE(rangeEnd, rangeBegin + 8);
          int64_t dataStart = skel.spanStart[rangeBegin];
          int64_t dataSize = skel.spanStart[rangeEnd] - dataStart;
          T* outData = (T*)alloca(sizeof(T) * dataSize);
          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize).setZero();

#if 1
          int64_t rangeSize = rangeEnd - rangeBegin;
          int64_t* boardRowPtr = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
          int64_t* boardRowPtrEnd = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
          std::pair<int64_t, int64_t>* colIndex = (std::pair<int64_t, int64_t>*)alloca(
              sizeof(std::pair<int64_t, int64_t>) * (rangeSize + 1));
          int64_t added = 0;
          for (int64_t i = 0; i < rangeSize; i++) {
            int64_t s = i + rangeBegin;
            int64_t b = boardRowPtr[i] = skel.boardRowPtr[s];
            int64_t bEnd = boardRowPtrEnd[i] = skel.boardRowPtr[s + 1] - 1;
            if (b < bEnd) {
              colIndex[added++] = {skel.boardColLump[b], i};
            }
          }
          rangeSize = added;
          std::sort(colIndex, colIndex + rangeSize);
          colIndex[rangeSize] = {std::numeric_limits<int64_t>::max(), 0};

          while (rangeSize) {
            auto [c, i] = colIndex[0];
            int64_t s = i + rangeBegin;
            int64_t b = boardRowPtr[i];

            if (c >= spanBegin) {
              int64_t sBegin = skel.spanStart[s];
              int64_t sSize = skel.spanStart[s + 1] - sBegin;
              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(outData + (sBegin - dataStart),
                                                                  sSize);

              int64_t cBegin = skel.spanStart[c];
              int64_t cSize = skel.spanStart[c + 1] - cBegin;
              int64_t offset = skel.chainData[skel.chainColPtr[c] + skel.boardColOrd[b]];

              Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(x + cBegin, cSize);
              Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  block(data + offset, sSize, cSize);
              outVec.noalias() += block * inVec;
            }

            b++;
            bool beforeEnd = b < boardRowPtrEnd[i];
            boardRowPtr[i] = b;
            std::pair<int64_t, int64_t> newColIndex(
                beforeEnd ? skel.boardColLump[b] : (std::numeric_limits<int64_t>::max() - 1), i);

            // re-sort column indices
            int64_t j = 1;
            while (colIndex[j] < newColIndex) {
              colIndex[j - 1] = colIndex[j];
              j++;
            }
            colIndex[j - 1] = newColIndex;

            if (!beforeEnd) {
              rangeSize--;
            }
          }
#endif
          for (int64_t s = rangeBegin; s < rangeEnd; s++) {
            int64_t sBegin = skel.spanStart[s];
            int64_t sSize = skel.spanStart[s + 1] - sBegin;
            Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(outData + (sBegin - dataStart),
                                                                sSize);

#if 0
            for (int64_t b = skel.boardRowPtr[s + 1] - 2, bEnd = skel.boardRowPtr[s]; b >= bEnd; b--) {
              int64_t c = skel.boardColLump[b];
              if (c < spanBegin) {
                break;
              }

              int64_t cBegin = skel.spanStart[c];
              int64_t cSize = skel.spanStart[c + 1] - cBegin;
              int64_t offset = skel.chainData[skel.chainColPtr[c] + skel.boardColOrd[b]];

              Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(x + cBegin, cSize);
              Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> block(
                  data + offset, sSize, cSize);
              outVec.noalias() += block * inVec;
            }
#endif

            // diagonal
            int64_t cPtr = skel.chainColPtr[s];
            Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec0(x + sBegin, sSize);
            Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dBlock(data + skel.chainData[cPtr], sSize, sSize);
            outVec.noalias() += dBlock.template triangularView<Eigen::Lower>() * inVec0;
            outVec.noalias() +=
                dBlock.template triangularView<Eigen::StrictlyLower>().adjoint() * inVec0;

            // blocks below diag
            for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
              int64_t r = skel.chainRowSpan[p];
              int64_t rBegin = skel.spanStart[r];
              int64_t rSize = skel.spanStart[r + 1] - rBegin;
              int64_t offset = skel.chainData[p];
              Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(x + rBegin, rSize);
              Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
                  block(data + offset, sSize, rSize);  // swapped
              outVec.noalias() += block * inVec;
            }
          }

          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(y + dataStart, dataSize) +=
              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize) * alpha;
        });
  }

  virtual void fragmentedSolveL(const T* data, int64_t spanBegin, int64_t spanEnd, T* y) override {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t s = spanBegin; s < spanEnd; s++) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];

        // diagonal
        smallSolveL(data + skel.chainData[cPtr], sSize, y + sBegin, sSize, 1);

        // blocks below diag
        if (sSize == 3) {
          const T d0 = y[sBegin], d1 = y[sBegin + 1], d2 = y[sBegin + 2];
          for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
            int64_t r = skel.chainRowSpan[p];
            int64_t rBegin = skel.spanStart[r];
            int64_t rSize = skel.spanStart[r + 1] - rBegin;
            const T* __restrict__ bPtr = data + skel.chainData[p];
            T* __restrict__ out = y + rBegin;
            for (int64_t i = 0; i < rSize; i++, bPtr += 3) {
              out[i] -= bPtr[0] * d0 + bPtr[1] * d1 + bPtr[2] * d2;
            }
          }
        } else if (sSize <= kSmallSolveMax) {
          const T* __restrict__ dVec = y + sBegin;
          for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
            int64_t r = skel.chainRowSpan[p];
            int64_t rBegin = skel.spanStart[r];
            int64_t rSize = skel.spanStart[r + 1] - rBegin;
            const T* __restrict__ bPtr = data + skel.chainData[p];
            T* __restrict__ out = y + rBegin;
            for (int64_t i = 0; i < rSize; i++, bPtr += sSize) {
              T sum = 0;
              for (int64_t j = 0; j < sSize; j++) {
                sum += bPtr[j] * dVec[j];
              }
              out[i] -= sum;
            }
          }
        } else {
          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);
          for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
            int64_t r = skel.chainRowSpan[p];
            int64_t rBegin = skel.spanStart[r];
            int64_t rSize = skel.spanStart[r + 1] - rBegin;
            int64_t offset = skel.chainData[p];
            Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(y + rBegin, rSize);
            Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                block(data + offset, rSize, sSize);
            outVec.noalias() -= block * dVec;
          }
        }
      }

      return;
    }

    // iterate [i, i+k] up to spanEnd, then [spanEnd, numSpans]
    static constexpr int kSpan = 128;
    for (int64_t i = spanBegin; i < spanEnd + kSpan; i += kSpan) {
      int64_t subBegin, subEnd;
      if (i < spanEnd) {
        subBegin = i;
        subEnd = std::min(subBegin + kSpan, spanEnd);
      } else {
        subBegin = spanEnd;
        subEnd = skel.numSpans();
      }

      if (subBegin > spanBegin && subBegin < subEnd) {
        dispenso::TaskSet taskSet(sym.threadPool);
        dispenso::parallel_for(
            taskSet, dispenso::makeChunkedRange(subBegin, subEnd, 4L),
            [&](int64_t rangeBegin, int64_t rangeEnd) {
              BASPACHO_CHECK_LE(rangeBegin, rangeEnd + 4);
              int64_t dataStart = skel.spanStart[rangeBegin];
              int64_t dataSize = skel.spanStart[rangeEnd] - dataStart;
              T* outData = (T*)alloca(sizeof(T) * dataSize);
              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize).setZero();

              int64_t rangeSize = rangeEnd - rangeBegin;
              int64_t* boardRowPtr = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
              int64_t* boardRowPtrEnd = (int64_t*)alloca(sizeof(int64_t) * rangeSize);
              std::pair<int64_t, int64_t>* colIndex = (std::pair<int64_t, int64_t>*)alloca(
                  sizeof(std::pair<int64_t, int64_t>) * (rangeSize + 1));
              int64_t added = 0;
              for (int64_t r = 0; r < rangeSize; r++) {
                int64_t s = r + rangeBegin;
                int64_t b = boardRowPtr[r] = skel.boardRowPtr[s];
                int64_t bEnd = boardRowPtrEnd[r] = skel.boardRowPtr[s + 1] - 1;
                if (b < bEnd && skel.boardColLump[b] < subBegin) {
                  colIndex[added++] = {skel.boardColLump[b], r};
                }
              }
              rangeSize = added;
              std::sort(colIndex, colIndex + rangeSize);
              colIndex[rangeSize] = {std::numeric_limits<int64_t>::max(), 0};

              while (rangeSize) {
                auto [c, k] = colIndex[0];
                int64_t s = k + rangeBegin;
                int64_t b = boardRowPtr[k];

                if (c >= spanBegin) {
                  int64_t sBegin = skel.spanStart[s];
                  int64_t sSize = skel.spanStart[s + 1] - sBegin;
                  Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(
                      outData + (sBegin - dataStart), sSize);

                  int64_t cBegin = skel.spanStart[c];
                  int64_t cSize = skel.spanStart[c + 1] - cBegin;
                  int64_t offset = skel.chainData[skel.chainColPtr[c] + skel.boardColOrd[b]];

                  Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + cBegin, cSize);
                  Eigen::Map<
                      const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                      block(data + offset, sSize, cSize);
                  outVec.noalias() -= block * inVec;
                }

                b++;
                bool beforeEnd = (b < boardRowPtrEnd[k]) && (skel.boardColLump[b] < subBegin);
                boardRowPtr[k] = b;
                std::pair<int64_t, int64_t> newColIndex(
                    beforeEnd ? skel.boardColLump[b] : std::numeric_limits<int64_t>::max() - 1, k);

                // re-sort column indices
                int64_t j = 1;
                while (colIndex[j] < newColIndex) {
                  colIndex[j - 1] = colIndex[j];
                  j++;
                }
                colIndex[j - 1] = newColIndex;

                if (!beforeEnd) {
                  rangeSize--;
                }
              }

              Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(y + dataStart, dataSize) +=
                  Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(outData, dataSize);
            });
      }  // if

      if (i >= spanEnd) {
        break;
      }

      for (int64_t s = subBegin; s < subEnd; s++) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];
        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

        // diagonal
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dBlock(
            data + skel.chainData[cPtr], sSize, sSize);
        dBlock.template triangularView<Eigen::Lower>().solveInPlace(dVec);

        // blocks below diag
        for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
          int64_t r = skel.chainRowSpan[p];
          if (r >= subEnd) {
            break;
          }
          int64_t rBegin = skel.spanStart[r];
          int64_t rSize = skel.spanStart[r + 1] - rBegin;
          int64_t offset = skel.chainData[p];
          Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> outVec(y + rBegin, rSize);
          Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> block(
              data + offset, rSize, sSize);  // swapped
          outVec.noalias() -= block * dVec;
        }
      }
    }
  }

  virtual void fragmentedSolveLt(const T* data, int64_t spanBegin, int64_t spanEnd, T* y) override {
    const CoalescedBlockMatrixSkel& skel = sym.skel;

    if (!sym.useThreads) {
      for (int64_t s = spanEnd - 1; s >= spanBegin; s--) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];

        if (sSize <= kSmallSolveMax) {
          T yBuf[kSmallSolveMax];
          T* __restrict__ dst = y + sBegin;
          for (int64_t j = 0; j < sSize; j++) {
            yBuf[j] = dst[j];
          }
          if (sSize == 3) {
            T y0 = yBuf[0], y1 = yBuf[1], y2 = yBuf[2];
            for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
              int64_t r = skel.chainRowSpan[p];
              int64_t rBegin = skel.spanStart[r];
              int64_t rSize = skel.spanStart[r + 1] - rBegin;
              const T* __restrict__ bPtr = data + skel.chainData[p];
              const T* __restrict__ in = y + rBegin;
              for (int64_t i = 0; i < rSize; i++, bPtr += 3) {
                const T yr = in[i];
                y0 -= bPtr[0] * yr;
                y1 -= bPtr[1] * yr;
                y2 -= bPtr[2] * yr;
              }
            }
            yBuf[0] = y0;
            yBuf[1] = y1;
            yBuf[2] = y2;
          } else {
            for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
              int64_t r = skel.chainRowSpan[p];
              int64_t rBegin = skel.spanStart[r];
              int64_t rSize = skel.spanStart[r + 1] - rBegin;
              const T* __restrict__ bPtr = data + skel.chainData[p];
              const T* __restrict__ in = y + rBegin;
              for (int64_t i = 0; i < rSize; i++, bPtr += sSize) {
                const T yr = in[i];
                for (int64_t j = 0; j < sSize; j++) {
                  yBuf[j] -= bPtr[j] * yr;
                }
              }
            }
          }
          smallSolveLt(data + skel.chainData[cPtr], sSize, yBuf, sSize, 1);
          for (int64_t j = 0; j < sSize; j++) {
            dst[j] = yBuf[j];
          }
          continue;
        }

        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

        // blocks below diag
        for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
          int64_t r = skel.chainRowSpan[p];
          int64_t rBegin = skel.spanStart[r];
          int64_t rSize = skel.spanStart[r + 1] - rBegin;
          int64_t offset = skel.chainData[p];
          Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + rBegin, rSize);
          Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> block(
              data + offset, sSize, rSize);  // swapped
          dVec.noalias() -= block * inVec;
        }

        // diagonal
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> dBlock(
            data + skel.chainData[cPtr], sSize, sSize);
        dBlock.template triangularView<Eigen::Upper>().solveInPlace(dVec);
      }
      return;
    }

    for (int64_t subEnd = spanEnd; subEnd > spanBegin; subEnd -= 64) {
      int64_t subBegin = std::max(subEnd - 64, spanBegin);

      if (subEnd < skel.numSpans()) {
        dispenso::TaskSet taskSet(sym.threadPool);
        dispenso::parallel_for(
            taskSet, dispenso::makeChunkedRange(subBegin, subEnd, 2L),
            [&](int64_t thBegin, int64_t thEnd) {
              BASPACHO_CHECK_LE(thEnd, thBegin + 2);

              for (int64_t s = thEnd - 1; s >= thBegin; s--) {
                int64_t sBegin = skel.spanStart[s];
                int64_t sSize = skel.spanStart[s + 1] - sBegin;
                T* dVecData = (T*)alloca(sizeof(T) * sSize);
                Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(dVecData, sSize);
                dVec.setZero();

                // blocks below diag
                for (int64_t p = skel.chainColPtr[s + 1] - 1; /* */; p--) {
                  int64_t r = skel.chainRowSpan[p];
                  if (r < subEnd) {
                    break;
                  }
                  int64_t rBegin = skel.spanStart[r];
                  int64_t rSize = skel.spanStart[r + 1] - rBegin;
                  int64_t offset = skel.chainData[p];
                  Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + rBegin, rSize);
                  Eigen::Map<
                      const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>
                      block(data + offset, sSize, rSize);  // swapped
                  dVec.noalias() -= block * inVec;
                }

                Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(y + sBegin, sSize) += dVec;
              }
            });
      }

      for (int64_t s = subEnd - 1; s >= subBegin; s--) {
        int64_t sBegin = skel.spanStart[s];
        int64_t sSize = skel.spanStart[s + 1] - sBegin;
        int64_t cPtr = skel.chainColPtr[s];
        Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> dVec(y + sBegin, sSize);

        // blocks below diag
        for (int64_t p = cPtr + 1, pEnd = skel.chainColPtr[s + 1]; p < pEnd; p++) {
          int64_t r = skel.chainRowSpan[p];
          if (r >= subEnd) {
            break;
          }
          int64_t rBegin = skel.spanStart[r];
          int64_t rSize = skel.spanStart[r + 1] - rBegin;
          int64_t offset = skel.chainData[p];
          Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> inVec(y + rBegin, rSize);
          Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> block(
              data + offset, sSize, rSize);  // swapped
          dVec.noalias() -= block * inVec;
        }

        // diagonal
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> dBlock(
            data + skel.chainData[cPtr], sSize, sSize);
        dBlock.template triangularView<Eigen::Upper>().solveInPlace(dVec);
      }
    }
  }

  using CpuBaseSolveCtx<T>::kSmallSolveMax;
  using CpuBaseSolveCtx<T>::smallSolveL;
  using CpuBaseSolveCtx<T>::smallSolveLt;
  using CpuBaseSolveCtx<T>::sparseElimSolveLRow;
  using CpuBaseSolveCtx<T>::sparseElimSolveLtLump;
  using CpuBaseSolveCtx<T>::nRHS;
  using CpuBaseSolveCtx<T>::tmpBuf;

  const BlasSymbolicCtx& sym;
};

#ifdef BASPACHO_USE_BLAS
template <>
void BlasSolveCtx<double>::symm(const double* data, int64_t offM, int64_t n, const double* C,
                                int64_t offC, int64_t ldc, double* D, int64_t ldd, double alpha) {
  auto timer = sym.symmStat.instance();
  cblas_dsymm(CblasColMajor, CblasLeft, CblasUpper, n, nRHS, alpha, data + offM, n, C + offC, ldc,
              1.0, D + offC, ldd);
}

template <>
void BlasSolveCtx<float>::symm(const float* data, int64_t offM, int64_t n, const float* C,
                               int64_t offC, int64_t ldc, float* D, int64_t ldd, float alpha) {
  auto timer = sym.symmStat.instance();
  cblas_ssymm(CblasColMajor, CblasLeft, CblasUpper, n, nRHS, alpha, data + offM, n, C + offC, ldc,
              1.0, D + offC, ldd);
}

template <>
void BlasSolveCtx<double>::solveL(const double* data, int64_t offM, int64_t n, double* C,
                                  int64_t offC, int64_t ldc) {
  auto timer = sym.solveLStat.instance();
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<float>::solveL(const float* data, int64_t offM, int64_t n, float* C, int64_t offC,
                                 int64_t ldc) {
  auto timer = sym.solveLStat.instance();
  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<double>::gemv(const double* data, int64_t offM, int64_t nRows, int64_t nCols,
                                const double* A, int64_t offA, int64_t lda, double alpha) {
  auto timer = sym.solveGemvStat.instance();
  if ((int64_t)tmpBuf.size() < nRows * nRHS) {
    tmpBuf.resize(nRows * nRHS);
  }
  cblas_dgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nRows, nRHS, nCols, alpha, data + offM,
              nCols, A + offA, lda, 0.0, tmpBuf.data(), nRows);
}

template <>
void BlasSolveCtx<float>::gemv(const float* data, int64_t offM, int64_t nRows, int64_t nCols,
                               const float* A, int64_t offA, int64_t lda, float alpha) {
  auto timer = sym.solveGemvStat.instance();
  if ((int64_t)tmpBuf.size() < nRows * nRHS) {
    tmpBuf.resize(nRows * nRHS);
  }
  cblas_sgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nRows, nRHS, nCols, alpha, data + offM,
              nCols, A + offA, lda, 0.0, tmpBuf.data(), nRows);
}

template <>
void BlasSolveCtx<double>::solveLt(const double* data, int64_t offM, int64_t n, double* C,
                                   int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance();
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<float>::solveLt(const float* data, int64_t offM, int64_t n, float* C,
                                  int64_t offC, int64_t ldc) {
  auto timer = sym.solveLtStat.instance();
  cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, nRHS, 1.0,
              data + offM, n, C + offC, ldc);
}

template <>
void BlasSolveCtx<double>::gemvT(const double* data, int64_t offM, int64_t nRows, int64_t nCols,
                                 double* A, int64_t offA, int64_t lda, double alpha) {
  auto timer = sym.solveGemvTStat.instance();
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, nCols, nRHS, nRows, alpha, data + offM,
              nCols, tmpBuf.data(), nRows, 1.0, A + offA, lda);
}

template <>
void BlasSolveCtx<float>::gemvT(const float* data, int64_t offM, int64_t nRows, int64_t nCols,
                                float* A, int64_t offA, int64_t lda, float alpha) {
  auto timer = sym.solveGemvTStat.instance();
  cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, nCols, nRHS, nRows, alpha, data + offM,
              nCols, tmpBuf.data(), nRows, 1.0, A + offA, lda);
}
#endif  // BASPACHO_USE_BLAS

NumericCtxBase* BlasSymbolicCtx::createNumericCtxForType(std::type_index tIdx, int64_t tempBufSize,
                                                         int batchSize) {
  BASPACHO_CHECK_EQ(batchSize, 1);
  if (tIdx == std::type_index(typeid(double))) {
    return new BlasNumericCtx<double>(*this, tempBufSize, skel.spanStart.size() - 1);
  } else if (tIdx == std::type_index(typeid(float))) {
    return new BlasNumericCtx<float>(*this, tempBufSize, skel.spanStart.size() - 1);
  } else {
    return nullptr;
  }
}

SolveCtxBase* BlasSymbolicCtx::createSolveCtxForType(std::type_index tIdx, int nRHS,
                                                     int batchSize) {
  BASPACHO_CHECK_EQ(batchSize, 1);
  if (tIdx == std::type_index(typeid(double))) {
    return new BlasSolveCtx<double>(*this, nRHS);
  } else if (tIdx == std::type_index(typeid(float))) {
    return new BlasSolveCtx<float>(*this, nRHS);
  } else {
    return nullptr;
  }
}

OpsPtr fastOps(int numThreads) { return OpsPtr(new BlasOps(numThreads)); }

}  // end namespace BaSpaCho
