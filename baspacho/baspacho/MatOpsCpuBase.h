/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cmath>
#include <cstring>
#include <vector>
#include "baspacho/baspacho/MatOps.h"
#include "baspacho/baspacho/Utils.h"

namespace BaSpaCho {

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
using MatCMaj = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
template <typename T>
using VecMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>;
template <typename T>
using VecMapK = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>;

struct AsmblColRun {
  int64_t srcStart;
  int64_t dstColOff;
  int64_t width;
  int64_t endBlockC;
};

struct CpuBaseSymElimCtx : SymElimCtx {
  CpuBaseSymElimCtx() {}
  virtual ~CpuBaseSymElimCtx() override {}

  // per-row pointers to chains in a rectagle:
  // * span-rows from lumpToSpan[lumpsEnd],
  // * board cols in interval lumpsBegin:lumpsEnd
  int64_t spanRowBegin;
  int64_t maxBufferSize;
  std::vector<int64_t> rowPtr;       // row data pointer
  std::vector<int64_t> colLump;      // col-lump
  std::vector<int64_t> chainColOrd;  // order in col chain elements
};

// common code for ref and blas implementations
struct CpuBaseSymbolicCtx : SymbolicCtx {
  explicit CpuBaseSymbolicCtx(const CoalescedBlockMatrixSkel& skel) : skel(skel) {
    int64_t maxRows = 0;
    for (int64_t l = 0; l < skel.numLumps(); l++) {
      int64_t chainColBegin = skel.chainColPtr[l];
      int64_t boardColBegin = skel.boardColPtr[l];
      int64_t boardColEnd = skel.boardColPtr[l + 1];
      int64_t belowDiagChainColOrd = skel.boardChainColOrd[boardColBegin + 1];
      int64_t numColChains = skel.boardChainColOrd[boardColEnd - 1];
      int64_t numRowsBelowDiag = skel.chainRowsTillEnd[chainColBegin + numColChains - 1] -
                                 skel.chainRowsTillEnd[chainColBegin + belowDiagChainColOrd - 1];
      if (numRowsBelowDiag > maxRows) {
        maxRows = numRowsBelowDiag;
      }
    }
    maxSolveTmpRows = maxRows;
  }

  virtual PermutedCoalescedAccessor deviceAccessor() override {
    throw std::runtime_error("no device accessor can be create from cpu-only backed!");
  }

  static int64_t computeMaxBufSize(const CpuBaseSymElimCtx& elim,
                                   const CoalescedBlockMatrixSkel& skel, int64_t sRel) {
    int64_t maxBufferSize = 0;

    // iterate over chains present in this row
    for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
      int64_t lump = elim.colLump[i];
      int64_t chainColOrd = elim.chainColOrd[i];
      BASPACHO_CHECK_GE(chainColOrd,
                        1);  // there must be a diagonal block

      int64_t ptrStart = skel.chainColPtr[lump] + chainColOrd;
      int64_t ptrEnd = skel.chainColPtr[lump + 1];

      int64_t nRowsAbove = skel.chainRowsTillEnd[ptrStart - 1];
      int64_t nRowsChain = skel.chainRowsTillEnd[ptrStart] - nRowsAbove;
      int64_t nRowsOnward = skel.chainRowsTillEnd[ptrEnd - 1] - nRowsAbove;

      maxBufferSize = std::max(maxBufferSize, nRowsOnward * nRowsChain);
    }

    return maxBufferSize;
  }

  virtual SymElimCtxPtr prepareElimination(int64_t lumpsBegin, int64_t lumpsEnd) override {
    CpuBaseSymElimCtx* elim = new CpuBaseSymElimCtx;

    int64_t spanRowBegin = skel.lumpToSpan[lumpsEnd];
    int64_t numSpanRows = skel.spanStart.size() - 1 - spanRowBegin;
    elim->rowPtr.assign(numSpanRows + 1, 0);
    for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
      for (int64_t i = skel.chainColPtr[l], iEnd = skel.chainColPtr[l + 1]; i < iEnd; i++) {
        int64_t s = skel.chainRowSpan[i];
        if (s < spanRowBegin) {
          continue;
        }
        int64_t sRel = s - spanRowBegin;
        elim->rowPtr[sRel]++;
      }
    }
    int64_t totNumChains = cumSumVec(elim->rowPtr);
    elim->colLump.resize(totNumChains);
    elim->chainColOrd.resize(totNumChains);
    for (int64_t l = lumpsBegin; l < lumpsEnd; l++) {
      for (int64_t iBegin = skel.chainColPtr[l], iEnd = skel.chainColPtr[l + 1], i = iBegin;
           i < iEnd; i++) {
        int64_t s = skel.chainRowSpan[i];
        if (s < spanRowBegin) {
          continue;
        }
        int64_t sRel = s - spanRowBegin;
        elim->colLump[elim->rowPtr[sRel]] = l;
        elim->chainColOrd[elim->rowPtr[sRel]] = i - iBegin;
        elim->rowPtr[sRel]++;
      }
    }
    rewindVec(elim->rowPtr);
    elim->spanRowBegin = spanRowBegin;

    elim->maxBufferSize = 0;
    for (int64_t r = 0; r < (int64_t)elim->rowPtr.size() - 1; r++) {
      elim->maxBufferSize = std::max(elim->maxBufferSize, computeMaxBufSize(*elim, skel, r));
    }
    return SymElimCtxPtr(elim);
  }

  const CoalescedBlockMatrixSkel& skel;
  int64_t maxSolveTmpRows = 0;
};

template <typename T>
struct CpuBaseNumericCtx : NumericCtx<T> {
  CpuBaseNumericCtx(const CpuBaseSymbolicCtx& sym, int64_t bufSize, int64_t numSpans)
      : sym(sym), tempBuffer(bufSize), spanToChainOffset(numSpans) {}

  virtual void potrf(int64_t n, T* data, int64_t offA) override {
    auto timer = sym.potrfStat.instance(sizeof(T), n);
    sym.potrfBiggestN = std::max(sym.potrfBiggestN, n);

    Eigen::Map<MatRMaj<T>> matA(data + offA, n, n);
    Eigen::LLT<Eigen::Ref<MatRMaj<T>>> llt(matA);
  }

  virtual void trsm(int64_t n, int64_t k, T* data, int64_t offA, int64_t offB) override {
    auto timer = sym.trsmStat.instance(sizeof(T), n, k);

    using MatCMajD = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    // col-major's upper = (row-major's lower).transpose()
    Eigen::Map<const MatCMajD> matA(data + offA, n, n);
    Eigen::Map<MatRMaj<T>> matB(data + offB, k, n);
    matA.template triangularView<Eigen::Upper>().template solveInPlace<Eigen::OnTheRight>(matB);
  }

  virtual void saveSyrkGemm(int64_t m, int64_t n, int64_t k, const T* data,
                            int64_t offset) override {
    auto timer = sym.sygeStat.instance(sizeof(T), m, n, k);
    BASPACHO_CHECK_LE(m * n, (int64_t)tempBuffer.size());

    const T* AB = data + offset;
    T* C = tempBuffer.data();
    Eigen::Map<const MatRMaj<T>> matA(AB, m, k);
    Eigen::Map<MatRMaj<T>> matC(C, n, m);
    if ((m == n && m >= 14) || m >= 20) {
      auto matCTop = matC.topRows(m);
      matCTop.template triangularView<Eigen::Lower>().setZero();
      matCTop.template selfadjointView<Eigen::Lower>().rankUpdate(matA, T(1));
      sym.syrkCalls++;
      if (n > m) {
        Eigen::Map<const MatRMaj<T>> matB(AB + m * k, n - m, k);
        matC.bottomRows(n - m).noalias() = matB * matA.transpose();
        sym.gemmCalls++;
      }
    } else {
      Eigen::Map<const MatRMaj<T>> matB(AB, n, k);
      matC.noalias() = matB * matA.transpose();
      sym.gemmCalls++;
    }
  }

  static constexpr int64_t kSmallBlockMax = 16;

  static inline void smallCholeskyAndTrsm(T* __restrict__ diag, int64_t diagStride, int64_t n,
                                          T* __restrict__ below, int64_t belowStride,
                                          int64_t numRows) {
    T invDiag[kSmallBlockMax];
    for (int64_t i = 0; i < n; i++) {
      T* __restrict__ rowI = diag + i * diagStride;
      for (int64_t j = 0; j < i; j++) {
        const T* __restrict__ rowJ = diag + j * diagStride;
        T sum = rowI[j];
        for (int64_t q = 0; q < j; q++) {
          sum -= rowI[q] * rowJ[q];
        }
        rowI[j] = sum * invDiag[j];
      }
      T sum = rowI[i];
      for (int64_t q = 0; q < i; q++) {
        sum -= rowI[q] * rowI[q];
      }
      T d = std::sqrt(sum);
      rowI[i] = d;
      invDiag[i] = T(1) / d;
    }

    if (numRows <= 0) {
      return;
    }

    if (n == 3) {
      const T inv0 = invDiag[0];
      const T inv1 = invDiag[1];
      const T inv2 = invDiag[2];
      const T l10 = diag[diagStride];
      const T l20 = diag[2 * diagStride];
      const T l21 = diag[2 * diagStride + 1];
      T* __restrict__ brow = below;
      for (int64_t r = 0; r < numRows; r++, brow += belowStride) {
        const T x0 = brow[0] * inv0;
        const T x1 = (brow[1] - x0 * l10) * inv1;
        const T x2 = (brow[2] - x0 * l20 - x1 * l21) * inv2;
        brow[0] = x0;
        brow[1] = x1;
        brow[2] = x2;
      }
      return;
    }

    T* __restrict__ brow = below;
    for (int64_t r = 0; r < numRows; r++, brow += belowStride) {
      for (int64_t j = 0; j < n; j++) {
        const T* __restrict__ rowJ = diag + j * diagStride;
        T sum = brow[j];
        for (int64_t q = 0; q < j; q++) {
          sum -= brow[q] * rowJ[q];
        }
        brow[j] = sum * invDiag[j];
      }
    }
  }

  // helper for elimination, does
  // 1. potrf on diagonal block corresponding to a supernode (lump), and
  // 2. trsm on all rows below
  static inline void factorLump(const CoalescedBlockMatrixSkel& skel, T* data, int64_t lump) {
    int64_t lumpStart = skel.lumpStart[lump];
    int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
    int64_t colStart = skel.chainColPtr[lump];
    int64_t dataPtr = skel.chainData[colStart];

    int64_t gatheredStart = skel.boardColPtr[lump];
    int64_t gatheredEnd = skel.boardColPtr[lump + 1];
    int64_t rowDataStart = skel.boardChainColOrd[gatheredStart + 1];
    int64_t rowDataEnd = skel.boardChainColOrd[gatheredEnd - 1];
    int64_t belowDiagStart = skel.chainData[colStart + rowDataStart];
    int64_t numRows = skel.chainRowsTillEnd[colStart + rowDataEnd - 1] -
                      skel.chainRowsTillEnd[colStart + rowDataStart - 1];

    if (lumpSize <= kSmallBlockMax) {
      smallCholeskyAndTrsm(data + dataPtr, lumpSize, lumpSize, data + belowDiagStart, lumpSize,
                           numRows);
      return;
    }

    // in-place lower diag cholesky dec on diagonal block
    Eigen::Map<MatRMaj<T>> diagBlock(data + dataPtr, lumpSize, lumpSize);
    {
      Eigen::LLT<Eigen::Ref<MatRMaj<T>>> llt(diagBlock);
    }

    if (numRows > 0) {
      Eigen::Map<MatRMaj<T>> belowDiagBlock(data + belowDiagStart, numRows, lumpSize);
      diagBlock.template triangularView<Eigen::Lower>()
          .transpose()
          .template solveInPlace<Eigen::OnTheRight>(belowDiagBlock);
    }
  }

  static inline void factorSpan(const CoalescedBlockMatrixSkel& skel, T* data, int64_t span) {
    int64_t lump = skel.spanToLump[span];
    int64_t spanOffsetInLump = skel.spanOffsetInLump[span];
    int64_t spanIndexInLump = span - skel.lumpToSpan[lump];
    int64_t spanSize = skel.spanStart[span + 1] - skel.spanStart[span];
    int64_t lumpStart = skel.lumpStart[lump];
    int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
    int64_t colStart = skel.chainColPtr[lump];
    int64_t diagBlockPtr = skel.chainData[colStart + spanIndexInLump] + spanOffsetInLump;

    int64_t gatheredEnd = skel.boardColPtr[lump + 1];
    int64_t rowDataEnd = skel.boardChainColOrd[gatheredEnd - 1];
    int64_t belowDiagPtr = skel.chainData[colStart + spanIndexInLump + 1] + spanOffsetInLump;
    int64_t numRows = skel.chainRowsTillEnd[colStart + rowDataEnd - 1] -
                      skel.chainRowsTillEnd[colStart + spanIndexInLump];

    if (spanSize <= kSmallBlockMax) {
      smallCholeskyAndTrsm(data + diagBlockPtr, lumpSize, spanSize, data + belowDiagPtr, lumpSize,
                           numRows);
      return;
    }

    // in-place lower diag cholesky dec on diagonal block
    OuterStridedMatM<T> diagBlock(data + diagBlockPtr, spanSize, spanSize, OuterStride(lumpSize));
    {
      Eigen::LLT<Eigen::Ref<MatRMaj<T>>> llt(diagBlock);
    }

    if (numRows > 0) {
      OuterStridedMatM<T> belowDiagBlock(data + belowDiagPtr, numRows, spanSize,
                                         OuterStride(lumpSize));
      diagBlock.template triangularView<Eigen::Lower>()
          .transpose()
          .template solveInPlace<Eigen::OnTheRight>(belowDiagBlock);
    }
  }

  static inline void stridedMatSub(T* __restrict__ dst, int64_t dstStride,
                                   const T* __restrict__ src, int64_t srcStride, int64_t rSize,
                                   int64_t cSize) {
    for (int64_t j = 0; j < rSize; j++) {
      for (int64_t i = 0; i < cSize; i++) {
        dst[i] -= src[i];
      }
      dst += dstStride;
      src += srcStride;
    }
  }

  static inline int64_t buildAssembleColRuns(const int64_t* chainRowsTillEnd,
                                             const int64_t* pToSpan,
                                             const int64_t* pSpanOffsetInLump, int64_t rectRowBegin,
                                             int64_t numBlockCols, AsmblColRun* colRuns) {
    if (numBlockCols <= 0) {
      return 0;
    }
    int64_t numRuns = 0;
    int64_t cStart = chainRowsTillEnd[-1] - rectRowBegin;
    int64_t cEnd = chainRowsTillEnd[0] - rectRowBegin;
    int64_t runSrcStart = cStart;
    int64_t runDstOff = pSpanOffsetInLump[pToSpan[0]];
    int64_t runWidth = cEnd - cStart;
    for (int64_t c = 1; c < numBlockCols; c++) {
      cStart = cEnd;
      cEnd = chainRowsTillEnd[c] - rectRowBegin;
      int64_t cSize = cEnd - cStart;
      int64_t dstOff = pSpanOffsetInLump[pToSpan[c]];
      if (dstOff == runDstOff + runWidth) {
        runWidth += cSize;
      } else {
        colRuns[numRuns++] = {runSrcStart, runDstOff, runWidth, c};
        runSrcStart = cStart;
        runDstOff = dstOff;
        runWidth = cSize;
      }
    }
    colRuns[numRuns++] = {runSrcStart, runDstOff, runWidth, numBlockCols};
    return numRuns;
  }

  static inline void assembleRowRange(T* __restrict__ data, const T* __restrict__ matRectPtr,
                                      int64_t rectRowBegin, int64_t dstStride, int64_t srcRectWidth,
                                      const int64_t* chainRowsTillEnd, const int64_t* pToSpan,
                                      const int64_t* pSpanToChainOffset, const AsmblColRun* colRuns,
                                      int64_t numRuns, int64_t numBlockCols, int64_t rFrom,
                                      int64_t rTo) {
    int64_t rTriEnd = std::min(rTo, numBlockCols);
    for (int64_t r = rFrom; r < rTriEnd; r++) {
      int64_t rBegin = chainRowsTillEnd[r - 1] - rectRowBegin;
      int64_t rEnd = chainRowsTillEnd[r] - rectRowBegin;
      int64_t rSize = rEnd - rBegin;
      int64_t rOffset = pSpanToChainOffset[pToSpan[r]];
      const T* matRowPtr = matRectPtr + rBegin * srcRectWidth;

      for (int64_t k = 0; k < numRuns; k++) {
        const AsmblColRun& run = colRuns[k];
        if (run.endBlockC < r + 1) {
          stridedMatSub(data + rOffset + run.dstColOff, dstStride, matRowPtr + run.srcStart,
                        srcRectWidth, rSize, run.width);
        } else if (run.endBlockC == r + 1) {
          stridedMatSub(data + rOffset + run.dstColOff, dstStride, matRowPtr + run.srcStart,
                        srcRectWidth, rSize, run.width);
          break;
        } else {
          int64_t clippedWidth = rEnd - run.srcStart;
          if (clippedWidth > 0) {
            stridedMatSub(data + rOffset + run.dstColOff, dstStride, matRowPtr + run.srcStart,
                          srcRectWidth, rSize, clippedWidth);
          }
          break;
        }
      }
    }

    int64_t r = std::max(rFrom, numBlockCols);
    while (r < rTo) {
      int64_t rBegin = chainRowsTillEnd[r - 1] - rectRowBegin;
      int64_t rTotalSize = chainRowsTillEnd[r] - rectRowBegin - rBegin;
      int64_t rOffset = pSpanToChainOffset[pToSpan[r]];
      int64_t rNext = r + 1;
      while (rNext < rTo) {
        int64_t nextOffset = pSpanToChainOffset[pToSpan[rNext]];
        if (nextOffset != rOffset + rTotalSize * dstStride) {
          break;
        }
        rTotalSize = chainRowsTillEnd[rNext] - rectRowBegin - rBegin;
        rNext++;
      }
      const T* matRowPtr = matRectPtr + rBegin * srcRectWidth;
      for (int64_t k = 0; k < numRuns; k++) {
        const AsmblColRun& run = colRuns[k];
        stridedMatSub(data + rOffset + run.dstColOff, dstStride, matRowPtr + run.srcStart,
                      srcRectWidth, rTotalSize, run.width);
      }
      r = rNext;
    }
  }

  static void prepareContextForTargetLump(const CoalescedBlockMatrixSkel& skel, int64_t targetLump,
                                          std::vector<int64_t>& spanToChainOffset) {
    for (int64_t i = skel.chainColPtr[targetLump], iEnd = skel.chainColPtr[targetLump + 1];
         i < iEnd; i++) {
      spanToChainOffset[skel.chainRowSpan[i]] = skel.chainData[i];
    }
  }

  template <int K>
  static inline T* elimDiagBlockFixedK(int m, T* __restrict__ A, int lda, const T* __restrict__ B) {
    T* A_row = A;
    const T* B_row = B;
    for (int i = 0; i < m; i++) {
      const T* C_row = B;
      for (int j = 0; j <= i; j++, C_row += K) {
        T s = 0;
        for (int q = 0; q < K; q++) {
          s += B_row[q] * C_row[q];
        }
        A_row[j] -= s;
      }
      A_row += lda;
      B_row += K;
    }
    return const_cast<T*>(B_row);
  }

  static inline T* elimDiagBlock(int m, int k, T* __restrict__ A, int lda,
                                 const T* __restrict__ B) {
    switch (k) {
      case 3:
        return elimDiagBlockFixedK<3>(m, A, lda, B);
      case 2:
        return elimDiagBlockFixedK<2>(m, A, lda, B);
      case 4:
        return elimDiagBlockFixedK<4>(m, A, lda, B);
      case 6:
        return elimDiagBlockFixedK<6>(m, A, lda, B);
      case 1:
        return elimDiagBlockFixedK<1>(m, A, lda, B);
      default:
        break;
    }
    T* A_row = A;
    const T* B_row = B;
    for (int i = 0; i < m; i++) {
      int j = 0;
      for (; j + 3 <= i; j += 4) {
        const T* c0 = B + (j + 0) * k;
        const T* c1 = B + (j + 1) * k;
        const T* c2 = B + (j + 2) * k;
        const T* c3 = B + (j + 3) * k;
        T s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int q = 0; q < k; q++) {
          T bq = B_row[q];
          s0 += bq * c0[q];
          s1 += bq * c1[q];
          s2 += bq * c2[q];
          s3 += bq * c3[q];
        }
        A_row[j + 0] -= s0;
        A_row[j + 1] -= s1;
        A_row[j + 2] -= s2;
        A_row[j + 3] -= s3;
      }
      for (; j <= i; j++) {
        const T* cj = B + j * k;
        T s = 0;
        for (int q = 0; q < k; q++) {
          s += B_row[q] * cj[q];
        }
        A_row[j] -= s;
      }
      A_row += lda;
      B_row += k;
    }
    return const_cast<T*>(B_row);
  }

  template <int K>
  static inline T* elimBlockFixedK(int m, int n, T* __restrict__ A, int lda,
                                   const T* __restrict__ B, const T* __restrict__ C) {
    T* A_row = A;
    const T* B_row = B;
    for (int i = 0; i < m; i++) {
      const T* C_row = C;
      for (int j = 0; j < n; j++, C_row += K) {
        T s = 0;
        for (int q = 0; q < K; q++) {
          s += B_row[q] * C_row[q];
        }
        A_row[j] -= s;
      }
      A_row += lda;
      B_row += K;
    }
    return const_cast<T*>(B_row);
  }

  static inline T* elimBlock(int m, int n, int k, T* __restrict__ A, int lda,
                             const T* __restrict__ B, const T* __restrict__ C) {
    switch (k) {
      case 3:
        return elimBlockFixedK<3>(m, n, A, lda, B, C);
      case 2:
        return elimBlockFixedK<2>(m, n, A, lda, B, C);
      case 4:
        return elimBlockFixedK<4>(m, n, A, lda, B, C);
      case 6:
        return elimBlockFixedK<6>(m, n, A, lda, B, C);
      case 1:
        return elimBlockFixedK<1>(m, n, A, lda, B, C);
      default:
        break;
    }
    T* A_row = A;
    const T* B_row = B;
    for (int i = 0; i < m; i++) {
      int j = 0;
      for (; j + 3 < n; j += 4) {
        const T* c0 = C + (j + 0) * k;
        const T* c1 = C + (j + 1) * k;
        const T* c2 = C + (j + 2) * k;
        const T* c3 = C + (j + 3) * k;
        T s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int q = 0; q < k; q++) {
          T bq = B_row[q];
          s0 += bq * c0[q];
          s1 += bq * c1[q];
          s2 += bq * c2[q];
          s3 += bq * c3[q];
        }
        A_row[j + 0] -= s0;
        A_row[j + 1] -= s1;
        A_row[j + 2] -= s2;
        A_row[j + 3] -= s3;
      }
      for (; j < n; j++) {
        const T* cj = C + j * k;
        T s = 0;
        for (int q = 0; q < k; q++) {
          s += B_row[q] * cj[q];
        }
        A_row[j] -= s;
      }
      A_row += lda;
      B_row += k;
    }
    return const_cast<T*>(B_row);
  }

  template <int K>
  static inline T* elimDiagBlockTransC(int m, T* __restrict__ A, int lda, const T* __restrict__ B,
                                       const T* __restrict__ cT, int cTStride) {
    T* A_row = A;
    const T* B_row = B;
    for (int i = 0; i < m; i++) {
      for (int q = 0; q < K; q++) {
        const T bq = B_row[q];
        const T* __restrict__ cq = cT + q * cTStride;
        for (int j = 0; j <= i; j++) {
          A_row[j] -= bq * cq[j];
        }
      }
      A_row += lda;
      B_row += K;
    }
    return const_cast<T*>(B_row);
  }

  template <int K>
  static inline T* elimBlockTransC(int m, int n, T* __restrict__ A, int lda,
                                   const T* __restrict__ B, const T* __restrict__ cT,
                                   int cTStride) {
    T* A_row = A;
    const T* B_row = B;
    if constexpr (K == 3) {
      const T* __restrict__ c0 = cT;
      const T* __restrict__ c1 = cT + cTStride;
      const T* __restrict__ c2 = cT + 2 * cTStride;
      for (int i = 0; i < m; i++) {
        const T b0 = B_row[0];
        const T b1 = B_row[1];
        const T b2 = B_row[2];
        for (int j = 0; j < n; j++) {
          A_row[j] -= b0 * c0[j] + b1 * c1[j] + b2 * c2[j];
        }
        A_row += lda;
        B_row += 3;
      }
      return const_cast<T*>(B_row);
    }
    for (int i = 0; i < m; i++) {
      for (int q = 0; q < K; q++) {
        const T bq = B_row[q];
        const T* __restrict__ cq = cT + q * cTStride;
        for (int j = 0; j < n; j++) {
          A_row[j] -= bq * cq[j];
        }
      }
      A_row += lda;
      B_row += K;
    }
    return const_cast<T*>(B_row);
  }

  static void eliminateRowChain(const CpuBaseSymElimCtx& elim, const CoalescedBlockMatrixSkel& skel,
                                T* data, int64_t sRel, std::vector<int64_t>& spanToChainOffset,
                                int64_t& lastTargetLump) {
    int64_t s = sRel + elim.spanRowBegin;
    if (elim.rowPtr[sRel] == elim.rowPtr[sRel + 1]) {
      return;
    }
    int64_t targetLump = skel.spanToLump[s];
    int64_t targetLumpSize = skel.lumpStart[targetLump + 1] - skel.lumpStart[targetLump];
    int64_t spanOffsetInLump = skel.spanStart[s] - skel.lumpStart[targetLump];
    if (targetLump != lastTargetLump) {
      prepareContextForTargetLump(skel, targetLump, spanToChainOffset);
      lastTargetLump = targetLump;
    }

    const int64_t* pChainRowsTillEnd = skel.chainRowsTillEnd.data();
    const int64_t* pChainRowSpan = skel.chainRowSpan.data();
    const int64_t* pSpanToChainOffset = spanToChainOffset.data();
    int64_t nRowsChain = skel.spanStart[s + 1] - skel.spanStart[s];
    T* headTargetData = data + spanOffsetInLump + pSpanToChainOffset[s];

    // iterate over chains present in this row
    for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
      int64_t lump = elim.colLump[i];
      int64_t chainColOrd = elim.chainColOrd[i];
      BASPACHO_CHECK_GE(chainColOrd,
                        1);  // there must be a diagonal block

      int64_t ptrStart = skel.chainColPtr[lump] + chainColOrd;
      int64_t ptrEnd = skel.chainColPtr[lump + 1];
      BASPACHO_CHECK_EQ(pChainRowSpan[ptrStart], s);

      int64_t nRowsAbove = pChainRowsTillEnd[ptrStart - 1];
      T* origDataStart = data + skel.chainData[ptrStart];
      BASPACHO_CHECK_EQ(pChainRowsTillEnd[ptrStart] - nRowsAbove, nRowsChain);
      int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];

      if (lumpSize == 3 && nRowsChain <= kSmallBlockMax) {
        T cT[3 * kSmallBlockMax];
        for (int64_t j = 0; j < nRowsChain; j++) {
          cT[0 * kSmallBlockMax + j] = origDataStart[j * 3 + 0];
          cT[1 * kSmallBlockMax + j] = origDataStart[j * 3 + 1];
          cT[2 * kSmallBlockMax + j] = origDataStart[j * 3 + 2];
        }
        T* nextDataStart = elimDiagBlockTransC<3>(nRowsChain, headTargetData, targetLumpSize,
                                                  origDataStart, cT, kSmallBlockMax);
        int64_t nextRelRow = pChainRowsTillEnd[ptrStart] - nRowsAbove;
        for (int64_t ptr = ptrStart + 1; ptr < ptrEnd; ptr++) {
          int64_t s2 = pChainRowSpan[ptr];
          int64_t relRow = nextRelRow;
          nextRelRow = pChainRowsTillEnd[ptr] - nRowsAbove;
          int64_t s2_size = nextRelRow - relRow;
          T* targetData = data + spanOffsetInLump + pSpanToChainOffset[s2];
          nextDataStart = elimBlockTransC<3>(s2_size, nRowsChain, targetData, targetLumpSize,
                                             nextDataStart, cT, kSmallBlockMax);
        }
        continue;
      }

      T* nextDataStart =
          elimDiagBlock(nRowsChain, lumpSize, headTargetData, targetLumpSize, origDataStart);

      // assemble blocks, iterating on chain and below chains
      int64_t nextRelRow = pChainRowsTillEnd[ptrStart] - nRowsAbove;
      for (int64_t ptr = ptrStart + 1; ptr < ptrEnd; ptr++) {
        int64_t s2 = pChainRowSpan[ptr];
        int64_t relRow = nextRelRow;
        nextRelRow = pChainRowsTillEnd[ptr] - nRowsAbove;
        int64_t s2_size = nextRelRow - relRow;

        T* targetData = data + spanOffsetInLump + pSpanToChainOffset[s2];

        nextDataStart = elimBlock(s2_size, nRowsChain, lumpSize, targetData, targetLumpSize,
                                  nextDataStart, origDataStart);
      }
    }
  }

  static void eliminateRowChain(const CpuBaseSymElimCtx& elim, const CoalescedBlockMatrixSkel& skel,
                                T* data, int64_t sRel, std::vector<int64_t>& spanToChainOffset) {
    int64_t lastTargetLump = -1;
    eliminateRowChain(elim, skel, data, sRel, spanToChainOffset, lastTargetLump);
  }

  static void eliminateVerySparseRowChain(const CpuBaseSymElimCtx& elim,
                                          const CoalescedBlockMatrixSkel& skel, T* data,
                                          int64_t sRel, std::vector<T>& /* reusableTmpBuf */) {
    int64_t s = sRel + elim.spanRowBegin;
    if (elim.rowPtr[sRel] == elim.rowPtr[sRel + 1]) {
      return;
    }
    int64_t targetLump = skel.spanToLump[s];
    int64_t targetLumpSize = skel.lumpStart[targetLump + 1] - skel.lumpStart[targetLump];
    int64_t spanOffsetInLump = skel.spanStart[s] - skel.lumpStart[targetLump];
    int64_t bisectStart = skel.chainColPtr[targetLump];
    int64_t bisectEnd = skel.chainColPtr[targetLump + 1];
    const int64_t* pChainRowsTillEnd = skel.chainRowsTillEnd.data();
    const int64_t* pChainRowSpan = skel.chainRowSpan.data();
    const int64_t* pTargetSpans = pChainRowSpan + bisectStart;
    int64_t targetNumSpans = bisectEnd - bisectStart;
    int64_t posDiag = bisect(pTargetSpans, targetNumSpans, s);
    T* headTargetData = data + spanOffsetInLump + skel.chainData[bisectStart + posDiag];

    // iterate over chains present in this row
    for (int64_t i = elim.rowPtr[sRel], iEnd = elim.rowPtr[sRel + 1]; i < iEnd; i++) {
      int64_t lump = elim.colLump[i];
      int64_t chainColOrd = elim.chainColOrd[i];
      BASPACHO_CHECK_GE(chainColOrd,
                        1);  // there must be a diagonal block

      int64_t ptrStart = skel.chainColPtr[lump] + chainColOrd;
      int64_t ptrEnd = skel.chainColPtr[lump + 1];
      BASPACHO_CHECK_EQ(pChainRowSpan[ptrStart], s);

      int64_t nRowsAbove = pChainRowsTillEnd[ptrStart - 1];
      int64_t nRowsChain = pChainRowsTillEnd[ptrStart] - nRowsAbove;
      T* origDataStart = data + skel.chainData[ptrStart];
      BASPACHO_CHECK_EQ(nRowsChain, skel.spanStart[s + 1] - skel.spanStart[s]);
      int64_t lumpSize = skel.lumpStart[lump + 1] - skel.lumpStart[lump];

      T* nextDataStart =
          elimDiagBlock(nRowsChain, lumpSize, headTargetData, targetLumpSize, origDataStart);

      int64_t searchLo = posDiag + 1;
      int64_t nextRelRow = pChainRowsTillEnd[ptrStart] - nRowsAbove;
      for (int64_t ptr = ptrStart + 1; ptr < ptrEnd; ptr++) {
        int64_t s2 = pChainRowSpan[ptr];
        int64_t relRow = nextRelRow;
        nextRelRow = pChainRowsTillEnd[ptr] - nRowsAbove;
        int64_t s2_size = nextRelRow - relRow;

        int64_t pos = searchLo + bisect(pTargetSpans + searchLo, targetNumSpans - searchLo, s2);
        searchLo = pos + 1;
        T* targetData = data + spanOffsetInLump + skel.chainData[bisectStart + pos];

        nextDataStart = elimBlock(s2_size, nRowsChain, lumpSize, targetData, targetLumpSize,
                                  nextDataStart, origDataStart);
      }
    }
  }

  // temporary data
  const CpuBaseSymbolicCtx& sym;
  std::vector<T> tempBuffer;
  std::vector<int64_t> spanToChainOffset;
};

template <typename T>
struct CpuBaseSolveCtx : SolveCtx<T> {
  CpuBaseSolveCtx(const CpuBaseSymbolicCtx& sym, int nRHS)
      : sym(sym), nRHS(nRHS), tmpBuf(sym.maxSolveTmpRows * nRHS) {}
  virtual ~CpuBaseSolveCtx() override {}

  static constexpr int64_t kSmallSolveMax = 16;

  static inline void smallSolveL(const T* __restrict__ L, int64_t n, T* __restrict__ X, int64_t ldc,
                                 int64_t nRHS) {
    if (n <= kSmallSolveMax) {
      if (n == 3) {
        const T inv0 = T(1) / L[0];
        const T inv1 = T(1) / L[4];
        const T inv2 = T(1) / L[8];
        const T l10 = L[3];
        const T l20 = L[6];
        const T l21 = L[7];
        for (int64_t r = 0; r < nRHS; r++) {
          T* __restrict__ x = X + r * ldc;
          const T x0 = x[0] * inv0;
          const T x1 = (x[1] - l10 * x0) * inv1;
          const T x2 = (x[2] - l20 * x0 - l21 * x1) * inv2;
          x[0] = x0;
          x[1] = x1;
          x[2] = x2;
        }
        return;
      }
      T invDiag[kSmallSolveMax];
      for (int64_t i = 0; i < n; i++) {
        invDiag[i] = T(1) / L[i * n + i];
      }
      for (int64_t r = 0; r < nRHS; r++) {
        T* __restrict__ x = X + r * ldc;
        for (int64_t i = 0; i < n; i++) {
          const T* __restrict__ Lrow = L + i * n;
          T sum = x[i];
          for (int64_t j = 0; j < i; j++) {
            sum -= Lrow[j] * x[j];
          }
          x[i] = sum * invDiag[i];
        }
      }
      return;
    }
    Eigen::Map<const MatRMaj<T>> diagBlock(L, n, n);
    OuterStridedCMajMatM<T> matC(X, n, nRHS, OuterStride(ldc));
    diagBlock.template triangularView<Eigen::Lower>().solveInPlace(matC);
  }

  static inline void smallSolveLt(const T* __restrict__ L, int64_t n, T* __restrict__ X,
                                  int64_t ldc, int64_t nRHS) {
    if (n <= kSmallSolveMax) {
      if (n == 3) {
        const T inv0 = T(1) / L[0];
        const T inv1 = T(1) / L[4];
        const T inv2 = T(1) / L[8];
        const T l10 = L[3];
        const T l20 = L[6];
        const T l21 = L[7];
        for (int64_t r = 0; r < nRHS; r++) {
          T* __restrict__ x = X + r * ldc;
          const T x2 = x[2] * inv2;
          const T x1 = (x[1] - l21 * x2) * inv1;
          const T x0 = (x[0] - l20 * x2 - l10 * x1) * inv0;
          x[0] = x0;
          x[1] = x1;
          x[2] = x2;
        }
        return;
      }
      T invDiag[kSmallSolveMax];
      for (int64_t i = 0; i < n; i++) {
        invDiag[i] = T(1) / L[i * n + i];
      }
      for (int64_t r = 0; r < nRHS; r++) {
        T* __restrict__ x = X + r * ldc;
        for (int64_t j = n - 1; j >= 0; j--) {
          const T* __restrict__ Lrow = L + j * n;
          const T xj = x[j] * invDiag[j];
          x[j] = xj;
          for (int64_t i = 0; i < j; i++) {
            x[i] -= Lrow[i] * xj;
          }
        }
      }
      return;
    }
    Eigen::Map<const MatRMaj<T>> diagBlock(L, n, n);
    OuterStridedCMajMatM<T> matC(X, n, nRHS, OuterStride(ldc));
    diagBlock.template triangularView<Eigen::Lower>().adjoint().solveInPlace(matC);
  }

  static inline void sparseElimSolveLRow(const CpuBaseSymElimCtx& elim,
                                         const CoalescedBlockMatrixSkel& skel, const T* data,
                                         int64_t sRel, T* C, int64_t ldc, int64_t nRHS) {
    int64_t iStart = elim.rowPtr[sRel];
    int64_t iEnd = elim.rowPtr[sRel + 1];
    if (iStart == iEnd) {
      return;
    }
    int64_t rowSpan = sRel + elim.spanRowBegin;
    int64_t rowSpanStart = skel.spanStart[rowSpan];
    int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;

    if (nRHS == 1 && rowSpanSize <= 32) {
      T qBuf[32];
      T* __restrict__ dstQ = C + rowSpanStart;
      for (int64_t r = 0; r < rowSpanSize; r++) {
        qBuf[r] = dstQ[r];
      }
      for (int64_t i = iStart; i < iEnd; i++) {
        int64_t lump = elim.colLump[i];
        int64_t lumpStart = skel.lumpStart[lump];
        int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
        int64_t chainColOrd = elim.chainColOrd[i];
        BASPACHO_CHECK_GE(chainColOrd, 1);

        int64_t ptr = skel.chainColPtr[lump] + chainColOrd;
        BASPACHO_CHECK_EQ(skel.chainRowSpan[ptr], rowSpan);
        const T* __restrict__ bPtr = data + skel.chainData[ptr];
        const T* __restrict__ cPtr = C + lumpStart;

        if (lumpSize == 3) {
          const T c0 = cPtr[0];
          const T c1 = cPtr[1];
          const T c2 = cPtr[2];
          for (int64_t r = 0; r < rowSpanSize; r++, bPtr += 3) {
            qBuf[r] -= bPtr[0] * c0 + bPtr[1] * c1 + bPtr[2] * c2;
          }
        } else if (lumpSize <= kSmallSolveMax) {
          for (int64_t r = 0; r < rowSpanSize; r++, bPtr += lumpSize) {
            T s = 0;
            for (int64_t k = 0; k < lumpSize; k++) {
              s += bPtr[k] * cPtr[k];
            }
            qBuf[r] -= s;
          }
        } else {
          Eigen::Map<const MatRMaj<T>> block(bPtr, rowSpanSize, lumpSize);
          VecMapK<T> vecC(cPtr, lumpSize);
          VecMap<T>(qBuf, rowSpanSize).noalias() -= block * vecC;
        }
      }
      for (int64_t r = 0; r < rowSpanSize; r++) {
        dstQ[r] = qBuf[r];
      }
      return;
    }

    if (rowSpanSize <= 16 && nRHS <= 8) {
      T qBuf[16 * 8];
      for (int64_t col = 0; col < nRHS; col++) {
        const T* __restrict__ src = C + rowSpanStart + col * ldc;
        T* __restrict__ dst = qBuf + col * rowSpanSize;
        for (int64_t r = 0; r < rowSpanSize; r++) {
          dst[r] = src[r];
        }
      }
      for (int64_t i = iStart; i < iEnd; i++) {
        int64_t lump = elim.colLump[i];
        int64_t lumpStart = skel.lumpStart[lump];
        int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
        int64_t chainColOrd = elim.chainColOrd[i];
        BASPACHO_CHECK_GE(chainColOrd, 1);

        int64_t ptr = skel.chainColPtr[lump] + chainColOrd;
        BASPACHO_CHECK_EQ(skel.chainRowSpan[ptr], rowSpan);
        const T* __restrict__ bPtr = data + skel.chainData[ptr];
        const T* __restrict__ cBase = C + lumpStart;

        if (lumpSize == 3) {
          T c0[8], c1[8], c2[8];
          for (int64_t col = 0; col < nRHS; col++) {
            const T* __restrict__ cc = cBase + col * ldc;
            c0[col] = cc[0];
            c1[col] = cc[1];
            c2[col] = cc[2];
          }
          for (int64_t col = 0; col < nRHS; col++) {
            const T x0 = c0[col], x1 = c1[col], x2 = c2[col];
            T* __restrict__ qc = qBuf + col * rowSpanSize;
            const T* __restrict__ br = bPtr;
            for (int64_t r = 0; r < rowSpanSize; r++, br += 3) {
              qc[r] -= br[0] * x0 + br[1] * x1 + br[2] * x2;
            }
          }
        } else if (lumpSize <= kSmallSolveMax) {
          for (int64_t col = 0; col < nRHS; col++) {
            const T* __restrict__ cc = cBase + col * ldc;
            T* __restrict__ qc = qBuf + col * rowSpanSize;
            const T* __restrict__ br = bPtr;
            for (int64_t r = 0; r < rowSpanSize; r++, br += lumpSize) {
              T s = 0;
              for (int64_t k = 0; k < lumpSize; k++) {
                s += br[k] * cc[k];
              }
              qc[r] -= s;
            }
          }
        } else {
          Eigen::Map<const MatRMaj<T>> block(bPtr, rowSpanSize, lumpSize);
          OuterStridedCMajMatK<T> matC(cBase, lumpSize, nRHS, OuterStride(ldc));
          Eigen::Map<MatCMaj<T>> matQBuf(qBuf, rowSpanSize, nRHS);
          matQBuf.noalias() -= block * matC;
        }
      }
      for (int64_t col = 0; col < nRHS; col++) {
        T* __restrict__ dst = C + rowSpanStart + col * ldc;
        const T* __restrict__ src = qBuf + col * rowSpanSize;
        for (int64_t r = 0; r < rowSpanSize; r++) {
          dst[r] = src[r];
        }
      }
      return;
    }

    OuterStridedCMajMatM<T> matQ(C + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));
    for (int64_t i = iStart; i < iEnd; i++) {
      int64_t lump = elim.colLump[i];
      int64_t lumpStart = skel.lumpStart[lump];
      int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
      int64_t chainColOrd = elim.chainColOrd[i];
      BASPACHO_CHECK_GE(chainColOrd, 1);

      int64_t ptr = skel.chainColPtr[lump] + chainColOrd;
      BASPACHO_CHECK_EQ(skel.chainRowSpan[ptr], rowSpan);
      int64_t blockPtr = skel.chainData[ptr];

      Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
      OuterStridedCMajMatK<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
      matQ.noalias() -= block * matC;
    }
  }

  static inline void sparseElimSolveLtLump(const CoalescedBlockMatrixSkel& skel, const T* data,
                                           int64_t lump, T* C, int64_t ldc, int64_t nRHS) {
    int64_t lumpStart = skel.lumpStart[lump];
    int64_t lumpSize = skel.lumpStart[lump + 1] - lumpStart;
    int64_t colStart = skel.chainColPtr[lump];
    int64_t colEnd = skel.chainColPtr[lump + 1];
    int64_t diagDataPtr = skel.chainData[colStart];

    if (nRHS == 1 && lumpSize <= 32) {
      T cBuf[32];
      T* __restrict__ dstC = C + lumpStart;
      for (int64_t k = 0; k < lumpSize; k++) {
        cBuf[k] = dstC[k];
      }
      if (lumpSize == 3) {
        T c0 = cBuf[0];
        T c1 = cBuf[1];
        T c2 = cBuf[2];
        for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
          int64_t rowSpan = skel.chainRowSpan[colPtr];
          int64_t rowSpanStart = skel.spanStart[rowSpan];
          int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
          const T* __restrict__ bPtr = data + skel.chainData[colPtr];
          const T* __restrict__ qPtr = C + rowSpanStart;
          for (int64_t r = 0; r < rowSpanSize; r++, bPtr += 3) {
            const T qr = qPtr[r];
            c0 -= bPtr[0] * qr;
            c1 -= bPtr[1] * qr;
            c2 -= bPtr[2] * qr;
          }
        }
        cBuf[0] = c0;
        cBuf[1] = c1;
        cBuf[2] = c2;
      } else {
        for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
          int64_t rowSpan = skel.chainRowSpan[colPtr];
          int64_t rowSpanStart = skel.spanStart[rowSpan];
          int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
          const T* __restrict__ bPtr = data + skel.chainData[colPtr];
          const T* __restrict__ qPtr = C + rowSpanStart;
          for (int64_t r = 0; r < rowSpanSize; r++, bPtr += lumpSize) {
            const T qr = qPtr[r];
            for (int64_t k = 0; k < lumpSize; k++) {
              cBuf[k] -= bPtr[k] * qr;
            }
          }
        }
      }
      smallSolveLt(data + diagDataPtr, lumpSize, cBuf, lumpSize, 1);
      for (int64_t k = 0; k < lumpSize; k++) {
        dstC[k] = cBuf[k];
      }
      return;
    }

    if (lumpSize <= kSmallSolveMax && nRHS <= 8) {
      T cBuf[kSmallSolveMax * 8];
      for (int64_t col = 0; col < nRHS; col++) {
        const T* __restrict__ src = C + lumpStart + col * ldc;
        T* __restrict__ dst = cBuf + col * lumpSize;
        for (int64_t k = 0; k < lumpSize; k++) {
          dst[k] = src[k];
        }
      }
      for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
        int64_t rowSpan = skel.chainRowSpan[colPtr];
        int64_t rowSpanStart = skel.spanStart[rowSpan];
        int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
        const T* __restrict__ bPtr = data + skel.chainData[colPtr];
        const T* __restrict__ qBase = C + rowSpanStart;

        if (lumpSize == 3) {
          for (int64_t col = 0; col < nRHS; col++) {
            const T* __restrict__ qc = qBase + col * ldc;
            T* __restrict__ cc = cBuf + col * 3;
            T c0 = cc[0], c1 = cc[1], c2 = cc[2];
            const T* __restrict__ br = bPtr;
            for (int64_t r = 0; r < rowSpanSize; r++, br += 3) {
              const T qr = qc[r];
              c0 -= br[0] * qr;
              c1 -= br[1] * qr;
              c2 -= br[2] * qr;
            }
            cc[0] = c0;
            cc[1] = c1;
            cc[2] = c2;
          }
        } else {
          for (int64_t col = 0; col < nRHS; col++) {
            const T* __restrict__ qc = qBase + col * ldc;
            T* __restrict__ cc = cBuf + col * lumpSize;
            const T* __restrict__ br = bPtr;
            for (int64_t r = 0; r < rowSpanSize; r++, br += lumpSize) {
              const T qr = qc[r];
              for (int64_t k = 0; k < lumpSize; k++) {
                cc[k] -= br[k] * qr;
              }
            }
          }
        }
      }
      smallSolveLt(data + diagDataPtr, lumpSize, cBuf, lumpSize, nRHS);
      for (int64_t col = 0; col < nRHS; col++) {
        T* __restrict__ dst = C + lumpStart + col * ldc;
        const T* __restrict__ src = cBuf + col * lumpSize;
        for (int64_t k = 0; k < lumpSize; k++) {
          dst[k] = src[k];
        }
      }
      return;
    }

    OuterStridedCMajMatM<T> matC(C + lumpStart, lumpSize, nRHS, OuterStride(ldc));
    for (int64_t colPtr = colStart + 1; colPtr < colEnd; colPtr++) {
      int64_t rowSpan = skel.chainRowSpan[colPtr];
      int64_t rowSpanStart = skel.spanStart[rowSpan];
      int64_t rowSpanSize = skel.spanStart[rowSpan + 1] - rowSpanStart;
      int64_t blockPtr = skel.chainData[colPtr];
      Eigen::Map<const MatRMaj<T>> block(data + blockPtr, rowSpanSize, lumpSize);
      OuterStridedCMajMatK<T> matQ(C + rowSpanStart, rowSpanSize, nRHS, OuterStride(ldc));
      matC.noalias() -= block.transpose() * matQ;
    }
    smallSolveLt(data + diagDataPtr, lumpSize, C + lumpStart, ldc, nRHS);
  }

  virtual void symm(const T* data, int64_t offM, int64_t n, const T* C, int64_t offC, int64_t ldc,
                    T* D, int64_t ldd, T alpha) override {
    auto timer = sym.symmStat.instance();
    Eigen::Map<const MatRMaj<T>> matA(data + offM, n, n);
    OuterStridedCMajMatK<T> matC(C + offC, n, nRHS, OuterStride(ldc));
    OuterStridedCMajMatM<T> matD(D + offC, n, nRHS, OuterStride(ldd));

    matD.noalias() += alpha * (matA.template selfadjointView<Eigen::Lower>() * matC);
  }

  virtual void solveL(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                      int64_t ldc) override {
    auto timer = sym.solveLStat.instance();
    if (n <= kSmallSolveMax) {
      smallSolveL(data + offM, n, C + offC, ldc, nRHS);
      return;
    }
    Eigen::Map<const MatRMaj<T>> matA(data + offM, n, n);
    if (nRHS == 1) {
      VecMap<T> vecC(C + offC, n);
      matA.template triangularView<Eigen::Lower>().solveInPlace(vecC);
    } else {
      OuterStridedCMajMatM<T> matC(C + offC, n, nRHS, OuterStride(ldc));
      matA.template triangularView<Eigen::Lower>().solveInPlace(matC);
    }
  }

  virtual void gemv(const T* data, int64_t offM, int64_t nRows, int64_t nCols, const T* A,
                    int64_t offA, int64_t lda, T alpha) override {
    auto timer = sym.solveGemvStat.instance();
    if ((int64_t)tmpBuf.size() < nRows * nRHS) {
      tmpBuf.resize(nRows * nRHS);
    }
    Eigen::Map<const MatRMaj<T>> matM(data + offM, nRows, nCols);
    if (nRHS == 1) {
      VecMapK<T> vecA(A + offA, nCols);
      VecMap<T> vecC(tmpBuf.data(), nRows);
      vecC.noalias() = alpha * (matM * vecA);
    } else if (nRHS <= 8) {
      // Strip-mine rows so each panel of M fits in L2 cache and is read once from L3/RAM
      // across all nRHS columns, while keeping Eigen's zero-packing 1D GEMV kernel.
      constexpr int64_t kTileElems = 16384;
      int64_t rowBlock = std::max<int64_t>(16, kTileElems / std::max<int64_t>(1, nCols));
      for (int64_t r0 = 0; r0 < nRows; r0 += rowBlock) {
        int64_t rb = std::min(rowBlock, nRows - r0);
        Eigen::Map<const MatRMaj<T>> matSub(data + offM + r0 * nCols, rb, nCols);
        for (int64_t c = 0; c < nRHS; c++) {
          VecMapK<T> vecA(A + offA + c * lda, nCols);
          VecMap<T> vecC(tmpBuf.data() + c * nRows + r0, rb);
          vecC.noalias() = alpha * (matSub * vecA);
        }
      }
    } else {
      OuterStridedCMajMatK<T> matA(A + offA, nCols, nRHS, OuterStride(lda));
      Eigen::Map<MatCMaj<T>> matC(tmpBuf.data(), nRows, nRHS);
      matC.noalias() = alpha * (matM * matA);
    }
  }

  virtual void solveLt(const T* data, int64_t offM, int64_t n, T* C, int64_t offC,
                       int64_t ldc) override {
    auto timer = sym.solveLtStat.instance();
    if (n <= kSmallSolveMax) {
      smallSolveLt(data + offM, n, C + offC, ldc, nRHS);
      return;
    }
    Eigen::Map<const MatRMaj<T>> matA(data + offM, n, n);
    if (nRHS == 1) {
      VecMap<T> vecC(C + offC, n);
      matA.template triangularView<Eigen::Lower>().adjoint().solveInPlace(vecC);
    } else {
      OuterStridedCMajMatM<T> matC(C + offC, n, nRHS, OuterStride(ldc));
      matA.template triangularView<Eigen::Lower>().adjoint().solveInPlace(matC);
    }
  }

  virtual void gemvT(const T* data, int64_t offM, int64_t nRows, int64_t nCols, T* A, int64_t offA,
                     int64_t lda, T alpha) override {
    auto timer = sym.solveGemvTStat.instance();
    Eigen::Map<const MatRMaj<T>> matM(data + offM, nRows, nCols);
    if (nRHS == 1) {
      VecMapK<T> vecC(tmpBuf.data(), nRows);
      VecMap<T> vecA(A + offA, nCols);
      vecA.noalias() += alpha * (matM.transpose() * vecC);
    } else if (nRHS <= 8) {
      constexpr int64_t kTileElems = 16384;
      int64_t rowBlock = std::max<int64_t>(16, kTileElems / std::max<int64_t>(1, nCols));
      for (int64_t r0 = 0; r0 < nRows; r0 += rowBlock) {
        int64_t rb = std::min(rowBlock, nRows - r0);
        Eigen::Map<const MatRMaj<T>> matSub(data + offM + r0 * nCols, rb, nCols);
        for (int64_t c = 0; c < nRHS; c++) {
          VecMapK<T> vecC(tmpBuf.data() + c * nRows + r0, rb);
          VecMap<T> vecA(A + offA + c * lda, nCols);
          vecA.noalias() += alpha * (matSub.transpose() * vecC);
        }
      }
    } else {
      OuterStridedCMajMatM<T> matA(A + offA, nCols, nRHS, OuterStride(lda));
      Eigen::Map<const MatCMaj<T>> matC(tmpBuf.data(), nRows, nRHS);
      matA.noalias() += alpha * (matM.transpose() * matC);
    }
  }

  const CpuBaseSymbolicCtx& sym;
  int64_t nRHS;
  std::vector<T> tmpBuf;
};

}  // end namespace BaSpaCho
