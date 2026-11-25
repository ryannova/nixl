/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "config.h"
#include "utils/m2n_verify.h"
#include "utils/neuron.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#if HAVE_CUDA
#include <cuda_runtime.h>
#elif HAVE_ROCM
#include <hip/hip_runtime.h>
#endif

namespace nixlbench::m2n {

namespace {

constexpr size_t kStagingChunkBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB bounded bounce buffer

inline void
storeLe64(uint8_t *dst, uint64_t val) noexcept {
    dst[0] = static_cast<uint8_t>(val & 0xFFU);
    dst[1] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
    dst[4] = static_cast<uint8_t>((val >> 32U) & 0xFFU);
    dst[5] = static_cast<uint8_t>((val >> 40U) & 0xFFU);
    dst[6] = static_cast<uint8_t>((val >> 48U) & 0xFFU);
    dst[7] = static_cast<uint8_t>((val >> 56U) & 0xFFU);
}

inline uint64_t
loadLe64(const uint8_t *src) noexcept {
    return static_cast<uint64_t>(src[0]) | (static_cast<uint64_t>(src[1]) << 8U) |
        (static_cast<uint64_t>(src[2]) << 16U) | (static_cast<uint64_t>(src[3]) << 24U) |
        (static_cast<uint64_t>(src[4]) << 32U) | (static_cast<uint64_t>(src[5]) << 40U) |
        (static_cast<uint64_t>(src[6]) << 48U) | (static_cast<uint64_t>(src[7]) << 56U);
}

} // namespace

std::string
VerifyMismatch::format() const {
    if (!has_mismatch) {
        return "OK (0 mismatches)";
    }
    std::ostringstream oss;
    oss << "rank=" << rank << " peer=" << peer_rank << " iter=" << iter
        << " local_off=" << local_offset << " global_off=" << global_offset << " expected=0x"
        << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(expected)
        << " actual=0x" << std::setw(2) << std::setfill('0') << static_cast<unsigned>(actual)
        << std::dec << " total_mismatches=" << total_mismatches;
    return oss.str();
}

void
fillHostSlice(uint8_t *dst,
              size_t len,
              size_t global_offset,
              uint64_t iter,
              int src_rank,
              int dst_rank,
              uint64_t salt) {
    if (len == 0 || dst == nullptr) {
        return;
    }
    const uint64_t seed = sliceSeed(iter, src_rank, dst_rank, salt);
    size_t i = 0;

    // Unaligned prefix until global_offset + i is a multiple of 8 bytes.
    while (i < len && ((global_offset + i) & 7U) != 0U) {
        dst[i] = expectedByte(global_offset + i, seed);
        ++i;
    }

    // Word-aligned body: 8 bytes per SplitMix64 evaluation.
    uint64_t word_idx = static_cast<uint64_t>(global_offset + i) >> 3U;
    while (i + 8U <= len) {
        storeLe64(dst + i, expectedWord(word_idx, seed));
        i += 8U;
        ++word_idx;
    }

    // Trailing tail bytes.
    while (i < len) {
        dst[i] = expectedByte(global_offset + i, seed);
        ++i;
    }
}

void
poisonHostSlice(uint8_t *dst, size_t len, uint64_t iter) {
    if (len == 0 || dst == nullptr) {
        return;
    }
    std::memset(dst, static_cast<int>(poisonByte(iter)), len);
}

VerifyMismatch
verifyHostSlice(const uint8_t *buf,
                size_t len,
                size_t local_offset_base,
                size_t global_offset_base,
                uint64_t iter,
                int my_rank,
                int peer_rank,
                int src_rank,
                int dst_rank,
                uint64_t salt) {
    VerifyMismatch res;
    if (len == 0 || buf == nullptr) {
        return res;
    }

    const uint64_t seed = sliceSeed(iter, src_rank, dst_rank, salt);
    auto recordByte = [&](size_t i, uint8_t exp, uint8_t act) {
        if (!res.has_mismatch) {
            res.has_mismatch = true;
            res.rank = my_rank;
            res.peer_rank = peer_rank;
            res.iter = iter;
            res.local_offset = local_offset_base + i;
            res.global_offset = global_offset_base + i;
            res.expected = exp;
            res.actual = act;
        }
        ++res.total_mismatches;
    };

    size_t i = 0;

    // Unaligned prefix
    while (i < len && ((global_offset_base + i) & 7U) != 0U) {
        const uint8_t exp = expectedByte(global_offset_base + i, seed);
        const uint8_t act = buf[i];
        if (act != exp) {
            recordByte(i, exp, act);
        }
        ++i;
    }

    // 8-byte fast path: single compare skips matching words immediately.
    uint64_t word_idx = static_cast<uint64_t>(global_offset_base + i) >> 3U;
    while (i + 8U <= len) {
        const uint64_t exp_word = expectedWord(word_idx, seed);
        const uint64_t act_word = loadLe64(buf + i);
        if (act_word != exp_word) [[unlikely]] {
            for (size_t b = 0; b < 8U; ++b) {
                const uint8_t exp = static_cast<uint8_t>((exp_word >> (b * 8U)) & 0xFFU);
                const uint8_t act = buf[i + b];
                if (act != exp) {
                    recordByte(i + b, exp, act);
                }
            }
        }
        i += 8U;
        ++word_idx;
    }

    // Trailing tail bytes
    while (i < len) {
        const uint8_t exp = expectedByte(global_offset_base + i, seed);
        const uint8_t act = buf[i];
        if (act != exp) {
            recordByte(i, exp, act);
        }
        ++i;
    }

    return res;
}

void
mergeMismatch(VerifyMismatch &accum, const VerifyMismatch &candidate) noexcept {
    if (!candidate.has_mismatch) {
        return;
    }
    if (!accum.has_mismatch) {
        accum = candidate;
    } else {
        accum.total_mismatches += candidate.total_mismatches;
    }
}

bool
fillMemorySlice(uintptr_t ptr,
                size_t len,
                bool is_vram,
                int dev_id,
                size_t global_offset,
                uint64_t iter,
                int src_rank,
                int dst_rank,
                uint64_t salt) {
    if (len == 0) {
        return true;
    }
    if (!is_vram) {
        fillHostSlice(reinterpret_cast<uint8_t *>(ptr), len, global_offset, iter, src_rank, dst_rank,
                      salt);
        return true;
    }

    const size_t chunk_cap = std::min(len, kStagingChunkBytes);
    std::vector<uint8_t> staging(chunk_cap);

    if (neuronCoreCount() > 0) {
        for (size_t off = 0; off < len; off += chunk_cap) {
            const size_t n = std::min(chunk_cap, len - off);
            fillHostSlice(staging.data(), n, global_offset + off, iter, src_rank, dst_rank, salt);
            if (neuronMemcpy(reinterpret_cast<void *>(ptr + off), staging.data(), n,
                             neuronMemcpyHostToDevice) != 0) {
                std::cerr << "Neuron: failed to copy verification slice H2D (dev=" << dev_id << ")"
                          << std::endl;
                return false;
            }
        }
        return true;
    }

#if HAVE_CUDA
    cudaError_t err = cudaSetDevice(dev_id);
    if (err != cudaSuccess) {
        std::cerr << "CUDA: cudaSetDevice(" << dev_id << ") failed in fillMemorySlice: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    for (size_t off = 0; off < len; off += chunk_cap) {
        const size_t n = std::min(chunk_cap, len - off);
        fillHostSlice(staging.data(), n, global_offset + off, iter, src_rank, dst_rank, salt);
        err = cudaMemcpy(
            reinterpret_cast<void *>(ptr + off), staging.data(), n, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            std::cerr << "CUDA: cudaMemcpy H2D failed in fillMemorySlice (dev=" << dev_id
                      << "): " << cudaGetErrorString(err) << std::endl;
            return false;
        }
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA: cudaDeviceSynchronize failed in fillMemorySlice: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
#elif HAVE_ROCM
    hipError_t err = hipSetDevice(dev_id);
    if (err != hipSuccess) {
        std::cerr << "HIP: hipSetDevice(" << dev_id << ") failed in fillMemorySlice: "
                  << hipGetErrorString(err) << std::endl;
        return false;
    }
    for (size_t off = 0; off < len; off += chunk_cap) {
        const size_t n = std::min(chunk_cap, len - off);
        fillHostSlice(staging.data(), n, global_offset + off, iter, src_rank, dst_rank, salt);
        err = hipMemcpy(
            reinterpret_cast<void *>(ptr + off), staging.data(), n, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            std::cerr << "HIP: hipMemcpy H2D failed in fillMemorySlice (dev=" << dev_id
                      << "): " << hipGetErrorString(err) << std::endl;
            return false;
        }
    }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        std::cerr << "HIP: hipDeviceSynchronize failed in fillMemorySlice: "
                  << hipGetErrorString(err) << std::endl;
        return false;
    }
    return true;
#else
    (void)dev_id;
    std::cerr << "VRAM verification not supported without CUDA, ROCm, or Neuron" << std::endl;
    return false;
#endif
}

bool
poisonMemorySlice(uintptr_t ptr, size_t len, bool is_vram, int dev_id, uint64_t iter) {
    if (len == 0) {
        return true;
    }
    const uint8_t sentinel = poisonByte(iter);
    if (!is_vram) {
        std::memset(reinterpret_cast<void *>(ptr), static_cast<int>(sentinel), len);
        return true;
    }

    if (neuronCoreCount() > 0) {
        if (neuronMemset(reinterpret_cast<void *>(ptr), sentinel, len) != 0) {
            std::cerr << "Neuron: neuronMemset failed in poisonMemorySlice" << std::endl;
            return false;
        }
        return true;
    }

#if HAVE_CUDA
    cudaError_t err = cudaSetDevice(dev_id);
    if (err != cudaSuccess) {
        std::cerr << "CUDA: cudaSetDevice(" << dev_id << ") failed in poisonMemorySlice: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    err = cudaMemset(reinterpret_cast<void *>(ptr), static_cast<int>(sentinel), len);
    if (err != cudaSuccess) {
        std::cerr << "CUDA: cudaMemset failed in poisonMemorySlice (dev=" << dev_id
                  << "): " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA: cudaDeviceSynchronize failed in poisonMemorySlice: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
#elif HAVE_ROCM
    hipError_t err = hipSetDevice(dev_id);
    if (err != hipSuccess) {
        std::cerr << "HIP: hipSetDevice(" << dev_id << ") failed in poisonMemorySlice: "
                  << hipGetErrorString(err) << std::endl;
        return false;
    }
    err = hipMemset(reinterpret_cast<void *>(ptr), static_cast<int>(sentinel), len);
    if (err != hipSuccess) {
        std::cerr << "HIP: hipMemset failed in poisonMemorySlice (dev=" << dev_id
                  << "): " << hipGetErrorString(err) << std::endl;
        return false;
    }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        std::cerr << "HIP: hipDeviceSynchronize failed in poisonMemorySlice: "
                  << hipGetErrorString(err) << std::endl;
        return false;
    }
    return true;
#else
    (void)dev_id;
    std::cerr << "VRAM verification not supported without CUDA, ROCm, or Neuron" << std::endl;
    return false;
#endif
}

bool
verifyMemorySlice(uintptr_t ptr,
                  size_t len,
                  bool is_vram,
                  int dev_id,
                  size_t local_offset_base,
                  size_t global_offset_base,
                  uint64_t iter,
                  int my_rank,
                  int peer_rank,
                  int src_rank,
                  int dst_rank,
                  uint64_t salt,
                  VerifyMismatch &out_mismatch) {
    out_mismatch = VerifyMismatch{};
    if (len == 0) {
        return true;
    }
    if (!is_vram) {
        out_mismatch = verifyHostSlice(reinterpret_cast<const uint8_t *>(ptr),
                                       len,
                                       local_offset_base,
                                       global_offset_base,
                                       iter,
                                       my_rank,
                                       peer_rank,
                                       src_rank,
                                       dst_rank,
                                       salt);
        return true;
    }

    const size_t chunk_cap = std::min(len, kStagingChunkBytes);
    std::vector<uint8_t> staging(chunk_cap);

    if (neuronCoreCount() > 0) {
        for (size_t off = 0; off < len; off += chunk_cap) {
            const size_t n = std::min(chunk_cap, len - off);
            if (neuronMemcpy(staging.data(), reinterpret_cast<void *>(ptr + off), n,
                             neuronMemcpyDeviceToHost) != 0) {
                std::cerr << "Neuron: neuronMemcpy D2H failed in verifyMemorySlice" << std::endl;
                return false;
            }
            const VerifyMismatch sub = verifyHostSlice(staging.data(),
                                                       n,
                                                       local_offset_base + off,
                                                       global_offset_base + off,
                                                       iter,
                                                       my_rank,
                                                       peer_rank,
                                                       src_rank,
                                                       dst_rank,
                                                       salt);
            mergeMismatch(out_mismatch, sub);
        }
        return true;
    }

#if HAVE_CUDA
    cudaError_t err = cudaSetDevice(dev_id);
    if (err != cudaSuccess) {
        std::cerr << "CUDA: cudaSetDevice(" << dev_id << ") failed in verifyMemorySlice: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    for (size_t off = 0; off < len; off += chunk_cap) {
        const size_t n = std::min(chunk_cap, len - off);
        err = cudaMemcpy(
            staging.data(), reinterpret_cast<const void *>(ptr + off), n, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            std::cerr << "CUDA: cudaMemcpy D2H failed in verifyMemorySlice (dev=" << dev_id
                      << "): " << cudaGetErrorString(err) << std::endl;
            return false;
        }
        const VerifyMismatch sub = verifyHostSlice(staging.data(),
                                                   n,
                                                   local_offset_base + off,
                                                   global_offset_base + off,
                                                   iter,
                                                   my_rank,
                                                   peer_rank,
                                                   src_rank,
                                                   dst_rank,
                                                   salt);
        mergeMismatch(out_mismatch, sub);
    }
    return true;
#elif HAVE_ROCM
    hipError_t err = hipSetDevice(dev_id);
    if (err != hipSuccess) {
        std::cerr << "HIP: hipSetDevice(" << dev_id << ") failed in verifyMemorySlice: "
                  << hipGetErrorString(err) << std::endl;
        return false;
    }
    for (size_t off = 0; off < len; off += chunk_cap) {
        const size_t n = std::min(chunk_cap, len - off);
        err = hipMemcpy(
            staging.data(), reinterpret_cast<const void *>(ptr + off), n, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            std::cerr << "HIP: hipMemcpy D2H failed in verifyMemorySlice (dev=" << dev_id
                      << "): " << hipGetErrorString(err) << std::endl;
            return false;
        }
        const VerifyMismatch sub = verifyHostSlice(staging.data(),
                                                   n,
                                                   local_offset_base + off,
                                                   global_offset_base + off,
                                                   iter,
                                                   my_rank,
                                                   peer_rank,
                                                   src_rank,
                                                   dst_rank,
                                                   salt);
        mergeMismatch(out_mismatch, sub);
    }
    return true;
#else
    (void)dev_id;
    std::cerr << "VRAM verification not supported without CUDA, ROCm, or Neuron" << std::endl;
    return false;
#endif
}

} // namespace nixlbench::m2n
