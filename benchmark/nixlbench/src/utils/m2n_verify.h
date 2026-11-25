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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_VERIFY_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_VERIFY_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace nixlbench::m2n {

// Invertible 64-bit SplitMix64 mixing permutation (bijection on uint64_t).
[[nodiscard]] inline uint64_t
splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Compute a deterministic, asymmetric seed keyed by (iter, src_rank, dst_rank, salt).
// Order of (src_rank, dst_rank) is intentionally non-commutative so swapped peer roles fail.
[[nodiscard]] inline uint64_t
sliceSeed(uint64_t iter, int src_rank, int dst_rank, uint64_t salt) noexcept {
    const uint64_t u_src = static_cast<uint64_t>(static_cast<uint32_t>(src_rank));
    const uint64_t u_dst = static_cast<uint64_t>(static_cast<uint32_t>(dst_rank));
    uint64_t h = splitmix64(salt ^ 0xa0761d6478bd642fULL);
    h = splitmix64(h ^ (iter + 1ULL));
    h = splitmix64(h ^ (u_src * 0xe7037ed1a0b428dbULL + 0x165667b19e3779f9ULL));
    h = splitmix64(h ^ (u_dst * 0x8ebc6af09c88c6e3ULL + 0x27d4eb2f165667c5ULL));
    return h;
}

// 64-bit pseudorandom word covering global byte indices [word_idx*8, word_idx*8 + 7].
[[nodiscard]] inline uint64_t
expectedWord(uint64_t word_idx, uint64_t seed) noexcept {
    return splitmix64(seed ^ (word_idx * 0x9e3779b97f4a7c15ULL));
}

// Expected byte at exact global logical offset `global_offset`.
[[nodiscard]] inline uint8_t
expectedByte(size_t global_offset, uint64_t seed) noexcept {
    const uint64_t word = expectedWord(static_cast<uint64_t>(global_offset) >> 3U, seed);
    const unsigned shift = static_cast<unsigned>(global_offset & 7U) * 8U;
    return static_cast<uint8_t>((word >> shift) & 0xFFU);
}

// Distinct per-iteration poison sentinel written to destination buffers before a checked transfer.
[[nodiscard]] inline uint8_t
poisonByte(uint64_t iter) noexcept {
    return static_cast<uint8_t>(0xDEU ^ static_cast<uint8_t>(iter & 0xFFU));
}

struct VerifyMismatch {
    bool has_mismatch = false;
    uint64_t total_mismatches = 0;
    int rank = -1;
    int peer_rank = -1;
    uint64_t iter = 0;
    size_t local_offset = 0;
    size_t global_offset = 0;
    uint8_t expected = 0;
    uint8_t actual = 0;

    [[nodiscard]] std::string
    format() const;
};

// Pure host-memory operations (used by DRAM path and unit tests).
void
fillHostSlice(uint8_t *dst,
              size_t len,
              size_t global_offset,
              uint64_t iter,
              int src_rank,
              int dst_rank,
              uint64_t salt);

void
poisonHostSlice(uint8_t *dst, size_t len, uint64_t iter);

[[nodiscard]] VerifyMismatch
verifyHostSlice(const uint8_t *buf,
                size_t len,
                size_t local_offset_base,
                size_t global_offset_base,
                uint64_t iter,
                int my_rank,
                int peer_rank,
                int src_rank,
                int dst_rank,
                uint64_t salt);

// Unified DRAM/VRAM operations (handles cudaSetDevice/hipSetDevice and chunked staging).
// Returns true on success (for verify, mismatch details returned in `out_mismatch`).
bool
fillMemorySlice(uintptr_t ptr,
                size_t len,
                bool is_vram,
                int dev_id,
                size_t global_offset,
                uint64_t iter,
                int src_rank,
                int dst_rank,
                uint64_t salt);

bool
poisonMemorySlice(uintptr_t ptr, size_t len, bool is_vram, int dev_id, uint64_t iter);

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
                  VerifyMismatch &out_mismatch);

// Merge `candidate` mismatch counts into `accum`, keeping the earliest first-mismatch sample.
void
mergeMismatch(VerifyMismatch &accum, const VerifyMismatch &candidate) noexcept;

} // namespace nixlbench::m2n

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_VERIFY_H
