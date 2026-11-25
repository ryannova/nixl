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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_PLANNER_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_PLANNER_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nixlbench::m2n {

enum class Pattern {
    AllToAll,
    Reshard,
};

struct ByteInterval {
    size_t lo = 0;
    size_t hi = 0;

    [[nodiscard]] constexpr size_t
    len() const noexcept {
        return hi > lo ? (hi - lo) : 0;
    }

    [[nodiscard]] constexpr bool
    empty() const noexcept {
        return hi <= lo;
    }

    bool
    operator==(const ByteInterval &other) const noexcept = default;
};

struct TransferSlice {
    int initiator_idx = 0;      // i in [0, M)
    int target_idx = 0;         // j in [0, N)
    int initiator_rank = 0;     // global rank = i
    int target_rank = 0;        // global rank = M + j
    size_t local_offset = 0;    // byte offset inside initiator i's buffer
    size_t remote_offset = 0;   // byte offset inside target j's buffer
    size_t global_offset = 0;   // byte offset inside logical [0, total_bytes)
    size_t length = 0;          // slice length in bytes (> 0)
    size_t batch_idx = 0;       // batch index in [0, batch_size)

    bool
    operator==(const TransferSlice &other) const noexcept = default;
};

struct Plan {
    Pattern pattern = Pattern::AllToAll;
    int num_initiators = 0;       // M
    int num_targets = 0;          // N
    size_t block_size = 0;        // per-batch tensor bytes (reshard) or per-pair slice bytes (all_to_all)
    size_t batch_size = 1;        // batch count
    size_t total_bytes = 0;       // total unique bytes across the entire iteration
    std::vector<size_t> initiator_buffer_bytes; // size M: required bytes per initiator rank
    std::vector<size_t> target_buffer_bytes;    // size N: required bytes per target rank
    std::vector<TransferSlice> slices;          // ordered by (initiator_idx, target_idx, batch_idx)

    // Filter helpers
    [[nodiscard]] std::vector<TransferSlice>
    slicesForInitiator(int initiator_idx) const;

    [[nodiscard]] std::vector<TransferSlice>
    slicesForTarget(int target_idx) const;

    [[nodiscard]] std::vector<TransferSlice>
    slicesForPair(int initiator_idx, int target_idx) const;

    // Sorted unique target indices [0, N) that initiator i communicates with
    [[nodiscard]] std::vector<int>
    activeTargetIndicesForInitiator(int initiator_idx) const;

    // Sorted unique initiator indices [0, M) that target j communicates with
    [[nodiscard]] std::vector<int>
    activeInitiatorIndicesForTarget(int target_idx) const;

    // Total bytes transferred by initiator i in one iteration
    [[nodiscard]] size_t
    bytesForInitiator(int initiator_idx) const;

    // Total bytes transferred involving target j in one iteration
    [[nodiscard]] size_t
    bytesForTarget(int target_idx) const;
};

// Parse / format pattern string ("all_to_all" | "reshard")
[[nodiscard]] std::optional<Pattern>
parsePattern(std::string_view name) noexcept;

[[nodiscard]] const char *
patternName(Pattern pattern) noexcept;

// Unique NIXL agent names for manytomany ranks
[[nodiscard]] std::string
agentName(bool is_initiator, int global_rank);

// Role-local NIC/device selection for explicit --device_list entries.
// Maps initiators by rank % devices.size() and targets by (rank - num_initiator_dev) % devices.size()
// so symmetric/asymmetric multi-node runs align each rank to its own host's GPU PCIe root.
[[nodiscard]] std::string
selectDeviceForRank(const std::vector<std::string> &devices,
                    bool is_initiator,
                    int rank,
                    int num_initiator_dev);

// Balanced contiguous partition of [0, total_bytes) across `count` shards (`idx in [0, count)`).
// Handles arbitrary divisible and non-divisible `total_bytes` with max 1-byte imbalance.
[[nodiscard]] ByteInterval
shardRange(int idx, int count, size_t total_bytes);

// Build a reshard plan (NCCL nccl_m2n byte-interval intersection) over a logical tensor of
// `block_size` bytes per batch slot (`total_bytes = block_size * batch_size`).
[[nodiscard]] Plan
buildReshardPlan(int num_initiators,
                 int num_targets,
                 size_t block_size,
                 size_t batch_size = 1);

// Build a dense all-to-all KV disaggregation plan where every initiator i in [0, M) exchanges
// `block_size` bytes per batch slot with every target j in [0, N) at disjoint non-overlapping
// offsets (`total_bytes = M * N * block_size * batch_size`).
[[nodiscard]] Plan
buildAllToAllPlan(int num_initiators,
                  int num_targets,
                  size_t block_size,
                  size_t batch_size = 1);

// Unified dispatch
[[nodiscard]] Plan
buildPlan(Pattern pattern,
          int num_initiators,
          int num_targets,
          size_t block_size,
          size_t batch_size = 1);

// Required local buffer capacity for a single rank at maximum `(max_block_size, max_batch_size)`.
[[nodiscard]] size_t
requiredInitiatorBufferBytes(Pattern pattern,
                             int num_initiators,
                             int num_targets,
                             size_t max_block_size,
                             size_t max_batch_size);

[[nodiscard]] size_t
requiredTargetBufferBytes(Pattern pattern,
                          int num_initiators,
                          int num_targets,
                          size_t max_block_size,
                          size_t max_batch_size);

// Sorted union of active (initiator_idx, target_idx) pairs across a doubling block-size sweep
// `[start_block_size, max_block_size]`. Used for minimal peer metadata exchange.
[[nodiscard]] std::vector<std::pair<int, int>>
activePeerPairsForSweep(Pattern pattern,
                        int num_initiators,
                        int num_targets,
                        size_t start_block_size,
                        size_t max_block_size);

} // namespace nixlbench::m2n

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_PLANNER_H
