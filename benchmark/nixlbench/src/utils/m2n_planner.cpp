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

#include "utils/m2n_planner.h"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace nixlbench::m2n {

namespace {

void
validateCounts(int num_initiators, int num_targets) {
    if (num_initiators <= 0 || num_targets <= 0) {
        throw std::invalid_argument("M-to-N planner requires num_initiators > 0 and num_targets > 0");
    }
}

size_t
checkedMul(size_t a, size_t b, const char *what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("size_t overflow computing ") + what);
    }
    return a * b;
}

} // namespace

std::optional<Pattern>
parsePattern(std::string_view name) noexcept {
    if (name == "all_to_all") {
        return Pattern::AllToAll;
    }
    if (name == "reshard") {
        return Pattern::Reshard;
    }
    return std::nullopt;
}

const char *
patternName(Pattern pattern) noexcept {
    switch (pattern) {
    case Pattern::AllToAll:
        return "all_to_all";
    case Pattern::Reshard:
        return "reshard";
    }
    return "unknown";
}

std::string
agentName(bool is_initiator, int global_rank) {
    return (is_initiator ? "initiator_" : "target_") + std::to_string(global_rank);
}

std::string
selectDeviceForRank(const std::vector<std::string> &devices,
                    bool is_initiator,
                    int rank,
                    int num_initiator_dev) {
    if (devices.empty() || devices[0] == "all") {
        return "all";
    }
    const int n = static_cast<int>(devices.size());
    const int local_idx = is_initiator ? rank : (rank - num_initiator_dev);
    const int safe_idx = (local_idx >= 0) ? (local_idx % n) : 0;
    return devices[static_cast<size_t>(safe_idx)];
}

ByteInterval
shardRange(int idx, int count, size_t total_bytes) {
    if (count <= 0) {
        throw std::invalid_argument("shardRange requires count > 0");
    }
    if (idx < 0 || idx >= count) {
        throw std::out_of_range("shardRange idx out of range");
    }
    const size_t n = static_cast<size_t>(count);
    const size_t k = static_cast<size_t>(idx);
    const size_t base = total_bytes / n;
    const size_t rem = total_bytes % n;
    const size_t lo = k * base + std::min(k, rem);
    const size_t len = base + (k < rem ? 1U : 0U);
    return ByteInterval{lo, lo + len};
}

std::vector<TransferSlice>
Plan::slicesForInitiator(int initiator_idx) const {
    std::vector<TransferSlice> out;
    for (const auto &s : slices) {
        if (s.initiator_idx == initiator_idx) {
            out.push_back(s);
        }
    }
    return out;
}

std::vector<TransferSlice>
Plan::slicesForTarget(int target_idx) const {
    std::vector<TransferSlice> out;
    for (const auto &s : slices) {
        if (s.target_idx == target_idx) {
            out.push_back(s);
        }
    }
    return out;
}

std::vector<TransferSlice>
Plan::slicesForPair(int initiator_idx, int target_idx) const {
    std::vector<TransferSlice> out;
    for (const auto &s : slices) {
        if (s.initiator_idx == initiator_idx && s.target_idx == target_idx) {
            out.push_back(s);
        }
    }
    return out;
}

std::vector<int>
Plan::activeTargetIndicesForInitiator(int initiator_idx) const {
    std::vector<int> out;
    for (const auto &s : slices) {
        if (s.initiator_idx == initiator_idx) {
            if (out.empty() || out.back() != s.target_idx) {
                out.push_back(s.target_idx);
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<int>
Plan::activeInitiatorIndicesForTarget(int target_idx) const {
    std::vector<int> out;
    for (const auto &s : slices) {
        if (s.target_idx == target_idx) {
            out.push_back(s.initiator_idx);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

size_t
Plan::bytesForInitiator(int initiator_idx) const {
    size_t total = 0;
    for (const auto &s : slices) {
        if (s.initiator_idx == initiator_idx) {
            total += s.length;
        }
    }
    return total;
}

size_t
Plan::bytesForTarget(int target_idx) const {
    size_t total = 0;
    for (const auto &s : slices) {
        if (s.target_idx == target_idx) {
            total += s.length;
        }
    }
    return total;
}

Plan
buildReshardPlan(int num_initiators,
                 int num_targets,
                 size_t block_size,
                 size_t batch_size) {
    validateCounts(num_initiators, num_targets);

    Plan plan;
    plan.pattern = Pattern::Reshard;
    plan.num_initiators = num_initiators;
    plan.num_targets = num_targets;
    plan.block_size = block_size;
    plan.batch_size = batch_size;
    plan.total_bytes = checkedMul(block_size, batch_size, "reshard total_bytes");
    plan.initiator_buffer_bytes.assign(static_cast<size_t>(num_initiators), 0);
    plan.target_buffer_bytes.assign(static_cast<size_t>(num_targets), 0);

    if (block_size == 0 || batch_size == 0) {
        return plan;
    }

    std::vector<ByteInterval> src(static_cast<size_t>(num_initiators));
    std::vector<ByteInterval> dst(static_cast<size_t>(num_targets));
    for (int i = 0; i < num_initiators; ++i) {
        src[static_cast<size_t>(i)] = shardRange(i, num_initiators, block_size);
        plan.initiator_buffer_bytes[static_cast<size_t>(i)] =
            checkedMul(src[static_cast<size_t>(i)].len(), batch_size, "initiator_buffer_bytes");
    }
    for (int j = 0; j < num_targets; ++j) {
        dst[static_cast<size_t>(j)] = shardRange(j, num_targets, block_size);
        plan.target_buffer_bytes[static_cast<size_t>(j)] =
            checkedMul(dst[static_cast<size_t>(j)].len(), batch_size, "target_buffer_bytes");
    }

    // Two-pointer sweep over sorted disjoint intervals produces every non-empty
    // intersection in O(M + N) per batch, ordered cleanly by (i, j, batch_idx).
    for (int i = 0; i < num_initiators; ++i) {
        const ByteInterval s_iv = src[static_cast<size_t>(i)];
        if (s_iv.empty()) {
            continue;
        }
        const size_t s_len = s_iv.len();
        for (int j = 0; j < num_targets; ++j) {
            const ByteInterval d_iv = dst[static_cast<size_t>(j)];
            if (d_iv.empty()) {
                continue;
            }
            const size_t lo = std::max(s_iv.lo, d_iv.lo);
            const size_t hi = std::min(s_iv.hi, d_iv.hi);
            if (hi <= lo) {
                continue;
            }
            const size_t d_len = d_iv.len();
            const size_t slice_len = hi - lo;
            const size_t base_local_off = lo - s_iv.lo;
            const size_t base_remote_off = lo - d_iv.lo;
            for (size_t b = 0; b < batch_size; ++b) {
                TransferSlice ts;
                ts.initiator_idx = i;
                ts.target_idx = j;
                ts.initiator_rank = i;
                ts.target_rank = num_initiators + j;
                ts.local_offset = b * s_len + base_local_off;
                ts.remote_offset = b * d_len + base_remote_off;
                ts.global_offset = b * block_size + lo;
                ts.length = slice_len;
                ts.batch_idx = b;
                plan.slices.push_back(ts);
            }
        }
    }

    return plan;
}

Plan
buildAllToAllPlan(int num_initiators,
                  int num_targets,
                  size_t block_size,
                  size_t batch_size) {
    validateCounts(num_initiators, num_targets);

    const size_t m = static_cast<size_t>(num_initiators);
    const size_t n = static_cast<size_t>(num_targets);

    Plan plan;
    plan.pattern = Pattern::AllToAll;
    plan.num_initiators = num_initiators;
    plan.num_targets = num_targets;
    plan.block_size = block_size;
    plan.batch_size = batch_size;

    const size_t per_init = checkedMul(checkedMul(batch_size, n, "a2a init slots"),
                                       block_size,
                                       "a2a initiator buffer");
    const size_t per_tgt = checkedMul(checkedMul(batch_size, m, "a2a tgt slots"),
                                      block_size,
                                      "a2a target buffer");
    plan.total_bytes = checkedMul(per_init, m, "a2a total_bytes");
    plan.initiator_buffer_bytes.assign(m, per_init);
    plan.target_buffer_bytes.assign(n, per_tgt);

    if (block_size == 0 || batch_size == 0) {
        return plan;
    }

    plan.slices.reserve(checkedMul(checkedMul(m, n, "a2a pairs"), batch_size, "a2a slices"));
    for (int i = 0; i < num_initiators; ++i) {
        const size_t ui = static_cast<size_t>(i);
        for (int j = 0; j < num_targets; ++j) {
            const size_t uj = static_cast<size_t>(j);
            for (size_t b = 0; b < batch_size; ++b) {
                TransferSlice ts;
                ts.initiator_idx = i;
                ts.target_idx = j;
                ts.initiator_rank = i;
                ts.target_rank = num_initiators + j;
                ts.local_offset = (b * n + uj) * block_size;
                ts.remote_offset = (b * m + ui) * block_size;
                ts.global_offset = ((b * m + ui) * n + uj) * block_size;
                ts.length = block_size;
                ts.batch_idx = b;
                plan.slices.push_back(ts);
            }
        }
    }

    return plan;
}

Plan
buildPlan(Pattern pattern,
          int num_initiators,
          int num_targets,
          size_t block_size,
          size_t batch_size) {
    switch (pattern) {
    case Pattern::AllToAll:
        return buildAllToAllPlan(num_initiators, num_targets, block_size, batch_size);
    case Pattern::Reshard:
        return buildReshardPlan(num_initiators, num_targets, block_size, batch_size);
    }
    throw std::invalid_argument("Unsupported M-to-N pattern");
}

size_t
requiredInitiatorBufferBytes(Pattern pattern,
                             int num_initiators,
                             int num_targets,
                             size_t max_block_size,
                             size_t max_batch_size) {
    validateCounts(num_initiators, num_targets);
    if (max_block_size == 0 || max_batch_size == 0) {
        return 0;
    }
    switch (pattern) {
    case Pattern::AllToAll:
        return checkedMul(
            checkedMul(static_cast<size_t>(num_targets), max_block_size, "a2a init row"),
            max_batch_size,
            "a2a init required buffer");
    case Pattern::Reshard: {
        // Shard 0 always holds ceil(max_block_size / M), the maximum shard length.
        const size_t max_shard = shardRange(0, num_initiators, max_block_size).len();
        return checkedMul(max_shard, max_batch_size, "reshard init required buffer");
    }
    }
    throw std::invalid_argument("Unsupported M-to-N pattern");
}

size_t
requiredTargetBufferBytes(Pattern pattern,
                          int num_initiators,
                          int num_targets,
                          size_t max_block_size,
                          size_t max_batch_size) {
    validateCounts(num_initiators, num_targets);
    if (max_block_size == 0 || max_batch_size == 0) {
        return 0;
    }
    switch (pattern) {
    case Pattern::AllToAll:
        return checkedMul(
            checkedMul(static_cast<size_t>(num_initiators), max_block_size, "a2a tgt row"),
            max_batch_size,
            "a2a tgt required buffer");
    case Pattern::Reshard: {
        // Shard 0 always holds ceil(max_block_size / N), the maximum shard length.
        const size_t max_shard = shardRange(0, num_targets, max_block_size).len();
        return checkedMul(max_shard, max_batch_size, "reshard tgt required buffer");
    }
    }
    throw std::invalid_argument("Unsupported M-to-N pattern");
}

std::vector<std::pair<int, int>>
activePeerPairsForSweep(Pattern pattern,
                        int num_initiators,
                        int num_targets,
                        size_t start_block_size,
                        size_t max_block_size) {
    validateCounts(num_initiators, num_targets);
    std::set<std::pair<int, int>> pairs;
    if (start_block_size == 0 || start_block_size > max_block_size) {
        return {};
    }

    if (pattern == Pattern::AllToAll) {
        std::vector<std::pair<int, int>> out;
        out.reserve(static_cast<size_t>(num_initiators) * static_cast<size_t>(num_targets));
        for (int i = 0; i < num_initiators; ++i) {
            for (int j = 0; j < num_targets; ++j) {
                out.emplace_back(i, j);
            }
        }
        return out;
    }

    for (size_t bs = start_block_size; bs <= max_block_size;) {
        const Plan p = buildReshardPlan(num_initiators, num_targets, bs, 1);
        for (const auto &s : p.slices) {
            pairs.emplace(s.initiator_idx, s.target_idx);
        }
        if (bs > max_block_size / 2) {
            break;
        }
        bs *= 2;
    }

    return std::vector<std::pair<int, int>>(pairs.begin(), pairs.end());
}

} // namespace nixlbench::m2n
