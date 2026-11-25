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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_METRICS_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_METRICS_H

#include "utils/m2n_verify.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace nixlbench::m2n {

inline constexpr const char *kMetricsSchemaName = "nixlbench.m2n.metrics";
inline constexpr int kMetricsSchemaVersion = 1;

struct LatencySummary {
    size_t count = 0;
    double min_us = 0.0;
    double avg_us = 0.0;
    double p50_us = 0.0;
    double p90_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
    double stddev_us = 0.0;
};

// Compute linear-interpolated percentile q in [0.0, 1.0] on an already-sorted non-empty vector.
[[nodiscard]] double
quantileSorted(const std::vector<double> &sorted, double q) noexcept;

// Compute min, avg, p50, p90, p95, p99, max, stddev from arbitrary unsorted samples (microseconds).
[[nodiscard]] LatencySummary
summarizeLatency(std::vector<double> samples);

// Compute GB/s using decimal 1e9 bytes/sec base (standard network/RDMA goodput definition).
[[nodiscard]] inline double
computeBandwidthGbps(uint64_t bytes, double elapsed_sec) noexcept {
    if (elapsed_sec <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(bytes) / (elapsed_sec * 1e9);
}

struct RankMetrics {
    int rank = 0;
    std::string agent_name;
    size_t active_peers = 0;
    uint64_t bytes_per_iter = 0;
    uint64_t total_bytes = 0;
    double wall_sec = 0.0;
    double bw_gbps = 0.0;
    LatencySummary latency;
};

struct ConsistencySummary {
    bool enabled = false;
    uint64_t rounds_run = 0;
    uint64_t rounds_passed = 0;
    uint64_t rounds_failed = 0;
    bool passed = true;
    uint64_t total_mismatches = 0;
    VerifyMismatch first_mismatch;
};

struct SoakWindow {
    uint64_t window_index = 0;
    double elapsed_sec = 0.0;
    double window_sec = 0.0;
    uint64_t start_iter = 0;
    uint64_t end_iter = 0;
    uint64_t iters = 0;
    uint64_t total_bytes = 0;
    double goodput_gbps = 0.0;
    LatencySummary latency;
    uint64_t checks_run = 0;
    uint64_t checks_failed = 0;
    uint64_t errors = 0;
    uint64_t timeouts = 0;
    uint64_t hangs = 0;
};

struct SizeResult {
    size_t block_size_bytes = 0;
    size_t batch_size = 1;
    std::string pattern;
    size_t logical_bytes_per_iter = 0;
    int warmup_iters = 0;
    uint64_t timed_iters = 0;
    uint64_t total_bytes = 0;
    double makespan_wall_sec = 0.0;
    double avg_rank_bw_gbps = 0.0;
    double min_rank_bw_gbps = 0.0;
    double max_rank_bw_gbps = 0.0;
    double sum_rank_bw_gbps = 0.0;
    double aggregate_goodput_gbps = 0.0;
    double baseline_bw_gbps = 0.0;
    double baseline_ratio = 0.0; // aggregate_goodput_gbps / baseline_bw_gbps (0 when unset)
    LatencySummary local_latency;
    LatencySummary makespan_latency;
    LatencySummary prepare_latency;
    LatencySummary post_latency;
    LatencySummary transfer_latency;
    std::vector<RankMetrics> initiator_ranks;
    ConsistencySummary consistency;
    uint64_t errors = 0;
    uint64_t timeouts = 0;
    uint64_t hangs = 0;
    bool soak_enabled = false;
    uint64_t soak_iters = 0;
    double soak_elapsed_sec = 0.0;
    double soak_p50_drift_pct = 0.0;
    double soak_p99_drift_pct = 0.0;
    std::vector<SoakWindow> soak_windows;
};

struct ConfigSnapshot {
    std::string runtime_type;
    std::string backend;
    std::string worker_type;
    std::string scheme;
    std::string mode;
    std::string m2n_pattern;
    std::string op_type;
    std::string initiator_seg_type;
    std::string target_seg_type;
    std::string device_list;
    int num_initiator_dev = 1;
    int num_target_dev = 1;
    int world_size = 2;
    size_t total_buffer_size = 0;
    size_t start_block_size = 0;
    size_t max_block_size = 0;
    size_t start_batch_size = 1;
    size_t max_batch_size = 1;
    int num_iter = 0;
    int warmup_iter = 0;
    int large_blk_iter_ftr = 16;
    int num_threads = 1;
    int pipeline_depth = 1;
    bool enable_pt = false;
    size_t progress_threads = 0;
    bool enable_vmm = false;
    bool use_hugepages = false;
    bool recreate_xfer = false;
    bool prepared_xfer = false;
    bool check_consistency = false;
    uint64_t verify_salt = 0;
    double xfer_timeout_sec = 0.0;
    double baseline_bw_gbps = 0.0;
    double soak_duration_sec = 0.0;
    double soak_report_interval_sec = 0.0;
    int soak_check_every = 0;
};

struct BenchmarkReport {
    std::string nixlbench_version = "1.5.2";
    std::string upstream_base_tag = "v1.5.2";
    std::string fork_branch = "feat/nixlbench-m2n-20261125";
    std::string git_commit = "unknown";
    std::string timestamp_utc;
    ConfigSnapshot config;
    std::vector<SizeResult> results;
};

// RFC 8259 JSON string escaper (returns string wrapped in double quotes).
[[nodiscard]] std::string
jsonQuote(std::string_view input);

// Return current UTC timestamp in ISO-8601 format (e.g. "2026-11-25T01:30:00Z").
[[nodiscard]] std::string
currentUtcTimestamp();

// Serialize a complete BenchmarkReport to formatted UTF-8 JSON.
[[nodiscard]] std::string
serializeReportJson(const BenchmarkReport &report);

// Write report atomically (write sibling temp file and rename when possible) to `path`.
// Returns true on success.
bool
writeReportJsonFile(const std::string &path, const BenchmarkReport &report, std::string &err_msg);

// Formatted console table helpers for scheme=manytomany.
void
printM2nTableHeader(std::ostream &os, bool has_baseline);

void
printM2nTableRow(std::ostream &os, const SizeResult &result, bool has_baseline);

void
printM2nSoakWindow(std::ostream &os, const SoakWindow &window, size_t block_size);

// Compute percentage drift between first and last soak windows containing actual latency
// samples (`latency.count > 0`). Ignores empty check-only windows so drift cannot become -100%.
void
computeSoakDriftPct(const std::vector<SoakWindow> &windows,
                    double &p50_drift_pct,
                    double &p99_drift_pct) noexcept;

} // namespace nixlbench::m2n

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_UTILS_M2N_METRICS_H
