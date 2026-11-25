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

#include <gtest/gtest.h>

#include "runtime/asio_runtime.h"
#include "utils/m2n_metrics.h"
#include "utils/m2n_planner.h"
#include "utils/m2n_verify.h"
#include "utils/utils.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace nixlbench::m2n;

// Helper that verifies a list of [lo, hi) intervals is an EXACT partition of [0, total_len)
// with zero gaps and zero overlaps.
void
assertExactPartition(std::vector<std::pair<size_t, size_t>> intervals,
                     size_t total_len,
                     const std::string &ctx) {
    if (total_len == 0) {
        EXPECT_TRUE(intervals.empty()) << ctx;
        return;
    }
    std::sort(intervals.begin(), intervals.end());
    size_t cursor = 0;
    for (const auto &[lo, hi] : intervals) {
        ASSERT_LT(lo, hi) << ctx << " zero/negative slice";
        ASSERT_EQ(lo, cursor) << ctx << " gap or overlap at byte " << cursor << " (got [" << lo
                              << ", " << hi << "))";
        cursor = hi;
    }
    ASSERT_EQ(cursor, total_len) << ctx << " incomplete coverage";
}

void
verifyPlanInvariants(const Plan &p, const std::string &label) {
    // 1. Verify global interval [0, p.total_bytes) exact partition.
    std::vector<std::pair<size_t, size_t>> global_ivs;
    global_ivs.reserve(p.slices.size());
    size_t sum_len = 0;
    for (const auto &s : p.slices) {
        EXPECT_GE(s.initiator_idx, 0) << label;
        EXPECT_LT(s.initiator_idx, p.num_initiators) << label;
        EXPECT_GE(s.target_idx, 0) << label;
        EXPECT_LT(s.target_idx, p.num_targets) << label;
        EXPECT_EQ(s.initiator_rank, s.initiator_idx) << label;
        EXPECT_EQ(s.target_rank, p.num_initiators + s.target_idx) << label;
        EXPECT_GT(s.length, 0U) << label;
        global_ivs.emplace_back(s.global_offset, s.global_offset + s.length);
        sum_len += s.length;
    }
    EXPECT_EQ(sum_len, p.total_bytes) << label;
    assertExactPartition(std::move(global_ivs), p.total_bytes, label + " global");

    // 2. Verify every initiator rank's local buffer [0, initiator_buffer_bytes[i]) exact partition.
    size_t init_sum = 0;
    for (int i = 0; i < p.num_initiators; ++i) {
        std::vector<std::pair<size_t, size_t>> ivs;
        for (const auto &s : p.slicesForInitiator(i)) {
            ivs.emplace_back(s.local_offset, s.local_offset + s.length);
        }
        const size_t expected = p.initiator_buffer_bytes[static_cast<size_t>(i)];
        assertExactPartition(std::move(ivs), expected, label + " init[" + std::to_string(i) + "]");
        EXPECT_EQ(p.bytesForInitiator(i), expected) << label;
        init_sum += expected;
    }
    EXPECT_EQ(init_sum, p.total_bytes) << label;

    // 3. Verify every target rank's remote buffer [0, target_buffer_bytes[j]) exact partition.
    size_t tgt_sum = 0;
    for (int j = 0; j < p.num_targets; ++j) {
        std::vector<std::pair<size_t, size_t>> ivs;
        for (const auto &s : p.slicesForTarget(j)) {
            ivs.emplace_back(s.remote_offset, s.remote_offset + s.length);
        }
        const size_t expected = p.target_buffer_bytes[static_cast<size_t>(j)];
        assertExactPartition(std::move(ivs), expected, label + " tgt[" + std::to_string(j) + "]");
        EXPECT_EQ(p.bytesForTarget(j), expected) << label;
        tgt_sum += expected;
    }
    EXPECT_EQ(tgt_sum, p.total_bytes) << label;
}

TEST(M2nPlannerTest, PatternAndAgentNaming) {
    EXPECT_EQ(parsePattern("all_to_all"), Pattern::AllToAll);
    EXPECT_EQ(parsePattern("reshard"), Pattern::Reshard);
    EXPECT_EQ(parsePattern("invalid"), std::nullopt);
    EXPECT_STREQ(patternName(Pattern::AllToAll), "all_to_all");
    EXPECT_STREQ(patternName(Pattern::Reshard), "reshard");
    EXPECT_EQ(agentName(true, 0), "initiator_0");
    EXPECT_EQ(agentName(true, 3), "initiator_3");
    EXPECT_EQ(agentName(false, 4), "target_4");
}

TEST(M2nPlannerTest, ReshardMatrixExactCoverage) {
    const std::vector<std::pair<int, int>> ratios = {
        {1, 1}, {2, 2}, {4, 4}, {8, 8},
        {1, 2}, {2, 1}, {2, 4}, {4, 2}, {4, 8}, {8, 4},
        {2, 3}, {3, 2}, {3, 5}, {5, 3}, {1, 3}, {3, 1},
        {3, 4}, {4, 3}, {7, 4}, {4, 7}, {5, 7}, {8, 3},
    };
    const std::vector<size_t> sizes = {
        0, 1, 3, 5, 7, 13, 255, 256, 257, 4096, 4097, 65537, 1000000,
    };
    const std::vector<size_t> batches = {1, 3};

    for (const auto &[m, n] : ratios) {
        for (size_t sz : sizes) {
            for (size_t b : batches) {
                const Plan p = buildReshardPlan(m, n, sz, b);
                const std::string tag = "reshard " + std::to_string(m) + ":" + std::to_string(n) +
                    " sz=" + std::to_string(sz) + " b=" + std::to_string(b);
                verifyPlanInvariants(p, tag);
                EXPECT_EQ(p.total_bytes, sz * b) << tag;
            }
        }
    }
}

TEST(M2nPlannerTest, ReshardMinimalEdgeCount) {
    // 8:8 reshard is strictly diagonal (8 peer edges, not 64).
    const Plan p88 = buildReshardPlan(8, 8, 65536, 1);
    EXPECT_EQ(p88.slices.size(), 8U);
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(p88.activeTargetIndicesForInitiator(i), std::vector<int>({i}));
        EXPECT_EQ(p88.activeInitiatorIndicesForTarget(i), std::vector<int>({i}));
    }

    // 2:3 reshard over 4096 bytes:
    // src: [0, 2048), [2048, 4096)
    // dst: [0, 1366), [1366, 2731), [2731, 4096)
    // Active edges: (0,0), (0,1), (1,1), (1,2) -> 4 edges (<= M + N - 1)
    const Plan p23 = buildReshardPlan(2, 3, 4096, 1);
    ASSERT_EQ(p23.slices.size(), 4U);
    EXPECT_EQ(p23.activeTargetIndicesForInitiator(0), (std::vector<int>{0, 1}));
    EXPECT_EQ(p23.activeTargetIndicesForInitiator(1), (std::vector<int>{1, 2}));
    EXPECT_EQ(p23.activeInitiatorIndicesForTarget(0), (std::vector<int>{0}));
    EXPECT_EQ(p23.activeInitiatorIndicesForTarget(1), (std::vector<int>{0, 1}));
    EXPECT_EQ(p23.activeInitiatorIndicesForTarget(2), (std::vector<int>{1}));

    // Sweep pairs for 8:8 reshard across 4KiB..64MiB stays strictly 8 pairs.
    const auto sweep88 = activePeerPairsForSweep(Pattern::Reshard, 8, 8, 4096, 64U * 1024U * 1024U);
    EXPECT_EQ(sweep88.size(), 8U);
}

TEST(M2nPlannerTest, AllToAllMatrixExactDisjointSlots) {
    const std::vector<std::pair<int, int>> ratios = {
        {1, 1}, {2, 2}, {4, 4}, {8, 8},
        {1, 2}, {2, 1}, {2, 4}, {4, 2}, {4, 8}, {8, 4},
        {2, 3}, {3, 2}, {3, 5}, {5, 3}, {1, 3}, {7, 4},
    };
    const std::vector<size_t> sizes = {0, 1, 64, 4096, 4097};
    const std::vector<size_t> batches = {1, 2, 3};

    for (const auto &[m, n] : ratios) {
        for (size_t sz : sizes) {
            for (size_t b : batches) {
                const Plan p = buildAllToAllPlan(m, n, sz, b);
                const std::string tag = "all_to_all " + std::to_string(m) + ":" +
                    std::to_string(n) + " sz=" + std::to_string(sz) + " b=" + std::to_string(b);
                verifyPlanInvariants(p, tag);
                EXPECT_EQ(p.total_bytes,
                          static_cast<size_t>(m) * static_cast<size_t>(n) * sz * b);
                if (sz > 0) {
                    EXPECT_EQ(p.slices.size(),
                              static_cast<size_t>(m) * static_cast<size_t>(n) * b);
                }
            }
        }
    }

    const auto sweep23 = activePeerPairsForSweep(Pattern::AllToAll, 2, 3, 4096, 65536);
    EXPECT_EQ(sweep23.size(), 6U);
}

TEST(M2nPlannerTest, RequiredBufferFootprintsAndInvalidArgs) {
    EXPECT_EQ(requiredInitiatorBufferBytes(Pattern::AllToAll, 2, 3, 4096, 2), 3U * 4096U * 2U);
    EXPECT_EQ(requiredTargetBufferBytes(Pattern::AllToAll, 2, 3, 4096, 2), 2U * 4096U * 2U);
    EXPECT_EQ(requiredInitiatorBufferBytes(Pattern::Reshard, 2, 3, 4096, 2), 2048U * 2U);
    EXPECT_EQ(requiredTargetBufferBytes(Pattern::Reshard, 2, 3, 4096, 2), 1366U * 2U);

    EXPECT_THROW((void)buildReshardPlan(0, 2, 4096, 1), std::invalid_argument);
    EXPECT_THROW((void)buildAllToAllPlan(2, 0, 4096, 1), std::invalid_argument);
    EXPECT_THROW((void)shardRange(3, 3, 100), std::out_of_range);
}

TEST(M2nPlannerTest, EndToEndSimulatedReshardAndAllToAllCopy) {
    constexpr uint64_t salt = 0xCAFEBABE12345678ULL;
    for (Pattern pat : {Pattern::Reshard, Pattern::AllToAll}) {
        const Plan p = buildPlan(pat, 3, 4, 4099, 2);
        std::vector<std::vector<uint8_t>> init_bufs(3);
        std::vector<std::vector<uint8_t>> tgt_bufs(4);
        for (int i = 0; i < 3; ++i) {
            init_bufs[static_cast<size_t>(i)].resize(p.initiator_buffer_bytes[static_cast<size_t>(i)],
                                                     0);
        }
        for (int j = 0; j < 4; ++j) {
            tgt_bufs[static_cast<size_t>(j)].resize(p.target_buffer_bytes[static_cast<size_t>(j)]);
            poisonHostSlice(tgt_bufs[static_cast<size_t>(j)].data(),
                            tgt_bufs[static_cast<size_t>(j)].size(),
                            /*iter=*/7);
        }
        // Initiators fill their slices
        for (const auto &s : p.slices) {
            fillHostSlice(init_bufs[static_cast<size_t>(s.initiator_idx)].data() + s.local_offset,
                          s.length,
                          s.global_offset,
                          7,
                          s.initiator_rank,
                          s.target_rank,
                          salt);
        }
        // Copy every slice from initiator to target
        for (const auto &s : p.slices) {
            std::memcpy(tgt_bufs[static_cast<size_t>(s.target_idx)].data() + s.remote_offset,
                        init_bufs[static_cast<size_t>(s.initiator_idx)].data() + s.local_offset,
                        s.length);
        }
        // Targets verify every slice
        for (const auto &s : p.slices) {
            const VerifyMismatch mm = verifyHostSlice(
                tgt_bufs[static_cast<size_t>(s.target_idx)].data() + s.remote_offset,
                s.length,
                s.remote_offset,
                s.global_offset,
                7,
                s.target_rank,
                s.initiator_rank,
                s.initiator_rank,
                s.target_rank,
                salt);
            EXPECT_FALSE(mm.has_mismatch) << mm.format();
        }
    }
}

TEST(M2nVerifyTest, ExactByteAlignmentAndReferenceMatch) {
    constexpr uint64_t salt = 0x5A17C0FFEEULL;
    const uint64_t iter = 42;
    const int src = 1;
    const int dst = 4;
    const uint64_t seed = sliceSeed(iter, src, dst, salt);

    for (size_t global_off : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{8}, size_t{13},
                              size_t{255}, size_t{256}, size_t{4097}}) {
        for (size_t len : {size_t{1}, size_t{2}, size_t{7}, size_t{8}, size_t{9}, size_t{15},
                           size_t{16}, size_t{17}, size_t{63}, size_t{257}, size_t{1025}}) {
            std::vector<uint8_t> buf(len, 0);
            fillHostSlice(buf.data(), len, global_off, iter, src, dst, salt);
            for (size_t i = 0; i < len; ++i) {
                ASSERT_EQ(buf[i], expectedByte(global_off + i, seed))
                    << "off=" << global_off << " len=" << len << " i=" << i;
            }
            const VerifyMismatch mm =
                verifyHostSlice(buf.data(), len, 100, global_off, iter, dst, src, src, dst, salt);
            EXPECT_FALSE(mm.has_mismatch) << mm.format();
            EXPECT_EQ(mm.total_mismatches, 0U);
        }
    }
}

TEST(M2nVerifyTest, CatchesSingleByteFlipShiftPeerSwapTruncationAndStaleIter) {
    constexpr uint64_t salt = 0x5A17C0FFEEULL;
    constexpr size_t kLen = 4096;
    std::vector<uint8_t> buf(kLen);

    // Reference valid buffer
    fillHostSlice(buf.data(), kLen, 13, /*iter=*/5, /*src=*/0, /*dst=*/3, salt);
    ASSERT_FALSE(verifyHostSlice(buf.data(), kLen, 0, 13, 5, 3, 0, 0, 3, salt).has_mismatch);

    // 1. Single-bit flip in unaligned prefix, body, and tail
    for (size_t pos : {size_t{0}, size_t{2}, size_t{777}, kLen - 1U}) {
        auto corrupt = buf;
        const uint8_t orig = corrupt[pos];
        corrupt[pos] ^= 0x01U;
        const VerifyMismatch mm = verifyHostSlice(corrupt.data(), kLen, 64, 13, 5, 3, 0, 0, 3, salt);
        EXPECT_TRUE(mm.has_mismatch);
        EXPECT_EQ(mm.total_mismatches, 1U);
        EXPECT_EQ(mm.rank, 3);
        EXPECT_EQ(mm.peer_rank, 0);
        EXPECT_EQ(mm.iter, 5U);
        EXPECT_EQ(mm.local_offset, 64U + pos);
        EXPECT_EQ(mm.global_offset, 13U + pos);
        EXPECT_EQ(mm.expected, orig);
        EXPECT_EQ(mm.actual, static_cast<uint8_t>(orig ^ 0x01U));
    }

    // 2. 256-byte offset shift (must catch — NO % 256 aliasing!)
    std::vector<uint8_t> shifted256(kLen);
    fillHostSlice(shifted256.data(), kLen, 13 + 256, 5, 0, 3, salt);
    const VerifyMismatch mm256 =
        verifyHostSlice(shifted256.data(), kLen, 0, 13, 5, 3, 0, 0, 3, salt);
    EXPECT_TRUE(mm256.has_mismatch);
    EXPECT_GT(mm256.total_mismatches, kLen * 90U / 100U);

    // 3. 1-byte and 8-byte shift
    std::vector<uint8_t> shifted8(kLen);
    fillHostSlice(shifted8.data(), kLen, 13 + 8, 5, 0, 3, salt);
    EXPECT_TRUE(verifyHostSlice(shifted8.data(), kLen, 0, 13, 5, 3, 0, 0, 3, salt).has_mismatch);

    // 4. Peer swap (initiator swapped: src=1 instead of 0; target swapped: dst=4 instead of 3;
    //    direction reversed: (3, 0) instead of (0, 3))
    EXPECT_TRUE(verifyHostSlice(buf.data(), kLen, 0, 13, 5, 3, 1, 1, 3, salt).has_mismatch);
    EXPECT_TRUE(verifyHostSlice(buf.data(), kLen, 0, 13, 5, 4, 0, 0, 4, salt).has_mismatch);
    EXPECT_TRUE(verifyHostSlice(buf.data(), kLen, 0, 13, 5, 0, 3, 3, 0, salt).has_mismatch);

    // 5. Truncation / untransferred tail poisoned with 0xDE ^ (iter & 0xFF)
    auto trunc = buf;
    poisonHostSlice(trunc.data() + kLen - 128, 128, /*iter=*/5);
    const VerifyMismatch mmt = verifyHostSlice(trunc.data(), kLen, 0, 13, 5, 3, 0, 0, 3, salt);
    EXPECT_TRUE(mmt.has_mismatch);
    EXPECT_GE(mmt.local_offset, kLen - 128U);
    EXPECT_GT(mmt.total_mismatches, 100U);

    // 6. Stale iteration reuse (iter 4 data checked against iter 5)
    EXPECT_TRUE(verifyHostSlice(buf.data(), kLen, 0, 13, /*iter=*/6, 3, 0, 0, 3, salt).has_mismatch);

    // 7. Salt mismatch
    EXPECT_TRUE(verifyHostSlice(buf.data(), kLen, 0, 13, 5, 3, 0, 0, 3, salt + 1).has_mismatch);

    // 8. Poison distinct across sequential iterations
    EXPECT_EQ(poisonByte(0), 0xDEU);
    EXPECT_EQ(poisonByte(1), static_cast<uint8_t>(0xDEU ^ 1U));
    EXPECT_NE(poisonByte(5), poisonByte(6));
}

TEST(M2nMetricsTest, PercentileAndBandwidthMath) {
    // Empty
    const auto empty = summarizeLatency({});
    EXPECT_EQ(empty.count, 0U);
    EXPECT_DOUBLE_EQ(empty.avg_us, 0.0);

    // Singleton
    const auto one = summarizeLatency({42.5});
    EXPECT_EQ(one.count, 1U);
    EXPECT_DOUBLE_EQ(one.min_us, 42.5);
    EXPECT_DOUBLE_EQ(one.p50_us, 42.5);
    EXPECT_DOUBLE_EQ(one.p95_us, 42.5);
    EXPECT_DOUBLE_EQ(one.p99_us, 42.5);
    EXPECT_DOUBLE_EQ(one.max_us, 42.5);
    EXPECT_DOUBLE_EQ(one.stddev_us, 0.0);

    // 1..101 (shuffled + one NaN ignored)
    std::vector<double> vals;
    for (int i = 100; i >= 0; --i) {
        vals.push_back(static_cast<double>(i));
    }
    vals.push_back(std::numeric_limits<double>::quiet_NaN());
    const auto s = summarizeLatency(vals);
    EXPECT_EQ(s.count, 101U);
    EXPECT_DOUBLE_EQ(s.min_us, 0.0);
    EXPECT_DOUBLE_EQ(s.avg_us, 50.0);
    EXPECT_DOUBLE_EQ(s.p50_us, 50.0);
    EXPECT_DOUBLE_EQ(s.p90_us, 90.0);
    EXPECT_DOUBLE_EQ(s.p95_us, 95.0);
    EXPECT_DOUBLE_EQ(s.p99_us, 99.0);
    EXPECT_DOUBLE_EQ(s.max_us, 100.0);
    EXPECT_LE(s.min_us, s.p50_us);
    EXPECT_LE(s.p50_us, s.p90_us);
    EXPECT_LE(s.p90_us, s.p95_us);
    EXPECT_LE(s.p95_us, s.p99_us);
    EXPECT_LE(s.p99_us, s.max_us);

    // Legacy xferMetricStats p50 check
    xferMetricStats ms;
    ms.add(10.0);
    ms.add(30.0);
    ms.add(20.0);
    ms.add(40.0);
    EXPECT_DOUBLE_EQ(ms.p50(), 25.0);
    EXPECT_DOUBLE_EQ(ms.min(), 10.0);
    EXPECT_DOUBLE_EQ(ms.max(), 40.0);
    EXPECT_DOUBLE_EQ(ms.avg(), 25.0);

    // Decimal 1e9 GB/s calculation
    EXPECT_NEAR(computeBandwidthGbps(1000000000ULL, 0.5), 2.0, 1e-12);
    EXPECT_DOUBLE_EQ(computeBandwidthGbps(1000ULL, 0.0), 0.0);
}

TEST(M2nMetricsTest, JsonSerializationAndFileWrite) {
    EXPECT_EQ(jsonQuote("a\"b\\c\n\t\x01"), "\"a\\\"b\\\\c\\n\\t\\u0001\"");

    BenchmarkReport rep;
    rep.timestamp_utc = "2026-11-25T01:30:00Z";
    rep.git_commit = "deadbeef1234";
    rep.config.runtime_type = "ASIO";
    rep.config.backend = "UCX";
    rep.config.worker_type = "nixl";
    rep.config.scheme = "manytomany";
    rep.config.mode = "SG";
    rep.config.m2n_pattern = "reshard";
    rep.config.op_type = "WRITE";
    rep.config.initiator_seg_type = "DRAM";
    rep.config.target_seg_type = "DRAM";
    rep.config.num_initiator_dev = 2;
    rep.config.num_target_dev = 3;
    rep.config.world_size = 5;
    rep.config.baseline_bw_gbps = 50.0;

    SizeResult sr;
    sr.block_size_bytes = 65536;
    sr.batch_size = 1;
    sr.pattern = "reshard";
    sr.logical_bytes_per_iter = 65536;
    sr.timed_iters = 10;
    sr.total_bytes = 655360;
    sr.makespan_wall_sec = 0.001;
    sr.avg_rank_bw_gbps = 0.32768;
    sr.aggregate_goodput_gbps = 0.65536;
    sr.baseline_bw_gbps = 50.0;
    sr.baseline_ratio = 0.65536 / 50.0;
    sr.local_latency = summarizeLatency({10.0, 20.0, 30.0});
    sr.makespan_latency = summarizeLatency({12.0, 22.0, 35.0});
    sr.consistency.enabled = true;
    sr.consistency.rounds_run = 2;
    sr.consistency.rounds_passed = 1;
    sr.consistency.rounds_failed = 1;
    sr.consistency.passed = false;
    sr.consistency.total_mismatches = 7;
    sr.consistency.first_mismatch = VerifyMismatch{
        true, 7, 3, 1, 2, 128, 4224, 0xAB, 0xCD};
    sr.soak_enabled = true;
    sr.soak_iters = 100;
    sr.soak_elapsed_sec = 5.0;
    SoakWindow sw;
    sw.window_index = 0;
    sw.elapsed_sec = 5.0;
    sw.iters = 100;
    sw.goodput_gbps = 0.65;
    sw.latency = summarizeLatency({10.0, 15.0, 25.0});
    sr.soak_windows.push_back(sw);
    rep.results.push_back(sr);

    const std::string json = serializeReportJson(rep);
    EXPECT_NE(json.find("\"schema\": \"nixlbench.m2n.metrics\""), std::string::npos);
    EXPECT_NE(json.find("\"schema_version\": 1"), std::string::npos);
    EXPECT_NE(json.find("\"kind\": \"local_fork_branch\""), std::string::npos);
    EXPECT_NE(json.find("\"passed\": false"), std::string::npos);
    EXPECT_NE(json.find("\"consistency_passed\": false"), std::string::npos);
    EXPECT_NE(json.find("\"expected\": \"0xab\""), std::string::npos);
    EXPECT_NE(json.find("\"actual\": \"0xcd\""), std::string::npos);
    EXPECT_NE(json.find("\"soak_iters\": 100"), std::string::npos);

    const std::string out_path = "/tmp/nixlbench_m2n_unit_test_report.json";
    std::string err;
    ASSERT_TRUE(writeReportJsonFile(out_path, rep, err)) << err;
    std::ifstream ifs(out_path);
    ASSERT_TRUE(ifs.is_open());
    const std::string read_back((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
    EXPECT_EQ(read_back, json);
    std::error_code ec;
    std::filesystem::remove(out_path, ec);
}

TEST(AsioHubRuntimeTest, MultiRankBarrierP2pBroadcastReduceAndGather) {
    constexpr int kWorld = 5; // mimics 2:3 non-divisible M:N
    auto hub = std::make_unique<xferBenchAsioRT>("127.0.0.1", 0, kWorld, 0, 10.0, 10.0);
    ASSERT_TRUE(hub->isReady()) << hub->lastError();
    ASSERT_EQ(hub->getRank(), 0);
    ASSERT_EQ(hub->getSize(), kWorld);
    const uint16_t port = hub->boundPort();
    ASSERT_GT(port, 0U);

    std::vector<std::unique_ptr<xferBenchAsioRT>> nodes(kWorld);
    nodes[0] = std::move(hub);

    // Connect all 4 clients concurrently with auto-assigned ranks (-1)
    std::vector<std::thread> init_threads;
    for (int i = 1; i < kWorld; ++i) {
        init_threads.emplace_back([&, i]() {
            nodes[static_cast<size_t>(i)] =
                std::make_unique<xferBenchAsioRT>("127.0.0.1", port, kWorld, -1, 10.0, 10.0);
        });
    }
    for (auto &t : init_threads) {
        t.join();
    }

    // Reorder pointer array by assigned rank and verify unique permutation [0, kWorld).
    std::vector<xferBenchAsioRT *> by_rank(kWorld, nullptr);
    std::set<int> seen_ranks;
    for (int i = 0; i < kWorld; ++i) {
        ASSERT_TRUE(nodes[static_cast<size_t>(i)]->isReady())
            << nodes[static_cast<size_t>(i)]->lastError();
        const int r = nodes[static_cast<size_t>(i)]->getRank();
        ASSERT_GE(r, 0);
        ASSERT_LT(r, kWorld);
        seen_ranks.insert(r);
        by_rank[static_cast<size_t>(r)] = nodes[static_cast<size_t>(i)].get();
    }
    ASSERT_EQ(seen_ranks.size(), static_cast<size_t>(kWorld));

    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (int r = 0; r < kWorld; ++r) {
        workers.emplace_back([&, r]() {
            auto *rt = by_rank[static_cast<size_t>(r)];

            // 1. Multiple consecutive barriers
            if (rt->barrier("start") != 0 || rt->barrier("round2") != 0) {
                ++failures;
                return;
            }

            // 2. Non-hub point-to-point sendInt/recvInt & sendChar/recvChar (full all-pairs)
            for (int peer = 0; peer < kWorld; ++peer) {
                if (peer == r) {
                    continue;
                }
                int sval = r * 1000 + peer;
                if (rt->sendInt(&sval, peer) != 0) {
                    ++failures;
                    return;
                }
                std::string payload = "msg_from_" + std::to_string(r) + "_to_" +
                    std::to_string(peer);
                if (rt->sendChar(payload.data(), payload.size(), peer) != 0) {
                    ++failures;
                    return;
                }
            }
            // Receive in REVERSE rank order to prove out-of-order sender buffering works!
            for (int peer = kWorld - 1; peer >= 0; --peer) {
                if (peer == r) {
                    continue;
                }
                int rval = -1;
                if (rt->recvInt(&rval, peer) != 0 || rval != peer * 1000 + r) {
                    ++failures;
                    return;
                }
                std::string expected = "msg_from_" + std::to_string(peer) + "_to_" +
                    std::to_string(r);
                std::string got(expected.size(), '\0');
                if (rt->recvChar(got.data(), got.size(), peer) != 0 || got != expected) {
                    ++failures;
                    return;
                }
            }

            // 3. Broadcast from rank 0 AND from non-hub rank 3
            int bbuf0[3] = {0, 0, 0};
            if (r == 0) {
                bbuf0[0] = 11;
                bbuf0[1] = 22;
                bbuf0[2] = 33;
            }
            if (rt->broadcastInt(bbuf0, 3, 0) != 0 || bbuf0[0] != 11 || bbuf0[1] != 22 ||
                bbuf0[2] != 33) {
                ++failures;
                return;
            }

            int bbuf3[2] = {0, 0};
            if (r == 3) {
                bbuf3[0] = 777;
                bbuf3[1] = -42;
            }
            if (rt->broadcastInt(bbuf3, 2, 3) != 0 || bbuf3[0] != 777 || bbuf3[1] != -42) {
                ++failures;
                return;
            }

            // 4. Sum, max, min reductions to both rank 0 and rank 2
            double lval = static_cast<double>(r + 1) * 10.0; // 10, 20, 30, 40, 50
            double sum = 0.0;
            if (rt->reduceSumDouble(&lval, &sum, 0) != 0) {
                ++failures;
                return;
            }
            if (r == 0 && std::abs(sum - 150.0) > 1e-9) {
                ++failures;
                return;
            }
            double mx = 0.0;
            if (rt->reduceMaxDouble(&lval, &mx, 2) != 0) {
                ++failures;
                return;
            }
            if (r == 2 && std::abs(mx - 50.0) > 1e-9) {
                ++failures;
                return;
            }
            double mn = 0.0;
            if (rt->reduceMinDouble(&lval, &mn, 0) != 0) {
                ++failures;
                return;
            }
            if (r == 0 && std::abs(mn - 10.0) > 1e-9) {
                ++failures;
                return;
            }

            // 5. allreduceMinInt and gatherDoubles
            int flag = (r == 3) ? 0 : 1;
            int gflag = -1;
            if (rt->allreduceMinInt(&flag, &gflag) != 0 || gflag != 0) {
                ++failures;
                return;
            }

            double send2[2] = {static_cast<double>(r), static_cast<double>(r) * 2.5};
            std::vector<double> gathered(kWorld * 2U, -1.0);
            if (rt->gatherDoubles(send2, 2, gathered.data(), 0) != 0) {
                ++failures;
                return;
            }
            if (r == 0) {
                for (int k = 0; k < kWorld; ++k) {
                    if (std::abs(gathered[static_cast<size_t>(k) * 2U] - k) > 1e-9 ||
                        std::abs(gathered[static_cast<size_t>(k) * 2U + 1U] - k * 2.5) > 1e-9) {
                        ++failures;
                        return;
                    }
                }
            }

            // 6. Clean finishing barrier
            if (rt->barrier("sync", true) != 0) {
                ++failures;
                return;
            }
        });
    }
    for (auto &w : workers) {
        w.join();
    }
    EXPECT_EQ(failures.load(), 0);
}

TEST(AsioHubRuntimeTest, ClientConnectRetryBeforeHubStarts) {
    // Pick a free ephemeral port cleanly via a short-lived probe acceptor.
    uint16_t free_port = 0;
    {
        asio::io_context probe;
        asio::ip::tcp::acceptor acc(
            probe, asio::ip::tcp::endpoint(asio::ip::make_address("127.0.0.1"), 0));
        free_port = acc.local_endpoint().port();
    }

    std::unique_ptr<xferBenchAsioRT> client;
    std::thread client_thr([&]() {
        client = std::make_unique<xferBenchAsioRT>(
            "127.0.0.1", free_port, /*world_size=*/2, /*requested_rank=*/1, 5.0, 5.0);
    });

    // Delay starting the hub so the client MUST retry connect().
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    auto hub = std::make_unique<xferBenchAsioRT>(
        "127.0.0.1", free_port, /*world_size=*/2, /*requested_rank=*/0, 5.0, 5.0);
    client_thr.join();

    ASSERT_TRUE(hub->isReady()) << hub->lastError();
    ASSERT_TRUE(client->isReady()) << client->lastError();
    EXPECT_EQ(hub->getRank(), 0);
    EXPECT_EQ(client->getRank(), 1);

    std::thread t0([&]() { EXPECT_EQ(hub->barrier("late_start", true), 0); });
    std::thread t1([&]() { EXPECT_EQ(client->barrier("late_start", true), 0); });
    t0.join();
    t1.join();
}

TEST(AsioHubRuntimeTest, RecvTimeoutReturnsErrorCleanly) {
    auto hub = std::make_unique<xferBenchAsioRT>("127.0.0.1", 0, 2, 0, 2.0, 0.25);
    ASSERT_TRUE(hub->isReady());
    const uint16_t port = hub->boundPort();

    auto client = std::make_unique<xferBenchAsioRT>("127.0.0.1", port, 2, 1, 2.0, 0.25);
    ASSERT_TRUE(client->isReady());

    // Client never sends an int; hub recvInt must fail cleanly after ~0.25s.
    int dummy = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = hub->recvInt(&dummy, 1);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_NE(rc, 0);
    EXPECT_GE(elapsed, 0.20);
    EXPECT_LT(elapsed, 2.0);
}

TEST(AsioHubRuntimeTest, LegacyTwoRankConstructorWorks) {
    // Verify 2-arg constructor matches backward-compatible signature.
    uint16_t port = 0;
    {
        asio::io_context probe;
        asio::ip::tcp::acceptor acc(
            probe, asio::ip::tcp::endpoint(asio::ip::make_address("127.0.0.1"), 0));
        port = acc.local_endpoint().port();
    }
    auto r0 = std::make_unique<xferBenchAsioRT>("127.0.0.1", port);
    ASSERT_TRUE(r0->isReady());
    auto r1 = std::make_unique<xferBenchAsioRT>("127.0.0.1", port);
    ASSERT_TRUE(r1->isReady());
    EXPECT_EQ(r0->getSize(), 2);
    EXPECT_EQ(r1->getSize(), 2);
    EXPECT_EQ(r0->getRank(), 0);
    EXPECT_EQ(r1->getRank(), 1);

    std::thread t0([&]() {
        int v = 1234;
        EXPECT_EQ(r0->sendInt(&v, 1), 0);
        EXPECT_EQ(r0->barrier("done", true), 0);
    });
    std::thread t1([&]() {
        int v = 0;
        EXPECT_EQ(r1->recvInt(&v, 0), 0);
        EXPECT_EQ(v, 1234);
        EXPECT_EQ(r1->barrier("done", true), 0);
    });
    t0.join();
    t1.join();
}

TEST(M2nPlannerTest, SelectDeviceForRankRoleLocal) {
    // Regression test for B3: explicit --device_list with 8 NICs on 4:4 packed_2node
    // must map target ranks 4..7 to role-local indices 0..3 (NOT 4..7!).
    const std::vector<std::string> eight_nics = {
        "mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4", "mlx5_5", "mlx5_6", "mlx5_7"};
    for (int r = 0; r < 4; ++r) {
        EXPECT_EQ(selectDeviceForRank(eight_nics, /*is_initiator=*/true, r, 4),
                  "mlx5_" + std::to_string(r));
    }
    for (int r = 4; r < 8; ++r) {
        EXPECT_EQ(selectDeviceForRank(eight_nics, /*is_initiator=*/false, r, 4),
                  "mlx5_" + std::to_string(r - 4));
    }

    // 2:2 on 4 NICs (e.g. a4x-baker 4 NICs passed explicitly)
    const std::vector<std::string> four_nics = {"mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3"};
    EXPECT_EQ(selectDeviceForRank(four_nics, true, 0, 2), "mlx5_0");
    EXPECT_EQ(selectDeviceForRank(four_nics, true, 1, 2), "mlx5_1");
    EXPECT_EQ(selectDeviceForRank(four_nics, false, 2, 2), "mlx5_0");
    EXPECT_EQ(selectDeviceForRank(four_nics, false, 3, 2), "mlx5_1");

    // 2:3 non-divisible on 2 NICs wraps cleanly per role
    const std::vector<std::string> two_nics = {"mlx5_0", "mlx5_1"};
    EXPECT_EQ(selectDeviceForRank(two_nics, true, 0, 2), "mlx5_0");
    EXPECT_EQ(selectDeviceForRank(two_nics, true, 1, 2), "mlx5_1");
    EXPECT_EQ(selectDeviceForRank(two_nics, false, 2, 2), "mlx5_0");
    EXPECT_EQ(selectDeviceForRank(two_nics, false, 3, 2), "mlx5_1");
    EXPECT_EQ(selectDeviceForRank(two_nics, false, 4, 2), "mlx5_0");

    // Single NIC, "all", and empty edge cases
    EXPECT_EQ(selectDeviceForRank({"mlx5_9"}, false, 7, 3), "mlx5_9");
    EXPECT_EQ(selectDeviceForRank({"all"}, true, 0, 1), "all");
    EXPECT_EQ(selectDeviceForRank({}, false, 2, 1), "all");
    EXPECT_EQ(selectDeviceForRank(four_nics, false, 0, 2), "mlx5_0");
}

TEST(M2nMetricsTest, ComputeSoakDriftPctSkipsZeroIterWindows) {
    // Regression test for B2: trailing/leading 0-iter check-only soak windows must NOT
    // distort p50/p99 drift to -100%.
    double p50_d = 999.0;
    double p99_d = 999.0;

    // Empty windows -> 0.0%
    computeSoakDriftPct({}, p50_d, p99_d);
    EXPECT_DOUBLE_EQ(p50_d, 0.0);
    EXPECT_DOUBLE_EQ(p99_d, 0.0);

    // Single valid window + trailing 0-iter check-only window -> 0.0% (NOT -100%!)
    SoakWindow w0;
    w0.window_index = 0;
    w0.iters = 1331;
    w0.checks_run = 1;
    w0.latency = summarizeLatency({10.0, 20.0, 30.0, 40.0, 50.0});

    SoakWindow w_zero;
    w_zero.window_index = 1;
    w_zero.iters = 0;
    w_zero.checks_run = 1;
    // latency.count == 0, p50_us == 0, p99_us == 0

    computeSoakDriftPct({w0, w_zero}, p50_d, p99_d);
    EXPECT_DOUBLE_EQ(p50_d, 0.0);
    EXPECT_DOUBLE_EQ(p99_d, 0.0);

    // Leading 0-iter + 2 valid windows + trailing 0-iter -> exact drift between valid first & last
    SoakWindow w1;
    w1.window_index = 2;
    w1.iters = 500;
    w1.latency.count = 100;
    w1.latency.p50_us = 20.0;
    w1.latency.p99_us = 100.0;

    SoakWindow w2;
    w2.window_index = 3;
    w2.iters = 500;
    w2.latency.count = 100;
    w2.latency.p50_us = 25.0; // +25%
    w2.latency.p99_us = 90.0; // -10%

    computeSoakDriftPct({w_zero, w1, w2, w_zero}, p50_d, p99_d);
    EXPECT_NEAR(p50_d, 25.0, 1e-9);
    EXPECT_NEAR(p99_d, -10.0, 1e-9);
}

TEST(AsioHubRuntimeTest, RecvCharSizeMismatchReturnsError) {
    auto hub = std::make_unique<xferBenchAsioRT>("127.0.0.1", 0, 2, 0, 5.0, 5.0);
    ASSERT_TRUE(hub->isReady());
    const uint16_t port = hub->boundPort();
    auto client = std::make_unique<xferBenchAsioRT>("127.0.0.1", port, 2, 1, 5.0, 5.0);
    ASSERT_TRUE(client->isReady());

    std::string payload = "hello_10b!";
    ASSERT_EQ(client->sendChar(payload.data(), payload.size(), 0), 0);

    // Ask for the wrong byte count (4 instead of 10): must return non-zero error, not truncate.
    char small_buf[4] = {};
    EXPECT_NE(hub->recvChar(small_buf, sizeof(small_buf), 1), 0);

    // Also test receiving larger expected count than sent (16 instead of 5).
    std::string short_msg = "short";
    ASSERT_EQ(client->sendChar(short_msg.data(), short_msg.size(), 0), 0);
    char big_buf[16] = {};
    EXPECT_NE(hub->recvChar(big_buf, sizeof(big_buf), 1), 0);
}

} // namespace
