/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "utils/utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

void assertExactPartition(std::vector<std::pair<size_t, size_t>> ivs, size_t total) {
    std::sort(ivs.begin(), ivs.end());
    size_t cur = 0;
    for (const auto &[lo, hi] : ivs) {
        ASSERT_LT(lo, hi);
        ASSERT_EQ(lo, cur);
        cur = hi;
    }
    ASSERT_EQ(cur, total);
}

TEST(M2nMinimalTest, ReshardMatrixExactCoverage) {
    const std::vector<std::pair<int, int>> ratios = {
        {1, 1}, {2, 2}, {4, 4}, {8, 8}, {1, 2}, {2, 1},
        {2, 4}, {4, 2}, {4, 8}, {8, 4}, {2, 3}, {3, 2},
        {1, 3}, {3, 1}, {3, 5}, {5, 3}, {7, 4},
    };
    const std::vector<size_t> totals = {1, 2, 3, 7, 8, 63, 4096, 65537};
    for (const auto &[m, n] : ratios) {
        for (size_t blk : totals) {
            const auto edges = xferBenchUtils::buildM2nEdges("reshard", m, n, blk, 1);
            std::vector<std::pair<size_t, size_t>> global_ivs;
            std::vector<std::vector<std::pair<size_t, size_t>>> init_ivs(static_cast<size_t>(m));
            std::vector<std::vector<std::pair<size_t, size_t>>> tgt_ivs(static_cast<size_t>(n));
            for (const auto &e : edges) {
                ASSERT_GE(e.init_idx, 0);
                ASSERT_LT(e.init_idx, m);
                ASSERT_GE(e.tgt_idx, 0);
                ASSERT_LT(e.tgt_idx, n);
                ASSERT_GT(e.len, 0U);
                global_ivs.emplace_back(e.global_off, e.global_off + e.len);
                init_ivs[size_t(e.init_idx)].emplace_back(e.init_off, e.init_off + e.len);
                tgt_ivs[size_t(e.tgt_idx)].emplace_back(e.tgt_off, e.tgt_off + e.len);
            }
            assertExactPartition(global_ivs, blk);
            for (int i = 0; i < m; ++i) {
                const size_t expected = (blk / size_t(m)) + (size_t(i) < (blk % size_t(m)) ? 1U : 0U);
                assertExactPartition(init_ivs[size_t(i)], expected);
            }
            for (int j = 0; j < n; ++j) {
                const size_t expected = (blk / size_t(n)) + (size_t(j) < (blk % size_t(n)) ? 1U : 0U);
                assertExactPartition(tgt_ivs[size_t(j)], expected);
            }
        }
    }
    EXPECT_TRUE(xferBenchUtils::buildM2nEdges("reshard", 2, 3, 0, 1).empty());
    EXPECT_TRUE(xferBenchUtils::buildM2nEdges(
                    "reshard", 2, 3, std::numeric_limits<size_t>::max(), 2)
                    .empty());
}

TEST(M2nMinimalTest, AllToAllDisjointSlots) {
    const auto edges = xferBenchUtils::buildM2nEdges("all_to_all", 2, 3, 512, 2);
    ASSERT_EQ(edges.size(), 6U);
    std::vector<std::pair<size_t, size_t>> global_ivs;
    std::vector<std::vector<std::pair<size_t, size_t>>> init_ivs(2), tgt_ivs(3);
    for (const auto &e : edges) {
        ASSERT_EQ(e.len, 1024U);
        global_ivs.emplace_back(e.global_off, e.global_off + e.len);
        init_ivs[size_t(e.init_idx)].emplace_back(e.init_off, e.init_off + e.len);
        tgt_ivs[size_t(e.tgt_idx)].emplace_back(e.tgt_off, e.tgt_off + e.len);
    }
    assertExactPartition(global_ivs, 6U * 1024U);
    for (auto &v : init_ivs) { assertExactPartition(v, 3U * 1024U); }
    for (auto &v : tgt_ivs) { assertExactPartition(v, 2U * 1024U); }
}

TEST(M2nMinimalTest, SplitMix64CatchesCorruptionShiftSwapTruncationAndStale) {
    constexpr size_t kLen = 1031; // odd unaligned length
    constexpr size_t kGlobalOff = 13; // unaligned global offset
    constexpr uint64_t kSalt = 0x123456789abcdef0ULL;
    std::vector<uint8_t> buf(kLen, 0);
    ASSERT_TRUE(xferBenchUtils::poisonM2nBuffer(uintptr_t(buf.data()), kLen, false, 0, 0xDE));
    EXPECT_FALSE(xferBenchUtils::verifyM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, 0, kGlobalOff, 2, 0, 0, 2, kSalt));

    ASSERT_TRUE(xferBenchUtils::fillM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, kGlobalOff, 0, 2, kSalt));
    EXPECT_TRUE(xferBenchUtils::verifyM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, 0, kGlobalOff, 2, 0, 0, 2, kSalt));

    // Peer swap, offset shift (256B), and stale salt all fail.
    EXPECT_FALSE(xferBenchUtils::verifyM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, 0, kGlobalOff, 2, 1, 1, 2, kSalt));
    EXPECT_FALSE(xferBenchUtils::verifyM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, 0, kGlobalOff + 256, 2, 0, 0, 2, kSalt));
    EXPECT_FALSE(xferBenchUtils::verifyM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, 0, kGlobalOff, 2, 0, 0, 2, kSalt + 1));

    // Single-byte flip caught.
    buf[777] ^= 0x01;
    EXPECT_FALSE(xferBenchUtils::verifyM2nSlice(
        uintptr_t(buf.data()), kLen, false, 0, 0, kGlobalOff, 2, 0, 0, 2, kSalt));
}

TEST(M2nMinimalTest, SelectDeviceForRankRoleLocal) {
    const std::vector<std::string> nics = {
        "mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4", "mlx5_5", "mlx5_6", "mlx5_7"};
    for (int r = 0; r < 4; ++r) {
        EXPECT_EQ(xferBenchConfig::selectDeviceForRank(nics, true, r, 4), "mlx5_" + std::to_string(r));
        EXPECT_EQ(xferBenchConfig::selectDeviceForRank(nics, false, r + 4, 4),
                  "mlx5_" + std::to_string(r));
    }
    EXPECT_EQ(xferBenchConfig::selectDeviceForRank({"mlx5_0", "mlx5_1"}, false, 4, 2), "mlx5_0");
    EXPECT_EQ(xferBenchConfig::selectDeviceForRank({"all"}, true, 0, 1), "all");
    EXPECT_EQ(xferBenchConfig::selectDeviceForRank({}, false, 2, 1), "all");
}

} // namespace
