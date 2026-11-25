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

#include "worker/nixl/nixl_worker.h"

#include "utils/m2n_metrics.h"
#include "utils/m2n_planner.h"
#include "utils/m2n_verify.h"
#include "utils/scope_guard.h"
#include "utils/utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <utils/serdes/serdes.h>

namespace {

using Clock = std::chrono::steady_clock;
using nixlbench::m2n::ConsistencySummary;
using nixlbench::m2n::LatencySummary;
using nixlbench::m2n::Pattern;
using nixlbench::m2n::Plan;
using nixlbench::m2n::RankMetrics;
using nixlbench::m2n::SizeResult;
using nixlbench::m2n::SoakWindow;
using nixlbench::m2n::TransferSlice;
using nixlbench::m2n::VerifyMismatch;

constexpr size_t kMaxStoredLatencySamples = 200000U;
constexpr const char *kM2nNotifPayload = "M2N";

enum class XferRunStatus {
    Ok = 0,
    Error = 1,
    Timeout = 2,
    Signaled = 3,
};

struct PeerXfer {
    int target_idx = 0;
    int target_rank = 0;
    std::string target_agent_name;
    std::vector<TransferSlice> slices;
    nixlXferReqH *req = nullptr;
    nixlDlistH *prep_local = nullptr;
    nixlDlistH *prep_remote = nullptr;
    std::vector<int> prep_indices;
    bool in_flight = false;
};

struct MismatchWire {
    uint64_t has_mismatch = 0;
    uint64_t total_mismatches = 0;
    int32_t rank = -1;
    int32_t peer_rank = -1;
    uint64_t iter = 0;
    uint64_t local_offset = 0;
    uint64_t global_offset = 0;
    uint8_t expected = 0;
    uint8_t actual = 0;
    uint8_t pad[6] = {};
};
static_assert(std::is_trivially_copyable_v<MismatchWire>, "MismatchWire must be POD");

MismatchWire
toWire(const VerifyMismatch &mm) {
    MismatchWire w;
    w.has_mismatch = mm.has_mismatch ? 1U : 0U;
    w.total_mismatches = mm.total_mismatches;
    w.rank = static_cast<int32_t>(mm.rank);
    w.peer_rank = static_cast<int32_t>(mm.peer_rank);
    w.iter = mm.iter;
    w.local_offset = static_cast<uint64_t>(mm.local_offset);
    w.global_offset = static_cast<uint64_t>(mm.global_offset);
    w.expected = mm.expected;
    w.actual = mm.actual;
    return w;
}

VerifyMismatch
fromWire(const MismatchWire &w) {
    VerifyMismatch mm;
    mm.has_mismatch = (w.has_mismatch != 0U);
    mm.total_mismatches = w.total_mismatches;
    mm.rank = static_cast<int>(w.rank);
    mm.peer_rank = static_cast<int>(w.peer_rank);
    mm.iter = w.iter;
    mm.local_offset = static_cast<size_t>(w.local_offset);
    mm.global_offset = static_cast<size_t>(w.global_offset);
    mm.expected = w.expected;
    mm.actual = w.actual;
    return mm;
}

struct RankCounterWire {
    double wall_sec = 0.0;
    uint64_t active_peers = 0;
    uint64_t bytes_per_iter = 0;
    uint64_t total_bytes = 0;
    uint64_t errors = 0;
    uint64_t timeouts = 0;
    uint64_t hangs = 0;
    uint64_t sample_count = 0;
    uint64_t prep_count = 0;
    uint64_t post_count = 0;
    uint64_t xfer_count = 0;
};
static_assert(std::is_trivially_copyable_v<RankCounterWire>, "RankCounterWire must be POD");

nixl_mem_t
segTypeFromString(const std::string &seg_str) {
    if (seg_str == XFERBENCH_SEG_TYPE_VRAM) {
        return VRAM_SEG;
    }
    return DRAM_SEG;
}

void
releasePeerXfer(nixlAgent *agent, PeerXfer &px, bool release_prep) {
    if (px.req != nullptr) {
        agent->releaseXferReq(px.req);
        px.req = nullptr;
    }
    px.in_flight = false;
    if (release_prep) {
        if (px.prep_local != nullptr) {
            agent->releasedDlistH(px.prep_local);
            px.prep_local = nullptr;
        }
        if (px.prep_remote != nullptr) {
            agent->releasedDlistH(px.prep_remote);
            px.prep_remote = nullptr;
        }
        px.prep_indices.clear();
    }
}

void
releaseAllPeerXfers(nixlAgent *agent, std::vector<PeerXfer> &peers, bool release_prep) {
    for (auto &px : peers) {
        releasePeerXfer(agent, px, release_prep);
    }
}

nixl_status_t
preparePeerXfer(nixlAgent *agent,
                nixlBackendH *backend_engine,
                nixl_xfer_op_t op,
                nixl_mem_t local_seg,
                nixl_mem_t remote_seg,
                const xferBenchIOV &local_base,
                const xferBenchIOV &remote_base,
                PeerXfer &px) {
    if (px.req != nullptr) {
        return NIXL_SUCCESS;
    }
    nixl_opt_args_t opt;
    opt.backends.push_back(backend_engine);
    opt.notif = kM2nNotifPayload;

    if (xferBenchConfig::prepared_xfer) {
        if (px.prep_local == nullptr) {
            nixl_xfer_dlist_t ld(local_seg);
            nixl_xfer_dlist_t rd(remote_seg);
            for (const auto &s : px.slices) {
                ld.addDesc(nixlBasicDesc(
                    local_base.addr + s.local_offset, s.length, static_cast<uint64_t>(local_base.devId)));
                rd.addDesc(nixlBasicDesc(
                    remote_base.addr + s.remote_offset, s.length, static_cast<uint64_t>(remote_base.devId)));
            }
            nixl_status_t rc = agent->prepXferDlist(NIXL_INIT_AGENT, ld, px.prep_local, &opt);
            if (rc != NIXL_SUCCESS) {
                return rc;
            }
            rc = agent->prepXferDlist(px.target_agent_name, rd, px.prep_remote, &opt);
            if (rc != NIXL_SUCCESS) {
                return rc;
            }
            px.prep_indices.resize(ld.descCount());
            std::iota(px.prep_indices.begin(), px.prep_indices.end(), 0);
        }
        return agent->makeXferReq(op,
                                  *px.prep_local,
                                  px.prep_indices,
                                  *px.prep_remote,
                                  px.prep_indices,
                                  px.req,
                                  &opt);
    }

    nixl_xfer_dlist_t ld(local_seg);
    nixl_xfer_dlist_t rd(remote_seg);
    for (const auto &s : px.slices) {
        ld.addDesc(nixlBasicDesc(
            local_base.addr + s.local_offset, s.length, static_cast<uint64_t>(local_base.devId)));
        rd.addDesc(nixlBasicDesc(
            remote_base.addr + s.remote_offset, s.length, static_cast<uint64_t>(remote_base.devId)));
    }
    return agent->createXferReq(op, ld, rd, px.target_agent_name, px.req, &opt);
}

XferRunStatus
runInitiatorIterations(nixlAgent *agent,
                       nixlBackendH *backend_engine,
                       xferBenchRT *rt,
                       nixl_xfer_op_t op,
                       nixl_mem_t local_seg,
                       nixl_mem_t remote_seg,
                       const xferBenchIOV &local_base,
                       const std::map<int, xferBenchIOV> &peer_target_iovs,
                       std::vector<PeerXfer> &peers,
                       int num_iters,
                       bool recreate,
                       double timeout_sec,
                       bool record_stats,
                       std::vector<double> *iter_lat_us,
                       std::vector<double> *prep_us,
                       std::vector<double> *post_us,
                       std::vector<double> *xfer_us,
                       double *out_wall_sec,
                       const std::function<bool()> &is_signaled,
                       int my_rank) {
    if (out_wall_sec) {
        *out_wall_sec = 0.0;
    }
    if (num_iters <= 0 || peers.empty()) {
        if (record_stats && iter_lat_us) {
            for (int k = 0; k < num_iters && iter_lat_us->size() < kMaxStoredLatencySamples; ++k) {
                iter_lat_us->push_back(0.0);
            }
        }
        return XferRunStatus::Ok;
    }

    const auto liveness_interval = std::chrono::seconds(5);
    auto last_liveness = Clock::now();
    const auto wall_t0 = Clock::now();

    for (int it = 0; it < num_iters; ++it) {
        if (is_signaled()) {
            return XferRunStatus::Signaled;
        }
        const auto iter_t0 = Clock::now();

        // 1. Prepare all active peer transfer requests (cached unless recreate_xfer).
        const auto prep_t0 = Clock::now();
        bool did_prep = false;
        for (auto &px : peers) {
            if (px.req == nullptr) {
                did_prep = true;
                const auto it_base = peer_target_iovs.find(px.target_rank);
                if (it_base == peer_target_iovs.end()) {
                    std::cerr << "[Rank " << my_rank << "] missing remote base descriptor for rank "
                              << px.target_rank << std::endl;
                    return XferRunStatus::Error;
                }
                const nixl_status_t rc = preparePeerXfer(
                    agent, backend_engine, op, local_seg, remote_seg, local_base, it_base->second, px);
                if (rc != NIXL_SUCCESS) {
                    std::cerr << "[Rank " << my_rank << "] preparePeerXfer to "
                              << px.target_agent_name << " failed: "
                              << nixlEnumStrings::statusStr(rc) << std::endl;
                    return XferRunStatus::Error;
                }
            }
        }
        const auto prep_t1 = Clock::now();
        if (record_stats && did_prep && prep_us && prep_us->size() < kMaxStoredLatencySamples) {
            prep_us->push_back(
                std::chrono::duration<double, std::micro>(prep_t1 - prep_t0).count());
        }

        // 2. Post all active peer transfers concurrently.
        const auto post_t0 = Clock::now();
        size_t in_flight_count = 0;
        for (auto &px : peers) {
            const nixl_status_t rc = agent->postXferReq(px.req);
            if (rc == NIXL_IN_PROG) {
                px.in_flight = true;
                ++in_flight_count;
            } else if (rc == NIXL_SUCCESS) {
                px.in_flight = false;
            } else {
                std::cerr << "[Rank " << my_rank << "] postXferReq to " << px.target_agent_name
                          << " failed: " << nixlEnumStrings::statusStr(rc) << std::endl;
                return XferRunStatus::Error;
            }
        }
        const auto post_t1 = Clock::now();
        if (record_stats && post_us && post_us->size() < kMaxStoredLatencySamples) {
            post_us->push_back(
                std::chrono::duration<double, std::micro>(post_t1 - post_t0).count());
        }

        // 3. Poll all in-flight peers until completion or watchdog timeout.
        auto last_progress = post_t1;
        while (in_flight_count > 0) {
            if (is_signaled()) {
                return XferRunStatus::Signaled;
            }
            bool made_progress = false;
            for (auto &px : peers) {
                if (!px.in_flight) {
                    continue;
                }
                const nixl_status_t rc = agent->getXferStatus(px.req);
                if (rc == NIXL_SUCCESS) {
                    px.in_flight = false;
                    --in_flight_count;
                    made_progress = true;
                } else if (rc != NIXL_IN_PROG) {
                    std::cerr << "[Rank " << my_rank << "] getXferStatus from "
                              << px.target_agent_name << " failed: "
                              << nixlEnumStrings::statusStr(rc) << std::endl;
                    return XferRunStatus::Error;
                }
            }
            const auto now = Clock::now();
            if (made_progress) {
                last_progress = now;
            } else {
                if (timeout_sec > 0.0) {
                    const double stalled = std::chrono::duration<double>(now - last_progress).count();
                    if (stalled > timeout_sec) {
                        std::ostringstream pending;
                        for (const auto &px : peers) {
                            if (px.in_flight) {
                                if (!pending.str().empty()) {
                                    pending << ",";
                                }
                                pending << px.target_agent_name;
                            }
                        }
                        std::cerr << "[Rank " << my_rank << "] TRANSFER TIMEOUT after "
                                  << std::fixed << std::setprecision(2) << stalled
                                  << "s (iter " << it << "/" << num_iters << ", hung_peers=["
                                  << pending.str() << "])" << std::endl;
                        return XferRunStatus::Timeout;
                    }
                }
                if (now - last_liveness >= liveness_interval) {
                    last_liveness = now;
                    if (rt && !rt->areAllPeersAlive()) {
                        std::cerr << "[Rank " << my_rank
                                  << "] peer liveness failure during transfer" << std::endl;
                        return XferRunStatus::Error;
                    }
                }
                std::this_thread::yield();
            }
        }
        const auto xfer_t1 = Clock::now();

        if (record_stats) {
            if (xfer_us && xfer_us->size() < kMaxStoredLatencySamples) {
                xfer_us->push_back(
                    std::chrono::duration<double, std::micro>(xfer_t1 - post_t1).count());
            }
            if (iter_lat_us && iter_lat_us->size() < kMaxStoredLatencySamples) {
                iter_lat_us->push_back(
                    std::chrono::duration<double, std::micro>(xfer_t1 - iter_t0).count());
            }
        }

        if (recreate) {
            releaseAllPeerXfers(agent, peers, /*release_prep=*/false);
        }
    }

    if (out_wall_sec) {
        *out_wall_sec = std::chrono::duration<double>(Clock::now() - wall_t0).count();
    }
    return XferRunStatus::Ok;
}

XferRunStatus
drainTargetNotifications(nixlAgent *agent,
                         xferBenchRT *rt,
                         const std::vector<std::string> &expected_senders,
                         std::map<std::string, uint64_t> &pending_notifs,
                         uint64_t expected_each,
                         double timeout_sec,
                         const std::function<bool()> &is_signaled,
                         int my_rank,
                         const char *phase_label) {
    if (expected_senders.empty() || expected_each == 0U) {
        return XferRunStatus::Ok;
    }

    auto allSatisfied = [&]() -> bool {
        for (const auto &sender : expected_senders) {
            auto it = pending_notifs.find(sender);
            if (it == pending_notifs.end() || it->second < expected_each) {
                return false;
            }
        }
        return true;
    };

    const auto liveness_interval = std::chrono::seconds(5);
    auto last_progress = Clock::now();
    auto last_liveness = last_progress;

    while (!allSatisfied()) {
        if (is_signaled()) {
            return XferRunStatus::Signaled;
        }
        nixl_notifs_t batch;
        const nixl_status_t st = agent->getNotifs(batch);
        if (st != NIXL_SUCCESS) {
            std::cerr << "[Rank " << my_rank << "] getNotifs failed in " << phase_label << ": "
                      << nixlEnumStrings::statusStr(st) << std::endl;
            return XferRunStatus::Error;
        }
        size_t gained = 0;
        for (const auto &[sender, msgs] : batch) {
            if (!msgs.empty()) {
                pending_notifs[sender] += static_cast<uint64_t>(msgs.size());
                gained += msgs.size();
            }
        }
        const auto now = Clock::now();
        if (gained > 0U) {
            last_progress = now;
        } else {
            if (timeout_sec > 0.0) {
                const double stalled = std::chrono::duration<double>(now - last_progress).count();
                if (stalled > timeout_sec) {
                    std::ostringstream missing;
                    for (const auto &sender : expected_senders) {
                        const uint64_t got =
                            pending_notifs.count(sender) ? pending_notifs[sender] : 0U;
                        if (got < expected_each) {
                            if (!missing.str().empty()) {
                                missing << ", ";
                            }
                            missing << sender << "=" << got << "/" << expected_each;
                        }
                    }
                    std::cerr << "[Rank " << my_rank << "] NOTIFICATION TIMEOUT in " << phase_label
                              << " after " << std::fixed << std::setprecision(2) << stalled
                              << "s (missing: " << missing.str() << ")" << std::endl;
                    return XferRunStatus::Timeout;
                }
            }
            if (now - last_liveness >= liveness_interval) {
                last_liveness = now;
                if (rt && !rt->areAllPeersAlive()) {
                    std::cerr << "[Rank " << my_rank << "] peer liveness failure in "
                              << phase_label << std::endl;
                    return XferRunStatus::Error;
                }
            }
            std::this_thread::yield();
        }
    }

    for (const auto &sender : expected_senders) {
        pending_notifs[sender] -= expected_each;
    }
    return XferRunStatus::Ok;
}

// Chunk large latency-vector gathers at 512 KiB (65,536 doubles) per sendChar/recvChar call
// so ETCD runtime stays safely below default etcd --max-request-bytes (1.5 MiB).
constexpr size_t kDoubleVecChunkElems = 65536U;

[[nodiscard]] bool
sendDoubleVector(xferBenchRT *rt, const std::vector<double> &vec, int dst_rank) {
    size_t offset = 0;
    while (offset < vec.size()) {
        const size_t n = std::min(kDoubleVecChunkElems, vec.size() - offset);
        if (rt->sendChar(const_cast<char *>(reinterpret_cast<const char *>(vec.data() + offset)),
                         n * sizeof(double),
                         dst_rank) != 0) {
            return false;
        }
        offset += n;
    }
    return true;
}

[[nodiscard]] bool
recvDoubleVector(xferBenchRT *rt, std::vector<double> &vec, size_t count, int src_rank) {
    vec.resize(count);
    size_t offset = 0;
    while (offset < count) {
        const size_t n = std::min(kDoubleVecChunkElems, count - offset);
        if (rt->recvChar(
                reinterpret_cast<char *>(vec.data() + offset), n * sizeof(double), src_rank) != 0) {
            return false;
        }
        offset += n;
    }
    return true;
}

void
appendVectorCapped(std::vector<double> &dst, const std::vector<double> &src) {
    if (dst.size() >= kMaxStoredLatencySamples) {
        return;
    }
    const size_t room = kMaxStoredLatencySamples - dst.size();
    const size_t n = std::min(room, src.size());
    dst.insert(dst.end(), src.begin(), src.begin() + static_cast<std::ptrdiff_t>(n));
}

} // namespace

int
xferBenchNixlWorker::exchangeManyToManyMetadata() {
    const int m = xferBenchConfig::num_initiator_dev;
    const int n = xferBenchConfig::num_target_dev;
    const int my_rank = rt->getRank();
    auto pat = nixlbench::m2n::parsePattern(xferBenchConfig::m2n_pattern);
    if (!pat.has_value()) {
        std::cerr << "Invalid m2n_pattern: " << xferBenchConfig::m2n_pattern << std::endl;
        return -1;
    }

    const auto pairs = nixlbench::m2n::activePeerPairsForSweep(
        *pat, m, n, xferBenchConfig::start_block_size, xferBenchConfig::max_block_size);

    std::string local_md;
    std::string local_desc_str;
    if (isTarget()) {
        if (local_regs_.empty() || local_regs_[0].iovs().empty()) {
            std::cerr << "[Rank " << my_rank << "] no registered target buffer for M2N exchange"
                      << std::endl;
            return -1;
        }
        const nixl_status_t st = agent->getLocalMD(local_md);
        if (st != NIXL_SUCCESS) {
            std::cerr << "[Rank " << my_rank << "] getLocalMD failed: "
                      << nixlEnumStrings::statusStr(st) << std::endl;
            return -1;
        }
        const xferBenchIOV &base_iov = local_regs_[0].iovs()[0];
        nixl_xfer_dlist_t dlist(seg_type);
        dlist.addDesc(nixlBasicDesc(
            base_iov.addr, base_iov.len, static_cast<uint64_t>(base_iov.devId)));
        nixlSerDes ser_des;
        dlist.serialize(&ser_des);
        local_desc_str = ser_des.exportStr();
    }

    m2n_peer_agent_names_.clear();
    m2n_peer_target_iovs_.clear();

    // Deterministic, deadlock-free lockstep exchange over sorted active (i, j) pairs.
    for (const auto &[init_idx, tgt_idx] : pairs) {
        const int init_rank = init_idx;
        const int tgt_rank = m + tgt_idx;

        if (my_rank == tgt_rank) {
            int md_sz = static_cast<int>(local_md.size());
            if (rt->sendInt(&md_sz, init_rank) != 0 ||
                rt->sendChar(local_md.data(), local_md.size(), init_rank) != 0) {
                std::cerr << "[Rank " << my_rank << "] failed to send metadata to initiator rank "
                          << init_rank << std::endl;
                return -1;
            }
            int desc_sz = static_cast<int>(local_desc_str.size());
            if (rt->sendInt(&desc_sz, init_rank) != 0 ||
                rt->sendChar(local_desc_str.data(), local_desc_str.size(), init_rank) != 0) {
                std::cerr << "[Rank " << my_rank
                          << "] failed to send base descriptor to initiator rank " << init_rank
                          << std::endl;
                return -1;
            }
        } else if (my_rank == init_rank) {
            int md_sz = 0;
            if (rt->recvInt(&md_sz, tgt_rank) != 0 || md_sz <= 0) {
                std::cerr << "[Rank " << my_rank << "] failed to receive metadata size from target "
                          << tgt_rank << std::endl;
                return -1;
            }
            std::string remote_md(static_cast<size_t>(md_sz), '\0');
            if (rt->recvChar(remote_md.data(), remote_md.size(), tgt_rank) != 0) {
                std::cerr << "[Rank " << my_rank << "] failed to receive metadata from target "
                          << tgt_rank << std::endl;
                return -1;
            }
            std::string loaded_name;
            const nixl_status_t st = agent->loadRemoteMD(remote_md, loaded_name);
            if (st != NIXL_SUCCESS) {
                std::cerr << "[Rank " << my_rank << "] loadRemoteMD from target " << tgt_rank
                          << " failed: " << nixlEnumStrings::statusStr(st) << std::endl;
                return -1;
            }
            const std::string expected_name = nixlbench::m2n::agentName(false, tgt_rank);
            if (loaded_name != expected_name) {
                std::cerr << "[Rank " << my_rank << "] warning: target rank " << tgt_rank
                          << " loaded agent name '" << loaded_name << "' (expected '"
                          << expected_name << "')" << std::endl;
            }
            m2n_peer_agent_names_[tgt_rank] = loaded_name;

            int desc_sz = 0;
            if (rt->recvInt(&desc_sz, tgt_rank) != 0 || desc_sz <= 0) {
                std::cerr << "[Rank " << my_rank
                          << "] failed to receive descriptor size from target " << tgt_rank
                          << std::endl;
                return -1;
            }
            std::string desc_str(static_cast<size_t>(desc_sz), '\0');
            if (rt->recvChar(desc_str.data(), desc_str.size(), tgt_rank) != 0) {
                std::cerr << "[Rank " << my_rank << "] failed to receive descriptor from target "
                          << tgt_rank << std::endl;
                return -1;
            }
            nixlSerDes ser_des;
            ser_des.importStr(desc_str);
            nixl_xfer_dlist_t remote_dlist(&ser_des);
            if (remote_dlist.descCount() != 1) {
                std::cerr << "[Rank " << my_rank << "] expected 1 base desc from target "
                          << tgt_rank << ", got " << remote_dlist.descCount() << std::endl;
                return -1;
            }
            const auto &d = remote_dlist[0];
            m2n_peer_target_iovs_.emplace(
                tgt_rank, xferBenchIOV(d.addr, d.len, static_cast<int>(d.devId)));
        }
    }

    if (rt->barrier("m2n_metadata_done") != 0) {
        std::cerr << "[Rank " << my_rank << "] barrier failed after M2N metadata exchange"
                  << std::endl;
        return -1;
    }
    return 0;
}

int
xferBenchNixlWorker::runManyToManySweep(const std::vector<std::vector<xferBenchIOV>> &iov_lists,
                                        nixlbench::m2n::BenchmarkReport &report) {
    if (iov_lists.empty() || iov_lists[0].empty()) {
        std::cerr << "M2N worker has no allocated local buffer" << std::endl;
        return -1;
    }
    const auto pat_opt = nixlbench::m2n::parsePattern(xferBenchConfig::m2n_pattern);
    if (!pat_opt.has_value()) {
        std::cerr << "Invalid m2n_pattern: " << xferBenchConfig::m2n_pattern << std::endl;
        return -1;
    }
    const Pattern pattern = *pat_opt;
    const int m = xferBenchConfig::num_initiator_dev;
    const int n = xferBenchConfig::num_target_dev;
    const int world_size = rt->getSize();
    const int my_rank = rt->getRank();
    const bool is_init = isInitiator();
    const bool is_read = (xferBenchConfig::op_type == XFERBENCH_OP_READ);
    const nixl_xfer_op_t xfer_op = is_read ? NIXL_READ : NIXL_WRITE;
    const nixl_mem_t init_seg = segTypeFromString(xferBenchConfig::initiator_seg_type);
    const nixl_mem_t tgt_seg = segTypeFromString(xferBenchConfig::target_seg_type);
    const bool local_is_vram = (seg_type == VRAM_SEG);
    const xferBenchIOV &local_base = iov_lists[0][0];
    const double timeout_sec = xferBenchConfig::xfer_timeout_sec;
    const double baseline_gbps = xferBenchConfig::baseline_bw_gbps;
    const bool has_baseline = baseline_gbps > 0.0;
    const bool do_check = xferBenchConfig::check_consistency;
    const bool do_soak = xferBenchConfig::soak_duration_sec > 0.0;
    const uint64_t salt = xferBenchConfig::verify_salt;
    const bool recreate = xferBenchConfig::recreate_xfer;

    auto is_signaled = [this]() -> bool { return signaled(); };

    if (isMasterRank()) {
        nixlbench::m2n::printM2nTableHeader(std::cout, has_baseline);
    }

    int overall_rc = 0;
    uint64_t verify_tag_counter = 0;
    std::map<std::string, uint64_t> pending_notifs;

    for (size_t block_size = xferBenchConfig::start_block_size;
         !signaled() && block_size <= xferBenchConfig::max_block_size;) {
        for (size_t batch_size = xferBenchConfig::start_batch_size;
             !signaled() && batch_size <= xferBenchConfig::max_batch_size;) {
            const Plan plan = nixlbench::m2n::buildPlan(pattern, m, n, block_size, batch_size);

            int warmup_iter = xferBenchConfig::warmup_iter;
            int timed_iter = xferBenchConfig::num_iter;
            if (block_size > LARGE_BLOCK_SIZE) {
                warmup_iter /= xferBenchConfig::large_blk_iter_ftr;
                timed_iter /= xferBenchConfig::large_blk_iter_ftr;
            }
            if (timed_iter < 1) {
                timed_iter = 1;
            }

            // Build per-rank peer lists from the deterministic plan.
            std::vector<PeerXfer> peer_xfers;
            std::vector<TransferSlice> my_init_slices;
            std::vector<TransferSlice> my_tgt_slices;
            std::vector<std::string> expected_sender_names;
            size_t my_bytes_per_iter = 0;

            if (is_init) {
                my_init_slices = plan.slicesForInitiator(my_rank);
                my_bytes_per_iter = plan.bytesForInitiator(my_rank);
                for (int tgt_idx : plan.activeTargetIndicesForInitiator(my_rank)) {
                    const int tgt_rank = m + tgt_idx;
                    auto name_it = m2n_peer_agent_names_.find(tgt_rank);
                    if (name_it == m2n_peer_agent_names_.end()) {
                        std::cerr << "[Rank " << my_rank << "] missing peer metadata for target "
                                  << tgt_rank << std::endl;
                        return -1;
                    }
                    PeerXfer px;
                    px.target_idx = tgt_idx;
                    px.target_rank = tgt_rank;
                    px.target_agent_name = name_it->second;
                    px.slices = plan.slicesForPair(my_rank, tgt_idx);
                    peer_xfers.push_back(std::move(px));
                }
            } else {
                const int tgt_idx = my_rank - m;
                my_tgt_slices = plan.slicesForTarget(tgt_idx);
                my_bytes_per_iter = plan.bytesForTarget(tgt_idx);
                for (int init_idx : plan.activeInitiatorIndicesForTarget(tgt_idx)) {
                    expected_sender_names.push_back(nixlbench::m2n::agentName(true, init_idx));
                }
            }

            auto xfer_guard = make_scope_guard([&]() {
                if (is_init) {
                    releaseAllPeerXfers(agent, peer_xfers, /*release_prep=*/true);
                }
            });

            // Helper: run one deterministic salted verification round across all M+N ranks.
            auto runVerifyRound = [&](uint64_t iter_tag,
                                      ConsistencySummary &cs,
                                      uint64_t &err_cnt,
                                      uint64_t &to_cnt,
                                      uint64_t &hang_cnt) -> bool {
                // Barrier before touching source/destination buffers so all ranks have completed
                // any preceding transfer across backend-agnostic transports.
                if (rt->barrier("m2n_vfy_pre") != 0) {
                    ++err_cnt;
                    return false;
                }

                // 1. Source fills salted bytes; destination poisons with distinct sentinel.
                bool mem_ok = true;
                if (!is_read) {
                    // WRITE: initiator fills -> target poisons
                    if (is_init) {
                        for (const auto &s : my_init_slices) {
                            mem_ok = nixlbench::m2n::fillMemorySlice(
                                         local_base.addr + s.local_offset,
                                         s.length,
                                         local_is_vram,
                                         local_base.devId,
                                         s.global_offset,
                                         iter_tag,
                                         /*src_rank=*/s.initiator_rank,
                                         /*dst_rank=*/s.target_rank,
                                         salt) &&
                                mem_ok;
                        }
                    } else {
                        const int tgt_idx = my_rank - m;
                        const size_t tgt_bytes =
                            plan.target_buffer_bytes[static_cast<size_t>(tgt_idx)];
                        mem_ok = nixlbench::m2n::poisonMemorySlice(
                            local_base.addr, tgt_bytes, local_is_vram, local_base.devId, iter_tag);
                    }
                } else {
                    // READ: target fills -> initiator poisons
                    if (!is_init) {
                        for (const auto &s : my_tgt_slices) {
                            mem_ok = nixlbench::m2n::fillMemorySlice(
                                         local_base.addr + s.remote_offset,
                                         s.length,
                                         local_is_vram,
                                         local_base.devId,
                                         s.global_offset,
                                         iter_tag,
                                         /*src_rank=*/s.target_rank,
                                         /*dst_rank=*/s.initiator_rank,
                                         salt) &&
                                mem_ok;
                        }
                    } else {
                        const size_t init_bytes =
                            plan.initiator_buffer_bytes[static_cast<size_t>(my_rank)];
                        mem_ok = nixlbench::m2n::poisonMemorySlice(
                            local_base.addr, init_bytes, local_is_vram, local_base.devId, iter_tag);
                    }
                }
                if (!mem_ok) {
                    ++err_cnt;
                    return false;
                }

                if (rt->barrier("m2n_vfy_prep") != 0) {
                    ++err_cnt;
                    return false;
                }

                // 2. Execute exactly 1 transfer round with timeout watchdog.
                XferRunStatus st = XferRunStatus::Ok;
                if (is_init) {
                    st = runInitiatorIterations(agent,
                                                backend_engine,
                                                rt,
                                                xfer_op,
                                                init_seg,
                                                tgt_seg,
                                                local_base,
                                                m2n_peer_target_iovs_,
                                                peer_xfers,
                                                1,
                                                recreate,
                                                timeout_sec,
                                                /*record_stats=*/false,
                                                nullptr,
                                                nullptr,
                                                nullptr,
                                                nullptr,
                                                nullptr,
                                                is_signaled,
                                                my_rank);
                } else {
                    st = drainTargetNotifications(agent,
                                                  rt,
                                                  expected_sender_names,
                                                  pending_notifs,
                                                  1U,
                                                  timeout_sec,
                                                  is_signaled,
                                                  my_rank,
                                                  "verify");
                }
                if (st == XferRunStatus::Timeout) {
                    ++to_cnt;
                    ++hang_cnt;
                    return false;
                }
                if (st != XferRunStatus::Ok) {
                    ++err_cnt;
                    return false;
                }

                if (rt->barrier("m2n_vfy_xfer") != 0) {
                    ++err_cnt;
                    return false;
                }

                // 3. Verify every slice on the receiving side.
                VerifyMismatch local_mm;
                bool vfy_ok = true;
                if (!is_read && !is_init) {
                    for (const auto &s : my_tgt_slices) {
                        VerifyMismatch slice_mm;
                        if (!nixlbench::m2n::verifyMemorySlice(local_base.addr + s.remote_offset,
                                                               s.length,
                                                               local_is_vram,
                                                               local_base.devId,
                                                               s.remote_offset,
                                                               s.global_offset,
                                                               iter_tag,
                                                               my_rank,
                                                               /*peer_rank=*/s.initiator_rank,
                                                               /*src_rank=*/s.initiator_rank,
                                                               /*dst_rank=*/s.target_rank,
                                                               salt,
                                                               slice_mm)) {
                            vfy_ok = false;
                            break;
                        }
                        nixlbench::m2n::mergeMismatch(local_mm, slice_mm);
                    }
                } else if (is_read && is_init) {
                    for (const auto &s : my_init_slices) {
                        VerifyMismatch slice_mm;
                        if (!nixlbench::m2n::verifyMemorySlice(local_base.addr + s.local_offset,
                                                               s.length,
                                                               local_is_vram,
                                                               local_base.devId,
                                                               s.local_offset,
                                                               s.global_offset,
                                                               iter_tag,
                                                               my_rank,
                                                               /*peer_rank=*/s.target_rank,
                                                               /*src_rank=*/s.target_rank,
                                                               /*dst_rank=*/s.initiator_rank,
                                                               salt,
                                                               slice_mm)) {
                            vfy_ok = false;
                            break;
                        }
                        nixlbench::m2n::mergeMismatch(local_mm, slice_mm);
                    }
                }
                if (!vfy_ok) {
                    ++err_cnt;
                    return false;
                }

                if (local_mm.has_mismatch) {
                    std::cerr << "[Rank " << my_rank << "] CONSISTENCY FAIL: "
                              << local_mm.format() << std::endl;
                }

                // 4. Aggregate exact mismatch stats across ALL M+N ranks to rank 0.
                VerifyMismatch round_agg;
                if (isMasterRank()) {
                    nixlbench::m2n::mergeMismatch(round_agg, local_mm);
                    for (int r = 1; r < world_size; ++r) {
                        MismatchWire w{};
                        if (rt->recvChar(reinterpret_cast<char *>(&w), sizeof(w), r) != 0) {
                            ++err_cnt;
                            return false;
                        }
                        nixlbench::m2n::mergeMismatch(round_agg, fromWire(w));
                    }
                } else {
                    MismatchWire w = toWire(local_mm);
                    if (rt->sendChar(reinterpret_cast<char *>(&w), sizeof(w), 0) != 0) {
                        ++err_cnt;
                        return false;
                    }
                }

                int local_pass = local_mm.has_mismatch ? 0 : 1;
                int global_pass = 1;
                if (rt->allreduceMinInt(&local_pass, &global_pass) != 0) {
                    ++err_cnt;
                    return false;
                }

                cs.rounds_run += 1U;
                if (global_pass == 1) {
                    cs.rounds_passed += 1U;
                } else {
                    cs.rounds_failed += 1U;
                    cs.passed = false;
                    if (isMasterRank()) {
                        nixlbench::m2n::mergeMismatch(cs.first_mismatch, round_agg);
                        cs.total_mismatches += round_agg.total_mismatches;
                    }
                }
                return true;
            };

            SizeResult sz_res;
            sz_res.block_size_bytes = block_size;
            sz_res.batch_size = batch_size;
            sz_res.pattern = nixlbench::m2n::patternName(pattern);
            sz_res.logical_bytes_per_iter = plan.total_bytes;
            sz_res.warmup_iters = warmup_iter;
            sz_res.baseline_bw_gbps = baseline_gbps;
            sz_res.consistency.enabled = do_check;
            sz_res.soak_enabled = do_soak;

            uint64_t local_errors = 0;
            uint64_t local_timeouts = 0;
            uint64_t local_hangs = 0;

            if (!rt->checkKeepAlive()) {
                std::cerr << "[Rank " << my_rank << "] keepalive check failed before step"
                          << std::endl;
                sz_res.errors = 1;
                if (isMasterRank()) {
                    report.results.push_back(std::move(sz_res));
                }
                return -1;
            }

            // Barrier before starting this (block_size, batch_size) step.
            if (rt->barrier("m2n_step_start") != 0) {
                sz_res.errors = 1;
                if (isMasterRank()) {
                    report.results.push_back(std::move(sz_res));
                }
                return -1;
            }

            // Phase A: Warmup (excluded from timing).
            if (warmup_iter > 0) {
                XferRunStatus wst = XferRunStatus::Ok;
                if (is_init) {
                    wst = runInitiatorIterations(agent,
                                                 backend_engine,
                                                 rt,
                                                 xfer_op,
                                                 init_seg,
                                                 tgt_seg,
                                                 local_base,
                                                 m2n_peer_target_iovs_,
                                                 peer_xfers,
                                                 warmup_iter,
                                                 recreate,
                                                 timeout_sec,
                                                 /*record_stats=*/false,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 is_signaled,
                                                 my_rank);
                } else {
                    wst = drainTargetNotifications(agent,
                                                   rt,
                                                   expected_sender_names,
                                                   pending_notifs,
                                                   static_cast<uint64_t>(warmup_iter),
                                                   timeout_sec,
                                                   is_signaled,
                                                   my_rank,
                                                   "warmup");
                }
                if (wst != XferRunStatus::Ok) {
                    if (wst == XferRunStatus::Timeout) {
                        ++local_timeouts;
                        ++local_hangs;
                    } else {
                        ++local_errors;
                    }
                    sz_res.errors = local_errors;
                    sz_res.timeouts = local_timeouts;
                    sz_res.hangs = local_hangs;
                    if (isMasterRank()) {
                        nixlbench::m2n::printM2nTableRow(std::cout, sz_res, has_baseline);
                        report.results.push_back(std::move(sz_res));
                    }
                    return -1;
                }
                if (rt->barrier("m2n_warmup_done") != 0) {
                    sz_res.errors = 1;
                    if (isMasterRank()) {
                        report.results.push_back(std::move(sz_res));
                    }
                    return -1;
                }
            }

            // Phase B: Timed iterations OR Sustained Soak Mode.
            if (!do_soak) {
                std::vector<double> local_iter_lat_us;
                std::vector<double> local_prep_us;
                std::vector<double> local_post_us;
                std::vector<double> local_xfer_us;
                double local_wall_sec = 0.0;
                if (is_init) {
                    const size_t cap =
                        std::min(static_cast<size_t>(timed_iter), kMaxStoredLatencySamples);
                    local_iter_lat_us.reserve(cap);
                    local_prep_us.reserve(recreate ? cap : 1U);
                    local_post_us.reserve(cap);
                    local_xfer_us.reserve(cap);
                }

                XferRunStatus tst = XferRunStatus::Ok;
                if (is_init) {
                    tst = runInitiatorIterations(agent,
                                                 backend_engine,
                                                 rt,
                                                 xfer_op,
                                                 init_seg,
                                                 tgt_seg,
                                                 local_base,
                                                 m2n_peer_target_iovs_,
                                                 peer_xfers,
                                                 timed_iter,
                                                 recreate,
                                                 timeout_sec,
                                                 /*record_stats=*/true,
                                                 &local_iter_lat_us,
                                                 &local_prep_us,
                                                 &local_post_us,
                                                 &local_xfer_us,
                                                 &local_wall_sec,
                                                 is_signaled,
                                                 my_rank);
                } else {
                    tst = drainTargetNotifications(agent,
                                                   rt,
                                                   expected_sender_names,
                                                   pending_notifs,
                                                   static_cast<uint64_t>(timed_iter),
                                                   timeout_sec,
                                                   is_signaled,
                                                   my_rank,
                                                   "timed");
                }

                if (tst != XferRunStatus::Ok) {
                    if (tst == XferRunStatus::Timeout) {
                        ++local_timeouts;
                        ++local_hangs;
                    } else {
                        ++local_errors;
                    }
                    sz_res.errors = local_errors;
                    sz_res.timeouts = local_timeouts;
                    sz_res.hangs = local_hangs;
                    if (isMasterRank()) {
                        nixlbench::m2n::printM2nTableRow(std::cout, sz_res, has_baseline);
                        report.results.push_back(std::move(sz_res));
                    }
                    return -1;
                }

                if (rt->barrier("m2n_timed_done") != 0) {
                    sz_res.errors = 1;
                    if (isMasterRank()) {
                        report.results.push_back(std::move(sz_res));
                    }
                    return -1;
                }

                // Phase C: Gather per-rank wall clock & per-iter latencies to rank 0.
                const uint64_t my_total_bytes =
                    static_cast<uint64_t>(my_bytes_per_iter) * static_cast<uint64_t>(timed_iter);
                RankCounterWire my_wire;
                my_wire.wall_sec = local_wall_sec;
                my_wire.active_peers = is_init ? peer_xfers.size() : expected_sender_names.size();
                my_wire.bytes_per_iter = my_bytes_per_iter;
                my_wire.total_bytes = my_total_bytes;
                my_wire.errors = local_errors;
                my_wire.timeouts = local_timeouts;
                my_wire.hangs = local_hangs;
                my_wire.sample_count = local_iter_lat_us.size();
                my_wire.prep_count = local_prep_us.size();
                my_wire.post_count = local_post_us.size();
                my_wire.xfer_count = local_xfer_us.size();

                if (isMasterRank()) {
                    std::vector<std::vector<double>> all_init_lats(static_cast<size_t>(m));
                    std::vector<double> pooled_lats;
                    std::vector<double> pooled_prep;
                    std::vector<double> pooled_post;
                    std::vector<double> pooled_xfer;
                    double max_wall_sec = my_wire.wall_sec;
                    uint64_t agg_bytes = my_wire.total_bytes;

                    all_init_lats[0] = local_iter_lat_us;
                    appendVectorCapped(pooled_lats, local_iter_lat_us);
                    appendVectorCapped(pooled_prep, local_prep_us);
                    appendVectorCapped(pooled_post, local_post_us);
                    appendVectorCapped(pooled_xfer, local_xfer_us);

                    RankMetrics rm0;
                    rm0.rank = 0;
                    rm0.agent_name = nixlbench::m2n::agentName(true, 0);
                    rm0.active_peers = peer_xfers.size();
                    rm0.bytes_per_iter = my_bytes_per_iter;
                    rm0.total_bytes = my_total_bytes;
                    rm0.wall_sec = local_wall_sec;
                    rm0.bw_gbps =
                        nixlbench::m2n::computeBandwidthGbps(my_total_bytes, local_wall_sec);
                    rm0.latency = nixlbench::m2n::summarizeLatency(local_iter_lat_us);
                    sz_res.initiator_ranks.push_back(std::move(rm0));

                    for (int r = 1; r < world_size; ++r) {
                        RankCounterWire rw{};
                        if (rt->recvChar(reinterpret_cast<char *>(&rw), sizeof(rw), r) != 0) {
                            sz_res.errors += 1;
                            report.results.push_back(std::move(sz_res));
                            return -1;
                        }
                        sz_res.errors += rw.errors;
                        sz_res.timeouts += rw.timeouts;
                        sz_res.hangs += rw.hangs;
                        if (r < m) {
                            std::vector<double> rlats, rprep, rpost, rxfer;
                            if (!recvDoubleVector(rt, rlats, rw.sample_count, r) ||
                                !recvDoubleVector(rt, rprep, rw.prep_count, r) ||
                                !recvDoubleVector(rt, rpost, rw.post_count, r) ||
                                !recvDoubleVector(rt, rxfer, rw.xfer_count, r)) {
                                sz_res.errors += 1;
                                report.results.push_back(std::move(sz_res));
                                return -1;
                            }
                            max_wall_sec = std::max(max_wall_sec, rw.wall_sec);
                            agg_bytes += rw.total_bytes;
                            RankMetrics rm;
                            rm.rank = r;
                            rm.agent_name = nixlbench::m2n::agentName(true, r);
                            rm.active_peers = static_cast<size_t>(rw.active_peers);
                            rm.bytes_per_iter = rw.bytes_per_iter;
                            rm.total_bytes = rw.total_bytes;
                            rm.wall_sec = rw.wall_sec;
                            rm.bw_gbps =
                                nixlbench::m2n::computeBandwidthGbps(rw.total_bytes, rw.wall_sec);
                            rm.latency = nixlbench::m2n::summarizeLatency(rlats);
                            sz_res.initiator_ranks.push_back(std::move(rm));

                            all_init_lats[static_cast<size_t>(r)] = std::move(rlats);
                            appendVectorCapped(
                                pooled_lats, all_init_lats[static_cast<size_t>(r)]);
                            appendVectorCapped(pooled_prep, rprep);
                            appendVectorCapped(pooled_post, rpost);
                            appendVectorCapped(pooled_xfer, rxfer);
                        }
                    }

                    // Cross-rank per-iteration makespan: max across all M initiators at each iter k.
                    size_t common_iters = all_init_lats[0].size();
                    for (int i = 1; i < m; ++i) {
                        common_iters =
                            std::min(common_iters, all_init_lats[static_cast<size_t>(i)].size());
                    }
                    std::vector<double> makespan_lats(common_iters, 0.0);
                    for (size_t k = 0; k < common_iters; ++k) {
                        double mx = 0.0;
                        for (int i = 0; i < m; ++i) {
                            mx = std::max(mx, all_init_lats[static_cast<size_t>(i)][k]);
                        }
                        makespan_lats[k] = mx;
                    }

                    double sum_bw = 0.0;
                    double min_bw = std::numeric_limits<double>::max();
                    double max_bw = 0.0;
                    for (const auto &rm : sz_res.initiator_ranks) {
                        sum_bw += rm.bw_gbps;
                        min_bw = std::min(min_bw, rm.bw_gbps);
                        max_bw = std::max(max_bw, rm.bw_gbps);
                    }
                    sz_res.timed_iters = static_cast<uint64_t>(timed_iter);
                    sz_res.total_bytes = agg_bytes;
                    sz_res.makespan_wall_sec = max_wall_sec;
                    sz_res.sum_rank_bw_gbps = sum_bw;
                    sz_res.avg_rank_bw_gbps = sum_bw / static_cast<double>(m);
                    sz_res.min_rank_bw_gbps = (m > 0) ? min_bw : 0.0;
                    sz_res.max_rank_bw_gbps = max_bw;
                    sz_res.aggregate_goodput_gbps =
                        nixlbench::m2n::computeBandwidthGbps(agg_bytes, max_wall_sec);
                    if (has_baseline) {
                        sz_res.baseline_ratio = sz_res.aggregate_goodput_gbps / baseline_gbps;
                    }
                    sz_res.local_latency = nixlbench::m2n::summarizeLatency(std::move(pooled_lats));
                    sz_res.makespan_latency =
                        nixlbench::m2n::summarizeLatency(std::move(makespan_lats));
                    sz_res.prepare_latency =
                        nixlbench::m2n::summarizeLatency(std::move(pooled_prep));
                    sz_res.post_latency = nixlbench::m2n::summarizeLatency(std::move(pooled_post));
                    sz_res.transfer_latency =
                        nixlbench::m2n::summarizeLatency(std::move(pooled_xfer));
                } else {
                    if (rt->sendChar(reinterpret_cast<char *>(&my_wire), sizeof(my_wire), 0) != 0) {
                        return -1;
                    }
                    if (is_init) {
                        if (!sendDoubleVector(rt, local_iter_lat_us, 0) ||
                            !sendDoubleVector(rt, local_prep_us, 0) ||
                            !sendDoubleVector(rt, local_post_us, 0) ||
                            !sendDoubleVector(rt, local_xfer_us, 0)) {
                            return -1;
                        }
                    }
                }

                // Phase D: Deterministic salted consistency verification (2 distinct rounds to
                // also catch stale iteration reuse across iterations!).
                if (do_check) {
                    for (int vr = 0; vr < 2; ++vr) {
                        ++verify_tag_counter;
                        if (!runVerifyRound(verify_tag_counter,
                                            sz_res.consistency,
                                            local_errors,
                                            local_timeouts,
                                            local_hangs)) {
                            sz_res.errors += local_errors;
                            sz_res.timeouts += local_timeouts;
                            sz_res.hangs += local_hangs;
                            if (isMasterRank()) {
                                nixlbench::m2n::printM2nTableRow(std::cout, sz_res, has_baseline);
                                report.results.push_back(std::move(sz_res));
                            }
                            return -1;
                        }
                    }
                    if (!sz_res.consistency.passed) {
                        overall_rc = -1;
                    }
                }
            } else {
                // Sustained Soak / Stress Mode (--soak_duration_sec > 0)
                const double soak_dur = xferBenchConfig::soak_duration_sec;
                const double rep_interval = xferBenchConfig::soak_report_interval_sec;
                const int check_every = xferBenchConfig::soak_check_every;

                uint64_t total_soak_iters = 0;
                uint64_t total_soak_bytes = 0;
                double total_rank_wall_sec = 0.0;
                std::vector<double> rank_wall_sum(static_cast<size_t>(m), 0.0);
                std::vector<double> all_makespan_lats;
                std::vector<double> all_local_lats;
                std::vector<double> all_prep_lats;
                std::vector<double> all_post_lats;
                std::vector<double> all_xfer_lats;

                // Per-window accumulator (rank 0)
                uint64_t win_idx = 0;
                uint64_t win_start_iter = 0;
                double win_xfer_sec = 0.0;
                std::vector<double> win_lats;
                uint64_t win_checks_run = 0;
                uint64_t win_checks_failed = 0;
                uint64_t win_errors = 0;
                uint64_t win_timeouts = 0;
                uint64_t win_hangs = 0;

                // Initial salted verification check before soak starts.
                if (do_check) {
                    ++verify_tag_counter;
                    const uint64_t before_fail = sz_res.consistency.rounds_failed;
                    if (!runVerifyRound(verify_tag_counter,
                                        sz_res.consistency,
                                        local_errors,
                                        local_timeouts,
                                        local_hangs)) {
                        sz_res.errors += local_errors;
                        sz_res.timeouts += local_timeouts;
                        sz_res.hangs += local_hangs;
                        if (isMasterRank()) {
                            report.results.push_back(std::move(sz_res));
                        }
                        return -1;
                    }
                    ++win_checks_run;
                    if (sz_res.consistency.rounds_failed > before_fail) {
                        ++win_checks_failed;
                        overall_rc = -1;
                    }
                }

                const auto soak_t0 = Clock::now();
                auto win_wall_t0 = soak_t0;
                double last_epoch_iter_sec = 0.0;
                uint64_t iters_since_check = 0;

                auto flushWindow = [&](double now_elapsed_sec, double wall_span_sec) {
                    const uint64_t iters_done = total_soak_iters - win_start_iter;
                    if (iters_done == 0U && win_checks_run == 0U && win_errors == 0U &&
                        win_timeouts == 0U && win_hangs == 0U) {
                        return;
                    }
                    // Fold trailing check-only activity (0 iterations) into the previous window
                    // so we never emit a bogus 0-iter/0-latency window that skews drift to -100%.
                    if (iters_done == 0U && !sz_res.soak_windows.empty()) {
                        auto &prev = sz_res.soak_windows.back();
                        prev.checks_run += win_checks_run;
                        prev.checks_failed += win_checks_failed;
                        prev.errors += win_errors;
                        prev.timeouts += win_timeouts;
                        prev.hangs += win_hangs;
                        win_xfer_sec = 0.0;
                        win_lats.clear();
                        win_checks_run = 0;
                        win_checks_failed = 0;
                        win_errors = 0;
                        win_timeouts = 0;
                        win_hangs = 0;
                        win_wall_t0 = Clock::now();
                        return;
                    }
                    SoakWindow w;
                    w.window_index = win_idx++;
                    w.elapsed_sec = now_elapsed_sec;
                    w.window_sec = win_xfer_sec > 0.0 ? win_xfer_sec : wall_span_sec;
                    w.start_iter = win_start_iter;
                    w.end_iter = total_soak_iters;
                    w.iters = iters_done;
                    w.total_bytes = iters_done * static_cast<uint64_t>(plan.total_bytes);
                    w.goodput_gbps =
                        nixlbench::m2n::computeBandwidthGbps(w.total_bytes, w.window_sec);
                    w.latency = nixlbench::m2n::summarizeLatency(std::move(win_lats));
                    w.checks_run = win_checks_run;
                    w.checks_failed = win_checks_failed;
                    w.errors = win_errors;
                    w.timeouts = win_timeouts;
                    w.hangs = win_hangs;
                    nixlbench::m2n::printM2nSoakWindow(std::cout, w, block_size);
                    sz_res.soak_windows.push_back(std::move(w));

                    win_start_iter = total_soak_iters;
                    win_xfer_sec = 0.0;
                    win_lats.clear();
                    win_checks_run = 0;
                    win_checks_failed = 0;
                    win_errors = 0;
                    win_timeouts = 0;
                    win_hangs = 0;
                    win_wall_t0 = Clock::now();
                };

                while (true) {
                    int ctrl[2] = {0, 0}; // [0]=epoch_iters (0=stop), [1]=run_verify_after
                    if (isMasterRank()) {
                        const double elapsed =
                            std::chrono::duration<double>(Clock::now() - soak_t0).count();
                        if (!signaled() && elapsed < soak_dur) {
                            const double rem = soak_dur - elapsed;
                            const double target_epoch_sec =
                                std::min({rep_interval * 0.25, rem, 0.5});
                            int ep_iters = 1;
                            if (last_epoch_iter_sec > 0.0) {
                                ep_iters = static_cast<int>(
                                    std::floor(target_epoch_sec / last_epoch_iter_sec));
                                ep_iters = std::clamp(ep_iters, 1, 2000);
                            }
                            if (do_check && check_every > 0) {
                                const int left_to_chk =
                                    std::max(1,
                                             check_every - static_cast<int>(iters_since_check));
                                if (ep_iters >= left_to_chk) {
                                    ep_iters = left_to_chk;
                                    ctrl[1] = 1;
                                }
                            }
                            ctrl[0] = ep_iters;
                        }
                    }
                    if (rt->broadcastInt(ctrl, 2, 0) != 0) {
                        sz_res.errors += 1;
                        if (isMasterRank()) {
                            report.results.push_back(std::move(sz_res));
                        }
                        return -1;
                    }
                    if (ctrl[0] <= 0) {
                        break;
                    }

                    const int ep_iters = ctrl[0];
                    const bool ep_verify = (ctrl[1] != 0);

                    std::vector<double> ep_lats, ep_prep, ep_post, ep_xfer;
                    double ep_wall = 0.0;
                    XferRunStatus est = XferRunStatus::Ok;
                    if (is_init) {
                        ep_lats.reserve(static_cast<size_t>(ep_iters));
                        est = runInitiatorIterations(agent,
                                                     backend_engine,
                                                     rt,
                                                     xfer_op,
                                                     init_seg,
                                                     tgt_seg,
                                                     local_base,
                                                     m2n_peer_target_iovs_,
                                                     peer_xfers,
                                                     ep_iters,
                                                     recreate,
                                                     timeout_sec,
                                                     /*record_stats=*/true,
                                                     &ep_lats,
                                                     &ep_prep,
                                                     &ep_post,
                                                     &ep_xfer,
                                                     &ep_wall,
                                                     is_signaled,
                                                     my_rank);
                    } else {
                        est = drainTargetNotifications(agent,
                                                       rt,
                                                       expected_sender_names,
                                                       pending_notifs,
                                                       static_cast<uint64_t>(ep_iters),
                                                       timeout_sec,
                                                       is_signaled,
                                                       my_rank,
                                                       "soak");
                    }
                    if (est != XferRunStatus::Ok) {
                        if (est == XferRunStatus::Timeout) {
                            ++local_timeouts;
                            ++local_hangs;
                        } else {
                            ++local_errors;
                        }
                        sz_res.errors += local_errors;
                        sz_res.timeouts += local_timeouts;
                        sz_res.hangs += local_hangs;
                        sz_res.soak_iters = total_soak_iters;
                        sz_res.soak_elapsed_sec =
                            std::chrono::duration<double>(Clock::now() - soak_t0).count();
                        if (isMasterRank()) {
                            nixlbench::m2n::printM2nTableRow(std::cout, sz_res, has_baseline);
                            report.results.push_back(std::move(sz_res));
                        }
                        return -1;
                    }

                    // Gather epoch wall clocks & iteration latencies from initiators to rank 0.
                    if (isMasterRank()) {
                        double ep_max_wall = ep_wall;
                        rank_wall_sum[0] += ep_wall;
                        std::vector<double> ep_mk = ep_lats;
                        appendVectorCapped(all_local_lats, ep_lats);
                        appendVectorCapped(all_prep_lats, ep_prep);
                        appendVectorCapped(all_post_lats, ep_post);
                        appendVectorCapped(all_xfer_lats, ep_xfer);
                        for (int i = 1; i < m; ++i) {
                            double pw = 0.0;
                            if (rt->recvChar(reinterpret_cast<char *>(&pw), sizeof(pw), i) != 0) {
                                sz_res.errors += 1;
                                report.results.push_back(std::move(sz_res));
                                return -1;
                            }
                            ep_max_wall = std::max(ep_max_wall, pw);
                            rank_wall_sum[static_cast<size_t>(i)] += pw;
                            std::vector<double> rl;
                            if (!recvDoubleVector(rt, rl, static_cast<size_t>(ep_iters), i)) {
                                sz_res.errors += 1;
                                report.results.push_back(std::move(sz_res));
                                return -1;
                            }
                            for (size_t k = 0; k < std::min(ep_mk.size(), rl.size()); ++k) {
                                ep_mk[k] = std::max(ep_mk[k], rl[k]);
                            }
                            appendVectorCapped(all_local_lats, rl);
                        }
                        total_soak_iters += static_cast<uint64_t>(ep_iters);
                        total_soak_bytes += static_cast<uint64_t>(ep_iters) *
                            static_cast<uint64_t>(plan.total_bytes);
                        total_rank_wall_sec += ep_max_wall;
                        win_xfer_sec += ep_max_wall;
                        last_epoch_iter_sec = ep_max_wall / static_cast<double>(ep_iters);
                        appendVectorCapped(all_makespan_lats, ep_mk);
                        appendVectorCapped(win_lats, ep_mk);
                        iters_since_check += static_cast<uint64_t>(ep_iters);
                    } else if (is_init) {
                        if (rt->sendChar(reinterpret_cast<char *>(&ep_wall), sizeof(ep_wall), 0) !=
                            0) {
                            return -1;
                        }
                        if (!sendDoubleVector(rt, ep_lats, 0)) {
                            return -1;
                        }
                    }

                    if (ep_verify && do_check) {
                        ++verify_tag_counter;
                        const uint64_t before_fail = sz_res.consistency.rounds_failed;
                        if (!runVerifyRound(verify_tag_counter,
                                            sz_res.consistency,
                                            local_errors,
                                            local_timeouts,
                                            local_hangs)) {
                            sz_res.errors += local_errors;
                            sz_res.timeouts += local_timeouts;
                            sz_res.hangs += local_hangs;
                            if (isMasterRank()) {
                                report.results.push_back(std::move(sz_res));
                            }
                            return -1;
                        }
                        if (sz_res.consistency.rounds_failed > before_fail) {
                            overall_rc = -1;
                        }
                        if (isMasterRank()) {
                            ++win_checks_run;
                            if (sz_res.consistency.rounds_failed > before_fail) {
                                ++win_checks_failed;
                            }
                            iters_since_check = 0;
                        }
                    }

                    if (isMasterRank()) {
                        const auto now = Clock::now();
                        const double win_span =
                            std::chrono::duration<double>(now - win_wall_t0).count();
                        if (win_span >= rep_interval) {
                            const double el =
                                std::chrono::duration<double>(now - soak_t0).count();
                            flushWindow(el, win_span);
                        }
                    }
                }

                // Final salted check at end of soak run (broadcast decision so all ranks agree).
                int run_final_check = 0;
                if (isMasterRank()) {
                    run_final_check =
                        (do_check && (check_every == 0 || iters_since_check > 0)) ? 1 : 0;
                }
                if (rt->broadcastInt(&run_final_check, 1, 0) != 0) {
                    sz_res.errors += 1;
                    if (isMasterRank()) {
                        report.results.push_back(std::move(sz_res));
                    }
                    return -1;
                }
                if (run_final_check != 0) {
                    ++verify_tag_counter;
                    const uint64_t before_fail = sz_res.consistency.rounds_failed;
                    if (!runVerifyRound(verify_tag_counter,
                                        sz_res.consistency,
                                        local_errors,
                                        local_timeouts,
                                        local_hangs)) {
                        sz_res.errors += local_errors;
                        sz_res.timeouts += local_timeouts;
                        sz_res.hangs += local_hangs;
                        if (isMasterRank()) {
                            report.results.push_back(std::move(sz_res));
                        }
                        return -1;
                    }
                    if (sz_res.consistency.rounds_failed > before_fail) {
                        overall_rc = -1;
                    }
                    if (isMasterRank()) {
                        ++win_checks_run;
                        if (sz_res.consistency.rounds_failed > before_fail) {
                            ++win_checks_failed;
                        }
                    }
                }

                if (isMasterRank()) {
                    const auto now = Clock::now();
                    const double elapsed = std::chrono::duration<double>(now - soak_t0).count();
                    const double rem_span =
                        std::chrono::duration<double>(now - win_wall_t0).count();
                    flushWindow(elapsed, rem_span);

                    double sum_bw = 0.0;
                    double min_bw = std::numeric_limits<double>::max();
                    double max_bw = 0.0;
                    for (int i = 0; i < m; ++i) {
                        const uint64_t bpi = static_cast<uint64_t>(plan.bytesForInitiator(i));
                        const uint64_t tb = bpi * total_soak_iters;
                        const double ws = rank_wall_sum[static_cast<size_t>(i)];
                        const double bw = nixlbench::m2n::computeBandwidthGbps(tb, ws);
                        RankMetrics rm;
                        rm.rank = i;
                        rm.agent_name = nixlbench::m2n::agentName(true, i);
                        rm.active_peers = plan.activeTargetIndicesForInitiator(i).size();
                        rm.bytes_per_iter = bpi;
                        rm.total_bytes = tb;
                        rm.wall_sec = ws;
                        rm.bw_gbps = bw;
                        sz_res.initiator_ranks.push_back(std::move(rm));
                        sum_bw += bw;
                        min_bw = std::min(min_bw, bw);
                        max_bw = std::max(max_bw, bw);
                    }
                    sz_res.timed_iters = total_soak_iters;
                    sz_res.total_bytes = total_soak_bytes;
                    sz_res.makespan_wall_sec = total_rank_wall_sec;
                    sz_res.sum_rank_bw_gbps = sum_bw;
                    sz_res.avg_rank_bw_gbps = sum_bw / static_cast<double>(m);
                    sz_res.min_rank_bw_gbps = (m > 0) ? min_bw : 0.0;
                    sz_res.max_rank_bw_gbps = max_bw;
                    sz_res.aggregate_goodput_gbps =
                        nixlbench::m2n::computeBandwidthGbps(total_soak_bytes, total_rank_wall_sec);
                    if (has_baseline) {
                        sz_res.baseline_ratio = sz_res.aggregate_goodput_gbps / baseline_gbps;
                    }
                    sz_res.local_latency =
                        nixlbench::m2n::summarizeLatency(std::move(all_local_lats));
                    sz_res.makespan_latency =
                        nixlbench::m2n::summarizeLatency(std::move(all_makespan_lats));
                    sz_res.prepare_latency =
                        nixlbench::m2n::summarizeLatency(std::move(all_prep_lats));
                    sz_res.post_latency =
                        nixlbench::m2n::summarizeLatency(std::move(all_post_lats));
                    sz_res.transfer_latency =
                        nixlbench::m2n::summarizeLatency(std::move(all_xfer_lats));
                    sz_res.soak_iters = total_soak_iters;
                    sz_res.soak_elapsed_sec = elapsed;

                    nixlbench::m2n::computeSoakDriftPct(sz_res.soak_windows,
                                                        sz_res.soak_p50_drift_pct,
                                                        sz_res.soak_p99_drift_pct);
                }
            }

            if (isMasterRank()) {
                nixlbench::m2n::printM2nTableRow(std::cout, sz_res, has_baseline);
                report.results.push_back(std::move(sz_res));
            }

            if (batch_size > xferBenchConfig::max_batch_size / 2U) {
                break;
            }
            batch_size *= 2U;
        }

        if (block_size > xferBenchConfig::max_block_size / 2U) {
            break;
        }
        block_size *= 2U;
    }

    return overall_rc;
}
