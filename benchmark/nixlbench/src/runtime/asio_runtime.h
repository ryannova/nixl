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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_ASIO_RUNTIME_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_ASIO_RUNTIME_H

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <asio.hpp>

#include "runtime/runtime.h"

// N-rank star/hub ASIO control-plane runtime.
// Rank 0 acts as the TCP coordinator hub (acceptor). Ranks 1..(world_size-1)
// connect to rank 0 and route point-to-point, broadcast, barrier, and reduce
// messages through the hub. Preserves backward compatibility with 2-rank
// pairwise invocations when constructed via the 2-argument constructor.
class xferBenchAsioRT : public xferBenchRT {
public:
    enum class MsgType : std::uint8_t {
        HELLO = 'H',
        WELCOME = 'W',
        INTEGER = 'i',
        INTEGER_ARRAY = 'a',
        STRING = 's',
        REDUCE = 'r',
        BARRIER_REQ = 'b',
        BARRIER_ACK = 'k',
    };

    enum class ReduceOp : std::uint8_t {
        SUM = 0,
        MAX = 1,
        MIN = 2,
    };

    struct Frame {
        MsgType type = MsgType::STRING;
        std::uint8_t flags = 0;
        std::int32_t src_rank = -1;
        std::int32_t dst_rank = -1;
        std::string payload;
    };

    // Legacy 2-rank auto-assigned constructor (preserves v1.5.2 signature).
    xferBenchAsioRT(const std::string &ip, std::uint16_t port);

    // Full N-rank hub/star constructor.
    // `requested_rank`: -1 for auto-assign (first to bind becomes rank 0 hub;
    // others connect and receive unique ranks 1..world_size-1), or explicit rank
    // in [0, world_size).
    xferBenchAsioRT(const std::string &ip,
                    std::uint16_t port,
                    int world_size,
                    int requested_rank = -1,
                    double connect_timeout_sec = 30.0,
                    double recv_timeout_sec = 30.0);

    ~xferBenchAsioRT() override;

    xferBenchAsioRT(const xferBenchAsioRT &) = delete;
    xferBenchAsioRT &
    operator=(const xferBenchAsioRT &) = delete;

    [[nodiscard]] bool
    isReady() const noexcept;

    [[nodiscard]] std::string
    lastError() const;

    // Returns the actual bound TCP port on rank 0 (useful when port == 0 for tests).
    [[nodiscard]] std::uint16_t
    boundPort() const noexcept;

    int
    sendInt(int *buffer, int dest_rank) override;
    int
    recvInt(int *buffer, int src_rank) override;
    int
    broadcastInt(int *buffer, std::size_t count, int root_rank) override;
    int
    sendChar(char *buffer, std::size_t count, int dest_rank) override;
    int
    recvChar(char *buffer, std::size_t count, int src_rank) override;
    int
    reduceSumDouble(double *local_value, double *global_value, int dest_rank) override;
    int
    reduceMaxDouble(double *local_value, double *global_value, int dest_rank) override;
    int
    reduceMinDouble(double *local_value, double *global_value, int dest_rank) override;
    int
    barrier(const std::string &barrier_id, bool finishing = false) override;

    [[nodiscard]] bool
    areAllPeersAlive() override;

    void
    cleanupForExit() override;

private:
    struct PeerConn;

    static constexpr std::size_t kHeaderSize = 16;
    static constexpr std::uint32_t kMaxPayloadBytes = 128U * 1024U * 1024U; // 128 MiB
    static constexpr std::uint8_t kFlagFinishing = 0x01U;

    static std::string
    encodeFrame(MsgType type,
                std::uint8_t flags,
                std::int32_t src_rank,
                std::int32_t dst_rank,
                const void *data,
                std::size_t size);

    static bool
    decodeHeader(const std::uint8_t hdr[kHeaderSize],
                 MsgType &type,
                 std::uint8_t &flags,
                 std::int32_t &src_rank,
                 std::int32_t &dst_rank,
                 std::uint32_t &payload_len) noexcept;

    bool
    tryStartHub(bool strict_hub);
    bool
    connectClient(int requested_rank);
    void
    ioThreadMain();

    // Hub-side (io_context thread only)
    void
    startAccept();
    void
    readClientHello(const std::shared_ptr<PeerConn> &conn);
    void
    sendWelcomeAndActivate(const std::shared_ptr<PeerConn> &conn,
                           int assigned_rank,
                           int status_rank);
    void
    startReadLoop(const std::shared_ptr<PeerConn> &conn);
    void
    enqueueWrite(const std::shared_ptr<PeerConn> &conn,
                 std::string encoded,
                 bool is_finishing_ack = false);
    void
    pumpWrite(const std::shared_ptr<PeerConn> &conn);
    void
    handleHubFrame(int from_rank, Frame frame);
    void
    forwardToRank(int dst_rank, std::string encoded, bool is_finishing_ack = false);
    void
    recordBarrierArrival(const std::string &tag, int rank, bool finishing);

    // Client-side (io_context thread only)
    void
    startClientReadLoop();
    void
    enqueueClientWrite(std::string encoded);
    void
    pumpClientWrite();

    // Common signaling helpers
    void
    deliverLocal(Frame frame);
    void
    failConnection(const std::string &reason);
    int
    sendFrame(MsgType type,
              std::uint8_t flags,
              std::int32_t dst_rank,
              const void *data,
              std::size_t size);
    int
    reduceDoubleImpl(ReduceOp op, double *local_value, double *global_value, int dest_rank);

    template<typename Pred>
    int
    waitForFrame(MsgType type, Pred &&pred, Frame &out_frame, double timeout_override_sec = -1.0);

    const std::string ip_;
    const std::uint16_t requested_port_;
    const int world_size_;
    const int requested_rank_;
    const double connect_timeout_sec_;
    const double recv_timeout_sec_;

    bool is_hub_ = false;
    std::uint16_t bound_port_ = 0;
    std::atomic<bool> ready_{false};
    std::atomic<bool> finishing_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<std::uint64_t> barrier_seq_{0};
    std::atomic<std::uint64_t> reduce_seq_{0};

    mutable std::mutex mutex_;
    std::condition_variable cond_;
    std::deque<Frame> incoming_;
    bool failed_ = false;
    std::string error_msg_;
    std::size_t pending_finishing_acks_ = 0;

    asio::io_context context_;
    std::unique_ptr<asio::executor_work_guard<asio::io_context::executor_type>> work_guard_;
    std::unique_ptr<asio::ip::tcp::acceptor> acceptor_;
    std::unique_ptr<asio::steady_timer> connect_timer_;

    // Hub connection table (accessed only on io_context thread after setup)
    std::vector<std::shared_ptr<PeerConn>> peers_; // size world_size_, index 0 unused
    std::vector<bool> rank_assigned_;
    std::map<int, std::deque<std::string>> pending_forwards_;
    int connected_clients_ = 0;
    struct BarrierState {
        std::set<int> arrived;
        bool finishing = false;
    };
    std::map<std::string, BarrierState> hub_barriers_;

    // Client socket (rank > 0, accessed only on io_context thread after handshake)
    std::shared_ptr<PeerConn> client_conn_;

    std::thread io_thread_;
};

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_ASIO_RUNTIME_H
