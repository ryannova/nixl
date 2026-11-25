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

#include "runtime/asio_runtime.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <utility>

namespace {

inline void
putLe32(std::uint8_t *p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
    p[3] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
}

inline std::uint32_t
getLe32(const std::uint8_t *p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
        (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}

inline std::int32_t
getLeI32(const std::uint8_t *p) noexcept {
    const std::uint32_t u = getLe32(p);
    std::int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline void
putLeI32(std::uint8_t *p, std::int32_t s) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    putLe32(p, u);
}

struct OutMsg {
    std::string bytes;
    bool is_finishing_ack = false;
};

} // namespace

struct xferBenchAsioRT::PeerConn {
    explicit PeerConn(asio::io_context &ctx) : socket(ctx) {}

    asio::ip::tcp::socket socket;
    int rank = -1;
    std::array<std::uint8_t, xferBenchAsioRT::kHeaderSize> hdr_buf{};
    MsgType cur_type = MsgType::STRING;
    std::uint8_t cur_flags = 0;
    std::int32_t cur_src = -1;
    std::int32_t cur_dst = -1;
    std::string cur_payload;
    std::deque<OutMsg> out_queue;
    bool writing = false;
    bool closed = false;
};

std::string
xferBenchAsioRT::encodeFrame(const MsgType type,
                             const std::uint8_t flags,
                             const std::int32_t src_rank,
                             const std::int32_t dst_rank,
                             const void *data,
                             const std::size_t size) {
    std::string out(kHeaderSize + size, '\0');
    auto *hdr = reinterpret_cast<std::uint8_t *>(out.data());
    hdr[0] = static_cast<std::uint8_t>(type);
    hdr[1] = flags;
    hdr[2] = 0;
    hdr[3] = 0;
    putLeI32(hdr + 4, src_rank);
    putLeI32(hdr + 8, dst_rank);
    putLe32(hdr + 12, static_cast<std::uint32_t>(size));
    if (size > 0 && data != nullptr) {
        std::memcpy(out.data() + kHeaderSize, data, size);
    }
    return out;
}

bool
xferBenchAsioRT::decodeHeader(const std::uint8_t hdr[kHeaderSize],
                              MsgType &type,
                              std::uint8_t &flags,
                              std::int32_t &src_rank,
                              std::int32_t &dst_rank,
                              std::uint32_t &payload_len) noexcept {
    const std::uint8_t raw_type = hdr[0];
    switch (static_cast<MsgType>(raw_type)) {
    case MsgType::HELLO:
    case MsgType::WELCOME:
    case MsgType::INTEGER:
    case MsgType::INTEGER_ARRAY:
    case MsgType::STRING:
    case MsgType::REDUCE:
    case MsgType::BARRIER_REQ:
    case MsgType::BARRIER_ACK:
        type = static_cast<MsgType>(raw_type);
        break;
    default:
        return false;
    }
    flags = hdr[1];
    src_rank = getLeI32(hdr + 4);
    dst_rank = getLeI32(hdr + 8);
    payload_len = getLe32(hdr + 12);
    return payload_len <= kMaxPayloadBytes;
}

xferBenchAsioRT::xferBenchAsioRT(const std::string &ip, const std::uint16_t port)
    : xferBenchAsioRT(ip, port, /*world_size=*/2, /*requested_rank=*/-1, 30.0, 30.0) {}

xferBenchAsioRT::xferBenchAsioRT(const std::string &ip,
                                 const std::uint16_t port,
                                 const int world_size,
                                 const int requested_rank,
                                 const double connect_timeout_sec,
                                 const double recv_timeout_sec)
    : ip_(ip.empty() ? "127.0.0.1" : ip),
      requested_port_(port),
      world_size_(world_size),
      requested_rank_(requested_rank),
      connect_timeout_sec_(connect_timeout_sec > 0.0 ? connect_timeout_sec : 30.0),
      recv_timeout_sec_(recv_timeout_sec > 0.0 ? recv_timeout_sec : 30.0) {
    if (world_size_ < 1) {
        setSize(0);
        setRank(-1);
        failConnection("Invalid ASIO world_size: " + std::to_string(world_size_));
        return;
    }
    if (requested_rank_ < -1 || requested_rank_ >= world_size_) {
        setSize(world_size_);
        setRank(-1);
        failConnection("Invalid ASIO requested rank " + std::to_string(requested_rank_) +
                       " for world_size " + std::to_string(world_size_));
        return;
    }

    setSize(world_size_);
    peers_.resize(static_cast<std::size_t>(world_size_));
    rank_assigned_.assign(static_cast<std::size_t>(world_size_), false);

    if (world_size_ == 1) {
        is_hub_ = true;
        setRank(0);
        ready_.store(true);
        return;
    }

    if (requested_rank_ == 0) {
        if (!tryStartHub(/*strict_hub=*/true)) {
            setRank(-1);
            return;
        }
    } else if (requested_rank_ > 0) {
        if (!connectClient(requested_rank_)) {
            setRank(-1);
            return;
        }
    } else {
        // Auto-assign: first instance that successfully binds becomes hub (rank 0).
        if (!tryStartHub(/*strict_hub=*/false)) {
            std::cout << "ASIO runtime bind/listen error -- using connect() instead" << std::endl;
            if (!connectClient(-1)) {
                setRank(-1);
                return;
            }
        }
    }

    work_guard_ =
        std::make_unique<asio::executor_work_guard<asio::io_context::executor_type>>(
            asio::make_work_guard(context_));

    if (is_hub_) {
        rank_assigned_[0] = true;
        connect_timer_ = std::make_unique<asio::steady_timer>(
            context_,
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::duration<double>(connect_timeout_sec_)));
        connect_timer_->async_wait([this](const asio::error_code &ec) {
            if (ec || stopping_.load()) {
                return;
            }
            if (connected_clients_ < world_size_ - 1) {
                failConnection("ASIO hub timeout waiting for peers (" +
                               std::to_string(connected_clients_ + 1) + "/" +
                               std::to_string(world_size_) + " connected)");
            }
        });
        startAccept();
    } else {
        startClientReadLoop();
    }

    ready_.store(true);
    io_thread_ = std::thread(&xferBenchAsioRT::ioThreadMain, this);
}

xferBenchAsioRT::~xferBenchAsioRT() {
    stopping_.store(true);
    finishing_.store(true);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cond_.notify_all();
    }
    if (work_guard_) {
        work_guard_->reset();
    }
    context_.stop();
    if (io_thread_.joinable()) {
        io_thread_.join();
    }
    asio::error_code ec;
    if (acceptor_ && acceptor_->is_open()) {
        acceptor_->close(ec);
    }
    if (client_conn_ && client_conn_->socket.is_open()) {
        client_conn_->socket.close(ec);
    }
    for (auto &peer : peers_) {
        if (peer && peer->socket.is_open()) {
            peer->socket.close(ec);
        }
    }
}

bool
xferBenchAsioRT::isReady() const noexcept {
    if (!ready_.load()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return !failed_;
}

std::string
xferBenchAsioRT::lastError() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_msg_;
}

std::uint16_t
xferBenchAsioRT::boundPort() const noexcept {
    return bound_port_;
}

bool
xferBenchAsioRT::tryStartHub(const bool strict_hub) {
    asio::error_code ec;
    asio::ip::address addr = asio::ip::make_address(ip_, ec);
    asio::ip::tcp::endpoint bind_ep;
    if (!ec) {
        bind_ep = asio::ip::tcp::endpoint(addr, requested_port_);
    } else if (strict_hub) {
        bind_ep = asio::ip::tcp::endpoint(asio::ip::tcp::v4(), requested_port_);
    } else {
        // Hostname/DNS target: attempt resolve to check if it binds locally.
        asio::ip::tcp::resolver resolver(context_);
        auto results = resolver.resolve(ip_, std::to_string(requested_port_), ec);
        if (ec || results.empty()) {
            return false;
        }
        bind_ep = results.begin()->endpoint();
    }

    auto acc = std::make_unique<asio::ip::tcp::acceptor>(context_);
    acc->open(bind_ep.protocol(), ec);
    if (ec) {
        if (strict_hub) {
            failConnection("ASIO hub open failed: " + ec.message());
        }
        return false;
    }
    acc->set_option(asio::ip::tcp::acceptor::reuse_address(true), ec);
    acc->bind(bind_ep, ec);
    if (ec && strict_hub && !bind_ep.address().is_unspecified()) {
        // On multi-node/pod deployments where --asio_server_ip holds an external/VIP address,
        // fall back to binding wildcard INADDR_ANY on explicit hub rank 0.
        asio::error_code close_ec;
        acc->close(close_ec);
        const auto proto = bind_ep.address().is_v6() ? asio::ip::tcp::v6() : asio::ip::tcp::v4();
        acc->open(proto, ec);
        if (!ec) {
            acc->set_option(asio::ip::tcp::acceptor::reuse_address(true), close_ec);
            acc->bind(asio::ip::tcp::endpoint(proto, requested_port_), ec);
        }
    }
    if (ec) {
        if (strict_hub) {
            failConnection("ASIO hub bind(" + ip_ + ":" + std::to_string(requested_port_) +
                           ") failed: " + ec.message());
        }
        return false;
    }
    acc->listen(asio::socket_base::max_listen_connections, ec);
    if (ec) {
        if (strict_hub) {
            failConnection("ASIO hub listen failed: " + ec.message());
        }
        return false;
    }

    asio::error_code lep_ec;
    bound_port_ = acc->local_endpoint(lep_ec).port();
    acceptor_ = std::move(acc);
    is_hub_ = true;
    setRank(0);
    return true;
}

bool
xferBenchAsioRT::connectClient(const int requested_rank) {
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::duration<double>(connect_timeout_sec_));

    auto retry_delay = std::chrono::milliseconds(20);
    std::string last_err = "unknown error";

    while (std::chrono::steady_clock::now() < deadline && !stopping_.load()) {
        asio::io_context probe_ctx;
        auto sock = std::make_shared<asio::ip::tcp::socket>(context_);

        // Resolve IP or DNS endpoint.
        asio::error_code resolve_ec;
        asio::ip::address direct_addr = asio::ip::make_address(ip_, resolve_ec);
        std::vector<asio::ip::tcp::endpoint> endpoints;
        if (!resolve_ec) {
            endpoints.emplace_back(direct_addr, requested_port_);
        } else {
            asio::ip::tcp::resolver resolver(probe_ctx);
            auto res = resolver.resolve(ip_, std::to_string(requested_port_), resolve_ec);
            if (!resolve_ec) {
                for (const auto &entry : res) {
                    endpoints.push_back(entry.endpoint());
                }
            } else {
                last_err = "resolve(" + ip_ + "): " + resolve_ec.message();
            }
        }

        if (!endpoints.empty()) {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            if (remaining.count() <= 0) {
                break;
            }

            // Connect with bounded timeout using async_connect on `context_` before io_thread_.
            asio::error_code conn_ec = asio::error::operation_aborted;
            bool timed_out = false;
            const auto step_timeout = std::min(remaining, std::chrono::milliseconds(2000));
            asio::steady_timer step_timer(context_, step_timeout);
            step_timer.async_wait([&](const asio::error_code &tec) {
                if (!tec) {
                    timed_out = true;
                    asio::error_code ce;
                    sock->close(ce);
                }
            });
            asio::async_connect(
                *sock,
                endpoints,
                [&](const asio::error_code &ec, const asio::ip::tcp::endpoint &) {
                    conn_ec = ec;
                    step_timer.cancel();
                });
            context_.restart();
            context_.run();

            if (!conn_ec && !timed_out) {
                asio::error_code opt_ec;
                sock->set_option(asio::ip::tcp::no_delay(true), opt_ec);

                // Send HELLO(requested_rank, world_size) and await WELCOME(assigned_rank, world_size).
                std::uint8_t hello_payload[8];
                putLeI32(hello_payload, requested_rank);
                putLeI32(hello_payload + 4, world_size_);
                const std::string hello_frame =
                    encodeFrame(MsgType::HELLO, 0, requested_rank, 0, hello_payload, 8);

                std::array<std::uint8_t, kHeaderSize> hdr{};
                std::uint8_t welcome_payload[8]{};
                asio::error_code io_ec;
                bool hs_timed_out = false;
                const auto hs_rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now());
                asio::steady_timer hs_timer(
                    context_, hs_rem.count() > 0 ? hs_rem : std::chrono::milliseconds(100));
                hs_timer.async_wait([&](const asio::error_code &tec) {
                    if (!tec) {
                        hs_timed_out = true;
                        asio::error_code ce;
                        sock->close(ce);
                    }
                });

                asio::async_write(
                    *sock,
                    asio::buffer(hello_frame),
                    [&](const asio::error_code &wec, std::size_t) {
                        if (wec) {
                            io_ec = wec;
                            hs_timer.cancel();
                            return;
                        }
                        asio::async_read(
                            *sock,
                            asio::buffer(hdr),
                            [&](const asio::error_code &rec, std::size_t) {
                                if (rec) {
                                    io_ec = rec;
                                    hs_timer.cancel();
                                    return;
                                }
                                MsgType mtype;
                                std::uint8_t mflags = 0;
                                std::int32_t msrc = -1;
                                std::int32_t mdst = -1;
                                std::uint32_t mlen = 0;
                                if (!decodeHeader(hdr.data(), mtype, mflags, msrc, mdst, mlen) ||
                                    mtype != MsgType::WELCOME || mlen != 8U) {
                                    io_ec = asio::error::invalid_argument;
                                    hs_timer.cancel();
                                    return;
                                }
                                asio::async_read(
                                    *sock,
                                    asio::buffer(welcome_payload, 8),
                                    [&](const asio::error_code &pec, std::size_t) {
                                        io_ec = pec;
                                        hs_timer.cancel();
                                    });
                            });
                    });

                context_.restart();
                context_.run();

                if (!io_ec && !hs_timed_out) {
                    const std::int32_t assigned = getLeI32(welcome_payload);
                    const std::int32_t hub_ws = getLeI32(welcome_payload + 4);
                    if (assigned <= 0 || assigned >= world_size_ || hub_ws != world_size_) {
                        failConnection("ASIO hub rejected registration (assigned_rank=" +
                                       std::to_string(assigned) + ", hub_world_size=" +
                                       std::to_string(hub_ws) + ", expected=" +
                                       std::to_string(world_size_) + ")");
                        return false;
                    }
                    client_conn_ = std::make_shared<PeerConn>(context_);
                    client_conn_->socket = std::move(*sock);
                    client_conn_->rank = assigned;
                    setRank(assigned);
                    context_.restart();
                    return true;
                }
                last_err = hs_timed_out ? "handshake timeout" : io_ec.message();
            } else {
                last_err = timed_out ? "connect timeout" : conn_ec.message();
            }
        }

        const auto rem = deadline - std::chrono::steady_clock::now();
        if (rem <= std::chrono::milliseconds(0)) {
            break;
        }
        const auto sleep_dur = std::min(
            std::chrono::duration_cast<std::chrono::milliseconds>(rem), retry_delay);
        std::this_thread::sleep_for(sleep_dur);
        retry_delay = std::min(retry_delay * 2, std::chrono::milliseconds(200));
    }

    failConnection("ASIO client failed to connect to " + ip_ + ":" +
                   std::to_string(requested_port_) + " (" + last_err + ")");
    return false;
}

void
xferBenchAsioRT::ioThreadMain() {
    try {
        context_.run();
    } catch (const std::exception &e) {
        failConnection(std::string("ASIO I/O exception: ") + e.what());
    } catch (...) {
        failConnection("ASIO unknown I/O exception");
    }
}

void
xferBenchAsioRT::startAccept() {
    if (!acceptor_ || stopping_.load()) {
        return;
    }
    auto conn = std::make_shared<PeerConn>(context_);
    acceptor_->async_accept(conn->socket, [this, conn](const asio::error_code &ec) {
        if (stopping_.load()) {
            return;
        }
        if (ec) {
            if (ec != asio::error::operation_aborted && !finishing_.load()) {
                failConnection("ASIO accept failed: " + ec.message());
            }
            return;
        }
        asio::error_code opt_ec;
        conn->socket.set_option(asio::ip::tcp::no_delay(true), opt_ec);
        readClientHello(conn);
        if (connected_clients_ < world_size_ - 1 && !stopping_.load()) {
            startAccept();
        }
    });
}

void
xferBenchAsioRT::readClientHello(const std::shared_ptr<PeerConn> &conn) {
    asio::async_read(
        conn->socket,
        asio::buffer(conn->hdr_buf),
        [this, conn](const asio::error_code &ec, std::size_t) {
            if (ec || stopping_.load()) {
                return;
            }
            MsgType type;
            std::uint8_t flags = 0;
            std::int32_t src = -1;
            std::int32_t dst = -1;
            std::uint32_t len = 0;
            if (!decodeHeader(conn->hdr_buf.data(), type, flags, src, dst, len) ||
                type != MsgType::HELLO || len != 8U) {
                asio::error_code ce;
                conn->socket.close(ce);
                return;
            }
            auto payload = std::make_shared<std::array<std::uint8_t, 8>>();
            asio::async_read(
                conn->socket,
                asio::buffer(*payload),
                [this, conn, payload](const asio::error_code &pec, std::size_t) {
                    if (pec || stopping_.load()) {
                        return;
                    }
                    const std::int32_t req_rank = getLeI32(payload->data());
                    const std::int32_t exp_ws = getLeI32(payload->data() + 4);
                    int assigned = -1;
                    if (exp_ws == world_size_) {
                        if (req_rank == -1) {
                            for (int r = 1; r < world_size_; ++r) {
                                if (!rank_assigned_[static_cast<std::size_t>(r)]) {
                                    assigned = r;
                                    break;
                                }
                            }
                        } else if (req_rank >= 1 && req_rank < world_size_ &&
                                   !rank_assigned_[static_cast<std::size_t>(req_rank)]) {
                            assigned = req_rank;
                        }
                    }
                    sendWelcomeAndActivate(conn, assigned, assigned);
                });
        });
}

void
xferBenchAsioRT::sendWelcomeAndActivate(const std::shared_ptr<PeerConn> &conn,
                                        const int assigned_rank,
                                        const int status_rank) {
    std::uint8_t wpayload[8];
    putLeI32(wpayload, status_rank);
    putLeI32(wpayload + 4, world_size_);
    auto resp = std::make_shared<std::string>(
        encodeFrame(MsgType::WELCOME, 0, 0, status_rank, wpayload, 8));

    if (assigned_rank <= 0) {
        asio::async_write(
            conn->socket,
            asio::buffer(*resp),
            [conn, resp](const asio::error_code &, std::size_t) {
                asio::error_code ce;
                conn->socket.close(ce);
            });
        return;
    }

    conn->rank = assigned_rank;
    rank_assigned_[static_cast<std::size_t>(assigned_rank)] = true;
    peers_[static_cast<std::size_t>(assigned_rank)] = conn;
    ++connected_clients_;
    if (connected_clients_ == world_size_ - 1 && connect_timer_) {
        connect_timer_->cancel();
    }

    enqueueWrite(conn, std::move(*resp));

    // Flush any frames already queued for this newly-connected rank.
    auto pending_it = pending_forwards_.find(assigned_rank);
    if (pending_it != pending_forwards_.end()) {
        for (auto &msg : pending_it->second) {
            enqueueWrite(conn, std::move(msg));
        }
        pending_forwards_.erase(pending_it);
    }

    startReadLoop(conn);
}

void
xferBenchAsioRT::startReadLoop(const std::shared_ptr<PeerConn> &conn) {
    asio::async_read(
        conn->socket,
        asio::buffer(conn->hdr_buf),
        [this, conn](const asio::error_code &ec, std::size_t) {
            if (ec) {
                conn->closed = true;
                if (!finishing_.load() && !stopping_.load() &&
                    ec != asio::error::operation_aborted) {
                    failConnection("ASIO peer rank " + std::to_string(conn->rank) +
                                   " disconnected: " + ec.message());
                }
                return;
            }
            std::uint32_t payload_len = 0;
            if (!decodeHeader(conn->hdr_buf.data(),
                              conn->cur_type,
                              conn->cur_flags,
                              conn->cur_src,
                              conn->cur_dst,
                              payload_len)) {
                failConnection("ASIO invalid frame header from rank " +
                               std::to_string(conn->rank));
                return;
            }
            conn->cur_payload.resize(payload_len);
            if (payload_len == 0) {
                Frame f;
                f.type = conn->cur_type;
                f.flags = conn->cur_flags;
                f.src_rank = conn->cur_src;
                f.dst_rank = conn->cur_dst;
                handleHubFrame(conn->rank, std::move(f));
                if (!stopping_.load()) {
                    startReadLoop(conn);
                }
                return;
            }
            asio::async_read(
                conn->socket,
                asio::buffer(conn->cur_payload.data(), conn->cur_payload.size()),
                [this, conn](const asio::error_code &pec, std::size_t) {
                    if (pec) {
                        conn->closed = true;
                        if (!finishing_.load() && !stopping_.load() &&
                            pec != asio::error::operation_aborted) {
                            failConnection("ASIO peer rank " + std::to_string(conn->rank) +
                                           " read error: " + pec.message());
                        }
                        return;
                    }
                    Frame f;
                    f.type = conn->cur_type;
                    f.flags = conn->cur_flags;
                    f.src_rank = conn->cur_src;
                    f.dst_rank = conn->cur_dst;
                    f.payload = std::move(conn->cur_payload);
                    handleHubFrame(conn->rank, std::move(f));
                    if (!stopping_.load()) {
                        startReadLoop(conn);
                    }
                });
        });
}

void
xferBenchAsioRT::enqueueWrite(const std::shared_ptr<PeerConn> &conn,
                              std::string encoded,
                              const bool is_finishing_ack) {
    if (!conn || conn->closed) {
        if (is_finishing_ack) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_finishing_acks_ > 0) {
                --pending_finishing_acks_;
            }
            cond_.notify_all();
        }
        return;
    }
    conn->out_queue.push_back(OutMsg{std::move(encoded), is_finishing_ack});
    if (!conn->writing) {
        pumpWrite(conn);
    }
}

void
xferBenchAsioRT::pumpWrite(const std::shared_ptr<PeerConn> &conn) {
    if (conn->out_queue.empty() || stopping_.load()) {
        conn->writing = false;
        return;
    }
    conn->writing = true;
    asio::async_write(
        conn->socket,
        asio::buffer(conn->out_queue.front().bytes),
        [this, conn](const asio::error_code &ec, std::size_t) {
            const bool was_fin_ack = conn->out_queue.front().is_finishing_ack;
            conn->out_queue.pop_front();
            if (was_fin_ack) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (pending_finishing_acks_ > 0) {
                    --pending_finishing_acks_;
                }
                cond_.notify_all();
            }
            if (ec) {
                conn->closed = true;
                conn->writing = false;
                if (!finishing_.load() && !stopping_.load() &&
                    ec != asio::error::operation_aborted) {
                    failConnection("ASIO write to rank " + std::to_string(conn->rank) +
                                   " failed: " + ec.message());
                }
                return;
            }
            pumpWrite(conn);
        });
}

void
xferBenchAsioRT::forwardToRank(const int dst_rank,
                               std::string encoded,
                               const bool is_finishing_ack) {
    if (dst_rank <= 0 || dst_rank >= world_size_) {
        return;
    }
    const auto &conn = peers_[static_cast<std::size_t>(dst_rank)];
    if (conn) {
        enqueueWrite(conn, std::move(encoded), is_finishing_ack);
    } else {
        if (is_finishing_ack) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_finishing_acks_ > 0) {
                --pending_finishing_acks_;
            }
            cond_.notify_all();
        }
        pending_forwards_[dst_rank].push_back(std::move(encoded));
    }
}

void
xferBenchAsioRT::recordBarrierArrival(const std::string &tag,
                                      const int rank,
                                      const bool finishing) {
    auto &st = hub_barriers_[tag];
    st.arrived.insert(rank);
    st.finishing = st.finishing || finishing;

    if (static_cast<int>(st.arrived.size()) == world_size_) {
        const bool fin = st.finishing;
        const std::uint8_t ack_flags = fin ? kFlagFinishing : 0U;
        if (fin) {
            finishing_.store(true);
            std::lock_guard<std::mutex> lock(mutex_);
            pending_finishing_acks_ += static_cast<std::size_t>(world_size_ - 1);
        }
        for (int r = 1; r < world_size_; ++r) {
            std::string ack = encodeFrame(
                MsgType::BARRIER_ACK, ack_flags, 0, r, tag.data(), tag.size());
            forwardToRank(r, std::move(ack), fin);
        }
        Frame local_ack;
        local_ack.type = MsgType::BARRIER_ACK;
        local_ack.flags = ack_flags;
        local_ack.src_rank = 0;
        local_ack.dst_rank = 0;
        local_ack.payload = tag;
        deliverLocal(std::move(local_ack));
        hub_barriers_.erase(tag);
    }
}

void
xferBenchAsioRT::handleHubFrame(const int from_rank, Frame frame) {
    if (frame.type == MsgType::BARRIER_REQ) {
        const bool fin = (frame.flags & kFlagFinishing) != 0U;
        recordBarrierArrival(frame.payload, from_rank, fin);
        return;
    }
    if (frame.type == MsgType::INTEGER_ARRAY && frame.dst_rank == -1) {
        // Broadcast to all ranks != from_rank
        for (int r = 0; r < world_size_; ++r) {
            if (r == from_rank) {
                continue;
            }
            if (r == 0) {
                deliverLocal(frame);
            } else {
                std::string raw = encodeFrame(MsgType::INTEGER_ARRAY,
                                              frame.flags,
                                              frame.src_rank,
                                              r,
                                              frame.payload.data(),
                                              frame.payload.size());
                forwardToRank(r, std::move(raw));
            }
        }
        return;
    }
    if (frame.dst_rank == 0) {
        deliverLocal(std::move(frame));
    } else if (frame.dst_rank > 0 && frame.dst_rank < world_size_) {
        std::string raw = encodeFrame(frame.type,
                                      frame.flags,
                                      frame.src_rank,
                                      frame.dst_rank,
                                      frame.payload.data(),
                                      frame.payload.size());
        forwardToRank(frame.dst_rank, std::move(raw));
    } else {
        failConnection("ASIO hub received frame with invalid dst_rank=" +
                       std::to_string(frame.dst_rank));
    }
}

void
xferBenchAsioRT::startClientReadLoop() {
    auto conn = client_conn_;
    if (!conn || stopping_.load()) {
        return;
    }
    asio::async_read(
        conn->socket,
        asio::buffer(conn->hdr_buf),
        [this, conn](const asio::error_code &ec, std::size_t) {
            if (ec) {
                conn->closed = true;
                if (!finishing_.load() && !stopping_.load() &&
                    ec != asio::error::operation_aborted) {
                    failConnection("ASIO hub disconnected: " + ec.message());
                }
                return;
            }
            std::uint32_t payload_len = 0;
            if (!decodeHeader(conn->hdr_buf.data(),
                              conn->cur_type,
                              conn->cur_flags,
                              conn->cur_src,
                              conn->cur_dst,
                              payload_len)) {
                failConnection("ASIO invalid frame header from hub");
                return;
            }
            conn->cur_payload.resize(payload_len);
            if (payload_len == 0) {
                Frame f;
                f.type = conn->cur_type;
                f.flags = conn->cur_flags;
                f.src_rank = conn->cur_src;
                f.dst_rank = conn->cur_dst;
                if (f.type == MsgType::BARRIER_ACK && (f.flags & kFlagFinishing) != 0U) {
                    finishing_.store(true);
                }
                deliverLocal(std::move(f));
                if (!stopping_.load() && !finishing_.load()) {
                    startClientReadLoop();
                }
                return;
            }
            asio::async_read(
                conn->socket,
                asio::buffer(conn->cur_payload.data(), conn->cur_payload.size()),
                [this, conn](const asio::error_code &pec, std::size_t) {
                    if (pec) {
                        conn->closed = true;
                        if (!finishing_.load() && !stopping_.load() &&
                            pec != asio::error::operation_aborted) {
                            failConnection("ASIO read data from hub failed: " + pec.message());
                        }
                        return;
                    }
                    Frame f;
                    f.type = conn->cur_type;
                    f.flags = conn->cur_flags;
                    f.src_rank = conn->cur_src;
                    f.dst_rank = conn->cur_dst;
                    f.payload = std::move(conn->cur_payload);
                    const bool is_fin =
                        (f.type == MsgType::BARRIER_ACK && (f.flags & kFlagFinishing) != 0U);
                    if (is_fin) {
                        finishing_.store(true);
                    }
                    deliverLocal(std::move(f));
                    if (!stopping_.load() && !is_fin) {
                        startClientReadLoop();
                    }
                });
        });
}

void
xferBenchAsioRT::enqueueClientWrite(std::string encoded) {
    auto conn = client_conn_;
    if (!conn || conn->closed) {
        return;
    }
    conn->out_queue.push_back(OutMsg{std::move(encoded), false});
    if (!conn->writing) {
        pumpClientWrite();
    }
}

void
xferBenchAsioRT::pumpClientWrite() {
    auto conn = client_conn_;
    if (!conn || conn->out_queue.empty() || stopping_.load()) {
        if (conn) {
            conn->writing = false;
        }
        return;
    }
    conn->writing = true;
    asio::async_write(
        conn->socket,
        asio::buffer(conn->out_queue.front().bytes),
        [this, conn](const asio::error_code &ec, std::size_t) {
            conn->out_queue.pop_front();
            if (ec) {
                conn->closed = true;
                conn->writing = false;
                if (!finishing_.load() && !stopping_.load() &&
                    ec != asio::error::operation_aborted) {
                    failConnection("ASIO client write failed: " + ec.message());
                }
                return;
            }
            pumpClientWrite();
        });
}

void
xferBenchAsioRT::deliverLocal(Frame frame) {
    std::lock_guard<std::mutex> lock(mutex_);
    incoming_.push_back(std::move(frame));
    cond_.notify_all();
}

void
xferBenchAsioRT::failConnection(const std::string &reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!failed_) {
        failed_ = true;
        error_msg_ = reason;
    }
    cond_.notify_all();
}

int
xferBenchAsioRT::sendFrame(const MsgType type,
                           const std::uint8_t flags,
                           const std::int32_t dst_rank,
                           const void *data,
                           const std::size_t size) {
    if (size > kMaxPayloadBytes) {
        std::cerr << "ASIO runtime message size " << size << " exceeds limit " << kMaxPayloadBytes
                  << std::endl;
        return -1;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            std::cerr << "ASIO error before send: " << error_msg_ << std::endl;
            return -1;
        }
    }

    const int my_rank = getRank();
    std::string payload;
    if (size > 0 && data != nullptr) {
        payload.assign(reinterpret_cast<const char *>(data), size);
    }

    if (is_hub_) {
        asio::post(context_, [this, type, flags, my_rank, dst_rank, p = std::move(payload)]() {
            if (stopping_.load()) {
                return;
            }
            if (type == MsgType::BARRIER_REQ) {
                recordBarrierArrival(p, my_rank, (flags & kFlagFinishing) != 0U);
            } else if (type == MsgType::INTEGER_ARRAY && dst_rank == -1) {
                for (int r = 1; r < world_size_; ++r) {
                    forwardToRank(
                        r, encodeFrame(MsgType::INTEGER_ARRAY, flags, my_rank, r, p.data(), p.size()));
                }
            } else if (dst_rank == 0) {
                Frame f{type, flags, my_rank, 0, p};
                deliverLocal(std::move(f));
            } else {
                forwardToRank(
                    dst_rank, encodeFrame(type, flags, my_rank, dst_rank, p.data(), p.size()));
            }
        });
    } else {
        std::string encoded = encodeFrame(type, flags, my_rank, dst_rank, payload.data(), size);
        asio::post(context_, [this, msg = std::move(encoded)]() mutable {
            if (!stopping_.load()) {
                enqueueClientWrite(std::move(msg));
            }
        });
    }
    return 0;
}

template<typename Pred>
int
xferBenchAsioRT::waitForFrame(const MsgType type,
                              Pred &&pred,
                              Frame &out_frame,
                              const double timeout_override_sec) {
    const double eff_timeout_sec =
        timeout_override_sec > 0.0 ? timeout_override_sec : recv_timeout_sec_;
    const auto timeout = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(eff_timeout_sec));
    std::unique_lock<std::mutex> lock(mutex_);
    bool got_frame = false;
    auto try_pop = [&]() -> bool {
        for (auto it = incoming_.begin(); it != incoming_.end(); ++it) {
            if (it->type == type && pred(*it)) {
                out_frame = std::move(*it);
                incoming_.erase(it);
                got_frame = true;
                return true;
            }
        }
        return false;
    };

    if (try_pop()) {
        return 0;
    }
    if (failed_) {
        std::cerr << "ASIO error (rank " << getRank() << "): " << error_msg_ << std::endl;
        return -1;
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    if (!cond_.wait_until(lock, deadline, [&]() {
            return try_pop() || failed_ || stopping_.load();
        })) {
        std::cerr << "ASIO receive timeout after " << eff_timeout_sec << "s (rank " << getRank()
                  << ")" << std::endl;
        return -1;
    }
    if (got_frame) {
        return 0;
    }
    if (failed_) {
        std::cerr << "ASIO error (rank " << getRank() << "): " << error_msg_ << std::endl;
    }
    return -1;
}

int
xferBenchAsioRT::sendInt(int *buffer, const int dest_rank) {
    if (!buffer || dest_rank < 0 || dest_rank >= world_size_ || dest_rank == getRank()) {
        std::cerr << "ASIO sendInt invalid dest_rank=" << dest_rank << " (rank=" << getRank()
                  << ", size=" << world_size_ << ")" << std::endl;
        return -1;
    }
    std::uint8_t raw[4];
    putLeI32(raw, static_cast<std::int32_t>(*buffer));
    return sendFrame(MsgType::INTEGER, 0, dest_rank, raw, sizeof(raw));
}

int
xferBenchAsioRT::recvInt(int *buffer, const int src_rank) {
    if (!buffer || src_rank < 0 || src_rank >= world_size_ || src_rank == getRank()) {
        std::cerr << "ASIO recvInt invalid src_rank=" << src_rank << " (rank=" << getRank()
                  << ", size=" << world_size_ << ")" << std::endl;
        return -1;
    }
    Frame f;
    f.src_rank = -1;
    const int rc = waitForFrame(
        MsgType::INTEGER,
        [src_rank](const Frame &cand) {
            return cand.src_rank == src_rank && cand.payload.size() == 4U;
        },
        f);
    if (rc != 0) {
        return -1;
    }
    *buffer = static_cast<int>(getLeI32(reinterpret_cast<const std::uint8_t *>(f.payload.data())));
    return 0;
}

int
xferBenchAsioRT::broadcastInt(int *buffer, const std::size_t count, const int root_rank) {
    if (world_size_ <= 1 || count == 0) {
        return 0;
    }
    if (!buffer || root_rank < 0 || root_rank >= world_size_) {
        return -1;
    }
    const std::size_t nbytes = count * sizeof(std::int32_t);
    if (getRank() == root_rank) {
        std::vector<std::uint8_t> raw(nbytes);
        for (std::size_t i = 0; i < count; ++i) {
            putLeI32(raw.data() + i * 4U, static_cast<std::int32_t>(buffer[i]));
        }
        return sendFrame(MsgType::INTEGER_ARRAY, 0, -1, raw.data(), raw.size());
    }
    Frame f;
    f.src_rank = -1;
    const int rc = waitForFrame(
        MsgType::INTEGER_ARRAY,
        [root_rank, nbytes](const Frame &cand) {
            return cand.src_rank == root_rank && cand.payload.size() == nbytes;
        },
        f);
    if (rc != 0) {
        return -1;
    }
    const auto *raw = reinterpret_cast<const std::uint8_t *>(f.payload.data());
    for (std::size_t i = 0; i < count; ++i) {
        buffer[i] = static_cast<int>(getLeI32(raw + i * 4U));
    }
    return 0;
}

int
xferBenchAsioRT::sendChar(char *buffer, const std::size_t count, const int dest_rank) {
    if (dest_rank < 0 || dest_rank >= world_size_ || dest_rank == getRank()) {
        std::cerr << "ASIO sendChar invalid dest_rank=" << dest_rank << " (rank=" << getRank()
                  << ", size=" << world_size_ << ")" << std::endl;
        return -1;
    }
    if (count > 0 && !buffer) {
        return -1;
    }
    return sendFrame(MsgType::STRING, 0, dest_rank, buffer, count);
}

int
xferBenchAsioRT::recvChar(char *buffer, const std::size_t count, const int src_rank) {
    if (src_rank < 0 || src_rank >= world_size_ || src_rank == getRank()) {
        std::cerr << "ASIO recvChar invalid src_rank=" << src_rank << " (rank=" << getRank()
                  << ", size=" << world_size_ << ")" << std::endl;
        return -1;
    }
    if (count > 0 && !buffer) {
        return -1;
    }
    Frame f;
    f.src_rank = -1;
    const int rc = waitForFrame(
        MsgType::STRING,
        [src_rank](const Frame &cand) { return cand.src_rank == src_rank; },
        f);
    if (rc != 0) {
        return -1;
    }
    if (f.payload.size() != count) {
        std::cerr << "ASIO recvChar size mismatch from rank " << src_rank << ": expected "
                  << count << " bytes, got " << f.payload.size() << " bytes" << std::endl;
        return -1;
    }
    if (count > 0) {
        std::memcpy(buffer, f.payload.data(), count);
    }
    return 0;
}

int
xferBenchAsioRT::reduceDoubleImpl(const ReduceOp op,
                                  double *local_value,
                                  double *global_value,
                                  const int dest_rank) {
    if (!local_value || !global_value || dest_rank < 0 || dest_rank >= world_size_) {
        return -1;
    }
    if (world_size_ <= 1) {
        *global_value = *local_value;
        return 0;
    }
    const std::uint64_t seq = reduce_seq_.fetch_add(1U) + 1U;
    const auto op_flag = static_cast<std::uint8_t>(op);

    if (getRank() != dest_rank) {
        char buf[sizeof(std::uint64_t) + sizeof(double)];
        std::memcpy(buf, &seq, sizeof(seq));
        std::memcpy(buf + sizeof(seq), local_value, sizeof(double));
        *global_value = -1.0;
        return sendFrame(MsgType::REDUCE, op_flag, dest_rank, buf, sizeof(buf));
    }

    double acc = *local_value;
    std::set<int> seen;
    const int expected = world_size_ - 1;
    for (int i = 0; i < expected; ++i) {
        Frame f;
        f.src_rank = -1;
        const int rc = waitForFrame(
            MsgType::REDUCE,
            [op_flag, seq, &seen](const Frame &cand) {
                if (cand.flags != op_flag ||
                    cand.payload.size() != sizeof(std::uint64_t) + sizeof(double)) {
                    return false;
                }
                if (seen.count(cand.src_rank) > 0) {
                    return false;
                }
                std::uint64_t msg_seq = 0;
                std::memcpy(&msg_seq, cand.payload.data(), sizeof(msg_seq));
                return msg_seq == seq;
            },
            f);
        if (rc != 0) {
            return -1;
        }
        seen.insert(f.src_rank);
        double peer_val = 0.0;
        std::memcpy(&peer_val, f.payload.data() + sizeof(std::uint64_t), sizeof(double));
        switch (op) {
        case ReduceOp::SUM:
            acc += peer_val;
            break;
        case ReduceOp::MAX:
            acc = std::max(acc, peer_val);
            break;
        case ReduceOp::MIN:
            acc = std::min(acc, peer_val);
            break;
        }
    }
    *global_value = acc;
    return 0;
}

int
xferBenchAsioRT::reduceSumDouble(double *local_value, double *global_value, const int dest_rank) {
    return reduceDoubleImpl(ReduceOp::SUM, local_value, global_value, dest_rank);
}

int
xferBenchAsioRT::reduceMaxDouble(double *local_value, double *global_value, const int dest_rank) {
    return reduceDoubleImpl(ReduceOp::MAX, local_value, global_value, dest_rank);
}

int
xferBenchAsioRT::reduceMinDouble(double *local_value, double *global_value, const int dest_rank) {
    return reduceDoubleImpl(ReduceOp::MIN, local_value, global_value, dest_rank);
}

int
xferBenchAsioRT::barrier(const std::string &barrier_id, const bool finishing) {
    if (world_size_ <= 1) {
        return 0;
    }
    const std::uint64_t seq = barrier_seq_.fetch_add(1U) + 1U;
    const std::string tag = barrier_id + "/" + std::to_string(seq);
    const std::uint8_t flags = finishing ? kFlagFinishing : 0U;

    if (sendFrame(MsgType::BARRIER_REQ, flags, 0, tag.data(), tag.size()) != 0) {
        return -1;
    }

    const double barrier_timeout_sec = (barrier_id == "start_barrier") ?
        std::max(connect_timeout_sec_, recv_timeout_sec_) :
        recv_timeout_sec_;
    Frame ack;
    ack.src_rank = -1;
    const int rc = waitForFrame(
        MsgType::BARRIER_ACK,
        [&tag](const Frame &cand) { return cand.payload == tag; },
        ack,
        barrier_timeout_sec);
    if (rc != 0) {
        return -1;
    }

    if (is_hub_ && finishing) {
        // Ensure all clients receive the finishing barrier ACK before rank 0 closes sockets.
        std::unique_lock<std::mutex> lock(mutex_);
        cond_.wait_for(
            lock, std::chrono::seconds(2), [&]() { return pending_finishing_acks_ == 0; });
    }
    return 0;
}

bool
xferBenchAsioRT::areAllPeersAlive() {
    std::lock_guard<std::mutex> lock(mutex_);
    return !failed_;
}

void
xferBenchAsioRT::cleanupForExit() {
    finishing_.store(true);
    stopping_.store(true);
}
