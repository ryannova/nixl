/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <thread>
#include <chrono>
#include <sstream>
#include <algorithm>
#include <iomanip>
#include <cstring>
#include <set>
#include <etcd/SyncClient.hpp>
#include <etcd/KeepAlive.hpp>
#include <etcd/Response.hpp>
#include "etcd_rt.h"

#define ETCD_EP_DEFAULT "http://localhost:2379"

namespace {
// Lease TTL in seconds: rank key auto-expires this long after the last keepalive.
constexpr int lease_ttl_s = 30;
constexpr auto kEtcdWaitTimeout = std::chrono::seconds(180);
constexpr auto kEtcdInitialPollDelay = std::chrono::milliseconds(20);
constexpr auto kEtcdMaxPollDelay = std::chrono::milliseconds(500);

inline std::chrono::milliseconds
nextPollDelay(std::chrono::milliseconds cur) {
    return std::min(cur * 2, kEtcdMaxPollDelay);
}

enum EtcdReduceOp {
    ETCD_REDUCE_SUM = 0,
    ETCD_REDUCE_MAX = 1,
    ETCD_REDUCE_MIN = 2,
};
} // namespace

// ETCD Runtime implementation
xferBenchEtcdRT::xferBenchEtcdRT(const std::string &benchmark_group,
                                 const std::string &etcd_endpoints,
                                 const int size,
                                 std::atomic<int> *terminate_input) {
    // Store parameters for later use in setup
    stored_etcd_endpoints = etcd_endpoints.empty() ? ETCD_EP_DEFAULT : etcd_endpoints;
    global_size = size;
    terminate = terminate_input;

    // Initialize other members
    namespace_prefix = "xferbench/" + benchmark_group + "/"; // Namespace for XFER benchmark
    barrier_gen = 0;
    reduce_gen = 0;
    bcast_gen = 0;
    my_rank = -1; // Will be set in setup()

    // Client will be initialized in setup()
}

int
xferBenchEtcdRT::setup() {
    // Connect to ETCD
    try {
        std::cout << "Connecting to ETCD at " << stored_etcd_endpoints << std::endl;
        client = std::make_unique<etcd::SyncClient>(stored_etcd_endpoints);
    }
    catch (const std::exception &e) {
        std::cerr << "Failed to connect to ETCD: " << e.what() << std::endl;
        return -1;
    }

    // Registration process - get a unique rank
    std::string lock_key = makeKey("lock");

    // Try to acquire a lock for registration
    auto lock_response = client->lock(lock_key);
    if (lock_response.error_code() != 0) {
        std::cerr << "Failed to acquire lock: " << lock_response.error_message() << std::endl;
        return -1;
    }

    // Get the current size - number of processes that have registered
    auto size_response = client->get(makeKey("size"));
    if (size_response.error_code() == 0) {
        my_rank = std::stoi(size_response.value().as_string());
    } else {
        my_rank = 0;
    }

    // Register the rank key with a lease before bumping "size"; a crash before
    // registration leaves size unchanged.
    try {
        // Reuse client's gRPC channel to avoid slow channel creation under load.
        keepalive = std::make_unique<etcd::KeepAlive>(*client, lease_ttl_s);
    }
    catch (const std::exception &e) {
        client->unlock(lock_response.lock_key());
        std::cerr << "Failed to start etcd keepalive: " << e.what() << std::endl;
        return -1;
    }

    const auto rank_response = client->put(makeKey("rank", my_rank), "active", keepalive->Lease());
    if (!rank_response.is_ok()) {
        client->unlock(lock_response.lock_key());
        keepalive->Cancel();
        keepalive.reset();
        std::cerr << "Failed to register rank key: " << rank_response.error_message() << std::endl;
        return -1;
    }

    // Bump the non-leased "size" counter only after the rank key is successfully
    // registered with a lease.
    client->put(makeKey("size"), std::to_string(my_rank + 1));

    // Release the lock
    client->unlock(lock_response.lock_key());

    // Set the parent class rank and size
    setRank(my_rank);
    setSize(global_size);

    if (my_rank >= global_size) {
        std::cerr << "Rank " << my_rank << " is greater than or equal to global size "
                  << global_size << std::endl;
        client->rmdir(makeKey(""), true);
        return -1;
    }
    std::cout << "ETCD Runtime: Registered as rank " << my_rank << " item " << my_rank + 1 << " of "
              << global_size << std::endl;

    return 0;
}

xferBenchEtcdRT::~xferBenchEtcdRT() {
    // Stop lease keepalive before cleanup so the rank key is removed by rmdir
    // rather than expiring after the TTL
    if (keepalive) {
        keepalive->Cancel();
        keepalive.reset();
    }
    // All ranks delete, as some could be missing if ETCD state is confused
    if (client) {
        client->rmdir(makeKey(""), true);
    }
}

void
xferBenchEtcdRT::cleanupForExit() {
    // Cancel keepalive first so the gRPC stream closes before we touch etcd.
    if (keepalive) {
        keepalive->Cancel();
        keepalive.reset();
    }
    // Remove the whole namespace so non-leased keys (e.g. "size") don't
    // linger and poison the next run in the same benchmark_group.
    if (client) {
        client->rmdir(makeKey(""), true);
    }
}

bool
xferBenchEtcdRT::checkKeepAlive() {
    if (keepalive) {
        try {
            keepalive->Check();
        }
        catch (const std::exception &e) {
            std::cerr << "nixlbench: keepalive Check() returns a failure detected in the past: "
                      << e.what() << std::endl;
            return false;
        }
    }
    return true;
}

bool
xferBenchEtcdRT::areAllPeersAlive() {
    for (int r = 0; r < global_size; r++) {
        if (r == my_rank) continue;
        auto resp = client->get(makeKey("rank", r));
        // For a single-key get(), is_ok() reflects gRPC success, NOT key existence:
        // a missing key returns is_ok()=true with an empty value().key().
        // resp.value().key() is non-empty only when the key actually exists in etcd.
        if (!resp.is_ok() || resp.value().key().empty()) {
            std::cerr << "nixlbench: peer rank " << r
                      << " key missing (or etcd error) -- peer may have died" << std::endl;
            return false;
        }
    }
    return true;
}

int
xferBenchEtcdRT::getRank() const {
    return my_rank;
}

int xferBenchEtcdRT::getSize() const {
    return global_size;
}

std::string xferBenchEtcdRT::makeTypedKey(const std::string& operation, int src,
                                          int dst, xferBenchEtcdMsgType type) {
    std::stringstream ss;
    ss << namespace_prefix << operation << "+"
       << (type == XFER_BENCH_ETCD_MSG_TYPE_INT ? "int_data" : "char_data") << "/"
       << "src=" << src << "/"
       << "dst=" << dst;
    return ss.str();
}

int xferBenchEtcdRT::sendInt(int* buffer, int dest_rank) {
    try {
        // Create the message key
        std::string msg_key = makeTypedKey("msg", my_rank, dest_rank, XFER_BENCH_ETCD_MSG_TYPE_INT);
        std::string ack_key = msg_key + "/ack";

        // Store the integer value directly as a string
        std::string value_str = std::to_string(*buffer);
        client->put(msg_key, value_str);

        const auto deadline = std::chrono::steady_clock::now() + kEtcdWaitTimeout;
        auto delay = kEtcdInitialPollDelay;
        bool ack_received = false;

        while (!ack_received && !error() && std::chrono::steady_clock::now() < deadline) {
            auto ack_response = client->get(ack_key);
            if (ack_response.error_code() == 0 && ack_response.value().as_string() == "received") {
                ack_received = true;
                // Clean up the acknowledgment
                client->rm(ack_key);
            } else {
                std::this_thread::sleep_for(delay);
                delay = nextPollDelay(delay);
            }
        }

        if (!ack_received) {
            std::cerr << "Timeout waiting for int data acknowledgment from rank " << dest_rank << std::endl;
            return -1;
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error sending int data: " << e.what() << std::endl;
        return -1;
    }
}

int xferBenchEtcdRT::recvInt(int* buffer, int src_rank) {
    // Create the message key
    std::string msg_key = makeTypedKey("msg", src_rank, my_rank, XFER_BENCH_ETCD_MSG_TYPE_INT);
    std::string ack_key = msg_key + "/ack";

    // Poll until the data is available (blocking)
    const auto deadline = std::chrono::steady_clock::now() + kEtcdWaitTimeout;
    auto delay = kEtcdInitialPollDelay;
    bool data_received = false;

    while (!data_received && !error() && std::chrono::steady_clock::now() < deadline) {
        auto response = client->get(msg_key);
        if (response.error_code() == 0) {
            // Get the value directly as a string
            std::string value_str = response.value().as_string();

            try {
                // Convert string to integer
                *buffer = std::stoi(value_str);

                // Delete msg_key BEFORE writing ack_key so sender can immediately send again
                // without risking overwriting/racing on the same key.
                client->rm(msg_key);
                client->put(ack_key, "received");
                data_received = true;

                return 0;
            }
            catch (const std::exception &e) {
                std::cerr << "Error converting value to integer: " << e.what() << std::endl;
                return -1;
            }
        } else {
            std::this_thread::sleep_for(delay);
            delay = nextPollDelay(delay);
        }
    }

    if (!data_received) {
        std::cerr << "Timeout waiting for int data from rank " << src_rank << std::endl;
        return -1;
    }

    return 0;
}


int xferBenchEtcdRT::sendChar(char* buffer, size_t count, int dest_rank) {
    try {
        // Create the message key and data key
        std::string msg_key = makeTypedKey("msg", my_rank, dest_rank, XFER_BENCH_ETCD_MSG_TYPE_CHAR);
        std::string data_key = msg_key + "/data";
        std::string ack_key = msg_key + "/ack";

        // Store raw character data directly
        std::string data_str(buffer, buffer + count);
        auto data_resp = client->put(data_key, data_str);
        if (!data_resp.is_ok()) {
            std::cerr << "Error writing char data to etcd (count=" << count
                      << "): " << data_resp.error_message() << std::endl;
            return -1;
        }

        // Store metadata
        std::string meta =
            std::to_string(my_rank) + ":" + std::to_string(dest_rank) + ":" + std::to_string(count);
        auto meta_resp = client->put(msg_key, meta);
        if (!meta_resp.is_ok()) {
            std::cerr << "Error writing char metadata to etcd: " << meta_resp.error_message()
                      << std::endl;
            return -1;
        }

        const auto deadline = std::chrono::steady_clock::now() + kEtcdWaitTimeout;
        auto delay = kEtcdInitialPollDelay;
        bool ack_received = false;

        while (!ack_received && !error() && std::chrono::steady_clock::now() < deadline) {
            auto ack_response = client->get(ack_key);
            if (ack_response.error_code() == 0 && ack_response.value().as_string() == "received") {
                ack_received = true;
                // Clean up the acknowledgment
                client->rm(ack_key);
            } else {
                std::this_thread::sleep_for(delay);
                delay = nextPollDelay(delay);
            }
        }

        if (!ack_received) {
            std::cerr << "Timeout waiting for char data acknowledgment from rank " << dest_rank << std::endl;
            return -1;
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error sending char data: " << e.what() << std::endl;
        return -1;
    }
}

int xferBenchEtcdRT::recvChar(char* buffer, size_t count, int src_rank) {
    // Create the message keys
    std::string msg_key = makeTypedKey("msg", src_rank, my_rank, XFER_BENCH_ETCD_MSG_TYPE_CHAR);
    std::string data_key = msg_key + "/data";
    std::string ack_key = msg_key + "/ack";

    // Poll until the data is available (blocking)
    const auto deadline = std::chrono::steady_clock::now() + kEtcdWaitTimeout;
    auto delay = kEtcdInitialPollDelay;
    bool data_received = false;

    while (!data_received && !error() && std::chrono::steady_clock::now() < deadline) {
        // First check if metadata exists
        auto meta_response = client->get(msg_key);
        if (meta_response.error_code() == 0) {
            // Now get the actual data
            auto data_response = client->get(data_key);
            if (data_response.error_code() == 0) {
                // Get the raw character data
                std::string data_str = data_response.value().as_string();

                // Copy to the buffer
                size_t copy_size = std::min(data_str.size(), count);
                std::copy(data_str.begin(), data_str.begin() + copy_size, buffer);

                // Delete payload keys before acknowledging so sender can reuse this slot safely.
                client->rm(data_key);
                client->rm(msg_key);
                client->put(ack_key, "received");
                data_received = true;

                return 0;
            }
        }

        std::this_thread::sleep_for(delay);
        delay = nextPollDelay(delay);
    }

    if (!data_received) {
        std::cerr << "Timeout waiting for char data from rank " << src_rank << std::endl;
        return -1;
    }

    return 0;
}

int
xferBenchEtcdRT::reduceDoubleImpl(int op_mode,
                                  double *local_value,
                                  double *global_value,
                                  int dest_rank) {
    try {
        if (global_size <= 1) {
            *global_value = *local_value;
            return 0;
        }
        const uint64_t gen = reduce_gen++;
        std::string reduce_key =
            makeKey("reduce/g" + std::to_string(gen) + "/dest-" + std::to_string(dest_rank));
        std::string value_key = reduce_key + "/rank-" + std::to_string(my_rank);

        // If we are NOT the destination rank, publish our generation-scoped contribution.
        if (my_rank != dest_rank) {
            std::stringstream ss;
            ss << std::fixed << std::setprecision(16) << *local_value;
            client->put(value_key, ss.str());
            return 0;
        }

        // Destination rank gathers contributions from ALL other (global_size - 1) ranks,
        // supporting arbitrary symmetric/asymmetric M:N topologies.
        double acc = *local_value;
        const int expected = global_size - 1;
        std::set<std::string> seen;
        const auto deadline = std::chrono::steady_clock::now() + kEtcdWaitTimeout;
        auto delay = kEtcdInitialPollDelay;

        const std::string reduce_prefix = reduce_key + "/";
        while (static_cast<int>(seen.size()) < expected && !error() &&
               std::chrono::steady_clock::now() < deadline) {
            auto response = client->ls(reduce_prefix);
            bool made_progress = false;
            if (response.error_code() == 0) {
                for (const auto &key : response.keys()) {
                    if (key == value_key || seen.count(key) > 0) {
                        continue;
                    }
                    auto get_response = client->get(key);
                    if (get_response.error_code() == 0) {
                        const double contrib_value =
                            std::stod(get_response.value().as_string());
                        if (op_mode == ETCD_REDUCE_SUM) {
                            acc += contrib_value;
                        } else if (op_mode == ETCD_REDUCE_MAX) {
                            acc = std::max(acc, contrib_value);
                        } else if (op_mode == ETCD_REDUCE_MIN) {
                            acc = std::min(acc, contrib_value);
                        }
                        client->rm(key);
                        seen.insert(key);
                        made_progress = true;
                    }
                }
            }

            if (static_cast<int>(seen.size()) < expected) {
                if (made_progress) {
                    delay = kEtcdInitialPollDelay;
                } else {
                    std::this_thread::sleep_for(delay);
                    delay = nextPollDelay(delay);
                }
            }
        }

        client->rmdir(reduce_prefix, true);

        if (static_cast<int>(seen.size()) < expected) {
            std::cerr << "Timeout waiting for reduction contributions (got " << seen.size() << "/"
                      << expected << " contributions)" << std::endl;
            return -1;
        }
        *global_value = acc;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error in reduce operation: " << e.what() << std::endl;
        return -1;
    }
}

int xferBenchEtcdRT::reduceSumDouble(double *local_value, double *global_value, int dest_rank) {
    return reduceDoubleImpl(ETCD_REDUCE_SUM, local_value, global_value, dest_rank);
}

int xferBenchEtcdRT::reduceMaxDouble(double *local_value, double *global_value, int dest_rank) {
    return reduceDoubleImpl(ETCD_REDUCE_MAX, local_value, global_value, dest_rank);
}

int xferBenchEtcdRT::reduceMinDouble(double *local_value, double *global_value, int dest_rank) {
    return reduceDoubleImpl(ETCD_REDUCE_MIN, local_value, global_value, dest_rank);
}

int
xferBenchEtcdRT::barrier(const std::string &barrier_id, const bool finishing) {
    (void)finishing;
    int count = 0;
    std::string barrier_suffix = "barrier/" + barrier_id + "/" + std::to_string(barrier_gen);
    std::string barrier_key = namespace_prefix + barrier_suffix + "/";
    barrier_gen++; // In case same barrier is reused too quickly

    try {
        auto resp = client->put(barrier_key + std::to_string(my_rank), "1");
        if (!resp.is_ok()) {
            throw std::runtime_error("put");
        }

        const auto deadline = std::chrono::steady_clock::now() + kEtcdWaitTimeout;
        auto delay = kEtcdInitialPollDelay;
        while (!error() && std::chrono::steady_clock::now() < deadline) {
            auto ls_resp = client->ls(barrier_key);
            if (ls_resp.error_code()) {
                break;
            }

            count = static_cast<int>(ls_resp.keys().size());
            if (count == 0 || // rank 0 observed completion and deleted the barrier
                count == global_size) {
                if (my_rank == 0) {
                    // Only one of them needs to cleanup
                    client->rmdir(barrier_key, true);
                }
                return 0;
            }

            std::this_thread::sleep_for(delay);
            delay = nextPollDelay(delay);
        }

        throw std::runtime_error("wait");
    }
    catch (const std::exception &e) {
        std::cerr << "Error in barrier " << e.what() << " " << barrier_key
            << " rank " << my_rank << " completed "
            << count << "/" << global_size << " ranks)" << std::endl;
        // Clean up after failure, otherwise next runs may be affected
        client->rmdir(barrier_key, true);
    }

    return -1;
}

int xferBenchEtcdRT::broadcastInt(int* buffer, size_t count, int root_rank) {
    try {
        // Create a generation-scoped key for this broadcast operation
        const uint64_t gen = bcast_gen++;
        std::string bcast_key =
            makeKey("bcast/g" + std::to_string(gen) + "/int", root_rank);
        std::string barrier_id =
            "bcast_int_" + std::to_string(gen) + "_" + std::to_string(root_rank);

        // First phase: root process puts the value in etcd
        if (my_rank == root_rank) {
            // Serialize array of integers using binary representation
            std::string value_str(reinterpret_cast<char *>(buffer), count * sizeof(int));
            client->put(bcast_key, value_str);
        }

        // Synchronize to ensure the value is written before non-root processes try to read it
        if (barrier(barrier_id + "_write") != 0) {
            return -1;
        }

        // Second phase: non-root processes read the value
        if (my_rank != root_rank) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            auto delay = kEtcdInitialPollDelay;
            bool data_received = false;

            while (!data_received && !error() && std::chrono::steady_clock::now() < deadline) {
                auto response = client->get(bcast_key);
                if (response.error_code() == 0) {
                    std::string value_str = response.value().as_string();
                    try {
                        // Deserialize binary data directly into the buffer
                        if (value_str.size() >= count * sizeof(int)) {
                            std::memcpy(buffer, value_str.data(), count * sizeof(int));
                            data_received = true;
                        } else {
                            std::cerr << "Received data size (" << value_str.size()
                                      << ") is smaller than expected (" << count * sizeof(int) << ")" << std::endl;
                            std::this_thread::sleep_for(delay);
                            delay = nextPollDelay(delay);
                        }
                    }
                    catch (const std::exception &e) {
                        std::cerr << "Error deserializing broadcast data: " << e.what() << std::endl;
                        return -1;
                    }
                } else {
                    std::this_thread::sleep_for(delay);
                    delay = nextPollDelay(delay);
                }
            }

            if (!data_received) {
                std::cerr << "Failed to read broadcast data from rank "
                          << root_rank << std::endl;
                return -1;
            }
        }

        // Synchronize to ensure all processes have read the value before cleaning up
        if (barrier(barrier_id + "_read") != 0) {
            return -1;
        }

        // Clean up
        if (my_rank == root_rank) {
            client->rm(bcast_key);
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error in broadcast operation: " << e.what() << std::endl;
        return -1;
    }
}
