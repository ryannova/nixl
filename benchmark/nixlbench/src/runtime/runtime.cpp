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

#include "runtime/runtime.h"

#include <algorithm>
#include <cstring>
#include <vector>

int xferBenchRT::getSize() const {
    return size;
}

int xferBenchRT::getRank() const {
    return rank;
}


int xferBenchRT::sendInt(int *buffer, int dest_rank) {
    (void)buffer;
    (void)dest_rank;
    return 0;
}

int xferBenchRT::recvInt(int *buffer, int src_rank) {
    (void)buffer;
    (void)src_rank;
    return 0;
}

int xferBenchRT::broadcastInt(int *buffer, size_t count, int root_rank) {
    (void)buffer;
    (void)count;
    (void)root_rank;
    return 0;
}

int xferBenchRT::sendChar(char *buffer, size_t count, int dest_rank) {
    (void)buffer;
    (void)count;
    (void)dest_rank;
    return 0;
}

int xferBenchRT::recvChar(char *buffer, size_t count, int src_rank) {
    (void)buffer;
    (void)count;
    (void)src_rank;
    return 0;
}

int xferBenchRT::reduceSumDouble(double *local_buffer, double *global_buffer, int dest_rank) {
    (void)dest_rank;
    if (local_buffer && global_buffer) {
        *global_buffer = *local_buffer;
    }
    return 0;
}

int
xferBenchRT::reduceMaxDouble(double *local_value, double *global_value, int dest_rank) {
    if (size <= 1) {
        *global_value = *local_value;
        return 0;
    }
    if (rank == dest_rank) {
        double acc = *local_value;
        for (int r = 0; r < size; ++r) {
            if (r == dest_rank) {
                continue;
            }
            double peer_val = 0.0;
            if (recvChar(reinterpret_cast<char *>(&peer_val), sizeof(double), r) != 0) {
                return -1;
            }
            acc = std::max(acc, peer_val);
        }
        *global_value = acc;
        return 0;
    }
    double val = *local_value;
    if (sendChar(reinterpret_cast<char *>(&val), sizeof(double), dest_rank) != 0) {
        return -1;
    }
    return 0;
}

int
xferBenchRT::reduceMinDouble(double *local_value, double *global_value, int dest_rank) {
    if (size <= 1) {
        *global_value = *local_value;
        return 0;
    }
    if (rank == dest_rank) {
        double acc = *local_value;
        for (int r = 0; r < size; ++r) {
            if (r == dest_rank) {
                continue;
            }
            double peer_val = 0.0;
            if (recvChar(reinterpret_cast<char *>(&peer_val), sizeof(double), r) != 0) {
                return -1;
            }
            acc = std::min(acc, peer_val);
        }
        *global_value = acc;
        return 0;
    }
    double val = *local_value;
    if (sendChar(reinterpret_cast<char *>(&val), sizeof(double), dest_rank) != 0) {
        return -1;
    }
    return 0;
}

int
xferBenchRT::allreduceMinInt(int *local_value, int *global_value) {
    if (size <= 1) {
        *global_value = *local_value;
        return 0;
    }
    int min_val = *local_value;
    if (rank == 0) {
        for (int r = 1; r < size; ++r) {
            int peer_val = 0;
            if (recvInt(&peer_val, r) != 0) {
                return -1;
            }
            min_val = std::min(min_val, peer_val);
        }
    } else {
        int v = *local_value;
        if (sendInt(&v, 0) != 0) {
            return -1;
        }
    }
    if (broadcastInt(&min_val, 1, 0) != 0) {
        return -1;
    }
    *global_value = min_val;
    return 0;
}

int
xferBenchRT::allreduceSumDouble(double *local_value, double *global_value) {
    if (size <= 1) {
        *global_value = *local_value;
        return 0;
    }
    double total = 0.0;
    if (reduceSumDouble(local_value, &total, 0) != 0) {
        return -1;
    }
    static_assert(sizeof(double) % sizeof(int) == 0, "double must be a multiple of int size");
    constexpr size_t kIntWords = sizeof(double) / sizeof(int);
    int packed[kIntWords] = {};
    if (rank == 0) {
        std::memcpy(packed, &total, sizeof(double));
    }
    if (broadcastInt(packed, kIntWords, 0) != 0) {
        return -1;
    }
    std::memcpy(global_value, packed, sizeof(double));
    return 0;
}

int
xferBenchRT::gatherDoubles(const double *sendbuf, size_t count, double *recvbuf, int root_rank) {
    if (count == 0) {
        return 0;
    }
    const size_t nbytes = count * sizeof(double);
    if (rank == root_rank) {
        std::memcpy(recvbuf + static_cast<size_t>(rank) * count, sendbuf, nbytes);
        for (int r = 0; r < size; ++r) {
            if (r == root_rank) {
                continue;
            }
            char *dst = reinterpret_cast<char *>(recvbuf + static_cast<size_t>(r) * count);
            if (recvChar(dst, nbytes, r) != 0) {
                return -1;
            }
        }
        return 0;
    }
    std::vector<char> tmp(nbytes);
    std::memcpy(tmp.data(), sendbuf, nbytes);
    return sendChar(tmp.data(), nbytes, root_rank);
}

int
xferBenchRT::barrier(const std::string &barrier_id, bool finishing) {
    (void)barrier_id;
    (void)finishing;
    return 0;
}
