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

#include "runtime/mpi/mpi_rt.h"

#if HAVE_MPI
#include <algorithm>
#include <iostream>
#include <limits>

xferBenchMpiRT::xferBenchMpiRT(int expected_size) : expected_size_(expected_size) {}

xferBenchMpiRT::~xferBenchMpiRT() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
        if (comm_ != MPI_COMM_NULL) {
            MPI_Comm_free(&comm_);
            comm_ = MPI_COMM_NULL;
        }
        if (owns_init_) {
            MPI_Finalize();
        }
    }
}

int
xferBenchMpiRT::setup() {
    int initialized = 0;
    if (MPI_Initialized(&initialized) != MPI_SUCCESS) {
        std::cerr << "MPI runtime: MPI_Initialized failed" << std::endl;
        return -1;
    }
    if (!initialized) {
        int provided = MPI_THREAD_SINGLE;
        if (MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) {
            std::cerr << "MPI runtime: MPI_Init_thread failed" << std::endl;
            return -1;
        }
        owns_init_ = true;
    }

    if (MPI_Comm_dup(MPI_COMM_WORLD, &comm_) != MPI_SUCCESS) {
        std::cerr << "MPI runtime: MPI_Comm_dup failed" << std::endl;
        return -1;
    }

    int world_rank = -1;
    int world_size = 0;
    MPI_Comm_rank(comm_, &world_rank);
    MPI_Comm_size(comm_, &world_size);

    if (expected_size_ > 0 && world_size != expected_size_) {
        if (world_rank == 0) {
            std::cerr << "MPI runtime: world size mismatch: mpirun launched " << world_size
                      << " ranks, but configuration expects " << expected_size_
                      << " (num_initiator_dev + num_target_dev)" << std::endl;
        }
        return -1;
    }

    setRank(world_rank);
    setSize(world_size);
    return 0;
}

int
xferBenchMpiRT::sendInt(int *buffer, int dest_rank) {
    if (!buffer || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Send(buffer, 1, MPI_INT, dest_rank, kTagInt, comm_) == MPI_SUCCESS) ? 0 : -1;
}

int
xferBenchMpiRT::recvInt(int *buffer, int src_rank) {
    if (!buffer || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Recv(buffer, 1, MPI_INT, src_rank, kTagInt, comm_, MPI_STATUS_IGNORE) ==
            MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::broadcastInt(int *buffer, size_t count, int root_rank) {
    if (count == 0) {
        return 0;
    }
    if (!buffer || comm_ == MPI_COMM_NULL ||
        count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return -1;
    }
    return (MPI_Bcast(buffer, static_cast<int>(count), MPI_INT, root_rank, comm_) == MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::sendChar(char *buffer, size_t count, int dest_rank) {
    if (comm_ == MPI_COMM_NULL || (count > 0 && !buffer)) {
        return -1;
    }
    const size_t max_chunk = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t sent = 0;
    do {
        const int chunk = static_cast<int>(std::min(count - sent, max_chunk));
        if (MPI_Send(buffer + sent, chunk, MPI_BYTE, dest_rank, kTagChar, comm_) != MPI_SUCCESS) {
            return -1;
        }
        sent += static_cast<size_t>(chunk);
    } while (sent < count);
    return 0;
}

int
xferBenchMpiRT::recvChar(char *buffer, size_t count, int src_rank) {
    if (comm_ == MPI_COMM_NULL || (count > 0 && !buffer)) {
        return -1;
    }
    const size_t max_chunk = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t recvd = 0;
    do {
        const int chunk = static_cast<int>(std::min(count - recvd, max_chunk));
        if (MPI_Recv(buffer + recvd, chunk, MPI_BYTE, src_rank, kTagChar, comm_,
                     MPI_STATUS_IGNORE) != MPI_SUCCESS) {
            return -1;
        }
        recvd += static_cast<size_t>(chunk);
    } while (recvd < count);
    return 0;
}

int
xferBenchMpiRT::reduceSumDouble(double *local_value, double *global_value, int dest_rank) {
    if (!local_value || !global_value || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Reduce(local_value, global_value, 1, MPI_DOUBLE, MPI_SUM, dest_rank, comm_) ==
            MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::reduceMaxDouble(double *local_value, double *global_value, int dest_rank) {
    if (!local_value || !global_value || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Reduce(local_value, global_value, 1, MPI_DOUBLE, MPI_MAX, dest_rank, comm_) ==
            MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::reduceMinDouble(double *local_value, double *global_value, int dest_rank) {
    if (!local_value || !global_value || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Reduce(local_value, global_value, 1, MPI_DOUBLE, MPI_MIN, dest_rank, comm_) ==
            MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::allreduceMinInt(int *local_value, int *global_value) {
    if (!local_value || !global_value || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Allreduce(local_value, global_value, 1, MPI_INT, MPI_MIN, comm_) == MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::allreduceSumDouble(double *local_value, double *global_value) {
    if (!local_value || !global_value || comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Allreduce(local_value, global_value, 1, MPI_DOUBLE, MPI_SUM, comm_) ==
            MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::gatherDoubles(const double *sendbuf,
                              size_t count,
                              double *recvbuf,
                              int root_rank) {
    if (count == 0) {
        return 0;
    }
    if (comm_ == MPI_COMM_NULL ||
        count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return -1;
    }
    const int n = static_cast<int>(count);
    return (MPI_Gather(const_cast<double *>(sendbuf),
                       n,
                       MPI_DOUBLE,
                       recvbuf,
                       n,
                       MPI_DOUBLE,
                       root_rank,
                       comm_) == MPI_SUCCESS) ?
        0 :
        -1;
}

int
xferBenchMpiRT::barrier(const std::string &barrier_id, bool finishing) {
    (void)barrier_id;
    (void)finishing;
    if (comm_ == MPI_COMM_NULL) {
        return -1;
    }
    return (MPI_Barrier(comm_) == MPI_SUCCESS) ? 0 : -1;
}
#endif // HAVE_MPI
