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

#ifndef NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_MPI_MPI_RT_H
#define NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_MPI_MPI_RT_H

#include "config.h"
#include "runtime/runtime.h"

#if HAVE_MPI
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#include <mpi.h>

class xferBenchMpiRT : public xferBenchRT {
public:
    explicit xferBenchMpiRT(int expected_size);
    ~xferBenchMpiRT() override;

    xferBenchMpiRT(const xferBenchMpiRT &) = delete;
    xferBenchMpiRT &
    operator=(const xferBenchMpiRT &) = delete;

    [[nodiscard]] int
    setup();

    int
    sendInt(int *buffer, int dest_rank) override;
    int
    recvInt(int *buffer, int src_rank) override;
    int
    broadcastInt(int *buffer, size_t count, int root_rank) override;
    int
    sendChar(char *buffer, size_t count, int dest_rank) override;
    int
    recvChar(char *buffer, size_t count, int src_rank) override;
    int
    reduceSumDouble(double *local_value, double *global_value, int dest_rank) override;
    int
    reduceMaxDouble(double *local_value, double *global_value, int dest_rank) override;
    int
    reduceMinDouble(double *local_value, double *global_value, int dest_rank) override;
    int
    allreduceMinInt(int *local_value, int *global_value) override;
    int
    allreduceSumDouble(double *local_value, double *global_value) override;
    int
    gatherDoubles(const double *sendbuf, size_t count, double *recvbuf, int root_rank) override;
    int
    barrier(const std::string &barrier_id, bool finishing = false) override;

private:
    static constexpr int kTagInt = 101;
    static constexpr int kTagChar = 102;

    int expected_size_ = 0;
    MPI_Comm comm_ = MPI_COMM_NULL;
    bool owns_init_ = false;
};

#endif // HAVE_MPI

#endif // NIXL_BENCHMARK_NIXLBENCH_SRC_RUNTIME_MPI_MPI_RT_H
