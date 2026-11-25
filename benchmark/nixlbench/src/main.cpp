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

#include "config.h"
#include <iostream>
#include <nixl.h>
#include <sys/time.h>
#include "utils/m2n_metrics.h"
#include "utils/utils.h"
#if HAVE_RAW_CLI
#include "utils/raw_cli.h"
#endif
#include "utils/scope_guard.h"
#include "worker/nixl/nixl_worker.h"
#if HAVE_NVSHMEM && HAVE_CUDA
#include "worker/nvshmem/nvshmem_worker.h"
#endif
#include <unistd.h>
#include <memory>
#include <csignal>

static std::pair<size_t, size_t> getStrideScheme(xferBenchWorker &worker, int num_threads) {
    int initiator_device, target_device;
    size_t buffer_size, count, stride;

    initiator_device = xferBenchConfig::num_initiator_dev;
    target_device = xferBenchConfig::num_target_dev;

    // Default value
    count = 1;
    buffer_size = xferBenchConfig::total_buffer_size / (initiator_device * num_threads);

    // TODO: add macro for schemes
    // Maybe, we can squeze ONE_TO_MANY and MANY_TO_ONE into TP scheme
    if (XFERBENCH_SCHEME_ONE_TO_MANY == xferBenchConfig::scheme) {
        if (worker.isInitiator()) {
            count = target_device;
        }
    } else if (XFERBENCH_SCHEME_MANY_TO_ONE == xferBenchConfig::scheme) {
        if (worker.isTarget()) {
            count = initiator_device;
        }
    } else if (XFERBENCH_SCHEME_TP == xferBenchConfig::scheme) {
        if (worker.isInitiator()) {
            if (initiator_device < target_device) {
                count = target_device / initiator_device;
            }
        } else if (worker.isTarget()) {
            if (target_device < initiator_device) {
                count = initiator_device / target_device;
            }
        }
    }
    stride = buffer_size / count;

    // For hugepages: ensure stride is a multiple of 2MB so addresses stay 2MB-aligned
    // This ensures dev_offset = (i * stride) % iov.len is always a multiple of 2MB
    if (xferBenchConfig::use_hugepages) {
        stride = ROUND_UP(stride, HUGEPAGE_SIZE);
    }

    return std::make_pair(count, stride);
}

static std::vector<std::vector<xferBenchIOV>> createTransferDescLists(xferBenchWorker &worker,
                                                                      std::vector<std::vector<xferBenchIOV>> &iov_lists,
                                                                      size_t block_size,
                                                                      size_t batch_size,
                                                                      int num_threads) {
    auto [count, stride] = getStrideScheme(worker, num_threads);
    std::vector<std::vector<xferBenchIOV>> xfer_lists;

    for (const auto &iov_list: iov_lists) {
        std::vector<xferBenchIOV> xfer_list;

        for (const auto &iov : iov_list) {
            for (size_t i = 0; i < count; i++) {
                size_t dev_offset = ((i * stride) % iov.len);

                for (size_t j = 0; j < batch_size; j++) {
                    size_t block_offset = ((j * block_size) % iov.len);
                    if (block_offset + block_size > iov.len) {
                        // Prevent memory overflow when iov.len is not divisible by block_size
                        block_offset = 0;
                    }
                    xfer_list.push_back(xferBenchIOV((iov.addr + dev_offset) + block_offset,
                                                     block_size,
                                                     iov.devId,
                                                     iov.metaInfo));
                }
            }
        }

        xfer_lists.push_back(xfer_list);
    }

    return xfer_lists;
}

static int processBatchSizes(xferBenchWorker &worker,
                             std::vector<std::vector<xferBenchIOV>> &iov_lists,
                             size_t block_size,
                             int num_threads,
                             nixlbench::m2n::BenchmarkReport *report) {
    for (size_t batch_size = xferBenchConfig::start_batch_size;
         !worker.signaled() &&
             batch_size <= xferBenchConfig::max_batch_size;
         batch_size *= 2) {
        size_t effective_batch = batch_size * xferBenchConfig::pipeline_depth;
        auto local_trans_lists =
            createTransferDescLists(worker, iov_lists, block_size, effective_batch, num_threads);

        if (worker.isTarget()) {
            if (xferBenchConfig::isStorageBackend()) {
                std::cerr << "storage backend should be always an initiator" << std::endl;
                return EXIT_FAILURE;
            }

            worker.exchangeIOV(local_trans_lists, block_size);
            worker.poll(block_size);

            if (!xferBenchUtils::validateTransfer(false, local_trans_lists, local_trans_lists)) {
                return EXIT_FAILURE;
            }
            if (IS_PAIRWISE_AND_SG()) {
                // TODO: This is here just to call throughput reduction
                // Separate reduction and print
                xferBenchUtils::printStats(true, block_size, batch_size, xferBenchStats());
            }
        } else if (worker.isInitiator()) {
            std::vector<std::vector<xferBenchIOV>> remote_trans_lists(
                worker.exchangeIOV(local_trans_lists, block_size));

            auto result = worker.transfer(block_size, local_trans_lists, remote_trans_lists);
            if (std::holds_alternative<int>(result)) {
                return 1;
            }

            if (!xferBenchUtils::validateTransfer(true, local_trans_lists, remote_trans_lists)) {
                return EXIT_FAILURE;
            }

            auto stats_val = std::get<xferBenchStats>(result);
            double total_bw_gbps = 0.0;
            xferBenchUtils::printStats(false, block_size, batch_size, stats_val, &total_bw_gbps);

            if (report != nullptr && worker.isMasterRank()) {
                int total_iter = xferBenchConfig::num_iter;
                if (block_size > LARGE_BLOCK_SIZE) {
                    total_iter /= xferBenchConfig::large_blk_iter_ftr;
                }
                const bool is_multi_sg = IS_PAIRWISE_AND_SG() && worker.getSize() > 2;
                const bool is_multi_dev_local =
                    IS_PAIRWISE_AND_MG() ||
                    (IS_PAIRWISE_AND_SG() && xferBenchConfig::num_initiator_dev > 1 &&
                     worker.getSize() == 1);
                size_t total_bytes = block_size * batch_size * static_cast<size_t>(total_iter);
                if (is_multi_dev_local) {
                    total_bytes *= static_cast<size_t>(xferBenchConfig::num_initiator_dev);
                }
                const double dur_sec = stats_val.total_duration.avg() / 1e6;
                const double rank_bw_gbps =
                    nixlbench::m2n::computeBandwidthGbps(total_bytes, dur_sec);
                const double agg_bw_gbps =
                    (total_bw_gbps > 0.0 || is_multi_sg) ? total_bw_gbps : rank_bw_gbps;
                const uint64_t reported_total_bytes = is_multi_sg ?
                    total_bytes * static_cast<uint64_t>(xferBenchConfig::num_initiator_dev) :
                    total_bytes;

                nixlbench::m2n::SizeResult sr;
                sr.block_size_bytes = block_size;
                sr.batch_size = batch_size;
                sr.pattern = xferBenchConfig::scheme;
                sr.logical_bytes_per_iter = (is_multi_sg || is_multi_dev_local) ?
                    block_size * batch_size *
                        static_cast<size_t>(xferBenchConfig::num_initiator_dev) :
                    block_size * batch_size;
                sr.warmup_iters = xferBenchConfig::warmup_iter;
                sr.timed_iters = static_cast<uint64_t>(total_iter);
                sr.total_bytes = reported_total_bytes;
                sr.makespan_wall_sec = dur_sec;
                sr.avg_rank_bw_gbps =
                    ((is_multi_sg || is_multi_dev_local) && xferBenchConfig::num_initiator_dev > 0) ?
                    (agg_bw_gbps / static_cast<double>(xferBenchConfig::num_initiator_dev)) :
                    rank_bw_gbps;
                sr.min_rank_bw_gbps = rank_bw_gbps;
                sr.max_rank_bw_gbps = rank_bw_gbps;
                sr.sum_rank_bw_gbps = agg_bw_gbps;
                sr.aggregate_goodput_gbps = agg_bw_gbps;
                sr.baseline_bw_gbps = xferBenchConfig::baseline_bw_gbps;
                if (xferBenchConfig::baseline_bw_gbps > 0.0) {
                    sr.baseline_ratio = agg_bw_gbps / xferBenchConfig::baseline_bw_gbps;
                }
                sr.prepare_latency =
                    nixlbench::m2n::summarizeLatency(stats_val.prepare_duration.values());
                sr.post_latency =
                    nixlbench::m2n::summarizeLatency(stats_val.post_duration.values());
                sr.transfer_latency =
                    nixlbench::m2n::summarizeLatency(stats_val.transfer_duration.values());
                sr.local_latency = sr.transfer_latency;
                sr.makespan_latency = sr.transfer_latency;
                sr.consistency.enabled = xferBenchConfig::check_consistency;
                sr.consistency.passed = true;
                report->results.push_back(std::move(sr));
            }
        }
    }

    return 0;
}

namespace {
std::unique_ptr<xferBenchWorker>
createWorker() {
    if (xferBenchConfig::worker_type == XFERBENCH_WORKER_NIXL) {
        std::vector<std::string> devices = xferBenchConfig::parseDeviceList();
        if (devices.empty()) {
            std::cerr << "Failed to parse device list" << std::endl;
            return nullptr;
        }
        return std::make_unique<xferBenchNixlWorker>(devices);
    } else if (xferBenchConfig::worker_type == XFERBENCH_WORKER_NVSHMEM) {
#if HAVE_NVSHMEM && HAVE_CUDA
        return std::make_unique<xferBenchNvshmemWorker>();
#else
        std::cerr << "NVSHMEM worker requested but NVSHMEM or CUDA is not available" << std::endl;
        return nullptr;
#endif
    } else {
        std::cerr << "Unsupported worker type: " << xferBenchConfig::worker_type << std::endl;
        return nullptr;
    }
}
} // namespace

static nixlbench::m2n::BenchmarkReport
buildInitialReport(int world_size) {
    nixlbench::m2n::BenchmarkReport rep;
    rep.nixlbench_version = "1.5.2";
    rep.upstream_base_tag = "v1.5.2";
#ifdef NIXLBENCH_GIT_BRANCH
    rep.fork_branch = NIXLBENCH_GIT_BRANCH;
#endif
#ifdef NIXLBENCH_GIT_COMMIT
    rep.git_commit = NIXLBENCH_GIT_COMMIT;
#endif
    rep.timestamp_utc = nixlbench::m2n::currentUtcTimestamp();

    auto &c = rep.config;
    c.runtime_type = xferBenchConfig::runtime_type;
    c.backend = xferBenchConfig::backend;
    c.worker_type = xferBenchConfig::worker_type;
    c.scheme = xferBenchConfig::scheme;
    c.mode = xferBenchConfig::mode;
    c.m2n_pattern = IS_MANY_TO_MANY() ? xferBenchConfig::m2n_pattern : xferBenchConfig::scheme;
    c.op_type = xferBenchConfig::op_type;
    c.initiator_seg_type = xferBenchConfig::initiator_seg_type;
    c.target_seg_type = xferBenchConfig::target_seg_type;
    c.device_list = xferBenchConfig::device_list;
    c.num_initiator_dev = xferBenchConfig::num_initiator_dev;
    c.num_target_dev = xferBenchConfig::num_target_dev;
    c.world_size = world_size;
    c.total_buffer_size = xferBenchConfig::total_buffer_size;
    c.start_block_size = xferBenchConfig::start_block_size;
    c.max_block_size = xferBenchConfig::max_block_size;
    c.start_batch_size = xferBenchConfig::start_batch_size;
    c.max_batch_size = xferBenchConfig::max_batch_size;
    c.num_iter = xferBenchConfig::num_iter;
    c.warmup_iter = xferBenchConfig::warmup_iter;
    c.large_blk_iter_ftr = xferBenchConfig::large_blk_iter_ftr;
    c.num_threads = xferBenchConfig::num_threads;
    c.pipeline_depth = xferBenchConfig::pipeline_depth;
    c.enable_pt = xferBenchConfig::enable_pt;
    c.progress_threads = xferBenchConfig::progress_threads;
    c.enable_vmm = xferBenchConfig::enable_vmm;
    c.use_hugepages = xferBenchConfig::use_hugepages;
    c.recreate_xfer = xferBenchConfig::recreate_xfer;
    c.prepared_xfer = xferBenchConfig::prepared_xfer;
    c.check_consistency = xferBenchConfig::check_consistency;
    c.verify_salt = xferBenchConfig::verify_salt;
    c.xfer_timeout_sec = xferBenchConfig::xfer_timeout_sec;
    c.baseline_bw_gbps = xferBenchConfig::baseline_bw_gbps;
    c.soak_duration_sec = xferBenchConfig::soak_duration_sec;
    c.soak_report_interval_sec = xferBenchConfig::soak_report_interval_sec;
    c.soak_check_every = xferBenchConfig::soak_check_every;
    return rep;
}

static void
flushJsonReportIfRequested(xferBenchWorker &worker, const nixlbench::m2n::BenchmarkReport &report) {
    if (xferBenchConfig::json_output.empty() || !worker.isMasterRank()) {
        return;
    }
    std::string err;
    if (!nixlbench::m2n::writeReportJsonFile(xferBenchConfig::json_output, report, err)) {
        std::cerr << "Warning: " << err << std::endl;
    } else {
        std::cout << "Wrote JSON metrics report to " << xferBenchConfig::json_output << std::endl;
    }
}

static int
runBenchmark() {
    int ret = 0;
    int num_threads = xferBenchConfig::num_threads;

    // Create the appropriate worker based on worker configuration
    std::unique_ptr<xferBenchWorker> worker_ptr = createWorker();
    if (!worker_ptr) {
        return EXIT_FAILURE;
    }

    std::signal(SIGINT, worker_ptr->signalHandler);
    std::signal(SIGTERM, worker_ptr->signalHandler);

    // Ensure all processes are ready before exchanging metadata
    ret = worker_ptr->synchronizeStart();
    if (0 != ret) {
        std::cerr << "Failed to synchronize all processes" << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<std::vector<xferBenchIOV>> iov_lists = worker_ptr->allocateMemory(num_threads);
    auto mem_guard = make_scope_guard ([&] {
        worker_ptr->deallocateMemory(iov_lists);
    });

    ret = worker_ptr->exchangeMetadata();
    if (0 != ret) {
        return EXIT_FAILURE;
    }

    auto report = buildInitialReport(worker_ptr->getSize());

    if (IS_MANY_TO_MANY()) {
        if (worker_ptr->isMasterRank() && !xferBenchConfig::plugin_parameters) {
            xferBenchConfig::printConfig();
        }
        ret = worker_ptr->runManyToManySweep(iov_lists, report);
        flushJsonReportIfRequested(*worker_ptr, report);
        if (0 != ret) {
            return EXIT_FAILURE;
        }
        ret = worker_ptr->synchronize(true);
        if (0 != ret) {
            return EXIT_FAILURE;
        }
        return worker_ptr->signaled() ? EXIT_FAILURE : EXIT_SUCCESS;
    }

    if (worker_ptr->isInitiator() && worker_ptr->isMasterRank()) {
        if (!xferBenchConfig::plugin_parameters) {
            xferBenchConfig::printConfig();
        }
        xferBenchUtils::printStatsHeader();
    }

    nixlbench::m2n::BenchmarkReport *rep_ptr =
        xferBenchConfig::json_output.empty() ? nullptr : &report;
    for (size_t block_size = xferBenchConfig::start_block_size;
         !worker_ptr->signaled() &&
         block_size <= xferBenchConfig::max_block_size;
         block_size *= 2) {
        ret = processBatchSizes(*worker_ptr, iov_lists, block_size, num_threads, rep_ptr);
        if (0 != ret) {
            flushJsonReportIfRequested(*worker_ptr, report);
            return EXIT_FAILURE;
        }
    }

    flushJsonReportIfRequested(*worker_ptr, report);

    ret = worker_ptr->synchronize(true); // Make sure environment is not used anymore
    if (0 != ret) {
        return EXIT_FAILURE;
    }

    return worker_ptr->signaled() ? EXIT_FAILURE : EXIT_SUCCESS;
}

int
main(int argc, char *argv[]) {
#if HAVE_RAW_CLI
    if (nixlbench::isRawCommand(argc, argv)) {
        const auto result = nixlbench::prepareRawCommand(argc, argv, std::cout, std::cerr);
        if (result.status != EXIT_SUCCESS || !result.execute) {
            return result.status;
        }
        return runBenchmark();
    }
#endif

    // Preserve the flags-only interface by routing every non-raw invocation directly to gflags.
    if (xferBenchConfig::parseConfig(argc, argv) != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return runBenchmark();
}
