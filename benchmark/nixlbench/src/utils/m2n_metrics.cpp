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

#include "utils/m2n_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <sstream>

namespace nixlbench::m2n {

namespace {

std::string
formatDouble(double v, int precision = 6) {
    if (!std::isfinite(v)) {
        return "null";
    }
    if (v == 0.0) {
        return "0";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    std::string s = oss.str();
    const auto dot = s.find('.');
    if (dot != std::string::npos) {
        size_t end = s.size();
        while (end > dot + 1 && s[end - 1] == '0') {
            --end;
        }
        if (end == dot + 1) {
            --end;
        }
        s.resize(end);
    }
    if (s == "-0") {
        return "0";
    }
    return s;
}

std::string
jsonHexByte(uint8_t b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "\"0x%02x\"", static_cast<unsigned>(b));
    return std::string(buf);
}

void
writeLatencyJson(std::ostringstream &oss, const LatencySummary &lat, const char *indent) {
    oss << "{\n"
        << indent << "  \"count\": " << lat.count << ",\n"
        << indent << "  \"min_us\": " << formatDouble(lat.min_us, 3) << ",\n"
        << indent << "  \"avg_us\": " << formatDouble(lat.avg_us, 3) << ",\n"
        << indent << "  \"p50_us\": " << formatDouble(lat.p50_us, 3) << ",\n"
        << indent << "  \"p90_us\": " << formatDouble(lat.p90_us, 3) << ",\n"
        << indent << "  \"p95_us\": " << formatDouble(lat.p95_us, 3) << ",\n"
        << indent << "  \"p99_us\": " << formatDouble(lat.p99_us, 3) << ",\n"
        << indent << "  \"max_us\": " << formatDouble(lat.max_us, 3) << ",\n"
        << indent << "  \"stddev_us\": " << formatDouble(lat.stddev_us, 3) << "\n"
        << indent << "}";
}

void
writeBool(std::ostringstream &oss, bool v) {
    oss << (v ? "true" : "false");
}

} // namespace

double
quantileSorted(const std::vector<double> &sorted, double q) noexcept {
    if (sorted.empty()) {
        return 0.0;
    }
    if (q <= 0.0 || sorted.size() == 1U) {
        return sorted.front();
    }
    if (q >= 1.0) {
        return sorted.back();
    }
    const double pos = q * static_cast<double>(sorted.size() - 1U);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) {
        return sorted[lo];
    }
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

LatencySummary
summarizeLatency(std::vector<double> samples) {
    LatencySummary s;
    // Drop any non-finite samples defensively while keeping normal data intact.
    samples.erase(std::remove_if(samples.begin(),
                                 samples.end(),
                                 [](double v) { return !std::isfinite(v); }),
                  samples.end());
    if (samples.empty()) {
        return s;
    }

    std::sort(samples.begin(), samples.end());
    s.count = samples.size();
    s.min_us = samples.front();
    s.max_us = samples.back();
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.avg_us = sum / static_cast<double>(s.count);
    s.p50_us = quantileSorted(samples, 0.50);
    s.p90_us = quantileSorted(samples, 0.90);
    s.p95_us = quantileSorted(samples, 0.95);
    s.p99_us = quantileSorted(samples, 0.99);

    if (s.count > 1U) {
        double sq_sum = 0.0;
        for (double v : samples) {
            const double d = v - s.avg_us;
            sq_sum += d * d;
        }
        s.stddev_us = std::sqrt(sq_sum / static_cast<double>(s.count));
    }
    return s;
}

std::string
jsonQuote(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 2U);
    out.push_back('"');
    for (unsigned char c : input) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20U) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                out += hex;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

std::string
currentUtcTimestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

std::string
serializeReportJson(const BenchmarkReport &report) {
    uint64_t total_errors = 0;
    uint64_t total_timeouts = 0;
    uint64_t total_hangs = 0;
    uint64_t total_mismatches = 0;
    bool all_consistency_passed = true;
    for (const auto &r : report.results) {
        total_errors += r.errors;
        total_timeouts += r.timeouts;
        total_hangs += r.hangs;
        total_mismatches += r.consistency.total_mismatches;
        if (r.consistency.enabled && !r.consistency.passed) {
            all_consistency_passed = false;
        }
    }
    const bool overall_passed =
        all_consistency_passed && total_errors == 0 && total_timeouts == 0 && total_hangs == 0;

    const std::string ts = report.timestamp_utc.empty() ? currentUtcTimestamp() : report.timestamp_utc;
    const auto &c = report.config;

    std::ostringstream oss;
    oss << "{\n"
        << "  \"schema\": " << jsonQuote(kMetricsSchemaName) << ",\n"
        << "  \"schema_version\": " << kMetricsSchemaVersion << ",\n"
        << "  \"nixlbench_version\": " << jsonQuote(report.nixlbench_version) << ",\n"
        << "  \"timestamp_utc\": " << jsonQuote(ts) << ",\n"
        << "  \"bandwidth_unit\": \"GB/s (1e9 bytes/sec)\",\n"
        << "  \"source_ref\": {\n"
        << "    \"kind\": \"local_fork_branch\",\n"
        << "    \"upstream_base_tag\": " << jsonQuote(report.upstream_base_tag) << ",\n"
        << "    \"branch\": " << jsonQuote(report.fork_branch) << ",\n"
        << "    \"commit\": " << jsonQuote(report.git_commit) << "\n"
        << "  },\n"
        << "  \"config\": {\n"
        << "    \"runtime_type\": " << jsonQuote(c.runtime_type) << ",\n"
        << "    \"backend\": " << jsonQuote(c.backend) << ",\n"
        << "    \"worker_type\": " << jsonQuote(c.worker_type) << ",\n"
        << "    \"scheme\": " << jsonQuote(c.scheme) << ",\n"
        << "    \"mode\": " << jsonQuote(c.mode) << ",\n"
        << "    \"m2n_pattern\": " << jsonQuote(c.m2n_pattern) << ",\n"
        << "    \"op_type\": " << jsonQuote(c.op_type) << ",\n"
        << "    \"initiator_seg_type\": " << jsonQuote(c.initiator_seg_type) << ",\n"
        << "    \"target_seg_type\": " << jsonQuote(c.target_seg_type) << ",\n"
        << "    \"device_list\": " << jsonQuote(c.device_list) << ",\n"
        << "    \"num_initiator_dev\": " << c.num_initiator_dev << ",\n"
        << "    \"num_target_dev\": " << c.num_target_dev << ",\n"
        << "    \"world_size\": " << c.world_size << ",\n"
        << "    \"total_buffer_size\": " << c.total_buffer_size << ",\n"
        << "    \"start_block_size\": " << c.start_block_size << ",\n"
        << "    \"max_block_size\": " << c.max_block_size << ",\n"
        << "    \"start_batch_size\": " << c.start_batch_size << ",\n"
        << "    \"max_batch_size\": " << c.max_batch_size << ",\n"
        << "    \"num_iter\": " << c.num_iter << ",\n"
        << "    \"warmup_iter\": " << c.warmup_iter << ",\n"
        << "    \"large_blk_iter_ftr\": " << c.large_blk_iter_ftr << ",\n"
        << "    \"num_threads\": " << c.num_threads << ",\n"
        << "    \"pipeline_depth\": " << c.pipeline_depth << ",\n"
        << "    \"enable_pt\": ";
    writeBool(oss, c.enable_pt);
    oss << ",\n"
        << "    \"progress_threads\": " << c.progress_threads << ",\n"
        << "    \"enable_vmm\": ";
    writeBool(oss, c.enable_vmm);
    oss << ",\n"
        << "    \"use_hugepages\": ";
    writeBool(oss, c.use_hugepages);
    oss << ",\n"
        << "    \"recreate_xfer\": ";
    writeBool(oss, c.recreate_xfer);
    oss << ",\n"
        << "    \"prepared_xfer\": ";
    writeBool(oss, c.prepared_xfer);
    oss << ",\n"
        << "    \"check_consistency\": ";
    writeBool(oss, c.check_consistency);
    oss << ",\n"
        << "    \"verify_salt\": " << c.verify_salt << ",\n"
        << "    \"xfer_timeout_sec\": " << formatDouble(c.xfer_timeout_sec, 3) << ",\n"
        << "    \"baseline_bw_gbps\": " << formatDouble(c.baseline_bw_gbps, 6) << ",\n"
        << "    \"soak_duration_sec\": " << formatDouble(c.soak_duration_sec, 3) << ",\n"
        << "    \"soak_report_interval_sec\": " << formatDouble(c.soak_report_interval_sec, 3) << ",\n"
        << "    \"soak_check_every\": " << c.soak_check_every << "\n"
        << "  },\n"
        << "  \"overall\": {\n"
        << "    \"passed\": ";
    writeBool(oss, overall_passed);
    oss << ",\n"
        << "    \"consistency_passed\": ";
    writeBool(oss, all_consistency_passed);
    oss << ",\n"
        << "    \"total_mismatches\": " << total_mismatches << ",\n"
        << "    \"total_errors\": " << total_errors << ",\n"
        << "    \"total_timeouts\": " << total_timeouts << ",\n"
        << "    \"total_hangs\": " << total_hangs << "\n"
        << "  },\n"
        << "  \"results\": [\n";

    for (size_t ri = 0; ri < report.results.size(); ++ri) {
        const auto &r = report.results[ri];
        oss << "    {\n"
            << "      \"block_size_bytes\": " << r.block_size_bytes << ",\n"
            << "      \"batch_size\": " << r.batch_size << ",\n"
            << "      \"pattern\": " << jsonQuote(r.pattern) << ",\n"
            << "      \"logical_bytes_per_iter\": " << r.logical_bytes_per_iter << ",\n"
            << "      \"warmup_iters\": " << r.warmup_iters << ",\n"
            << "      \"timed_iters\": " << r.timed_iters << ",\n"
            << "      \"total_bytes\": " << r.total_bytes << ",\n"
            << "      \"makespan_wall_sec\": " << formatDouble(r.makespan_wall_sec, 6) << ",\n"
            << "      \"avg_rank_bw_gbps\": " << formatDouble(r.avg_rank_bw_gbps, 6) << ",\n"
            << "      \"min_rank_bw_gbps\": " << formatDouble(r.min_rank_bw_gbps, 6) << ",\n"
            << "      \"max_rank_bw_gbps\": " << formatDouble(r.max_rank_bw_gbps, 6) << ",\n"
            << "      \"sum_rank_bw_gbps\": " << formatDouble(r.sum_rank_bw_gbps, 6) << ",\n"
            << "      \"aggregate_goodput_gbps\": " << formatDouble(r.aggregate_goodput_gbps, 6) << ",\n"
            << "      \"baseline_bw_gbps\": " << formatDouble(r.baseline_bw_gbps, 6) << ",\n"
            << "      \"baseline_ratio\": "
            << (r.baseline_bw_gbps > 0.0 ? formatDouble(r.baseline_ratio, 6) : std::string("null"))
            << ",\n"
            << "      \"local_latency\": ";
        writeLatencyJson(oss, r.local_latency, "      ");
        oss << ",\n      \"makespan_latency\": ";
        writeLatencyJson(oss, r.makespan_latency, "      ");
        oss << ",\n      \"prepare_latency\": ";
        writeLatencyJson(oss, r.prepare_latency, "      ");
        oss << ",\n      \"post_latency\": ";
        writeLatencyJson(oss, r.post_latency, "      ");
        oss << ",\n      \"transfer_latency\": ";
        writeLatencyJson(oss, r.transfer_latency, "      ");
        oss << ",\n      \"per_rank_bw_gbps\": [";
        for (size_t k = 0; k < r.initiator_ranks.size(); ++k) {
            if (k > 0) {
                oss << ", ";
            }
            oss << formatDouble(r.initiator_ranks[k].bw_gbps, 6);
        }
        oss << "],\n"
            << "      \"initiator_ranks\": [\n";
        for (size_t k = 0; k < r.initiator_ranks.size(); ++k) {
            const auto &rm = r.initiator_ranks[k];
            oss << "        {\n"
                << "          \"rank\": " << rm.rank << ",\n"
                << "          \"agent_name\": " << jsonQuote(rm.agent_name) << ",\n"
                << "          \"active_peers\": " << rm.active_peers << ",\n"
                << "          \"bytes_per_iter\": " << rm.bytes_per_iter << ",\n"
                << "          \"total_bytes\": " << rm.total_bytes << ",\n"
                << "          \"wall_sec\": " << formatDouble(rm.wall_sec, 6) << ",\n"
                << "          \"bw_gbps\": " << formatDouble(rm.bw_gbps, 6) << ",\n"
                << "          \"latency\": ";
            writeLatencyJson(oss, rm.latency, "          ");
            oss << "\n        }" << (k + 1U < r.initiator_ranks.size() ? "," : "") << "\n";
        }
        oss << "      ],\n"
            << "      \"consistency\": {\n"
            << "        \"enabled\": ";
        writeBool(oss, r.consistency.enabled);
        oss << ",\n"
            << "        \"rounds_run\": " << r.consistency.rounds_run << ",\n"
            << "        \"rounds_passed\": " << r.consistency.rounds_passed << ",\n"
            << "        \"rounds_failed\": " << r.consistency.rounds_failed << ",\n"
            << "        \"passed\": ";
        writeBool(oss, r.consistency.passed);
        oss << ",\n"
            << "        \"total_mismatches\": " << r.consistency.total_mismatches << ",\n"
            << "        \"first_mismatch\": ";
        if (r.consistency.first_mismatch.has_mismatch) {
            const auto &mm = r.consistency.first_mismatch;
            oss << "{\n"
                << "          \"rank\": " << mm.rank << ",\n"
                << "          \"peer_rank\": " << mm.peer_rank << ",\n"
                << "          \"iter\": " << mm.iter << ",\n"
                << "          \"local_offset\": " << mm.local_offset << ",\n"
                << "          \"global_offset\": " << mm.global_offset << ",\n"
                << "          \"expected\": " << jsonHexByte(mm.expected) << ",\n"
                << "          \"actual\": " << jsonHexByte(mm.actual) << ",\n"
                << "          \"expected_dec\": " << static_cast<unsigned>(mm.expected) << ",\n"
                << "          \"actual_dec\": " << static_cast<unsigned>(mm.actual) << "\n"
                << "        }\n";
        } else {
            oss << "null\n";
        }
        oss << "      },\n"
            << "      \"errors\": " << r.errors << ",\n"
            << "      \"timeouts\": " << r.timeouts << ",\n"
            << "      \"hangs\": " << r.hangs << ",\n"
            << "      \"soak\": {\n"
            << "        \"enabled\": ";
        writeBool(oss, r.soak_enabled);
        oss << ",\n"
            << "        \"soak_iters\": " << r.soak_iters << ",\n"
            << "        \"elapsed_sec\": " << formatDouble(r.soak_elapsed_sec, 6) << ",\n"
            << "        \"p50_drift_pct\": " << formatDouble(r.soak_p50_drift_pct, 3) << ",\n"
            << "        \"p99_drift_pct\": " << formatDouble(r.soak_p99_drift_pct, 3) << ",\n"
            << "        \"windows\": [\n";
        for (size_t wi = 0; wi < r.soak_windows.size(); ++wi) {
            const auto &w = r.soak_windows[wi];
            oss << "          {\n"
                << "            \"window_index\": " << w.window_index << ",\n"
                << "            \"elapsed_sec\": " << formatDouble(w.elapsed_sec, 6) << ",\n"
                << "            \"window_sec\": " << formatDouble(w.window_sec, 6) << ",\n"
                << "            \"start_iter\": " << w.start_iter << ",\n"
                << "            \"end_iter\": " << w.end_iter << ",\n"
                << "            \"iters\": " << w.iters << ",\n"
                << "            \"total_bytes\": " << w.total_bytes << ",\n"
                << "            \"goodput_gbps\": " << formatDouble(w.goodput_gbps, 6) << ",\n"
                << "            \"checks_run\": " << w.checks_run << ",\n"
                << "            \"checks_failed\": " << w.checks_failed << ",\n"
                << "            \"errors\": " << w.errors << ",\n"
                << "            \"timeouts\": " << w.timeouts << ",\n"
                << "            \"hangs\": " << w.hangs << ",\n"
                << "            \"latency\": ";
            writeLatencyJson(oss, w.latency, "            ");
            oss << "\n          }" << (wi + 1U < r.soak_windows.size() ? "," : "") << "\n";
        }
        oss << "        ]\n"
            << "      }\n"
            << "    }" << (ri + 1U < report.results.size() ? "," : "") << "\n";
    }

    oss << "  ]\n"
        << "}\n";
    return oss.str();
}

bool
writeReportJsonFile(const std::string &path, const BenchmarkReport &report, std::string &err_msg) {
    if (path.empty()) {
        err_msg = "JSON output path is empty";
        return false;
    }
    const std::string payload = serializeReportJson(report);
    const std::filesystem::path target(path);
    std::error_code ec;
    if (target.has_parent_path() && !target.parent_path().empty()) {
        std::filesystem::create_directories(target.parent_path(), ec);
        if (ec) {
            err_msg = "Failed to create directory for JSON output '" + path + "': " + ec.message();
            return false;
        }
    }

    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc | std::ios::binary);
        if (!ofs.is_open()) {
            err_msg = "Failed to open JSON output temp file '" + tmp_path + "'";
            return false;
        }
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) {
            err_msg = "Failed to write JSON output temp file '" + tmp_path + "'";
            return false;
        }
    }
    std::filesystem::rename(tmp_path, target, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        // Fallback direct write (e.g. special paths like /dev/stdout)
        std::ofstream ofs(path, std::ios::out | std::ios::trunc | std::ios::binary);
        if (!ofs.is_open()) {
            err_msg = "Failed to write JSON output '" + path + "': " + ec.message();
            return false;
        }
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!ofs.good()) {
            err_msg = "Failed writing JSON output '" + path + "'";
            return false;
        }
    }
    return true;
}

void
printM2nTableHeader(std::ostream &os, bool has_baseline) {
    os << std::left << std::setw(12) << "Block(B)" << std::setw(7) << "Batch" << std::setw(11)
       << "Pattern" << std::setw(14) << "Bytes/Iter" << std::setw(8) << "Iters" << std::setw(13)
       << "RankBW(GB/s)" << std::setw(13) << "AggGP(GB/s)";
    if (has_baseline) {
        os << std::setw(9) << "Ratio";
    }
    os << std::setw(10) << "Min(us)" << std::setw(10) << "P50(us)" << std::setw(10) << "Avg(us)"
       << std::setw(10) << "P95(us)" << std::setw(10) << "P99(us)" << std::setw(10) << "Max(us)"
       << std::setw(8) << "Check" << '\n';
    os << std::string(has_baseline ? 155 : 146, '-') << '\n';
}

void
printM2nTableRow(std::ostream &os, const SizeResult &r, bool has_baseline) {
    const auto &lat =
        (r.makespan_latency.count > 0) ? r.makespan_latency : r.local_latency;
    std::string check_str = "SKIP";
    if (r.errors > 0 || r.timeouts > 0 || r.hangs > 0) {
        check_str = (r.timeouts > 0) ? "TIMEOUT" : "ERROR";
    } else if (r.consistency.enabled) {
        check_str = r.consistency.passed ? "PASS" : "FAIL";
    }

    os << std::left << std::setw(12) << r.block_size_bytes << std::setw(7) << r.batch_size
       << std::setw(11) << r.pattern << std::setw(14) << r.logical_bytes_per_iter << std::setw(8)
       << r.timed_iters << std::fixed << std::setprecision(4) << std::setw(13)
       << r.avg_rank_bw_gbps << std::setw(13) << r.aggregate_goodput_gbps;
    if (has_baseline) {
        os << std::setprecision(3) << std::setw(9) << r.baseline_ratio;
    }
    os << std::setprecision(1) << std::setw(10) << lat.min_us << std::setw(10) << lat.p50_us
       << std::setw(10) << lat.avg_us << std::setw(10) << lat.p95_us << std::setw(10) << lat.p99_us
       << std::setw(10) << lat.max_us << std::setw(8) << check_str << '\n';

    if (!r.initiator_ranks.empty()) {
        os << "  per_rank_bw_gbps=[";
        for (size_t i = 0; i < r.initiator_ranks.size(); ++i) {
            if (i > 0) {
                os << ", ";
            }
            os << "r" << r.initiator_ranks[i].rank << ":" << std::fixed << std::setprecision(3)
               << r.initiator_ranks[i].bw_gbps;
        }
        os << "] sum_bw=" << std::setprecision(4) << r.sum_rank_bw_gbps
           << " GB/s total_bytes=" << r.total_bytes << " wall=" << std::setprecision(4)
           << r.makespan_wall_sec << "s";
        if (r.consistency.enabled) {
            os << " verify=" << r.consistency.rounds_passed << "/" << r.consistency.rounds_run
               << " mismatches=" << r.consistency.total_mismatches;
        }
        if (r.errors > 0 || r.timeouts > 0 || r.hangs > 0) {
            os << " err=" << r.errors << " timeout=" << r.timeouts << " hang=" << r.hangs;
        }
        os << '\n';
    }
    os.flush();
}

void
printM2nSoakWindow(std::ostream &os, const SoakWindow &w, size_t block_size) {
    os << "[SOAK] blk=" << block_size << " win=" << w.window_index << " elapsed=" << std::fixed
       << std::setprecision(2) << w.elapsed_sec << "s iters=" << w.iters << " [" << w.start_iter
       << ".." << w.end_iter << ") gp=" << std::setprecision(4) << w.goodput_gbps
       << " GB/s lat_us(p50=" << std::setprecision(1) << w.latency.p50_us
       << " p95=" << w.latency.p95_us << " p99=" << w.latency.p99_us
       << " max=" << w.latency.max_us << ") checks=" << (w.checks_run - w.checks_failed) << "/"
       << w.checks_run << " err=" << w.errors << " timeout=" << w.timeouts << " hang=" << w.hangs
       << '\n';
    os.flush();
}

void
computeSoakDriftPct(const std::vector<SoakWindow> &windows,
                    double &p50_drift_pct,
                    double &p99_drift_pct) noexcept {
    p50_drift_pct = 0.0;
    p99_drift_pct = 0.0;
    const SoakWindow *first_valid = nullptr;
    const SoakWindow *last_valid = nullptr;
    for (const auto &w : windows) {
        if (w.latency.count > 0U && w.iters > 0U) {
            if (first_valid == nullptr) {
                first_valid = &w;
            }
            last_valid = &w;
        }
    }
    if (first_valid == nullptr || last_valid == nullptr || first_valid == last_valid) {
        return;
    }
    if (first_valid->latency.p50_us > 0.0) {
        p50_drift_pct =
            ((last_valid->latency.p50_us - first_valid->latency.p50_us) /
             first_valid->latency.p50_us) *
            100.0;
    }
    if (first_valid->latency.p99_us > 0.0) {
        p99_drift_pct =
            ((last_valid->latency.p99_us - first_valid->latency.p99_us) /
             first_valid->latency.p99_us) *
            100.0;
    }
}

} // namespace nixlbench::m2n
