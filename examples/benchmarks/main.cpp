#include "bench_suite.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::string detect_cpu_name() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string s = line.substr(pos + 1);
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                return s;
            }
        }
    }
#endif
    return "Unknown CPU";
}

std::string detect_isa() {
#if defined(__AVX512F__)
    return "AVX-512 + FMA";
#elif defined(__AVX2__) && defined(__FMA__)
    return "AVX2 + FMA (256-bit)";
#elif defined(__AVX2__)
    return "AVX2 (256-bit)";
#elif defined(__aarch64__)
    return "ARM64 NEON";
#else
    return "Scalar Baseline";
#endif
}

std::string detect_compiler() {
#if defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "C++23";
#endif
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --suite <all|math|finance|simd|systems>  Filter by category (default: all)\n"
              << "  --filter <substr>                        Filter by benchmark id/name\n"
              << "  --scale <float>                          Batch size multiplier (default: 1.0)\n"
              << "  --pmu                                    Collect Linux perf_event IPC & branch misses\n"
              << "  --markdown                               Print Markdown comparison table\n"
              << "  --csv                                    Print CSV output\n"
              << "  --json <path>                            Export native_results.json for Web UI\n"
              << "  --gbench-json <path>                     Export Google Benchmark JSON (compare.py)\n";
}

std::string make_bar(double speedup) {
    const int blocks = std::clamp(static_cast<int>(std::round(std::log2(std::max(1.0, speedup)) * 4.0 + 2.0)), 1, 16);
    std::string s;
    for (int i = 0; i < blocks; ++i) s += "#";
    return s;
}

} // namespace

int main(int argc, char** argv) {
    std::string suite = "all";
    std::string filter;
    std::string json_path;
    std::string gbench_path;
    double scale = 1.0;
    bool enable_pmu = false;
    bool fmt_md = false;
    bool fmt_csv = false;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--suite" && i + 1 < argc)       suite = argv[++i];
        else if (arg == "--filter" && i + 1 < argc)      filter = argv[++i];
        else if (arg == "--scale" && i + 1 < argc)       scale = std::stod(argv[++i]);
        else if (arg == "--json" && i + 1 < argc)        json_path = argv[++i];
        else if (arg == "--gbench-json" && i + 1 < argc) gbench_path = argv[++i];
        else if (arg == "--pmu")      enable_pmu = true;
        else if (arg == "--markdown") fmt_md = true;
        else if (arg == "--csv")      fmt_csv = true;
    }

    const std::string cpu = detect_cpu_name();
    const std::string isa = detect_isa();
    const std::string compiler = detect_compiler();
    const auto roof = l01qbench::measure_roofline();

#if defined(L01Q_BENCH_HAS_RIGTORP) || defined(L01Q_BENCH_HAS_ANKERL) || defined(L01Q_BENCH_HAS_GLM)
    constexpr bool kExternal = true;
#else
    constexpr bool kExternal = false;
#endif

    const auto& reg = l01qbench::registry();
    std::vector<std::pair<const l01qbench::BenchMeta*, l01qbench::BenchOutcome>> results;

    if (!fmt_md && !fmt_csv) {
        std::cout << "\033[1;36m=== L01Q Formal Throughput Benchmark Suite ===\033[0m\n"
                  << "  CPU:      " << cpu << "\n"
                  << "  ISA:      " << isa << "  |  Compiler: " << compiler << "\n"
                  << "  Roofline: STREAM Triad " << std::fixed << std::setprecision(1) << roof.stream_triad_gbs
                  << " GB/s  |  Peak F32 FMA " << roof.peak_fma_gflops << " GFLOP/s\n"
                  << "  Suite:    " << suite << "  |  Scale: " << std::setprecision(2) << scale
                  << "  |  PMU: " << (enable_pmu ? "enabled" : "off")
                  << "  |  External libs: " << (kExternal ? "ON (rigtorp/ankerl/GLM)" : "OFF (-DL01Q_BENCH_EXTERNAL=ON)") << "\n\n";
    }

    std::string last_cat;
    for (const auto& meta : reg) {
        if (suite != "all" && meta.category != suite) continue;
        if (!filter.empty() &&
            meta.id.find(filter) == std::string_view::npos &&
            meta.name.find(filter) == std::string_view::npos) {
            continue;
        }

        if (!fmt_md && !fmt_csv && meta.cat_label != last_cat) {
            last_cat = std::string(meta.cat_label);
            std::cout << "\033[1;33m[" << last_cat << "]\033[0m\n";
            std::cout << std::left << std::setw(36) << "  Benchmark"
                      << std::right << std::setw(10) << "Baseline"
                      << std::setw(10) << "StdLib"
                      << std::setw(10) << "L01Q"
                      << std::setw(11) << "Unit"
                      << std::setw(8) << "vsBase"
                      << std::setw(8) << "vsStd"
                      << "  Check / Notes\n";
            std::cout << "  " << std::string(110, '-') << "\n";
        }

        auto res = l01qbench::run_benchmark(meta.id, scale, enable_pmu, &roof);
        results.emplace_back(&meta, res);

        if (!fmt_md && !fmt_csv) {
            const char* spd_col = (res.speedup >= 1.5) ? "\033[1;32m" :
                                  (res.speedup >= 0.95 ? "\033[1;36m" : "\033[1;31m");
            std::cout << "  " << std::left << std::setw(34) << meta.name
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(10) << res.baseline_mops;
            if (res.has_std) std::cout << std::setw(10) << res.std_mops;
            else             std::cout << std::setw(10) << "-";
            std::cout << std::setw(10) << res.l01q_mops
                      << " " << std::left << std::setw(10) << meta.unit
                      << spd_col << std::right << std::setw(7) << res.speedup << "x\033[0m";
            if (res.has_std) {
                const char* scol = (res.speedup_vs_std >= 1.0) ? "\033[1;35m" : "\033[1;33m";
                std::cout << scol << std::setw(7) << res.speedup_vs_std << "x\033[0m  ";
            } else {
                std::cout << std::setw(8) << "-" << "  ";
            }
            std::cout << (res.verified ? "\033[32mPASS\033[0m " : "\033[31mFAIL\033[0m ")
                      << std::left << std::setw(9) << make_bar(res.speedup)
                      << " " << res.accuracy_note;
            if (res.has_std) std::cout << " | std: " << res.std_label;
            if (!res.roofline_note.empty()) std::cout << " | " << res.roofline_note;
            if (res.has_pmu) {
                std::cout << " | IPC " << std::setprecision(2) << res.baseline_ipc
                          << "->" << res.l01q_ipc
                          << " bmiss " << res.baseline_branch_misses
                          << "->" << res.l01q_branch_misses;
            }
            std::cout << "\n";
        }
    }

    if (fmt_csv) {
        std::cout << "id,category,name,unit,baseline_mops,std_label,std_mops,l01q_mops,baseline_ns,l01q_ns,speedup,speedup_vs_std,verified,roofline_note,accuracy_note\n";
        for (const auto& [m, r] : results) {
            std::cout << m->id << "," << m->category << ",\"" << m->name << "\"," << m->unit << ","
                      << std::fixed << std::setprecision(3)
                      << r.baseline_mops << ",\"" << r.std_label << "\"," << r.std_mops << "," << r.l01q_mops << ","
                      << r.baseline_ns << "," << r.l01q_ns << ","
                      << r.speedup << "," << (r.has_std ? r.speedup_vs_std : 0.0) << ","
                      << (r.verified ? "PASS" : "FAIL")
                      << ",\"" << r.roofline_note << "\",\"" << r.accuracy_note << "\"\n";
        }
    } else if (fmt_md) {
        std::cout << "### L01Q Formal Throughput Benchmarks\n"
                  << "- **CPU:** " << cpu << " | **ISA:** " << isa << " | **Compiler:** " << compiler << "\n"
                  << "- **Roofline:** STREAM Triad `" << std::fixed << std::setprecision(1) << roof.stream_triad_gbs
                  << " GB/s` | Peak F32 FMA `" << roof.peak_fma_gflops << " GFLOP/s`\n\n"
                  << "| Category | Benchmark | Baseline | Known Std | L01Q | Unit | vs Base | vs Std | Roofline / Notes |\n"
                  << "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |\n";
        for (const auto& [m, r] : results) {
            std::cout << "| " << m->cat_label << " | " << m->name << " | "
                      << std::fixed << std::setprecision(2) << r.baseline_mops << " | ";
            if (r.has_std) std::cout << r.std_mops << " (" << r.std_label << ")";
            else           std::cout << "—";
            std::cout << " | **" << r.l01q_mops << "** | " << m->unit << " | **" << r.speedup << "x** | ";
            if (r.has_std) std::cout << "**" << r.speedup_vs_std << "x**";
            else           std::cout << "—";
            std::cout << " | " << (r.roofline_note.empty() ? r.accuracy_note : r.roofline_note) << " |\n";
        }
    }

    if (!json_path.empty()) {
        std::ofstream jf(json_path);
        if (!jf) {
            std::cerr << "Error: could not open " << json_path << " for writing\n";
            return 1;
        }
        jf << "{\n"
           << "  \"cpu\": \"" << json_escape(cpu) << "\",\n"
           << "  \"isa\": \"" << json_escape(isa) << "\",\n"
           << "  \"compiler\": \"" << json_escape(compiler) << "\",\n"
           << "  \"external_libs\": " << (kExternal ? "true" : "false") << ",\n"
           << "  \"stream_triad_gbs\": " << std::fixed << std::setprecision(2) << roof.stream_triad_gbs << ",\n"
           << "  \"peak_fma_gflops\": " << roof.peak_fma_gflops << ",\n"
           << "  \"results\": {\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& [m, r] = results[i];
            jf << "    \"" << m->id << "\": {"
               << "\"baseline_mops\": " << std::fixed << std::setprecision(3) << r.baseline_mops << ", "
               << "\"l01q_mops\": " << r.l01q_mops << ", "
               << "\"baseline_ns\": " << r.baseline_ns << ", "
               << "\"l01q_ns\": " << r.l01q_ns << ", "
               << "\"baseline_cyc\": " << r.baseline_cyc << ", "
               << "\"l01q_cyc\": " << r.l01q_cyc << ", "
               << "\"speedup\": " << r.speedup << ", "
               << "\"has_std\": " << (r.has_std ? "true" : "false") << ", "
               << "\"std_label\": \"" << json_escape(r.std_label) << "\", "
               << "\"std_mops\": " << r.std_mops << ", "
               << "\"std_ns\": " << r.std_ns << ", "
               << "\"speedup_vs_std\": " << r.speedup_vs_std << ", "
               << "\"roofline_note\": \"" << json_escape(r.roofline_note) << "\", "
               << "\"verified\": " << (r.verified ? "true" : "false") << ", "
               << "\"accuracy_note\": \"" << json_escape(r.accuracy_note) << "\", "
               << "\"has_pmu\": " << (r.has_pmu ? "true" : "false") << ", "
               << "\"baseline_ipc\": " << r.baseline_ipc << ", "
               << "\"l01q_ipc\": " << r.l01q_ipc << ", "
               << "\"baseline_branch_misses\": " << r.baseline_branch_misses << ", "
               << "\"l01q_branch_misses\": " << r.l01q_branch_misses
               << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
        if (!fmt_md && !fmt_csv) {
            std::cout << "\nExported native reference JSON to: " << json_path << "\n";
        }
    }

    if (!gbench_path.empty()) {
        std::ofstream gf(gbench_path);
        if (!gf) {
            std::cerr << "Error: could not open " << gbench_path << " for writing\n";
            return 1;
        }
        gf << "{\n"
           << "  \"context\": {\n"
           << "    \"host_name\": \"" << json_escape(cpu) << "\",\n"
           << "    \"num_cpus\": " << std::thread::hardware_concurrency() << ",\n"
           << "    \"library_build_type\": \"release\",\n"
           << "    \"l01q_isa\": \"" << json_escape(isa) << "\",\n"
           << "    \"stream_triad_gbs\": " << std::fixed << std::setprecision(2) << roof.stream_triad_gbs << ",\n"
           << "    \"peak_fma_gflops\": " << roof.peak_fma_gflops << "\n"
           << "  },\n"
           << "  \"benchmarks\": [\n";
        bool first = true;
        auto emit_entry = [&](const std::string& nm, uint64_t iters, double ns_per_op, double mops) {
            if (!first) gf << ",\n";
            first = false;
            gf << "    {\"name\": \"" << json_escape(nm) << "\", "
               << "\"run_name\": \"" << json_escape(nm) << "\", "
               << "\"run_type\": \"iteration\", \"repetitions\": 1, \"threads\": 1, "
               << "\"iterations\": " << iters << ", "
               << "\"real_time\": " << std::fixed << std::setprecision(4) << ns_per_op << ", "
               << "\"cpu_time\": " << ns_per_op << ", "
               << "\"time_unit\": \"ns\", "
               << "\"items_per_second\": " << std::setprecision(1) << (mops * 1e6) << "}";
        };
        for (const auto& [m, r] : results) {
            emit_entry(std::string(m->id) + "/baseline", r.total_ops, r.baseline_ns, r.baseline_mops);
            if (r.has_std) {
                emit_entry(std::string(m->id) + "/std_" + r.std_label, r.total_ops, r.std_ns, r.std_mops);
            }
            emit_entry(std::string(m->id) + "/l0", r.total_ops, r.l01q_ns, r.l01q_mops);
        }
        gf << "\n  ]\n}\n";
        if (!fmt_md && !fmt_csv) {
            std::cout << "Exported Google Benchmark JSON to: " << gbench_path << "\n";
        }
    }

    return 0;
}
