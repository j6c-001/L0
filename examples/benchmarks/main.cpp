#include "bench_suite.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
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
              << "  --json <path>                            Export native_results.json for Web UI\n";
}

std::string make_bar(double speedup) {
    const int blocks = std::clamp(static_cast<int>(std::round(std::log2(std::max(1.0, speedup)) * 4.0 + 2.0)), 1, 18);
    std::string s;
    for (int i = 0; i < blocks; ++i) s += "#";
    return s;
}

} // namespace

int main(int argc, char** argv) {
    std::string suite = "all";
    std::string filter;
    std::string json_path;
    double scale = 1.0;
    bool enable_pmu = false;
    bool fmt_md = false;
    bool fmt_csv = false;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--suite" && i + 1 < argc)  suite = argv[++i];
        else if (arg == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (arg == "--scale" && i + 1 < argc)  scale = std::stod(argv[++i]);
        else if (arg == "--json" && i + 1 < argc)   json_path = argv[++i];
        else if (arg == "--pmu")      enable_pmu = true;
        else if (arg == "--markdown") fmt_md = true;
        else if (arg == "--csv")      fmt_csv = true;
    }

    const std::string cpu = detect_cpu_name();
    const std::string isa = detect_isa();
    const std::string compiler = detect_compiler();

    const auto& reg = l0bench::registry();
    std::vector<std::pair<const l0bench::BenchMeta*, l0bench::BenchOutcome>> results;

    if (!fmt_md && !fmt_csv) {
        std::cout << "\033[1;36m=== L0 Formal Throughput Benchmark Suite ===\033[0m\n"
                  << "  CPU:      " << cpu << "\n"
                  << "  ISA:      " << isa << "  |  Compiler: " << compiler << "\n"
                  << "  Suite:    " << suite << "  |  Scale: " << scale
                  << "  |  PMU: " << (enable_pmu ? "enabled" : "off") << "\n\n";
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
                      << std::right << std::setw(12) << "Baseline"
                      << std::setw(12) << "L0"
                      << std::setw(11) << "Unit"
                      << std::setw(9) << "Speedup"
                      << "  Check / Notes\n";
            std::cout << "  " << std::string(96, '-') << "\n";
        }

        auto res = l0bench::run_benchmark(meta.id, scale, enable_pmu);
        results.emplace_back(&meta, res);

        if (!fmt_md && !fmt_csv) {
            const char* spd_col = (res.speedup >= 1.5) ? "\033[1;32m" :
                                  (res.speedup >= 0.95 ? "\033[1;36m" : "\033[1;31m");
            std::cout << "  " << std::left << std::setw(34) << meta.name
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(12) << res.baseline_mops
                      << std::setw(12) << res.l0_mops
                      << " " << std::left << std::setw(10) << meta.unit
                      << spd_col << std::right << std::setw(7) << res.speedup << "x\033[0m  "
                      << (res.verified ? "\033[32mPASS\033[0m " : "\033[31mFAIL\033[0m ")
                      << std::left << std::setw(10) << make_bar(res.speedup)
                      << " " << res.accuracy_note;
            if (res.has_pmu) {
                std::cout << " | IPC " << std::setprecision(2) << res.baseline_ipc
                          << "->" << res.l0_ipc
                          << " bmiss " << res.baseline_branch_misses
                          << "->" << res.l0_branch_misses;
            }
            std::cout << "\n";
        }
    }

    if (fmt_csv) {
        std::cout << "id,category,name,unit,baseline_mops,l0_mops,baseline_ns,l0_ns,baseline_cyc,l0_cyc,speedup,verified,accuracy_note\n";
        for (const auto& [m, r] : results) {
            std::cout << m->id << "," << m->category << ",\"" << m->name << "\"," << m->unit << ","
                      << std::fixed << std::setprecision(3)
                      << r.baseline_mops << "," << r.l0_mops << ","
                      << r.baseline_ns << "," << r.l0_ns << ","
                      << r.baseline_cyc << "," << r.l0_cyc << ","
                      << r.speedup << "," << (r.verified ? "PASS" : "FAIL")
                      << ",\"" << r.accuracy_note << "\"\n";
        }
    } else if (fmt_md) {
        std::cout << "### L0 Formal Throughput Benchmarks\n"
                  << "- **CPU:** " << cpu << " | **ISA:** " << isa << " | **Compiler:** " << compiler << "\n\n"
                  << "| Category | Benchmark | Baseline | L0 | Unit | Speedup | Accuracy |\n"
                  << "| --- | --- | ---: | ---: | --- | ---: | --- |\n";
        for (const auto& [m, r] : results) {
            std::cout << "| " << m->cat_label << " | " << m->name << " | "
                      << std::fixed << std::setprecision(2) << r.baseline_mops << " | "
                      << r.l0_mops << " | " << m->unit << " | **" << r.speedup << "x** | "
                      << (r.verified ? "PASS" : "FAIL") << " (" << r.accuracy_note << ") |\n";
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
           << "  \"results\": {\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& [m, r] = results[i];
            jf << "    \"" << m->id << "\": {"
               << "\"baseline_mops\": " << std::fixed << std::setprecision(3) << r.baseline_mops << ", "
               << "\"l0_mops\": " << r.l0_mops << ", "
               << "\"baseline_ns\": " << r.baseline_ns << ", "
               << "\"l0_ns\": " << r.l0_ns << ", "
               << "\"baseline_cyc\": " << r.baseline_cyc << ", "
               << "\"l0_cyc\": " << r.l0_cyc << ", "
               << "\"speedup\": " << r.speedup << ", "
               << "\"verified\": " << (r.verified ? "true" : "false") << ", "
               << "\"accuracy_note\": \"" << json_escape(r.accuracy_note) << "\", "
               << "\"has_pmu\": " << (r.has_pmu ? "true" : "false") << ", "
               << "\"baseline_ipc\": " << r.baseline_ipc << ", "
               << "\"l0_ipc\": " << r.l0_ipc << ", "
               << "\"baseline_branch_misses\": " << r.baseline_branch_misses << ", "
               << "\"l0_branch_misses\": " << r.l0_branch_misses
               << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
        if (!fmt_md && !fmt_csv) {
            std::cout << "\nExported native reference JSON to: " << json_path << "\n";
        }
    }

    return 0;
}
