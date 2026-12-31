#include "../bench_suite.h"

#include <emscripten/emscripten.h>

#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace {

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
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

std::string g_registry_json;
std::string g_last_result_json;
std::string g_inspect_json;
std::string g_roofline_json;
l01qbench::RooflineMetrics g_roofline{};
bool g_roofline_ready = false;

template <typename Prog>
void fill_ir_cpp(const Prog& prog, std::string& ir_out, std::string& cpp_out) {
    std::ostringstream ir_ss, cpp_ss;
    l01q::dump_ir(prog, ir_ss);
    l01q::emit_cpp(prog, &cpp_ss);
    ir_out = ir_ss.str();
    cpp_out = cpp_ss.str();
}

void inspect_kernel(std::string_view id, std::string& ir_out, std::string& cpp_out) {
    if (id == "isqrt_u64")             fill_ir_cpp(l01qbench::kIsqrt, ir_out, cpp_out);
    else if (id == "powmod_const")     fill_ir_cpp(l01qbench::kPowmod, ir_out, cpp_out);
    else if (id == "mat4_vec4")        fill_ir_cpp(l01qbench::kMat4Vec4, ir_out, cpp_out);
    else if (id == "collatz_sweep")    fill_ir_cpp(l01qbench::kCollatz16, ir_out, cpp_out);
    else if (id == "binary_gcd")       fill_ir_cpp(l01qbench::kBinaryGcd16, ir_out, cpp_out);
    else if (id == "sieve_3tier")      fill_ir_cpp(l01qbench::kSieveMod30Pos, ir_out, cpp_out);
    else if (id == "pascal_rodata")    fill_ir_cpp(l01qbench::kPascalAdd, ir_out, cpp_out);
    else if (id == "fee_risk_u64")     fill_ir_cpp(l01qbench::kFeeRisk, ir_out, cpp_out);
    else if (id == "black_scholes")    fill_ir_cpp(l01qbench::kBlackScholes, ir_out, cpp_out);
    else if (id == "lut2d_bicubic")    fill_ir_cpp(l01qbench::kBicubic2D, ir_out, cpp_out);
    else if (id == "sdf_raymarch")     fill_ir_cpp(l01qbench::kSdfRaymarch, ir_out, cpp_out);
    else if (id == "audio_waveshaper") fill_ir_cpp(l01qbench::kWaveshaper, ir_out, cpp_out);
    else if (id == "wire_risk_map")    fill_ir_cpp(l01qbench::kPretradeRisk, ir_out, cpp_out);
    else {
        ir_out = "// Header-only C++23 lock-free primitive (include/l01q/ring.h) — no L01Q DSL IR.";
        cpp_out = "// Header-only C++23 lock-free primitive (include/l01q/ring.h) — already native C++23.";
    }
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
int bench_count() {
    return static_cast<int>(l01qbench::registry().size());
}

EMSCRIPTEN_KEEPALIVE
const char* bench_registry_json() {
    if (!g_registry_json.empty()) return g_registry_json.c_str();
    const auto& reg = l01qbench::registry();
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < reg.size(); ++i) {
        const auto& m = reg[i];
        if (i > 0) os << ",";
        os << "{"
           << "\"index\":" << i << ","
           << "\"id\":\"" << json_escape(m.id) << "\","
           << "\"name\":\"" << json_escape(m.name) << "\","
           << "\"category\":\"" << json_escape(m.category) << "\","
           << "\"cat_label\":\"" << json_escape(m.cat_label) << "\","
           << "\"unit\":\"" << json_escape(m.unit) << "\","
           << "\"baseline_label\":\"" << json_escape(m.baseline_label) << "\","
           << "\"l01q_label\":\"" << json_escape(m.l01q_label) << "\","
           << "\"description\":\"" << json_escape(m.description) << "\","
           << "\"l01q_source\":\"" << json_escape(m.l01q_source) << "\","
           << "\"cpp_source\":\"" << json_escape(m.cpp_source) << "\","
           << "\"wasm_supported\":" << (m.wasm_supported ? "true" : "false") << ","
           << "\"audit\":{"
               << "\"instrs\":" << m.audit.instrs << ","
               << "\"regs\":" << m.audit.regs << ","
               << "\"branches\":" << m.audit.branches << ","
               << "\"idivs\":" << m.audit.idivs << ","
               << "\"magic_divs\":" << m.audit.magic_divs << ","
               << "\"selects\":" << m.audit.selects << ","
               << "\"unrolled_iters\":" << m.audit.unrolled_iters
           << "}"
           << "}";
    }
    os << "]";
    g_registry_json = os.str();
    return g_registry_json.c_str();
}

EMSCRIPTEN_KEEPALIVE
const char* bench_roofline_json() {
    if (!g_roofline_ready) {
        g_roofline = l01qbench::measure_roofline();
        g_roofline_ready = true;
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "{\"stream_triad_gbs\":" << g_roofline.stream_triad_gbs
       << ",\"peak_fma_gflops\":" << g_roofline.peak_fma_gflops << "}";
    g_roofline_json = os.str();
    return g_roofline_json.c_str();
}

EMSCRIPTEN_KEEPALIVE
const char* bench_run_json(int index, double scale) {
    const auto& reg = l01qbench::registry();
    if (index < 0 || static_cast<std::size_t>(index) >= reg.size()) {
        g_last_result_json = "{\"error\":\"index out of range\"}";
        return g_last_result_json.c_str();
    }
    if (!g_roofline_ready) {
        g_roofline = l01qbench::measure_roofline();
        g_roofline_ready = true;
    }
    const auto& m = reg[static_cast<std::size_t>(index)];
    auto r = l01qbench::run_benchmark(m.id, scale, false, &g_roofline);
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"id\":\"" << json_escape(r.id) << "\","
       << "\"ran\":" << (r.ran ? "true" : "false") << ","
       << "\"verified\":" << (r.verified ? "true" : "false") << ","
       << "\"baseline_mops\":" << r.baseline_mops << ","
       << "\"l01q_mops\":" << r.l01q_mops << ","
       << "\"baseline_ns\":" << r.baseline_ns << ","
       << "\"l01q_ns\":" << r.l01q_ns << ","
       << "\"speedup\":" << r.speedup << ","
       << "\"has_std\":" << (r.has_std ? "true" : "false") << ","
       << "\"std_label\":\"" << json_escape(r.std_label) << "\","
       << "\"std_mops\":" << r.std_mops << ","
       << "\"std_ns\":" << r.std_ns << ","
       << "\"speedup_vs_std\":" << r.speedup_vs_std << ","
       << "\"roofline_note\":\"" << json_escape(r.roofline_note) << "\","
       << "\"total_ops\":" << r.total_ops << ","
       << "\"accuracy_note\":\"" << json_escape(r.accuracy_note) << "\""
       << "}";
    g_last_result_json = os.str();
    return g_last_result_json.c_str();
}

EMSCRIPTEN_KEEPALIVE
const char* bench_inspect_json(int index) {
    const auto& reg = l01qbench::registry();
    if (index < 0 || static_cast<std::size_t>(index) >= reg.size()) {
        g_inspect_json = "{\"error\":\"index out of range\"}";
        return g_inspect_json.c_str();
    }
    std::string ir_str, cpp_str;
    inspect_kernel(reg[static_cast<std::size_t>(index)].id, ir_str, cpp_str);
    std::ostringstream os;
    os << "{\"ir\":\"" << json_escape(ir_str) << "\","
       << "\"cpp\":\"" << json_escape(cpp_str) << "\"}";
    g_inspect_json = os.str();
    return g_inspect_json.c_str();
}

} // extern "C"
