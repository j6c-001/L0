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

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
int bench_count() {
    return static_cast<int>(l0bench::registry().size());
}

EMSCRIPTEN_KEEPALIVE
const char* bench_registry_json() {
    if (!g_registry_json.empty()) return g_registry_json.c_str();
    const auto& reg = l0bench::registry();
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
           << "\"l0_label\":\"" << json_escape(m.l0_label) << "\","
           << "\"description\":\"" << json_escape(m.description) << "\","
           << "\"l0_source\":\"" << json_escape(m.l0_source) << "\","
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
const char* bench_run_json(int index, double scale) {
    const auto& reg = l0bench::registry();
    if (index < 0 || static_cast<std::size_t>(index) >= reg.size()) {
        g_last_result_json = "{\"error\":\"index out of range\"}";
        return g_last_result_json.c_str();
    }
    const auto& m = reg[static_cast<std::size_t>(index)];
    auto r = l0bench::run_benchmark(m.id, scale, false);
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"id\":\"" << json_escape(r.id) << "\","
       << "\"ran\":" << (r.ran ? "true" : "false") << ","
       << "\"verified\":" << (r.verified ? "true" : "false") << ","
       << "\"baseline_mops\":" << r.baseline_mops << ","
       << "\"l0_mops\":" << r.l0_mops << ","
       << "\"baseline_ns\":" << r.baseline_ns << ","
       << "\"l0_ns\":" << r.l0_ns << ","
       << "\"speedup\":" << r.speedup << ","
       << "\"total_ops\":" << r.total_ops << ","
       << "\"accuracy_note\":\"" << json_escape(r.accuracy_note) << "\""
       << "}";
    g_last_result_json = os.str();
    return g_last_result_json.c_str();
}

} // extern "C"
