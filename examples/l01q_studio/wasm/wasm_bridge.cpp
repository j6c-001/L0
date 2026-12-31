// L01Q Studio WebAssembly Bridge — compiles with Emscripten (em++ -O3 -std=c++23)
// Exposes two pure in-memory C functions to JavaScript:
//   const char* l01q_compile(const char* src);
//   const char* l01q_eval(const char* req_json);

#include <l01q/runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_WASM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_WASM_EXPORT extern "C"
#endif

namespace {

std::string g_result_buf;

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string json_get_string(std::string_view body, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string_view::npos) return {};
    p = body.find(':', p + pat.size());
    if (p == std::string_view::npos) return {};
    p = body.find('"', p + 1);
    if (p == std::string_view::npos) return {};
    ++p;
    std::string out;
    while (p < body.size()) {
        char c = body[p++];
        if (c == '"') break;
        if (c == '\\' && p < body.size()) {
            char e = body[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                default:   out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::vector<double> json_get_double_array(std::string_view body, std::string_view key) {
    std::vector<double> vals;
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string_view::npos) return vals;
    p = body.find('[', p + pat.size());
    if (p == std::string_view::npos) return vals;
    std::size_t e = body.find(']', p + 1);
    if (e == std::string_view::npos) return vals;
    std::string_view arr = body.substr(p + 1, e - p - 1);
    std::size_t i = 0;
    while (i < arr.size()) {
        while (i < arr.size() && (arr[i] == ' ' || arr[i] == ',' || arr[i] == '\t' || arr[i] == '\n')) ++i;
        if (i >= arr.size()) break;
        std::size_t j = i;
        while (j < arr.size() && arr[j] != ',' && arr[j] != ' ' && arr[j] != '\t') ++j;
        try { vals.push_back(std::stod(std::string(arr.substr(i, j - i)))); }
        catch (...) { vals.push_back(0.0); }
        i = j;
    }
    return vals;
}

int json_get_int(std::string_view body, std::string_view key, int def = 0) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string_view::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string_view::npos) return def;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    try { return std::stoi(std::string(body.substr(p, 16))); }
    catch (...) { return def; }
}

double json_get_double(std::string_view body, std::string_view key, double def = 0.0) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string_view::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string_view::npos) return def;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    try { return std::stod(std::string(body.substr(p, 24))); }
    catch (...) { return def; }
}

bool json_get_bool(std::string_view body, std::string_view key, bool def = false) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t p = body.find(pat);
    if (p == std::string_view::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string_view::npos) return def;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (body.substr(p, 4) == "true") return true;
    if (body.substr(p, 5) == "false") return false;
    return def;
}

const char* value_type_str(l01q::ValueType t) noexcept {
    switch (t) {
        case l01q::ValueType::U64:    return "u64";
        case l01q::ValueType::I64:    return "i64";
        case l01q::ValueType::F64:    return "f64";
        case l01q::ValueType::Bool:   return "bool";
        case l01q::ValueType::InRec:  return "in_rec";
        case l01q::ValueType::OutRec: return "out_rec";
        default:                    return "u64";
    }
}

} // namespace

L01Q_WASM_EXPORT const char* l01q_compile(const char* src_cstr) {
    const std::string_view src = src_cstr ? std::string_view(src_cstr) : std::string_view{};
    auto res = l01q::compile_runtime(src);
    if (!res) {
        std::ostringstream out;
        out << "{\"ok\":false,\"line\":" << res.error().line
            << ",\"col\":" << res.error().col
            << ",\"error\":\"" << json_escape(res.error().message) << "\"}";
        g_result_buf = out.str();
        return g_result_buf.c_str();
    }
    const auto& prog = *res;
    const auto rep = prog.audit();
    const std::string cpp = prog.emit_cpp();
    std::ostringstream ir_ss;
    prog.dump_ir(ir_ss);

    std::ostringstream out;
    out << "{\"ok\":true,\"fn_name\":\"" << json_escape(prog.name())
        << "\",\"ret_type\":\"" << value_type_str(prog.ir.ret_type)
        << "\",\"ret_count\":" << static_cast<int>(prog.ir.ret_count)
        << ",\"params\":[";
    for (std::size_t i = 0; i < prog.ir.param_count; ++i) {
        if (i) out << ',';
        out << "{\"name\":\"" << json_escape(prog.ir.param_names[i].view())
            << "\",\"type\":\"" << value_type_str(prog.ir.param_types[i]) << "\"}";
    }
    const bool simd_ok = (rep.branches == 0 && rep.idivs == 0);
    out << "],\"audit\":{\"instrs\":" << rep.instrs
        << ",\"regs\":" << rep.regs
        << ",\"branches\":" << rep.branches
        << ",\"idivs\":" << rep.idivs
        << ",\"simd_ok\":" << (simd_ok ? "true" : "false")
        << "},\"cpp\":\"" << json_escape(cpp)
        << "\",\"ir\":\"" << json_escape(ir_ss.str()) << "\"}";
    g_result_buf = out.str();
    return g_result_buf.c_str();
}

L01Q_WASM_EXPORT const char* l01q_eval(const char* req_cstr) {
    const std::string_view body = req_cstr ? std::string_view(req_cstr) : std::string_view{};
    const std::string src = json_get_string(body, "source");
    auto res = l01q::compile_runtime(src);
    if (!res) {
        g_result_buf = "{\"ok\":false,\"error\":\"" + json_escape(res.error().message) + "\"}";
        return g_result_buf.c_str();
    }
    const auto& prog = *res;
    const auto dargs = json_get_double_array(body, "args");
    const bool want_trace = json_get_bool(body, "trace", false);
    const int plot_param = json_get_int(body, "plot_param", -1);
    const double plot_min = json_get_double(body, "plot_min", 0.0);
    const double plot_max = json_get_double(body, "plot_max", 1.0);

    auto pack_args = [&](const std::vector<double>& dv) {
        std::vector<uint64_t> packed(prog.ir.param_count, 0ULL);
        for (std::size_t i = 0; i < prog.ir.param_count; ++i) {
            const double v = (i < dv.size()) ? dv[i] : 0.0;
            if (prog.ir.param_types[i] == l01q::ValueType::F64) {
                packed[i] = std::bit_cast<uint64_t>(v);
            } else if (prog.ir.param_types[i] == l01q::ValueType::I64) {
                packed[i] = static_cast<uint64_t>(static_cast<int64_t>(v));
            } else {
                packed[i] = static_cast<uint64_t>(std::max(0.0, v));
            }
        }
        return packed;
    };

    const auto packed = pack_args(dargs);
    std::ostringstream trace_ss;
    const auto ev = prog.eval(packed, want_trace ? &trace_ss : nullptr, 50'000);

    std::ostringstream out;
    out << "{\"ok\":true,\"aborted\":" << (ev.aborted_step_limit ? "true" : "false") << ",\"values\":[";
    for (uint8_t i = 0; i < ev.ret_count; ++i) {
        if (i) out << ',';
        if (ev.ret_type == l01q::ValueType::F64) {
            double v = ev.as_f64(i);
            if (!std::isfinite(v)) v = 0.0;
            out << v;
        } else if (ev.ret_type == l01q::ValueType::I64) {
            out << static_cast<int64_t>(ev.vals[i]);
        } else {
            out << ev.vals[i];
        }
    }
    out << "]";
    if (want_trace) {
        out << ",\"trace\":\"" << json_escape(trace_ss.str()) << "\"";
    }
    if (plot_param >= 0 && static_cast<std::size_t>(plot_param) < prog.ir.param_count) {
        constexpr int kSamples = 96;
        out << ",\"plot\":[";
        std::vector<double> sweep = dargs;
        if (sweep.size() < prog.ir.param_count) sweep.resize(prog.ir.param_count, 0.0);
        for (int s = 0; s < kSamples; ++s) {
            const double u = static_cast<double>(s) / static_cast<double>(kSamples - 1);
            sweep[static_cast<std::size_t>(plot_param)] = plot_min + u * (plot_max - plot_min);
            const auto p = pack_args(sweep);
            const auto r = prog.eval(p, nullptr, 10'000);
            double y = (r.ret_type == l01q::ValueType::F64) ? r.as_f64(0) : static_cast<double>(r.vals[0]);
            if (!std::isfinite(y)) y = 0.0;
            if (s) out << ',';
            out << y;
        }
        out << "]";
    }
    out << "}";
    g_result_buf = out.str();
    return g_result_buf.c_str();
}
