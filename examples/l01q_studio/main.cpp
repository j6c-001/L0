#include "ui.h"

#include <l01q/l01q.h>
#include <l01q/runtime.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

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

// Minimal JSON string extractor for flat request objects: {"key":"value", ...}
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

std::string url_decode(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            char hex[3] = {in[i + 1], in[i + 2], 0};
            out.push_back(static_cast<char>(std::strtol(hex, nullptr, 16)));
            i += 2;
        } else if (in[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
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

struct InlineKernel {
    std::string id;
    std::string label;
    std::string rel_file;
    std::string source;
};

struct StudioServer {
    fs::path root_dir;
    bool public_mode = false;
    std::vector<InlineKernel> inline_kernels;

    bool resolve_safe_path(const std::string& rel, fs::path& out) const {
        if (rel.empty() || rel.find("..") != std::string::npos || rel[0] == '/') return false;
        std::error_code ec;
        fs::path cand = fs::weakly_canonical(root_dir / rel, ec);
        if (ec) return false;
        const std::string root_s = fs::weakly_canonical(root_dir, ec).string();
        const std::string cand_s = cand.string();
        if (cand_s.size() < root_s.size() || cand_s.compare(0, root_s.size(), root_s) != 0) return false;
        out = cand;
        return true;
    }

    void scan_inline_kernels() {
        inline_kernels.clear();
        std::error_code ec;
        if (!fs::is_directory(root_dir, ec)) return;
        for (const auto& entry : fs::recursive_directory_iterator(root_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const auto ext = entry.path().extension().string();
            if (ext != ".h" && ext != ".hpp" && ext != ".cpp") continue;
            // Skip build directories if root is repo root
            const std::string ps = entry.path().string();
            if (ps.find("/build") != std::string::npos || ps.find("/cmake-build") != std::string::npos) continue;

            std::ifstream ifs(entry.path());
            if (!ifs) continue;
            std::ostringstream ss; ss << ifs.rdbuf();
            const std::string text = ss.str();

            const std::string marker = "l01q::compile<R\"(";
            std::size_t pos = 0;
            while ((pos = text.find(marker, pos)) != std::string::npos) {
                const std::size_t start = pos + marker.size();
                const std::size_t end = text.find(")\">", start);
                if (end == std::string::npos) break;
                std::string src = text.substr(start, end - start);
                // Trim leading/trailing blank lines
                while (!src.empty() && (src.front() == '\n' || src.front() == '\r')) src.erase(src.begin());
                while (!src.empty() && (src.back() == '\n' || src.back() == '\r' || src.back() == ' ')) src.pop_back();

                // Extract fn name
                std::string fn_name = "kernel";
                if (auto fn_pos = src.find("fn "); fn_pos != std::string::npos) {
                    std::size_t ns = fn_pos + 3;
                    std::size_t ne = src.find('(', ns);
                    if (ne != std::string::npos && ne > ns) fn_name = src.substr(ns, ne - ns);
                }
                const std::string rel = fs::relative(entry.path(), root_dir, ec).string();
                const std::string id = "inline:" + rel + "#" + fn_name;
                inline_kernels.push_back({id, fn_name + "  (" + entry.path().parent_path().filename().string() + ")", rel, src});
                pos = end + 3;
            }
        }
        std::sort(inline_kernels.begin(), inline_kernels.end(),
                  [](const InlineKernel& a, const InlineKernel& b) { return a.label < b.label; });
    }

    std::string handle_tree() {
        scan_inline_kernels();
        std::vector<std::string> l01q_files;
        std::error_code ec;
        for (const auto& entry : fs::recursive_directory_iterator(root_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() != ".l01q") continue;
            const std::string ps = entry.path().string();
            if (ps.find("/build") != std::string::npos || ps.find("/cmake-build") != std::string::npos) continue;
            l01q_files.push_back(fs::relative(entry.path(), root_dir, ec).string());
        }
        std::sort(l01q_files.begin(), l01q_files.end());

        std::ostringstream out;
        out << "{\"public_mode\":" << (public_mode ? "true" : "false")
            << ",\"root\":\"" << json_escape(root_dir.string()) << "\",\"files\":[";
        for (std::size_t i = 0; i < l01q_files.size(); ++i) {
            if (i) out << ',';
            out << '\"' << json_escape(l01q_files[i]) << '\"';
        }
        out << "],\"inline\":[";
        for (std::size_t i = 0; i < inline_kernels.size(); ++i) {
            if (i) out << ',';
            out << "{\"id\":\"" << json_escape(inline_kernels[i].id)
                << "\",\"label\":\"" << json_escape(inline_kernels[i].label)
                << "\",\"file\":\"" << json_escape(inline_kernels[i].rel_file) << "\"}";
        }
        out << "]}";
        return out.str();
    }

    std::string handle_file(const std::string& path_param) const {
        if (path_param.rfind("inline:", 0) == 0) {
            for (const auto& k : inline_kernels) {
                if (k.id == path_param) {
                    return "{\"ok\":true,\"readonly\":true,\"path\":\"" + json_escape(k.id) +
                           "\",\"source\":\"" + json_escape(k.source) + "\"}";
                }
            }
            return "{\"ok\":false,\"error\":\"Inline kernel not found\"}";
        }
        fs::path full;
        if (!resolve_safe_path(path_param, full)) {
            return "{\"ok\":false,\"error\":\"Invalid or forbidden path\"}";
        }
        std::ifstream ifs(full);
        if (!ifs) return "{\"ok\":false,\"error\":\"Cannot open file\"}";
        std::ostringstream ss; ss << ifs.rdbuf();
        return "{\"ok\":true,\"readonly\":" + std::string(public_mode ? "true" : "false") +
               ",\"path\":\"" + json_escape(path_param) +
               "\",\"source\":\"" + json_escape(ss.str()) + "\"}";
    }

    std::string handle_save(std::string_view body) const {
        if (public_mode) return "{\"ok\":false,\"error\":\"Read-only in --public mode\"}";
        const std::string rel = json_get_string(body, "path");
        const std::string src = json_get_string(body, "source");
        if (rel.size() < 3 || rel.substr(rel.size() - 3) != ".l01q") {
            return "{\"ok\":false,\"error\":\"Can only save .l01q files\"}";
        }
        fs::path full;
        if (!resolve_safe_path(rel, full)) {
            return "{\"ok\":false,\"error\":\"Invalid or forbidden path\"}";
        }
        std::error_code ec;
        fs::create_directories(full.parent_path(), ec);
        std::ofstream ofs(full);
        if (!ofs) return "{\"ok\":false,\"error\":\"Failed to write file\"}";
        ofs << src;
        return "{\"ok\":true,\"path\":\"" + json_escape(rel) + "\"}";
    }

    static std::string handle_compile(std::string_view body) {
        const std::string src = json_get_string(body, "source");
        auto res = l01q::compile_runtime(src);
        if (!res) {
            std::ostringstream out;
            out << "{\"ok\":false,\"line\":" << res.error().line
                << ",\"col\":" << res.error().col
                << ",\"error\":\"" << json_escape(res.error().message) << "\"}";
            return out.str();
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
        return out.str();
    }

    static std::string handle_eval(std::string_view body) {
        const std::string src = json_get_string(body, "source");
        auto res = l01q::compile_runtime(src);
        if (!res) {
            return "{\"ok\":false,\"error\":\"" + json_escape(res.error().message) + "\"}";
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
        return out.str();
    }

    void send_response(int fd, int status, const char* content_type, std::string_view body) const {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status << (status == 200 ? " OK" : " Bad Request") << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Cache-Control: no-store\r\n"
            << "Connection: close\r\n\r\n";
        const std::string h = hdr.str();
        (void)::send(fd, h.data(), h.size(), MSG_NOSIGNAL);
        (void)::send(fd, body.data(), body.size(), MSG_NOSIGNAL);
    }

    void handle_client(int fd) {
        std::string req;
        req.reserve(4096);
        char buf[4096];
        std::size_t header_end = std::string::npos;
        std::size_t content_len = 0;
        constexpr std::size_t kMaxReqBytes = 256 * 1024;

        while (req.size() < kMaxReqBytes) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<std::size_t>(n));
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    const std::string_view hdrs(req.data(), header_end);
                    auto cl_pos = hdrs.find("Content-Length:");
                    if (cl_pos == std::string_view::npos) cl_pos = hdrs.find("content-length:");
                    if (cl_pos != std::string_view::npos) {
                        content_len = static_cast<std::size_t>(std::strtoull(hdrs.data() + cl_pos + 15, nullptr, 10));
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
        }

        if (header_end == std::string::npos) return;
        const std::size_t line_end = req.find("\r\n");
        const std::string_view req_line(req.data(), line_end);
        const std::size_t sp1 = req_line.find(' ');
        const std::size_t sp2 = req_line.find(' ', sp1 + 1);
        if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) return;

        const std::string_view method = req_line.substr(0, sp1);
        const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        const std::string_view body(req.data() + header_end + 4, req.size() - (header_end + 4));

        if (method == "GET" && (target == "/" || target == "/index.html")) {
            send_response(fd, 200, "text/html; charset=utf-8", l01q_studio::kIndexHtml);
        } else if (method == "GET" && target == "/api/tree") {
            send_response(fd, 200, "application/json", handle_tree());
        } else if (method == "GET" && target.rfind("/api/file?path=", 0) == 0) {
            const std::string p = url_decode(target.substr(15));
            send_response(fd, 200, "application/json", handle_file(p));
        } else if (method == "POST" && target == "/api/compile") {
            send_response(fd, 200, "application/json", handle_compile(body));
        } else if (method == "POST" && target == "/api/eval") {
            send_response(fd, 200, "application/json", handle_eval(body));
        } else if (method == "POST" && target == "/api/save") {
            send_response(fd, 200, "application/json", handle_save(body));
        } else {
            send_response(fd, 404, "text/plain", "Not Found");
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    StudioServer srv;
    int port = 8765;
    bool auto_open = true;
#ifdef L01Q_STUDIO_DEFAULT_ROOT
    srv.root_dir = L01Q_STUDIO_DEFAULT_ROOT;
#else
    srv.root_dir = fs::current_path();
#endif

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--root" && i + 1 < argc) srv.root_dir = argv[++i];
        else if (a == "--public") { srv.public_mode = true; auto_open = false; }
        else if (a == "--no-open") auto_open = false;
    }

    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { std::perror("socket"); return EXIT_FAILURE; }
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = srv.public_mode ? INADDR_ANY : htonl(INADDR_LOOPBACK);

    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(sfd);
        return EXIT_FAILURE;
    }
    if (::listen(sfd, 32) < 0) {
        std::perror("listen");
        ::close(sfd);
        return EXIT_FAILURE;
    }

    const std::string url = "http://127.0.0.1:" + std::to_string(port) + "/";
    std::cout << "=== L01Q Studio Web IDE ===\n"
              << "  URL  : " << url << "\n"
              << "  Root : " << srv.root_dir.string() << "\n"
              << "  Mode : " << (srv.public_mode ? "PUBLIC (read-only sandbox)" : "LOCAL (read/write)") << "\n"
              << std::flush;

    if (auto_open) {
        const std::string cmd = "xdg-open \"" + url + "\" >/dev/null 2>&1 &";
        const int rc = std::system(cmd.c_str());
        (void)rc;
    }

    for (;;) {
        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        srv.handle_client(cfd);
        ::close(cfd);
    }
    return EXIT_SUCCESS;
}
