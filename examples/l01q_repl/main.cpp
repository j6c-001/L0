#include <l01q/l01q.h>
#include <l01q/runtime.h>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string trim(std::string_view s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string{s.substr(a, b - a)};
}

std::vector<std::string> split_ws(std::string_view s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size()) break;
        const std::size_t start = i;
        while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        out.emplace_back(s.substr(start, i - start));
    }
    return out;
}

bool parse_arg(const std::string& tok, l01q::ValueType t, uint64_t& out) {
    try {
        std::size_t pos = 0;
        if (l01q::is_float_type(t)) {
            const double v = std::stod(tok, &pos);
            if (pos != tok.size()) return false;
            out = std::bit_cast<uint64_t>(v);
            return true;
        }
        if (l01q::is_signed_type(t)) {
            const int64_t v = std::stoll(tok, &pos, 0);
            if (pos != tok.size()) return false;
            out = static_cast<uint64_t>(v);
            return true;
        }
        const uint64_t v = std::stoull(tok, &pos, 0);
        if (pos != tok.size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

void print_result(const l01q::RuntimeResult& res) {
    if (res.aborted_step_limit) {
        std::cout << "error: aborted (exceeded step limit)\n";
        return;
    }
    if (res.ret_count == 3) {
        std::cout << "=> (" << std::setprecision(12)
                  << res.as_f64(0) << ", " << res.as_f64(1) << ", " << res.as_f64(2) << ")\n";
    } else if (res.ret_count == 2) {
        std::cout << "=> (" << std::setprecision(12)
                  << res.as_f64(0) << ", " << res.as_f64(1) << ")\n";
    } else if (l01q::is_float_type(res.ret_type)) {
        std::cout << "=> " << std::setprecision(12) << res.as_f64() << "\n";
    } else if (l01q::is_signed_type(res.ret_type)) {
        std::cout << "=> " << res.as_i64() << "\n";
    } else {
        std::cout << "=> " << res.as_u64()
                  << " (0x" << std::hex << res.as_u64() << std::dec << ")\n";
    }
}

void print_audit(const l01q::RuntimeProgram& prog) {
    const auto rep = prog.audit();
    std::cout << "audit [" << prog.name() << "]: "
              << "instrs=" << rep.instrs
              << ", regs=" << rep.regs
              << ", branches=" << rep.branches
              << ", idivs=" << rep.idivs
              << ", magic_divs=" << rep.magic_divs
              << ", selects=" << rep.selects
              << ", const_folds=" << rep.const_folds
              << ", unrolled_iters=" << rep.unrolled_iters;
    if (prog.ir.has_fallback) {
        std::cout << ", fallback_pc=" << prog.ir.fallback_pc;
    }
    std::cout << "\n";
}

void print_help() {
    std::cout
        << "L01Q Interactive REPL\n"
        << "  Define a kernel : type/paste `bitfield ...` / `fn name(...) -> type { ... }`\n"
        << "  Quick eval      : type an expression, e.g. `fast_exp(0.5) * 100.0`\n"
        << "  Call shorthand  : `name(arg1, arg2)`\n"
        << "Commands:\n"
        << "  :run [fn] <args...>   Run active (or named) kernel\n"
        << "  :trace [fn] <args...> Run with step-by-step IR register trace\n"
        << "  :ir [fn]              Dump compiled IR\n"
        << "  :audit [fn]           Show static audit report\n"
        << "  :cpp [fn] [out.cpp]   Emit standalone C++23 (or save to file)\n"
        << "  :load <file.l01q>       Load & compile an L01Q file (searches ./ and kernels/)\n"
        << "  :examples             List bundled example kernels available to :load\n"
        << "  :reload               Re-load last file\n"
        << "  :list                 List compiled kernels in session\n"
        << "  :use <fn>             Switch active kernel\n"
        << "  :help                 Show this help\n"
        << "  :quit / :q            Exit\n"
        << "\nTry pasting:\n"
        << "  fn spread_bps(bid: u64, ask: u64) -> u64 {\n"
        << "      let diff = if ask >= bid { ask - bid } else { 0 };\n"
        << "      return (diff * 10_000) / 100;\n"
        << "  }\n"
        << "Then run: spread_bps(100, 102)  or  :cpp\n";
}

struct Session {
    std::map<std::string, l01q::RuntimeProgram> progs;
    std::string active;
    std::string last_file;

    const l01q::RuntimeProgram* get(const std::string& name = {}) const {
        const std::string& key = name.empty() ? active : name;
        auto it = progs.find(key);
        return (it != progs.end()) ? &it->second : nullptr;
    }

    bool compile_and_store(std::string_view src) {
        auto res = l01q::compile_runtime(src);
        if (!res) {
            std::cout << "compile error (L" << res.error().line << ":" << res.error().col
                      << "): " << res.error().message << "\n";
            return false;
        }
        std::string name{res->name()};
        progs[name] = *res;
        active = name;
        std::cout << "compiled `fn " << name << "(";
        for (std::size_t i = 0; i < res->ir.param_count; ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << res->ir.param_names[i].view() << ": " << l01q::type_name(res->ir.param_types[i]);
        }
        std::cout << ") -> " << l01q::type_name(res->ir.ret_type) << "` "
                  << "[" << res->ir.inst_count << " insts, " << res->ir.reg_count << " regs]\n";
        return true;
    }

    void run_prog(const l01q::RuntimeProgram& prog, const std::vector<std::string>& raw_args, bool trace) const {
        if (raw_args.size() != prog.param_count()) {
            std::cout << "error: `" << prog.name() << "` expects " << prog.param_count()
                      << " arg(s), got " << raw_args.size() << "\n";
            return;
        }
        std::vector<uint64_t> packed(raw_args.size());
        for (std::size_t i = 0; i < raw_args.size(); ++i) {
            if (l01q::is_handle_type(prog.ir.param_types[i])) {
                std::cout << "error: handle parameter `" << prog.ir.param_names[i].view()
                          << "` (" << l01q::type_name(prog.ir.param_types[i])
                          << ") is not supported in interactive mode\n";
                return;
            }
            if (!parse_arg(raw_args[i], prog.ir.param_types[i], packed[i])) {
                std::cout << "error: could not parse arg " << i << " (`" << raw_args[i]
                          << "`) as " << l01q::type_name(prog.ir.param_types[i]) << "\n";
                return;
            }
        }
        const auto res = prog.eval(packed, trace ? &std::cout : nullptr);
        print_result(res);
    }
};

bool try_shorthand_call(Session& sess, const std::string& line) {
    const auto lp = line.find('(');
    const auto rp = line.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp < lp) return false;
    const std::string fn = trim(std::string_view{line}.substr(0, lp));
    const auto* prog = sess.get(fn);
    if (!prog) return false;
    if (!trim(std::string_view{line}.substr(rp + 1)).empty()) return false;

    std::vector<std::string> args;
    const std::string inner = trim(std::string_view{line}.substr(lp + 1, rp - lp - 1));
    if (!inner.empty()) {
        std::size_t start = 0;
        while (start <= inner.size()) {
            const auto comma = inner.find(',', start);
            const std::string piece = trim(
                comma == std::string::npos ? std::string_view{inner}.substr(start)
                                           : std::string_view{inner}.substr(start, comma - start));
            if (!piece.empty()) args.push_back(piece);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    sess.run_prog(*prog, args, false);
    return true;
}

std::filesystem::path exe_dir(const char* argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !self.empty()) return self.parent_path();
    if (argv0 && *argv0) {
        fs::path p = fs::weakly_canonical(argv0, ec);
        if (!ec && !p.empty()) return p.parent_path();
    }
    return fs::current_path(ec);
}

std::vector<std::filesystem::path> kernel_search_dirs(const std::filesystem::path& bin_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    std::error_code ec;
    const fs::path cwd_kernels = fs::current_path(ec) / "kernels";
    if (!ec) dirs.push_back(cwd_kernels);
    if (!bin_dir.empty()) dirs.push_back(bin_dir / "kernels");
#ifdef L01Q_REPL_SOURCE_KERNELS_DIR
    dirs.emplace_back(L01Q_REPL_SOURCE_KERNELS_DIR);
#endif
    return dirs;
}

std::filesystem::path resolve_kernel_path(const std::string& raw, const std::filesystem::path& bin_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto check = [&](const fs::path& p) -> bool {
        return fs::is_regular_file(p, ec) && !ec;
    };

    const fs::path direct(raw);
    if (check(direct)) return direct;
    if (direct.extension() != ".l01q") {
        fs::path with_ext = direct;
        with_ext += ".l01q";
        if (check(with_ext)) return with_ext;
    }

    for (const auto& dir : kernel_search_dirs(bin_dir)) {
        const fs::path candidate = dir / raw;
        if (check(candidate)) return candidate;
        if (candidate.extension() != ".l01q") {
            fs::path with_ext = candidate;
            with_ext += ".l01q";
            if (check(with_ext)) return with_ext;
        }
    }
    return {};
}

void print_examples(const std::filesystem::path& bin_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto& dir : kernel_search_dirs(bin_dir)) {
        if (!fs::is_directory(dir, ec) || ec) continue;
        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".l01q") {
                files.push_back(entry.path().filename().string());
            }
        }
        if (!files.empty()) {
            std::sort(files.begin(), files.end());
            std::cout << "Example kernels in " << dir.string() << ":\n";
            for (const auto& f : files) {
                std::cout << "  " << f << "   (load with: :load " << f << ")\n";
            }
            return;
        }
    }
    std::cout << "(no example .l01q kernels found)\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto bin_dir = exe_dir(argc > 0 ? argv[0] : nullptr);
    Session sess;
    std::cout << "L01Q Interactive REPL (type :help for commands, :examples for bundled kernels, :quit to exit)\n";

    std::string buffer;
    int brace_depth = 0;
    bool in_multiline = false;
    bool saw_fn = false;

    std::string line;
    while (true) {
        std::cout << (in_multiline ? "... " : "l0> ") << std::flush;
        if (!std::getline(std::cin, line)) {
            std::cout << "\n";
            break;
        }

        const std::string t = trim(line);
        if (!in_multiline && t.empty()) continue;

        if (!in_multiline && t[0] == ':') {
            auto toks = split_ws(t);
            const std::string& cmd = toks[0];

            if (cmd == ":quit" || cmd == ":q" || cmd == ":exit") {
                break;
            } else if (cmd == ":help" || cmd == ":h") {
                print_help();
            } else if (cmd == ":list") {
                if (sess.progs.empty()) {
                    std::cout << "(no kernels loaded)\n";
                } else {
                    for (const auto& [name, p] : sess.progs) {
                        std::cout << (name == sess.active ? "* " : "  ")
                                  << name << " (" << p.ir.inst_count << " insts)\n";
                    }
                }
            } else if (cmd == ":use") {
                if (toks.size() < 2) {
                    std::cout << "usage: :use <fn_name>\n";
                } else if (!sess.get(toks[1])) {
                    std::cout << "error: unknown kernel `" << toks[1] << "`\n";
                } else {
                    sess.active = toks[1];
                    std::cout << "active kernel: " << sess.active << "\n";
                }
            } else if (cmd == ":examples") {
                print_examples(bin_dir);
            } else if (cmd == ":load" || cmd == ":reload") {
                std::string path;
                if (cmd == ":load") {
                    if (toks.size() < 2) {
                        std::cout << "usage: :load <file.l01q>\n";
                        print_examples(bin_dir);
                        continue;
                    }
                    const auto resolved = resolve_kernel_path(toks[1], bin_dir);
                    if (resolved.empty()) {
                        std::cout << "error: could not open `" << toks[1] << "`\n";
                        continue;
                    }
                    path = resolved.string();
                } else {
                    if (sess.last_file.empty()) {
                        std::cout << "error: no previous file to reload\n";
                        continue;
                    }
                    path = sess.last_file;
                }
                std::ifstream ifs(path);
                if (!ifs) {
                    std::cout << "error: could not open `" << path << "`\n";
                    continue;
                }
                std::ostringstream ss;
                ss << ifs.rdbuf();
                sess.last_file = path;
                std::cout << "loaded " << path << "\n";
                sess.compile_and_store(ss.str());
            } else if (cmd == ":ir" || cmd == ":audit") {
                const std::string target = toks.size() >= 2 ? toks[1] : "";
                const auto* prog = sess.get(target);
                if (!prog) {
                    std::cout << "error: no active kernel (define one or :load a file)\n";
                } else if (cmd == ":ir") {
                    prog->dump_ir(std::cout);
                } else {
                    print_audit(*prog);
                }
            } else if (cmd == ":cpp") {
                std::string target;
                std::string out_file;
                if (toks.size() == 2) {
                    if (sess.get(toks[1])) target = toks[1];
                    else out_file = toks[1];
                } else if (toks.size() >= 3) {
                    target = toks[1];
                    out_file = toks[2];
                }
                const auto* prog = sess.get(target);
                if (!prog) {
                    std::cout << "error: no active kernel\n";
                } else if (out_file.empty()) {
                    prog->emit_cpp(&std::cout);
                } else {
                    std::ofstream ofs(out_file);
                    if (!ofs) {
                        std::cout << "error: could not write `" << out_file << "`\n";
                    } else {
                        prog->emit_cpp(&ofs);
                        std::cout << "wrote C++23 for `" << prog->name() << "` to " << out_file << "\n";
                    }
                }
            } else if (cmd == ":run" || cmd == ":trace") {
                const bool do_trace = (cmd == ":trace");
                std::string target;
                std::size_t arg_start = 1;
                if (toks.size() >= 2 && sess.get(toks[1])) {
                    target = toks[1];
                    arg_start = 2;
                }
                const auto* prog = sess.get(target);
                if (!prog) {
                    std::cout << "error: no active kernel\n";
                } else {
                    std::vector<std::string> args(toks.begin() + static_cast<std::ptrdiff_t>(arg_start), toks.end());
                    sess.run_prog(*prog, args, do_trace);
                }
            } else {
                std::cout << "unknown command `" << cmd << "` (type :help)\n";
            }
            continue;
        }

        // Check shorthand call `fn_name(a, b)` when not in multi-line definition
        if (!in_multiline && try_shorthand_call(sess, t)) {
            continue;
        }

        // Detect start of a kernel / bitfield definition
        const bool starts_def = (t.rfind("fn ", 0) == 0 || t.rfind("bitfield ", 0) == 0);
        if (!in_multiline && !starts_def && t.find('{') == std::string::npos) {
            // Single-line expression quick eval: infer result type from the IR instruction defining ret_reg
            std::string expr_src = "fn _expr() -> u64 { return " + t + "; }";
            auto r_expr = l01q::compile_runtime(expr_src);
            if (r_expr) {
                l01q::ValueType inferred = l01q::ValueType::U64;
                for (std::size_t pc = 0; pc < r_expr->ir.inst_count; ++pc) {
                    const auto& ins = r_expr->ir.insts[pc];
                    if (ins.op != l01q::Op::Ret && ins.op != l01q::Op::Nop && ins.dst == r_expr->ir.ret_reg) {
                        inferred = ins.type;
                    }
                }
                auto res = r_expr->eval({});
                res.ret_type = inferred;
                print_result(res);
                continue;
            }
            std::cout << "error: " << r_expr.error().message << "\n";
            continue;
        }

        // Accumulate multi-line definition until braces balance and a `fn` has been closed
        in_multiline = true;
        if (t.rfind("fn ", 0) == 0 || t.find(" fn ") != std::string::npos) saw_fn = true;
        buffer += line;
        buffer += '\n';

        bool in_line_comment = false;
        for (std::size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '/' && i + 1 < line.size() && line[i + 1] == '/') {
                in_line_comment = true;
                break;
            }
            if (!in_line_comment) {
                if (line[i] == '{') ++brace_depth;
                else if (line[i] == '}') --brace_depth;
            }
        }

        if (brace_depth <= 0 && saw_fn && buffer.find('{') != std::string::npos) {
            sess.compile_and_store(buffer);
            buffer.clear();
            brace_depth = 0;
            in_multiline = false;
            saw_fn = false;
        } else if (brace_depth < 0) {
            std::cout << "error: unmatched '}'\n";
            buffer.clear();
            brace_depth = 0;
            in_multiline = false;
            saw_fn = false;
        }
    }

    return 0;
}
