#pragma once
// L01Q Consteval Lexer (extracted from compiler.h for modularity)

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace l01q::detail {

enum class TokKind : uint8_t {
    Eof,
    Ident,
    Int,
    Float,
    Bitfield,
    Fn,
    Let,
    Mut,
    Return,
    If,
    Else,
    Unroll,
    For,
    In,
    While,
    Break,
    True,
    False,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Colon,
    Semi,
    Comma,
    Dot,
    Arrow,
    DotDot,
    Assign,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Shl,
    Shr,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string_view text{};
    uint64_t int_val = 0;
    uint16_t line = 1;
    uint16_t col = 1;
};

struct Lexer {
    std::string_view src;
    std::size_t pos = 0;
    uint16_t line = 1;
    uint16_t col = 1;

    static constexpr bool is_alpha(char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    }
    static constexpr bool is_digit(char c) noexcept {
        return c >= '0' && c <= '9';
    }
    static constexpr bool is_alnum(char c) noexcept {
        return is_alpha(c) || is_digit(c);
    }

    constexpr void bump() noexcept {
        if (pos < src.size()) {
            if (src[pos] == '\n') {
                ++line;
                col = 1;
            } else {
                ++col;
            }
            ++pos;
        }
    }

    constexpr void skip_ws_and_comments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                bump();
            } else if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                bump(); bump();
                while (pos < src.size() && src[pos] != '\n') bump();
            } else {
                break;
            }
        }
    }

    constexpr Token next() {
        skip_ws_and_comments();
        const uint16_t tok_line = line;
        const uint16_t tok_col = col;
        if (pos >= src.size()) {
            return Token{TokKind::Eof, {}, 0, tok_line, tok_col};
        }

        const char c = src[pos];

        // Identifiers & keywords
        if (is_alpha(c)) {
            const std::size_t start = pos;
            while (pos < src.size() && is_alnum(src[pos])) bump();
            const std::string_view sv = src.substr(start, pos - start);
            if (sv == "bitfield") return {TokKind::Bitfield, sv, 0, tok_line, tok_col};
            if (sv == "fn")       return {TokKind::Fn, sv, 0, tok_line, tok_col};
            if (sv == "let")      return {TokKind::Let, sv, 0, tok_line, tok_col};
            if (sv == "mut")      return {TokKind::Mut, sv, 0, tok_line, tok_col};
            if (sv == "return")   return {TokKind::Return, sv, 0, tok_line, tok_col};
            if (sv == "if")       return {TokKind::If, sv, 0, tok_line, tok_col};
            if (sv == "else")     return {TokKind::Else, sv, 0, tok_line, tok_col};
            if (sv == "unroll")   return {TokKind::Unroll, sv, 0, tok_line, tok_col};
            if (sv == "for")      return {TokKind::For, sv, 0, tok_line, tok_col};
            if (sv == "in")       return {TokKind::In, sv, 0, tok_line, tok_col};
            if (sv == "while")    return {TokKind::While, sv, 0, tok_line, tok_col};
            if (sv == "break")    return {TokKind::Break, sv, 0, tok_line, tok_col};
            if (sv == "true")     return {TokKind::True, sv, 1, tok_line, tok_col};
            if (sv == "false")    return {TokKind::False, sv, 0, tok_line, tok_col};
            return {TokKind::Ident, sv, 0, tok_line, tok_col};
        }

        // Integer & Floating-point literals
        if (is_digit(c)) {
            const std::size_t start = pos;
            uint64_t val = 0;
            if (c == '0' && pos + 1 < src.size() && (src[pos + 1] == 'x' || src[pos + 1] == 'X')) {
                bump(); bump();
                while (pos < src.size()) {
                    const char h = src[pos];
                    if (h == '_') { bump(); continue; }
                    if (h >= '0' && h <= '9') { val = (val << 4) | static_cast<uint64_t>(h - '0'); bump(); }
                    else if (h >= 'a' && h <= 'f') { val = (val << 4) | static_cast<uint64_t>(10 + h - 'a'); bump(); }
                    else if (h >= 'A' && h <= 'F') { val = (val << 4) | static_cast<uint64_t>(10 + h - 'A'); bump(); }
                    else break;
                }
                return {TokKind::Int, src.substr(start, pos - start), val, tok_line, tok_col};
            } else if (c == '0' && pos + 1 < src.size() && (src[pos + 1] == 'b' || src[pos + 1] == 'B')) {
                bump(); bump();
                while (pos < src.size()) {
                    const char b = src[pos];
                    if (b == '_') { bump(); continue; }
                    if (b == '0' || b == '1') { val = (val << 1) | static_cast<uint64_t>(b - '0'); bump(); }
                    else break;
                }
                return {TokKind::Int, src.substr(start, pos - start), val, tok_line, tok_col};
            } else {
                while (pos < src.size()) {
                    const char d = src[pos];
                    if (d == '_') { bump(); continue; }
                    if (is_digit(d)) { val = val * 10ULL + static_cast<uint64_t>(d - '0'); bump(); }
                    else break;
                }
                const bool has_dot = (pos + 1 < src.size() && src[pos] == '.' && is_digit(src[pos + 1]));
                const bool has_exp = (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E'));
                if (has_dot || has_exp) {
                    double fval = static_cast<double>(val);
                    if (has_dot) {
                        bump();
                        double scale = 0.1;
                        while (pos < src.size()) {
                            const char d = src[pos];
                            if (d == '_') { bump(); continue; }
                            if (is_digit(d)) {
                                fval += static_cast<double>(d - '0') * scale;
                                scale *= 0.1;
                                bump();
                            } else break;
                        }
                    }
                    if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
                        bump();
                        bool neg_exp = false;
                        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) {
                            neg_exp = (src[pos] == '-');
                            bump();
                        }
                        int exp_val = 0;
                        while (pos < src.size() && is_digit(src[pos])) {
                            exp_val = exp_val * 10 + (src[pos] - '0');
                            bump();
                        }
                        double p10 = 1.0;
                        for (int k = 0; k < exp_val; ++k) p10 *= 10.0;
                        fval = neg_exp ? (fval / p10) : (fval * p10);
                    }
                    return {TokKind::Float, src.substr(start, pos - start), std::bit_cast<uint64_t>(fval), tok_line, tok_col};
                }
                return {TokKind::Int, src.substr(start, pos - start), val, tok_line, tok_col};
            }
        }

        // Two-character tokens
        if (pos + 1 < src.size()) {
            const char n = src[pos + 1];
            const std::string_view two = src.substr(pos, 2);
            if (c == '-' && n == '>') { bump(); bump(); return {TokKind::Arrow, two, 0, tok_line, tok_col}; }
            if (c == '.' && n == '.') { bump(); bump(); return {TokKind::DotDot, two, 0, tok_line, tok_col}; }
            if (c == '<' && n == '<') { bump(); bump(); return {TokKind::Shl, two, 0, tok_line, tok_col}; }
            if (c == '>' && n == '>') { bump(); bump(); return {TokKind::Shr, two, 0, tok_line, tok_col}; }
            if (c == '=' && n == '=') { bump(); bump(); return {TokKind::EqEq, two, 0, tok_line, tok_col}; }
            if (c == '!' && n == '=') { bump(); bump(); return {TokKind::BangEq, two, 0, tok_line, tok_col}; }
            if (c == '<' && n == '=') { bump(); bump(); return {TokKind::Le, two, 0, tok_line, tok_col}; }
            if (c == '>' && n == '=') { bump(); bump(); return {TokKind::Ge, two, 0, tok_line, tok_col}; }
        }

        const std::string_view one = src.substr(pos, 1);
        bump();
        switch (c) {
            case '(': return {TokKind::LParen, one, 0, tok_line, tok_col};
            case ')': return {TokKind::RParen, one, 0, tok_line, tok_col};
            case '{': return {TokKind::LBrace, one, 0, tok_line, tok_col};
            case '}': return {TokKind::RBrace, one, 0, tok_line, tok_col};
            case ':': return {TokKind::Colon, one, 0, tok_line, tok_col};
            case ';': return {TokKind::Semi, one, 0, tok_line, tok_col};
            case ',': return {TokKind::Comma, one, 0, tok_line, tok_col};
            case '.': return {TokKind::Dot, one, 0, tok_line, tok_col};
            case '=': return {TokKind::Assign, one, 0, tok_line, tok_col};
            case '+': return {TokKind::Plus, one, 0, tok_line, tok_col};
            case '-': return {TokKind::Minus, one, 0, tok_line, tok_col};
            case '*': return {TokKind::Star, one, 0, tok_line, tok_col};
            case '/': return {TokKind::Slash, one, 0, tok_line, tok_col};
            case '%': return {TokKind::Percent, one, 0, tok_line, tok_col};
            case '&': return {TokKind::Amp, one, 0, tok_line, tok_col};
            case '|': return {TokKind::Pipe, one, 0, tok_line, tok_col};
            case '^': return {TokKind::Caret, one, 0, tok_line, tok_col};
            case '~': return {TokKind::Tilde, one, 0, tok_line, tok_col};
            case '!': return {TokKind::Bang, one, 0, tok_line, tok_col};
            case '<': return {TokKind::Lt, one, 0, tok_line, tok_col};
            case '>': return {TokKind::Gt, one, 0, tok_line, tok_col};
            default:
                throw "l01q::Lexer: unexpected character in source";
        }
    }
};

} // namespace l01q::detail
