#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ptts {

// Minimal zero-dependency Unigram Viterbi tokenizer matching Kyutai's
// HuggingFace tokenizer.json (Metaspace '▁' + byte_fallback).
class UnigramTokenizer {
public:
    void load(const std::string& json_path) {
        std::ifstream f(json_path);
        if (!f) throw std::runtime_error("UnigramTokenizer: cannot open " + json_path);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string s = ss.str();

        // Locate `"vocab": [` inside `"model": { ... }`
        size_t pos = s.find("\"vocab\"");
        if (pos == std::string::npos) throw std::runtime_error("tokenizer.json: missing vocab");
        pos = s.find('[', pos);
        if (pos == std::string::npos) throw std::runtime_error("tokenizer.json: bad vocab");
        ++pos;

        vocab_.clear();
        scores_.clear();
        piece_to_id_.clear();
        max_piece_len_ = 0;

        int id = 0;
        while (pos < s.size()) {
            skip_ws(s, pos);
            if (s[pos] == ']') break;
            if (s[pos] != '[') throw std::runtime_error("tokenizer.json: expected '['");
            ++pos;
            std::string piece = parse_json_str(s, pos);
            skip_ws(s, pos);
            if (s[pos] == ',') ++pos;
            double score = parse_json_num(s, pos);
            skip_ws(s, pos);
            if (s[pos] == ']') ++pos;
            skip_ws(s, pos);
            if (s[pos] == ',') ++pos;

            vocab_.push_back(piece);
            scores_.push_back(score);
            // Skip special tokens <unk>, <s>, </s>, <pad> from normal matching
            if (id >= 4) {
                piece_to_id_[piece] = id;
                if (piece.size() > max_piece_len_) max_piece_len_ = piece.size();
            }
            // Detect byte fallback tokens <0xHH>
            if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
                int b = std::stoi(piece.substr(3, 2), nullptr, 16);
                if (b >= 0 && b < 256) byte_id_[b] = id;
            }
            ++id;
        }
    }

    // Matches Pocket TTS's english.yaml text preprocessing + Metaspace '▁' + Viterbi Unigram.
    std::vector<int32_t> encode(const std::string& raw_text) const {
        std::string text = preprocess_english(raw_text);
        // Metaspace (prepend="▁", replacement="▁", split=True):
        // Split on ASCII whitespace into words, each prefixed by UTF-8 "▁" (\xe2\x96\x81).
        const std::string SPIECE = "\xe2\x96\x81";
        std::vector<std::string> chunks;
        size_t i = 0;
        while (i < text.size()) {
            while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
            if (i >= text.size()) break;
            size_t j = i;
            while (j < text.size() && text[j] != ' ' && text[j] != '\t' && text[j] != '\n' && text[j] != '\r') ++j;
            chunks.push_back(SPIECE + text.substr(i, j - i));
            i = j;
        }

        std::vector<int32_t> out;
        for (const auto& chunk : chunks) {
            viterbi_encode(chunk, out);
        }
        return out;
    }

    size_t vocab_size() const { return vocab_.size(); }

private:
    std::vector<std::string> vocab_;
    std::vector<double> scores_;
    std::unordered_map<std::string, int> piece_to_id_;
    int byte_id_[256] = {};
    size_t max_piece_len_ = 0;

    static std::string preprocess_english(const std::string& in) {
        // Trim whitespace
        size_t a = 0, b = in.size();
        while (a < b && std::isspace(static_cast<unsigned char>(in[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(in[b - 1]))) --b;
        std::string s = in.substr(a, b - a);
        if (s.empty()) return s;

        // Replace curly apostrophes ’ (\xe2\x80\x99) and ‘ (\xe2\x80\x98) with '
        auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
            size_t p = 0;
            while ((p = str.find(from, p)) != std::string::npos) {
                str.replace(p, from.size(), to);
                p += to.size();
            }
        };
        replace_all(s, "\xe2\x80\x99", "'");
        replace_all(s, "\xe2\x80\x98", "'");

        // Capitalize first ASCII letter
        if (std::islower(static_cast<unsigned char>(s[0]))) {
            s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
        }
        // Append terminal punctuation if ending with alphanumeric
        if (std::isalnum(static_cast<unsigned char>(s.back()))) {
            s.push_back('.');
        }
        return s;
    }

    void viterbi_encode(const std::string& s, std::vector<int32_t>& out) const {
        const size_t n = s.size();
        const double NEG_INF = -1e30;
        std::vector<double> best(n + 1, NEG_INF);
        std::vector<int> prev_pos(n + 1, -1);
        std::vector<int> best_id(n + 1, -1);
        best[0] = 0.0;

        for (size_t i = 0; i < n; ++i) {
            if (best[i] <= NEG_INF * 0.5) continue;
            bool matched = false;
            size_t max_len = std::min(max_piece_len_, n - i);
            for (size_t len = 1; len <= max_len; ++len) {
                auto it = piece_to_id_.find(s.substr(i, len));
                if (it != piece_to_id_.end()) {
                    double cand = best[i] + scores_[it->second];
                    if (cand > best[i + len]) {
                        best[i + len] = cand;
                        prev_pos[i + len] = static_cast<int>(i);
                        best_id[i + len] = it->second;
                    }
                    matched = true;
                }
            }
            // Byte fallback if no piece starts at i (or as low-score fallback)
            if (!matched) {
                uint8_t byte = static_cast<uint8_t>(s[i]);
                double cand = best[i] - 100.0;
                if (cand > best[i + 1]) {
                    best[i + 1] = cand;
                    prev_pos[i + 1] = static_cast<int>(i);
                    best_id[i + 1] = byte_id_[byte];
                }
            }
        }

        std::vector<int32_t> rev;
        for (int cur = static_cast<int>(n); cur > 0; cur = prev_pos[cur]) {
            if (best_id[cur] < 0) break;
            rev.push_back(best_id[cur]);
        }
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) out.push_back(*it);
    }

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    static std::string parse_json_str(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("tokenizer JSON: expected '\"'");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                if (s[i] == '"' || s[i] == '\\' || s[i] == '/') out.push_back(s[i]);
                else if (s[i] == 'n') out.push_back('\n');
                else if (s[i] == 'r') out.push_back('\r');
                else if (s[i] == 't') out.push_back('\t');
                else if (s[i] == 'u' && i + 4 < s.size()) {
                    unsigned cp = std::stoul(s.substr(i + 1, 4), nullptr, 16);
                    i += 4;
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                } else {
                    out.push_back(s[i]);
                }
            } else {
                out.push_back(s[i]);
            }
            ++i;
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    }

    static double parse_json_num(const std::string& s, size_t& i) {
        skip_ws(s, i);
        size_t start = i;
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
               s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) ++i;
        return std::stod(s.substr(start, i - start));
    }
};

} // namespace ptts
