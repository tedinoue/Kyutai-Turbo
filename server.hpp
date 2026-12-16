#pragma once
#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace ptts {

inline std::vector<float> time_stretch_wsola(const std::vector<float>& in, float speed, int sr = 24000) {
    if (in.empty() || std::fabs(speed - 1.0f) < 1e-3f) return in;
    speed = std::max(0.5f, std::min(2.0f, speed));
    const int win = (sr * 20) / 1000;      // 480 samples (20 ms @ 24 kHz)
    const int hop_s = win / 2;             // 240 samples (10 ms synthesis hop)
    const int search = hop_s / 2;          // +-120 samples (+-5 ms search)
    const int n_in = static_cast<int>(in.size());
    if (n_in < win + search + 2) return in;

    // Periodic Hann window: w[i] + w[i + hop_s] == 1.0 (exact COLA)
    std::vector<float> hann(win);
    const double two_pi = 6.28318530717958647692;
    for (int i = 0; i < win; ++i) {
        hann[i] = 0.5f * (1.0f - static_cast<float>(std::cos(two_pi * i / win)));
    }

    const int est_out = static_cast<int>(std::ceil(n_in / speed)) + win;
    std::vector<float> out(est_out, 0.0f);
    std::vector<float> wsum(est_out, 0.0f);

    int out_pos = 0;
    int prev_in = 0;
    double in_pos_d = 0.0;

    // Seed first frame directly
    for (int i = 0; i < win; ++i) {
        out[i] += in[i] * hann[i];
        wsum[i] += hann[i];
    }
    out_pos += hop_s;
    in_pos_d += hop_s * static_cast<double>(speed);

    while (true) {
        int nominal = static_cast<int>(std::llround(in_pos_d));
        if (nominal + win >= n_in) break;

        // Natural continuation of previous frame starts at prev_in + hop_s
        int ref_start = prev_in + hop_s;
        int best_in = nominal;
        if (ref_start + hop_s <= n_in) {
            int lo = std::max(0, nominal - search);
            int hi = std::min(n_in - win, nominal + search);
            double best_corr = -1e30;
            for (int cand = lo; cand <= hi; ++cand) {
                double dot = 0.0, e_cand = 1e-12;
                for (int i = 0; i < hop_s; i += 2) {
                    double r = in[ref_start + i];
                    double c = in[cand + i];
                    dot += r * c;
                    e_cand += c * c;
                }
                double score = dot / std::sqrt(e_cand);
                if (score > best_corr) {
                    best_corr = score;
                    best_in = cand;
                }
            }
        }

        if (out_pos + win > static_cast<int>(out.size())) {
            out.resize(out_pos + win + hop_s, 0.0f);
            wsum.resize(out.size(), 0.0f);
        }
        for (int i = 0; i < win; ++i) {
            out[out_pos + i] += in[best_in + i] * hann[i];
            wsum[out_pos + i] += hann[i];
        }
        prev_in = best_in;
        out_pos += hop_s;
        in_pos_d += hop_s * static_cast<double>(speed);
    }

    int final_len = std::min(static_cast<int>(out.size()), out_pos + hop_s);
    out.resize(final_len);
    for (int i = 0; i < final_len; ++i) {
        if (wsum[i] > 1e-4f) out[i] /= wsum[i];
    }
    return out;
}

inline std::vector<uint8_t> encode_wav_pcm16_bytes(const std::vector<float>& samples, int sr = 24000) {
    uint32_t data_bytes = static_cast<uint32_t>(samples.size() * 2);
    uint32_t riff_size = 36 + data_bytes;
    uint16_t audio_fmt = 1, channels = 1, bits = 16, block_align = 2;
    uint32_t fmt_size = 16, sample_rate = sr, byte_rate = sr * 2;
    std::vector<uint8_t> out(44 + data_bytes);
    uint8_t* p = out.data();
    auto w = [&](const void* src, size_t n) { std::memcpy(p, src, n); p += n; };
    w("RIFF", 4); w(&riff_size, 4); w("WAVEfmt ", 8); w(&fmt_size, 4);
    w(&audio_fmt, 2); w(&channels, 2); w(&sample_rate, 4); w(&byte_rate, 4);
    w(&block_align, 2); w(&bits, 2); w("data", 4); w(&data_bytes, 4);
    int16_t* pcm = reinterpret_cast<int16_t*>(p);
    for (size_t i = 0; i < samples.size(); ++i) {
        float s = std::max(-1.0f, std::min(1.0f, samples[i]));
        pcm[i] = static_cast<int16_t>(std::lrintf(s * 32767.0f));
    }
    return out;
}

template <typename EngineT>
class PocketHTTPServer {
public:
    PocketHTTPServer(EngineT& eng, std::string voices_dir, std::string default_voice,
                     std::string engine_tag = "kyutai-turbo", bool cuda_graphs = true)
        : eng_(eng), voices_dir_(std::move(voices_dir)), default_voice_(std::move(default_voice)),
          engine_tag_(std::move(engine_tag)), cuda_graphs_(cuda_graphs) {}

    void serve(const std::string& host, int port) {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) throw std::runtime_error("socket() failed");
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(srv);
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (::listen(srv, 64) < 0) {
            ::close(srv);
            throw std::runtime_error("listen() failed");
        }
        std::cout << "kyutai-turbo HTTP server listening on http://" << host << ":" << port
                  << " (default_voice=" << default_voice_ << ")\n" << std::flush;

        while (true) {
            int fd = ::accept(srv, nullptr, nullptr);
            if (fd < 0) continue;
            handle_client(fd);
            ::close(fd);
        }
    }

private:
    EngineT& eng_;
    std::string voices_dir_;
    std::string default_voice_;
    std::string engine_tag_;
    bool cuda_graphs_ = true;
    std::mutex mu_;

    void sync_new_voices_locked() {
        if (voices_dir_.empty() || !std::filesystem::is_directory(voices_dir_)) return;
        for (const auto& entry : std::filesystem::directory_iterator(voices_dir_)) {
            if (entry.path().extension() == ".safetensors") {
                std::string name = entry.path().stem().string();
                if (!eng_.has_voice(name)) {
                    eng_.load_voice(name, entry.path().string());
                    std::cout << "Dynamically loaded voice: " << name << "\n" << std::flush;
                }
            }
        }
    }

    static void send_all(int fd, const void* buf, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        while (len > 0) {
            ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
            if (n <= 0) break;
            p += n; len -= static_cast<size_t>(n);
        }
    }

    static void send_resp(int fd, int code, const char* status, const char* ctype,
                          const void* body, size_t len, const std::string& extra_hdr = "") {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: " << ctype << "\r\n"
            << "Content-Length: " << len << "\r\n"
            << extra_hdr
            << "Connection: close\r\n\r\n";
        std::string h = hdr.str();
        send_all(fd, h.data(), h.size());
        if (len > 0) send_all(fd, body, len);
    }

    static std::string extract_multipart_field(const std::string& body, const std::string& boundary, const std::string& name) {
        std::string needle = "name=\"" + name + "\"";
        size_t pos = body.find(needle);
        if (pos == std::string::npos) return "";
        size_t val_start = body.find("\r\n\r\n", pos);
        if (val_start == std::string::npos) return "";
        val_start += 4;
        std::string delim = "\r\n--" + boundary;
        size_t val_end = body.find(delim, val_start);
        if (val_end == std::string::npos) val_end = body.size();
        return body.substr(val_start, val_end - val_start);
    }

    static float extract_json_float(const std::string& body, const std::string& key, float fallback) {
        std::string needle = "\"" + key + "\"";
        size_t p = body.find(needle);
        if (p == std::string::npos) return fallback;
        p = body.find(':', p + needle.size());
        if (p == std::string::npos) return fallback;
        ++p;
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == '"')) ++p;
        if (p >= body.size()) return fallback;
        try {
            size_t end = 0;
            float v = std::stof(body.substr(p), &end);
            return end > 0 ? v : fallback;
        } catch (...) {
            return fallback;
        }
    }

    static float parse_float_or(const std::string& s, float fallback) {
        if (s.empty()) return fallback;
        try {
            return std::stof(s);
        } catch (...) {
            return fallback;
        }
    }

    static void append_utf8_codepoint(std::string& out, uint32_t cp) {
        // Map common typographic punctuation directly to speech-friendly ASCII
        switch (cp) {
            case 0x2014: case 0x2013: case 0x2012: case 0x2015: out += ", "; return; // em/en dash
            case 0x2018: case 0x2019: case 0x2032: out.push_back('\''); return;      // curly single quotes
            case 0x201C: case 0x201D: case 0x2033: out.push_back('"'); return;       // curly double quotes
            case 0x2026: out += "..."; return;                                       // ellipsis
            case 0x00A0: case 0x2009: case 0x202F: out.push_back(' '); return;       // non-breaking/thin space
            default: break;
        }
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(' ');
        }
    }

    static std::string sanitize_tts_text(const std::string& in) {
        std::string out;
        out.reserve(in.size());
        size_t i = 0;
        while (i < in.size()) {
            unsigned char c = static_cast<unsigned char>(in[i]);
            if (c < 0x80) {
                out.push_back(static_cast<char>(c));
                ++i;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < in.size()) {
                uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(in[i + 1]) & 0x3F);
                append_utf8_codepoint(out, cp);
                i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < in.size()) {
                uint32_t cp = ((c & 0x0F) << 12) |
                              ((static_cast<unsigned char>(in[i + 1]) & 0x3F) << 6) |
                              (static_cast<unsigned char>(in[i + 2]) & 0x3F);
                append_utf8_codepoint(out, cp);
                i += 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < in.size()) {
                // Drop 4-byte emoji / supplementary symbols rather than feeding junk to SentencePiece
                out.push_back(' ');
                i += 4;
            } else {
                ++i;
            }
        }
        return out;
    }

    static std::string extract_json_str(const std::string& body, const std::string& key) {
        std::string needle = "\"" + key + "\"";
        size_t p = body.find(needle);
        if (p == std::string::npos) return "";
        p = body.find(':', p + needle.size());
        if (p == std::string::npos) return "";
        p = body.find('"', p + 1);
        if (p == std::string::npos) return "";
        ++p;
        std::string out;
        while (p < body.size() && body[p] != '"') {
            if (body[p] == '\\' && p + 1 < body.size()) {
                ++p;
                char esc = body[p];
                if (esc == 'n') out.push_back(' ');
                else if (esc == 'r') {}
                else if (esc == 't') out.push_back(' ');
                else if (esc == 'u' && p + 4 < body.size()) {
                    std::string hex = body.substr(p + 1, 4);
                    try {
                        uint32_t cp = static_cast<uint32_t>(std::stoul(hex, nullptr, 16));
                        append_utf8_codepoint(out, cp);
                        p += 4;
                    } catch (...) {
                        out.push_back(' ');
                    }
                } else {
                    out.push_back(esc);
                }
            } else {
                out.push_back(body[p]);
            }
            ++p;
        }
        return out;
    }

    void handle_client(int fd) {
        std::string req;
        req.reserve(8192);
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;

        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    std::string hlow = req.substr(0, hdr_end);
                    for (char& c : hlow) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    size_t cl = hlow.find("content-length:");
                    if (cl != std::string::npos) {
                        content_len = std::stoull(hlow.substr(cl + 15));
                    }
                    if (hlow.find("expect: 100-continue") != std::string::npos && req.size() < hdr_end + 4 + content_len) {
                        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
                        send_all(fd, cont, std::strlen(cont));
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
        }
        if (hdr_end == std::string::npos) return;

        std::string header = req.substr(0, hdr_end);
        std::string body = req.substr(hdr_end + 4, content_len);
        std::istringstream rl(header);
        std::string method, path;
        rl >> method >> path;

        if (method == "GET" && path == "/health") {
            std::string j = "{\"status\":\"healthy\",\"engine\":\"" + engine_tag_ +
                            "\",\"cuda_graphs\":" + (cuda_graphs_ ? "true" : "false") + "}";
            send_resp(fd, 200, "OK", "application/json", j.data(), j.size());
            return;
        }
        if (method == "GET" && path == "/voices") {
            std::vector<std::string> vs;
            {
                std::lock_guard<std::mutex> lk(mu_);
                sync_new_voices_locked();
                vs = eng_.list_voices();
            }
            std::ostringstream j;
            j << "{\"local\":[";
            for (size_t i = 0; i < vs.size(); ++i) j << (i ? "," : "") << "\"" << vs[i] << "\"";
            j << "],\"default\":\"" << default_voice_ << "\"}";
            std::string s = j.str();
            send_resp(fd, 200, "OK", "application/json", s.data(), s.size());
            return;
        }
        if (method == "POST" && (path == "/tts" || path == "/v1/audio/speech")) {
            std::string text, voice;
            float temp = 0.3f;
            float speed = 1.0f;
            size_t bpos = header.find("boundary=");
            if (bpos != std::string::npos) {
                size_t bend = header.find_first_of("\r\n;", bpos + 9);
                std::string boundary = header.substr(bpos + 9, bend - (bpos + 9));
                if (!boundary.empty() && boundary.front() == '"' && boundary.back() == '"')
                    boundary = boundary.substr(1, boundary.size() - 2);
                text = extract_multipart_field(body, boundary, "text");
                voice = extract_multipart_field(body, boundary, "voice_url");
                if (voice.empty()) voice = extract_multipart_field(body, boundary, "voice");
                std::string t_str = extract_multipart_field(body, boundary, "temperature");
                if (t_str.empty()) t_str = extract_multipart_field(body, boundary, "temp");
                temp = parse_float_or(t_str, 0.3f);
                speed = parse_float_or(extract_multipart_field(body, boundary, "speed"), 1.0f);
            } else {
                text = extract_json_str(body, "text");
                if (text.empty()) text = extract_json_str(body, "input");
                voice = extract_json_str(body, "voice_url");
                if (voice.empty()) voice = extract_json_str(body, "voice");
                temp = extract_json_float(body, "temperature",
                                          extract_json_float(body, "temp", 0.3f));
                speed = extract_json_float(body, "speed", 1.0f);
            }
            temp = std::max(0.0f, std::min(1.5f, temp));
            speed = std::max(0.5f, std::min(2.0f, speed));
            text = sanitize_tts_text(text);
            if (voice.empty()) voice = default_voice_;
            if (text.empty()) {
                std::string e = "{\"error\":\"text is required\"}";
                send_resp(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                return;
            }
            auto t0 = std::chrono::steady_clock::now();
            std::vector<float> pcm;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!eng_.has_voice(voice)) sync_new_voices_locked();
                if (!eng_.has_voice(voice)) {
                    std::string e = "{\"error\":\"unknown voice: " + voice + "\"}";
                    send_resp(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                    return;
                }
                pcm = eng_.synthesize(voice, text, temp, -4.0f, 350, true, 0);
            }
            if (std::fabs(speed - 1.0f) >= 1e-3f) {
                pcm = time_stretch_wsola(pcm, speed, EngineT::SAMPLE_RATE);
            }
            auto wav = encode_wav_pcm16_bytes(pcm, EngineT::SAMPLE_RATE);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double dur = pcm.size() / 24000.0;
            std::cout << "[POST " << path << "] voice=" << voice << " temp=" << temp
                      << " speed=" << speed << " dur=" << dur
                      << "s gen=" << ms << "ms (" << (dur * 1000.0 / ms) << "x RT)\n" << std::flush;
            send_resp(fd, 200, "OK", "audio/wav", wav.data(), wav.size(),
                      "Content-Disposition: attachment; filename=generated_speech.wav\r\n");
            return;
        }
        std::string e = "{\"error\":\"not found\"}";
        send_resp(fd, 404, "Not Found", "application/json", e.data(), e.size());
    }
};

} // namespace ptts
