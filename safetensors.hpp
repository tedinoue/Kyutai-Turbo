#pragma once
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ptts {

enum class DType { F32, BF16, F16, I64, I32, U8, UNKNOWN };

struct TensorMeta {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t data_offset = 0; // relative to data section start
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

// Minimal, zero-dependency mmap reader for HuggingFace .safetensors files.
class SafeTensors {
public:
    SafeTensors() = default;
    ~SafeTensors() { close(); }
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;
    SafeTensors(SafeTensors&& o) noexcept { *this = std::move(o); }
    SafeTensors& operator=(SafeTensors&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_; map_ = o.map_; size_ = o.size_; data_start_ = o.data_start_;
            tensors_ = std::move(o.tensors_);
            o.fd_ = -1; o.map_ = nullptr; o.size_ = 0; o.data_start_ = 0;
        }
        return *this;
    }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("SafeTensors: cannot open " + path);
        struct stat st {};
        if (fstat(fd_, &st) != 0 || st.st_size < 8) {
            close();
            throw std::runtime_error("SafeTensors: invalid file size " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        map_ = static_cast<const uint8_t*>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            close();
            throw std::runtime_error("SafeTensors: mmap failed " + path);
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, map_, 8);
        if (8 + hdr_len > size_) {
            close();
            throw std::runtime_error("SafeTensors: corrupt header length in " + path);
        }
        data_start_ = 8 + static_cast<size_t>(hdr_len);
        std::string hdr(reinterpret_cast<const char*>(map_ + 8), hdr_len);
        parse_header(hdr);
    }

    void close() {
        if (map_) { munmap(const_cast<uint8_t*>(map_), size_); map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0; data_start_ = 0;
        tensors_.clear();
    }

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }

    const TensorMeta& meta(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("SafeTensors: missing tensor " + name);
        return it->second;
    }

    const uint8_t* raw_ptr(const std::string& name) const {
        const auto& m = meta(name);
        return map_ + data_start_ + m.data_offset;
    }

    // Convert any F32 or BF16 tensor to a host float32 vector.
    std::vector<float> read_f32(const std::string& name) const {
        const auto& m = meta(name);
        int64_t n = m.numel();
        std::vector<float> out(n);
        const uint8_t* p = raw_ptr(name);
        if (m.dtype == DType::F32) {
            std::memcpy(out.data(), p, n * sizeof(float));
        } else if (m.dtype == DType::BF16) {
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(p);
            for (int64_t i = 0; i < n; ++i) {
                uint32_t bits = static_cast<uint32_t>(bp[i]) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
        } else {
            throw std::runtime_error("SafeTensors: unsupported dtype for read_f32 on " + name);
        }
        return out;
    }

    int64_t read_i64_scalar(const std::string& name) const {
        const auto& m = meta(name);
        if (m.dtype != DType::I64 || m.numel() < 1)
            throw std::runtime_error("SafeTensors: expected I64 scalar for " + name);
        int64_t v = 0;
        std::memcpy(&v, raw_ptr(name), sizeof(int64_t));
        return v;
    }

    const std::unordered_map<std::string, TensorMeta>& all() const { return tensors_; }

private:
    int fd_ = -1;
    const uint8_t* map_ = nullptr;
    size_t size_ = 0;
    size_t data_start_ = 0;
    std::unordered_map<std::string, TensorMeta> tensors_;

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    static std::string parse_string(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON: expected '\"'");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                if (s[i] == '"' || s[i] == '\\' || s[i] == '/') out.push_back(s[i]);
                else if (s[i] == 'n') out.push_back('\n');
                else if (s[i] == 't') out.push_back('\t');
                else out.push_back(s[i]);
            } else {
                out.push_back(s[i]);
            }
            ++i;
        }
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON: unterminated string");
        ++i;
        return out;
    }

    static int64_t parse_int(const std::string& s, size_t& i) {
        skip_ws(s, i);
        size_t start = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        return std::stoll(s.substr(start, i - start));
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') { parse_string(s, i); return; }
        if (s[i] == '{') {
            int depth = 1; ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') parse_string(s, i);
                else { if (s[i] == '{') ++depth; else if (s[i] == '}') --depth; ++i; }
            }
            return;
        }
        if (s[i] == '[') {
            int depth = 1; ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') parse_string(s, i);
                else { if (s[i] == '[') ++depth; else if (s[i] == ']') --depth; ++i; }
            }
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }

    static DType parse_dtype(const std::string& d) {
        if (d == "F32") return DType::F32;
        if (d == "BF16") return DType::BF16;
        if (d == "F16") return DType::F16;
        if (d == "I64") return DType::I64;
        if (d == "I32") return DType::I32;
        if (d == "U8") return DType::U8;
        return DType::UNKNOWN;
    }

    void parse_header(const std::string& s) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("SafeTensors: bad JSON root");
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (s[i] == '}') break;
            std::string key = parse_string(s, i);
            skip_ws(s, i);
            if (s[i] != ':') throw std::runtime_error("SafeTensors: expected ':'");
            ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (s[i] != '{') throw std::runtime_error("SafeTensors: expected object");
                ++i;
                TensorMeta m;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string fk = parse_string(s, i);
                    skip_ws(s, i); ++i; // ':'
                    if (fk == "dtype") {
                        m.dtype = parse_dtype(parse_string(s, i));
                    } else if (fk == "shape") {
                        skip_ws(s, i); ++i; // '['
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            m.shape.push_back(parse_int(s, i));
                            skip_ws(s, i);
                            if (s[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws(s, i); ++i; // '['
                        int64_t a = parse_int(s, i);
                        skip_ws(s, i); if (s[i] == ',') ++i;
                        int64_t b = parse_int(s, i);
                        skip_ws(s, i); if (s[i] == ']') ++i;
                        m.data_offset = static_cast<size_t>(a);
                        m.nbytes = static_cast<size_t>(b - a);
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (s[i] == ',') ++i;
                }
                tensors_[key] = std::move(m);
            }
            skip_ws(s, i);
            if (s[i] == ',') ++i;
        }
    }
};

} // namespace ptts
