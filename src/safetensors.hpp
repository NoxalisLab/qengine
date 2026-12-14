// Minimal safetensors reader: memory-maps every shard of a checkpoint and exposes tensors by name.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <dirent.h>

namespace st {

struct Tensor {
    std::string dtype;            // "BF16", "F32", "I64", ...
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;  // points into the mapped file
    size_t nbytes = 0;
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};

// Tiny JSON scanner, enough for safetensors headers: {"name": {"dtype": "..", "shape": [..], "data_offsets": [a, b]}, ...}
class Header {
  public:
    explicit Header(const std::string& s) : s_(s) {}
    template <class F> void each(F f) {
        skip(); expect('{');
        while (true) {
            skip(); if (peek() == '}') break;
            std::string name = str(); skip(); expect(':'); skip();
            if (name == "__metadata__") { skip_value(); }
            else {
                std::string dtype; std::vector<int64_t> shape; int64_t a = 0, b = 0;
                expect('{');
                while (true) {
                    skip(); if (peek() == '}') { pos_++; break; }
                    std::string key = str(); skip(); expect(':'); skip();
                    if (key == "dtype") dtype = str();
                    else if (key == "shape") shape = ints();
                    else if (key == "data_offsets") { auto v = ints(); a = v.at(0); b = v.at(1); }
                    else skip_value();
                    skip(); if (peek() == ',') pos_++;
                }
                f(name, dtype, shape, a, b);
            }
            skip(); if (peek() == ',') pos_++;
        }
    }

  private:
    const std::string& s_;
    size_t pos_ = 0;
    char peek() const { return s_.at(pos_); }
    void skip() { while (pos_ < s_.size() && isspace((unsigned char)s_[pos_])) pos_++; }
    void expect(char c) { skip(); if (s_.at(pos_) != c) throw std::runtime_error("safetensors header parse error"); pos_++; }
    std::string str() {
        expect('"'); std::string out;
        while (s_.at(pos_) != '"') { if (s_[pos_] == '\\') pos_++; out += s_[pos_++]; }
        pos_++; return out;
    }
    std::vector<int64_t> ints() {
        expect('['); std::vector<int64_t> v;
        while (true) {
            skip(); if (peek() == ']') { pos_++; break; }
            v.push_back(strtoll(s_.c_str() + pos_, nullptr, 10));
            while (s_[pos_] == '-' || isdigit((unsigned char)s_[pos_])) pos_++;
            skip(); if (peek() == ',') pos_++;
        }
        return v;
    }
    void skip_value() {
        skip(); char c = peek();
        if (c == '"') { str(); return; }
        if (c == '{' || c == '[') {
            int depth = 0; bool in_str = false;
            for (; pos_ < s_.size(); pos_++) {
                char ch = s_[pos_];
                if (in_str) { if (ch == '\\') pos_++; else if (ch == '"') in_str = false; continue; }
                if (ch == '"') in_str = true;
                else if (ch == '{' || ch == '[') depth++;
                else if (ch == '}' || ch == ']') { if (--depth == 0) { pos_++; return; } }
            }
        }
        while (pos_ < s_.size() && s_[pos_] != ',' && s_[pos_] != '}') pos_++;
    }
};

class Checkpoint {
  public:
    explicit Checkpoint(const std::string& dir) {
        DIR* d = opendir(dir.c_str());
        if (!d) throw std::runtime_error("cannot open " + dir);
        std::vector<std::string> files;
        while (auto* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(dir + "/" + n);
        }
        closedir(d);
        for (auto& f : files) map_file(f);
    }
    ~Checkpoint() { for (auto& m : maps_) munmap(m.first, m.second); }

    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const Tensor& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    const std::map<std::string, Tensor>& all() const { return tensors_; }
    // tensors of another file replace those of the same name (QE_MTP_WEIGHTS: a retrained draft head)
    // only names under `prefix` are taken (the target's own weights can never be replaced this way)
    void overlay(const std::string& path, const std::string& prefix) { map_file(path, prefix); }

  private:
    std::map<std::string, Tensor> tensors_;
    std::vector<std::pair<void*, size_t>> maps_;

    void map_file(const std::string& path, const std::string& only = "") {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat sb; fstat(fd, &sb);
        void* base = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed " + path);
        maps_.push_back({base, (size_t)sb.st_size});
        const uint8_t* p = (const uint8_t*)base;
        uint64_t hlen; memcpy(&hlen, p, 8);
        std::string header((const char*)p + 8, hlen);
        const uint8_t* data = p + 8 + hlen;
        Header(header).each([&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                                int64_t a, int64_t b) {
            if (!only.empty() && name.compare(0, only.size(), only) != 0) throw std::runtime_error("overlay tensor outside " + only + ": " + name);
            Tensor t; t.dtype = dtype; t.shape = shape; t.data = data + a; t.nbytes = (size_t)(b - a);
            tensors_[name] = t;
        });
    }
};

}  // namespace st
