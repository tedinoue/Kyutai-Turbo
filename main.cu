#include "engine.cuh"
#include "server.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

static std::vector<float> read_bin_f32(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + p);
    size_t sz = f.tellg();
    f.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

static std::vector<int32_t> read_bin_i32(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + p);
    size_t sz = f.tellg();
    f.seekg(0);
    std::vector<int32_t> v(sz / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage:\n"
                  << "  kyutai_turbo --parity <model.safetensors> <tokenizer.json> <voice.safetensors> <ref_dir>\n"
                  << "  kyutai_turbo --synth  <model.safetensors> <tokenizer.json> <voice.safetensors> <text> <out.wav>\n"
                  << "  kyutai_turbo --serve  <model.safetensors> <tokenizer.json> <voices_dir> [host] [port] [default_voice]\n";
        return 2;
    }
    std::string mode = argv[1];
    std::string model_path = argv[2];
    std::string tok_path = argv[3];
    std::string voice_path = argv[4];

    auto t0 = std::chrono::steady_clock::now();
    ptts::PocketTTSEngine eng;
    eng.load(model_path, tok_path);
    if (mode == "--serve") {
        std::string voices_dir = voice_path;
        for (const auto& entry : std::filesystem::directory_iterator(voices_dir)) {
            if (entry.path().extension() == ".safetensors") {
                std::string name = entry.path().stem().string();
                eng.load_voice(name, entry.path().string());
                std::cout << "Loaded voice: " << name << "\n";
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "Engine ready in " << load_ms << " ms\n";
        std::string host = (argc > 5) ? argv[5] : "0.0.0.0";
        int port = (argc > 6) ? std::stoi(argv[6]) : 8002;
        std::string def_v = (argc > 7) ? argv[7] : (eng.list_voices().empty() ? "" : eng.list_voices().front());
        // Warm up CUDA graphs once before serving
        (void)eng.synthesize(def_v, "Ready.", 0.3f, -4.0f, 32, true, 1);
        ptts::PocketHTTPServer<ptts::PocketTTSEngine> srv(eng, voices_dir, def_v, "kyutai-turbo", true);
        srv.serve(host, port);
        return 0;
    }
    eng.load_voice("v", voice_path);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::cout << std::fixed << std::setprecision(2)
              << "Loaded model + voice in " << load_ms << " ms | VRAM used ~"
              << (total_b - free_b) / (1024.0 * 1024.0) << " MiB\n";

    if (mode == "--parity") {
        std::string ref_dir = argv[5];
        auto tokens = read_bin_i32(ref_dir + "/tokens.bin");
        auto noises = read_bin_f32(ref_dir + "/noises.bin");
        auto ref_lat = read_bin_f32(ref_dir + "/latents.bin");
        auto ref_wav = read_bin_f32(ref_dir + "/wav.bin");
        int n_steps = static_cast<int>(noises.size() / 32);

        std::vector<float> got_lat, got_wav;
        // Warmup + timed run
        eng.run_parity("v", tokens, noises, n_steps, got_lat, got_wav);
        auto p0 = std::chrono::steady_clock::now();
        eng.run_parity("v", tokens, noises, n_steps, got_lat, got_wav);
        auto p1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

        double max_lat = 0, sum_lat = 0;
        for (size_t i = 0; i < ref_lat.size(); ++i) {
            double d = std::fabs(got_lat[i] - ref_lat[i]);
            max_lat = std::max(max_lat, d);
            sum_lat += d;
        }
        double max_wav = 0, sum_wav = 0;
        for (size_t i = 0; i < ref_wav.size(); ++i) {
            double d = std::fabs(got_wav[i] - ref_wav[i]);
            max_wav = std::max(max_wav, d);
            sum_wav += d;
        }
        std::cout << "Parity (" << n_steps << " frames = " << n_steps * 0.08 << "s audio) in "
                  << ms << " ms (" << (n_steps * 80.0 / ms) << "x real-time)\n";
        std::cout << std::setprecision(6)
                  << "  latents: max_abs_err=" << max_lat << "  mean_abs_err=" << sum_lat / ref_lat.size() << "\n"
                  << "  wav:     max_abs_err=" << max_wav << "  mean_abs_err=" << sum_wav / ref_wav.size() << "\n";
        for (int f = 0; f < n_steps; ++f) {
            double fl = 0, fw = 0;
            for (int i = 0; i < 32; ++i) fl = std::max(fl, double(std::fabs(got_lat[f*32+i] - ref_lat[f*32+i])));
            for (int i = 0; i < 1920; ++i) fw = std::max(fw, double(std::fabs(got_wav[f*1920+i] - ref_wav[f*1920+i])));
            std::cout << "    frame " << f << ": lat_max=" << fl << "  wav_max=" << fw << "\n";
        }
        return 0;
    }

    if (mode == "--synth") {
        std::string text = argv[5];
        std::string out_wav = argv[6];
        // Warmup
        auto w0 = eng.synthesize("v", text, 0.3f, -4.0f, 350, true, 42);
        auto s0 = std::chrono::steady_clock::now();
        auto wav = eng.synthesize("v", text, 0.3f, -4.0f, 350, true, 42);
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        double dur_s = wav.size() / 24000.0;
        ptts::write_wav_pcm16(out_wav, wav, 24000);
        std::cout << "Synthesized " << dur_s << "s audio in " << ms << " ms ("
                  << (dur_s * 1000.0 / ms) << "x real-time, RTF=" << (ms / (dur_s * 1000.0))
                  << ") -> " << out_wav << "\n";
        return 0;
    }
    return 1;
}
