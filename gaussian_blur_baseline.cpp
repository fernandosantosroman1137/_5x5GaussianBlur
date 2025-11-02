// gaussian_blur_baseline.cpp
// Baseline CPU implementation of a 5x5 Gaussian blur on an 8-bit grayscale image (PGM).
// Pure standard C++17, single-threaded. Designed to be ported to CUDA with:
//  - 2D grid/block layout
//  - dynamic shared memory tiles (+ halo) with 1-column padding to avoid bank conflicts
//  - coalesced global reads, on-chip reuse via shared memory
//  - robust error handling (cuda* calls) and kernel timing (events) in your CUDA version

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <tuple>
#include <vector>

// -------------------- Small utilities --------------------
struct ImageU8 {
    int w = 0, h = 0;
    std::vector<uint8_t> px; // row-major
};

static void fail(const std::string& msg) {
    std::cerr << "[error] " << msg << std::endl;
    std::exit(1);
}

// Read binary PGM (P5) 8-bit
static ImageU8 read_pgm(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open input file: " + path);

    std::string magic;
    f >> magic;
    if (magic != "P5") fail("unsupported PGM (need P5)");

    // Skip comments
    auto skip_comments = [&]() {
        int c = f.peek();
        while (c == '#') { std::string dummy; std::getline(f, dummy); c = f.peek(); }
    };

    skip_comments();
    int w = 0, h = 0, maxv = 0;
    f >> w; skip_comments();
    f >> h; skip_comments();
    f >> maxv;
    if (!f || w <= 0 || h <= 0 || maxv != 255) fail("malformed PGM header or maxval!=255");
    f.get(); // single whitespace after maxval

    ImageU8 img;
    img.w = w; img.h = h; img.px.resize(size_t(w) * size_t(h));
    f.read(reinterpret_cast<char*>(img.px.data()), img.px.size());
    if (!f) fail("short read on pixel data");
    return img;
}

// Write binary PGM (P5) 8-bit
static void write_pgm(const std::string& path, const ImageU8& img) {
    std::ofstream f(path, std::ios::binary);
    if (!f) fail("cannot open output file: " + path);
    f << "P5\n" << img.w << " " << img.h << "\n255\n";
    f.write(reinterpret_cast<const char*>(img.px.data()), img.px.size());
}

// Generate a deterministic synthetic image (gradient + noise), real-world enough for testing
static ImageU8 generate_synthetic(int w, int h, uint32_t seed = 42) {
    ImageU8 img; img.w = w; img.h = h; img.px.resize(size_t(w) * size_t(h));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> noise(0, 35); // mild noise

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float gx = 255.0f * x / std::max(1, w - 1);
            float gy = 255.0f * y / std::max(1, h - 1);
            int val = int(0.6f * gx + 0.4f * gy) + noise(rng);
            if (val < 0) val = 0; if (val > 255) val = 255;
            img.px[size_t(y) * size_t(w) + size_t(x)] = static_cast<uint8_t>(val);
        }
    }
    return img;
}

// -------------------- Gaussian kernel (5x5) --------------------
// Classic normalized 5x5 Gaussian with sigma ~1.0–1.2 (separable in theory; here we use full 2D).
// Integer weights that sum to 273 for exactness, then we normalize in float.
static std::vector<float> gaussian5x5() {
    // 1  4  7  4 1
    // 4 16 26 16 4
    // 7 26 41 26 7
    // 4 16 26 16 4
    // 1  4  7  4 1   (sum = 273)
    const int w[25] = {
        1,  4,  7,  4, 1,
        4, 16, 26, 16, 4,
        7, 26, 41, 26, 7,
        4, 16, 26, 16, 4,
        1,  4,  7,  4, 1
    };
    constexpr float invSum = 1.0f / 273.0f;
    std::vector<float> k(25);
    for (int i = 0; i < 25; ++i) k[i] = w[i] * invSum;
    return k;
}

// Clamp coordinates to image bounds (border handling)
static inline int clamp(int v, int lo, int hi) {
    return (v < lo) ? lo : (v > hi ? hi : v);
}

// Reference CPU convolution (single-threaded, straightforward)
static std::vector<uint8_t> convolve5x5_u8(
    const uint8_t* in, int w, int h, const float* k5x5
) {
    std::vector<uint8_t> out(size_t(w) * size_t(h));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int ky = -2; ky <= 2; ++ky) {
                for (int kx = -2; kx <= 2; ++kx) {
                    int xx = clamp(x + kx, 0, w - 1);
                    int yy = clamp(y + ky, 0, h - 1);
                    float wgt = k5x5[(ky + 2) * 5 + (kx + 2)];
                    acc += wgt * static_cast<float>(in[size_t(yy) * size_t(w) + size_t(xx)]);
                }
            }
            int iv = static_cast<int>(acc + 0.5f);
            if (iv < 0) iv = 0; if (iv > 255) iv = 255;
            out[size_t(y) * size_t(w) + size_t(x)] = static_cast<uint8_t>(iv);
        }
    }
    return out;
}

// -------------------- Main --------------------
int main(int argc, char** argv) {
    try {
        ImageU8 input;
        std::string outPath;

        if (argc >= 2) {
            std::string inPath = argv[1];
            input = read_pgm(inPath);
            outPath = (argc >= 3) ? argv[2] : "blurred.pgm";
        } else {
            // No args: make a synthetic image to keep the demo self-contained
            input = generate_synthetic(2048, 2048);
            outPath = "blurred.pgm";
            std::cout << "[info] No input provided -> generated synthetic " 
                      << input.w << "x" << input.h << " image.\n";
        }

        const auto kernel = gaussian5x5();
        std::cout << "[info] Applying 5x5 Gaussian blur to " << input.w << "x" << input.h << "...\n";

        auto t0 = std::chrono::high_resolution_clock::now();
        auto outPx = convolve5x5_u8(input.px.data(), input.w, input.h, kernel.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        ImageU8 output{input.w, input.h, std::move(outPx)};
        write_pgm(outPath, output);

        std::cout << "[ok] Wrote: " << outPath << "\n";
        std::cout << "[timing] CPU single-thread: " << ms << " ms\n";
        std::cout << "[hint] Use this as the ground-truth reference when you port to CUDA.\n";
        std::cout << "       For verification, compare CUDA output (PGM) byte-for-byte or via RMSE/PSNR.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[exception] " << e.what() << "\n";
        return 2;
    } catch (...) {
        std::cerr << "[exception] unknown error\n";
        return 3;
    }
}
