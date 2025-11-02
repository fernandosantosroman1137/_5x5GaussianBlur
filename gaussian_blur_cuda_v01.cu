// chrono necessary
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
// tuple necessary?
#include <tuple>
#include <vector>
// the new one
#include <cuda_runtime.h>
#include <algorithm>

// -------------------- Small utilities --------------------

// To avoid passing the kernel (weights) as a pointer parameter
__constant__ float K5x5[25];

struct ImageU8
{
    int w = 0, h = 0;
    std::vector<uint8_t> px; // row-major
};

static void fail(const std::string &msg)
{
    std::cerr << "[error] " << msg << std::endl;
    std::exit(1);
}

// Read binary PGM (P5) 8-bit
static ImageU8 read_pgm(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        fail("cannot open input file: " + path);

    std::string magic;
    f >> magic;
    if (magic != "P5")
        fail("unsupported PGM (need P5)");

    // Skip comments
    auto skip_comments = [&]()
    {
        int c = f.peek();
        while (c == '#')
        {
            std::string dummy;
            std::getline(f, dummy);
            c = f.peek();
        }
    };

    skip_comments();
    int w = 0, h = 0, maxv = 0;
    f >> w;
    skip_comments();
    f >> h;
    skip_comments();
    f >> maxv;
    if (!f || w <= 0 || h <= 0 || maxv != 255)
        fail("malformed PGM header or maxval!=255");
    f.get(); // single whitespace after maxval

    ImageU8 img;
    img.w = w;
    img.h = h;
    img.px.resize(size_t(w) * size_t(h));
    f.read(reinterpret_cast<char *>(img.px.data()), img.px.size());
    if (!f)
        fail("short read on pixel data");
    return img;
}

// Write binary PGM (P5) 8-bit
static void write_pgm(const std::string &path, const ImageU8 &img)
{
    std::ofstream f(path, std::ios::binary);
    if (!f)
        fail("cannot open output file: " + path);
    f << "P5\n"
      << img.w << " " << img.h << "\n255\n";
    f.write(reinterpret_cast<const char *>(img.px.data()), img.px.size());
}

// Generate a deterministic synthetic image (gradient + noise), real-world enough for testing
static ImageU8 generate_synthetic(int w, int h, uint32_t seed = 42)
{
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.px.resize(size_t(w) * size_t(h));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> noise(0, 35); // mild noise

    for (int y = 0; y < h; ++y)
    {
        for (int x = 0; x < w; ++x)
        {
            float gx = 255.0f * x / std::max(1, w - 1);
            float gy = 255.0f * y / std::max(1, h - 1);
            int val = int(0.6f * gx + 0.4f * gy) + noise(rng);
            if (val < 0)
                val = 0;
            if (val > 255)
                val = 255;
            img.px[size_t(y) * size_t(w) + size_t(x)] = static_cast<uint8_t>(val);
        }
    }
    return img;
}

// -------------------- Gaussian kernel (5x5) --------------------
// Classic normalized 5x5 Gaussian with sigma ~1.0–1.2 (separable in theory; here we use full 2D).
// Integer weights that sum to 273 for exactness, then we normalize in float.
static std::vector<float> gaussian5x5()
{
    // 1  4  7  4 1
    // 4 16 26 16 4
    // 7 26 41 26 7
    // 4 16 26 16 4
    // 1  4  7  4 1   (sum = 273)
    const int w[25] = {
        1, 4, 7, 4, 1,
        4, 16, 26, 16, 4,
        7, 26, 41, 26, 7,
        4, 16, 26, 16, 4,
        1, 4, 7, 4, 1};
    constexpr float invSum = 1.0f / 273.0f;
    std::vector<float> k(25);
    for (int i = 0; i < 25; ++i)
        k[i] = w[i] * invSum;
    return k;
}

// d_clamp coordinates to image bounds (border handling)
__device__ __forceinline__ int d_clamp(int v, int lo, int hi)
{
    return (v < lo) ? lo : (v > hi ? hi : v);
}

// It is not a CPU function any more
// 5x5 Gaussian blur kernel (each thread computes one output pixel)
__global__ void convolve5x5_u8(
    const uint8_t *__restrict__ in, uint8_t *__restrict__ out, int w, int h)
{
    /*
    One approach had been:
        int index_x = blockIdx.x * blockDim.x + threadIdx.x;
        int index_y = blockIdx.y * blockDim.y + threadIdx.y;
        int stride_x = blockDim.x * gridDim.x;
        int stride_y = blockDim.y * gridDim.y;
        for (int y = index_y; y < h; y += stride_y)
        {
            for (int x = index_x; x < w; x += stride_x)
            {
                float acc = 0.0f;
                for (int ky = -2; ky <= 2; ++ky)
                {
            ....
    But, since each thread handles exactly one (x, y) pixel it is not necessary.
    Besides, grid-stride loops are a common best practice for flexibility
    */
    /*  // Shared-memory tile (clue):
        // (By+4) × (Bx+4+1)  -> +1 padding column avoids bank conflicts.
        // Uncomment if you implement the tiled path.
        extern __shared__ uint8_t tile[];
        const int Bx = blockDim.x, By = blockDim.y;
        const int pitch = Bx + 4 + 1;   // = blockDim.x + 5
        // Suggested shared indices for this thread’s output pixel:
        const int sx = threadIdx.x + 2;
        const int sy = threadIdx.y + 2;
    */
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return; // bounds guard
    float acc = 0.0f;
    for (int ky = -2; ky <= 2; ++ky)
    {
        for (int kx = -2; kx <= 2; ++kx)
        {
            int xx = d_clamp(x + kx, 0, w - 1);
            int yy = d_clamp(y + ky, 0, h - 1);
            float wgt = K5x5[(ky + 2) * 5 + (kx + 2)];
            acc += wgt * (float)(in[yy * w + xx]);
        }
    }
    // avoiding size_t on device
    int iv = (int)(acc + 0.5f);
    if (iv < 0)
        iv = 0;
    if (iv > 255)
        iv = 255;
    out[y * w + x] = (uint8_t)(iv);
}

// Robust CUDA error checking
// *it looks weird but it avoids attaching to the wrong if
#define CUDA_CHECK(stmt)                                                         \
    do                                                                           \
    {                                                                            \
        cudaError_t _err = (stmt);                                               \
        if (_err != cudaSuccess)                                                 \
        {                                                                        \
            std::cerr << "[cuda] " #stmt " failed: "                             \
                      << cudaGetErrorString(_err) << " (" << int(_err) << ")\n"; \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// -------------------- Main --------------------
int main(int argc, char **argv)
{
    try
    {
        ImageU8 input;
        ImageU8 output;
        std::string outPath;

        uint8_t *inPx = nullptr;
        uint8_t *outPx = nullptr;

        if (argc >= 2)
        {
            std::string inPath = argv[1];
            input = read_pgm(inPath);
            outPath = (argc >= 3) ? argv[2] : "blurred.pgm";
        }
        else
        {
            // No args: make a synthetic image to keep the demo self-contained
            input = generate_synthetic(2048, 2048);
            outPath = "blurred.pgm";
            std::cout << "[info] No input provided -> generated synthetic "
                      << input.w << "x" << input.h << " image.\n";
        }

        const auto kernel = gaussian5x5();
        std::cout << "[info] Applying 5x5 Gaussian blur to " << input.w << "x" << input.h << "...\n";

        // Preparing host output before using "output.px.data()"
        // This change replaces the previous line:
        // > ImageU8 output{input.w, input.h, std::move(outPx)}; (before, it was located below)
        output.w = input.w;
        output.h = input.h;
        output.px.resize(size_t(output.w) * size_t(output.h));

        // now time is measured through events
        // auto t0 = std::chrono::high_resolution_clock::now();

        const size_t npx = size_t(input.w) * size_t(input.h);

        CUDA_CHECK(cudaMalloc(&inPx, npx * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&outPx, npx * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(inPx, input.px.data(), npx * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyToSymbol(K5x5, kernel.data(), 25 * sizeof(float)));

        // 2D Launch
        dim3 block(16, 16);                           // 256 threads per block
        dim3 grid((input.w + block.x - 1) / block.x,  // ceil(w/16)
                  (input.h + block.y - 1) / block.y); // ceil(h/16)

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        /**
         * An interesting exercise would be to change (16, 16):
         *  - into 32×8
         *  - into 32×16
         * and then to profile the outcome
         */
        // <> TODO: the exercise

        CUDA_CHECK(cudaEventRecord(start));
        // Launch the CUDA kernel (replaces the previous CPU reference implementation)
        convolve5x5_u8<<<grid, block>>>(inPx, outPx, input.w, input.h);
        // Clue: enable a shared-memory tiled kernel (halo + padding to avoid bank conflicts).
        /*
            size_t smem_bytes = size_t(block.y + 4) * size_t(block.x + 4 + 1) * sizeof(uint8_t);
            // Then launch with dynamic shared memory:
            convolve5x5_u8<<<grid, block, smem_bytes>>>(inPx, outPx, input.w, input.h);
        */
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));

        CUDA_CHECK(cudaEventSynchronize(stop));
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

        CUDA_CHECK(cudaMemcpy(output.px.data(), outPx, npx * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        // Free device memory
        CUDA_CHECK(cudaFree(inPx));
        CUDA_CHECK(cudaFree(outPx));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        // now time is measured through events
        // auto t1 = std::chrono::high_resolution_clock::now();
        // double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        write_pgm(outPath, output);

        std::cout << "[ok] Wrote: " << outPath << "\n";
        std::cout << "5x5 Gaussian blur completed in " << milliseconds << " ms\n";

        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "[exception] " << e.what() << "\n";
        return 2;
    }
    catch (...)
    {
        std::cerr << "[exception] unknown error\n";
        return 3;
    }
}
