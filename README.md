# 5x5 Gaussian Blur

CUDA vs. CPU implementation of a 5x5 Gaussian blur used to explore optimization trade-offs. The HTML report walks through methodology, profiling results, and findings; the code and scripts here reproduce the study.

## Repository Tour
- `report/report.html` — project report; open in a browser for the narrative, figures, and tables. Supporting assets live in `report/style.css` and `report/img/`.
- `gaussian_blur_baseline.cpp` — single-threaded C++ reference blur implementation. The built binary is `gaussian_blur_baseline`.
- `gaussian_blur_cuda_v01.cu` — CUDA version analyzed in the report. The compiled binary is `gaussian_blur_cuda_v01`.
- `compile.sh` — convenience script that builds both CPU and GPU executables with `g++` and `nvcc` (requires CUDA toolkit and `g++-10`).
- `run.sh` — wrapper that runs each executable on `input/input.pgm`, writes outputs into `output/`, and captures logs. It also shows how to profile the CUDA binary with `nsys`.
- `nsys_easy` — helper shim expected by `run.sh`; fetch the script from <https://github.com/harrism/nsys_easy> if you want automated Nsight Systems runs.
- `input/` — sample source image (`input.pgm`) used for testing.
- `output/` — blurred outputs saved by the scripts (`cpp_blurred.pgm`, `cuda_blurred.pgm`).
- `*.log` — run artifacts: `gaussian_blur_baseline.log`, `gaussian_blur_cuda_v01_simple.log`, and `gaussian_blur_cuda_v01.log` capture timing/profiling output referenced in the report.

## Getting Started
1. Ensure you have a CUDA-capable GPU, the CUDA toolkit (including `nvcc`, Nsight Systems for profiling, and `g++-10`), and `make` or shell access.
2. Run `./compile.sh` to build the CPU and CUDA binaries.
3. Execute `./run.sh` to blur `input/input.pgm` with both implementations, generate logs, and (optionally) profile with `nsys_easy`.
4. Review `report/report.html` for the full analysis and interpretation.
