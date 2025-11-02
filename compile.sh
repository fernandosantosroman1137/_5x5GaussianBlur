#!/bin/bash

# To compile the C++ program:
g++ gaussian_blur_baseline.cpp -o gaussian_blur_baseline

# To compile the CUDA program:
nvcc -O3 -std=c++17 -ccbin g++-10 gaussian_blur_cuda_v01.cu -o gaussian_blur_cuda_v01
