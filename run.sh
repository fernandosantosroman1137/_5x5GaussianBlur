#!/bin/bash

# To run the C++ program:
./gaussian_blur_baseline ./input/input.pgm ./output/cpp_blurred.pgm > ./gaussian_blur_baseline.log;

# To run the CUDA program:
# simple log:
./nsys_easy gaussian_blur_cuda_v01 ./input/input.pgm ./output/cuda_blurred.pgm > ./gaussian_blur_cuda_v01_simple.log;
# complete log:
./nsys_easy -t cuda,nvtx,osrt -s none -c none -o nsys_blur -r cuda_gpu_sum gaussian_blur_cuda_v01 ./input/input.pgm ./output/cuda_blurred.pgm > ./gaussian_blur_cuda_v01.log;
# TODO: create a ncu wrapper for kernel metrics
# ./ncu_easy.sh ./gaussian_blur_cuda_v01 "./input/input.pgm" "./output/cuda_blurred.pgm" > "./gaussian_blur_cuda_v01_ncu.log"
