#include <iostream>
#include <cuda_runtime.h>
#include <chrono>
#include <bits/stdc++.h>
// #include <hip/hip_runtime.h>

using namespace std;
const int TR_BLK = 32;
const int N = (1<<9);

__host__ __device__ inline int ceil_div(int n, int d) {
    // Standard division, plus 1 if there is any remainder
    return n / d + (n % d != 0); 
}

int* mat_transpose(int* B, int N){
    int* Bt;
    cudaMalloc(&Bt, N*N*sizeof(int));
    for (int i = 0; i<N; i++)for (int j = 0; j<N; j++){
        Bt[j*N + i] = B[i*N + j];
    }
    return Bt;
}

__global__ void mat_mul_tile(int* A, int* B, int* C, int N) {
    int gl_row = blockIdx.y * blockDim.y + threadIdx.y;
    int gl_col = blockIdx.x * blockDim.x + threadIdx.x;
    int lc_row = threadIdx.y;
    int lc_col = threadIdx.x;
    C[gl_row*N + gl_col] = 0;
    __shared__ int sa[TR_BLK][TR_BLK], sb[TR_BLK][TR_BLK];
    for (int i = 0; i<ceil_div(N, TR_BLK); i++){
        sa[lc_row][lc_col] = A[gl_row*N + i*TR_BLK + lc_col];
        sb[lc_row][lc_col] = B[(i*TR_BLK + lc_row)*N + gl_col];
        __syncthreads();
        int acc = 0;
        for (int j = 0; j<TR_BLK; j++){
            acc += sa[lc_row][j]*sb[j][lc_col];
        }
        C[gl_row*N + gl_col] += acc;
        __syncthreads();
    }
}

__global__ void mat_mul_naive(int* A, int* B, int* C, int N){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    C[row*N + col] = 0;
    for (int i = 0; i<N; i++){
        C[row*N + col] += A[row*N + i] * B[i*N + col];
    }
}

__global__ void mat_mul_coalesced(int* A, int* Bt, int* C, int N){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    C[row*N + col] = 0;
    for (int i = 0; i<N; i++){
        C[row*N + col] += A[row*N + i] * Bt[col*N + i];
    }
}

// pair<int*, float> run_mat_mul(
//     int* A, int* B, int* C, int N, dim3 blks, dim3 tiles,
//     void (*mat_mul)(int*, int*, int*, int)
// ){
//     auto start = chrono::steady_clock::now();
//     hipLaunchKernelGGL(mat_mul, blks, tiles, 0, 0, A, B, C, N);

//     cudaDeviceSynchronize();

//     auto end = chrono::steady_clock::now();
//     auto duration = chrono::duration_cast<chrono::nanoseconds>(end-start);
//     int* Ch;
//     cudaMallocHost(&Ch, N*N*sizeof(int));
//     cudaMemcpy(Ch, C, N*N*sizeof(int), cudaMemcpyDeviceToHost);
//     return {Ch, duration.count()/1e9};
// }

int main() {
    int *h_A, *h_B, *h_C;

    cudaMallocHost(&h_A, N*N*sizeof(int));
    cudaMallocHost(&h_B, N*N*sizeof(int));
    cudaMallocHost(&h_C, N*N*sizeof(int));
    for (int i = 0; i<N; i++){
        for (int j = 0; j<N; j++){
            h_A[i*N + j] = 1;
            h_B[i*N + j] = 1;
            h_C[i*N + j] = 0;
        }
    }
    int* A, *B, *C;
    cudaMalloc(&A, N*N*sizeof(int));
    cudaMalloc(&B, N*N*sizeof(int));
    cudaMalloc(&C, N*N*sizeof(int));

    cudaMemcpy(A, h_A, N*N*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(B, h_B, N*N*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(C, h_C, N*N*sizeof(int), cudaMemcpyHostToDevice);

    for (int N = (1<<8); N <= (1<<9); N <<= 1){
        int blks = ceil_div(N, TR_BLK);
        dim3 num_blocks (blks, blks), tiles (TR_BLK, TR_BLK);
        auto start = chrono::steady_clock::now();

        mat_mul_tile<<<num_blocks, tiles>>> (A, B, C, N);
        cudaDeviceSynchronize();
        
        auto end = chrono::steady_clock::now();
        auto duration = chrono::duration_cast<chrono::milliseconds>(end-start);
        float dur_sec = static_cast<int>(duration.count()) / 1e3;
        int* Ch;
        // cudaMallocHost(&Ch, N*N*sizeof(int));
        // cudaMemcpy(Ch, C, N*N*sizeof(int), cudaMemcpyDeviceToHost);
        // cudaFreeHost(Ch);
        cout << dur_sec << endl;
        float tflops = (2*N*N*N) / dur_sec / 1e12;
        cout << "TFLOPS: " << tflops << endl;
    }

    cout << "Navie implementation" << endl;
    for (int N = (1<<7); N <= (1<<9); N <<= 1){
        int blks = ceil_div(N, TR_BLK);
        dim3 num_blocks (blks, blks), tiles (TR_BLK, TR_BLK);
        auto start = chrono::steady_clock::now();

        mat_mul_naive<<<num_blocks, tiles>>> (A, B, C, N);
        cudaDeviceSynchronize();
        
        auto end = chrono::steady_clock::now();
        auto duration = chrono::duration_cast<chrono::milliseconds>(end-start);
        float dur_sec = static_cast<int>(duration.count()) / 1e3;
        int* Ch;
        cudaMallocHost(&Ch, N*N*sizeof(int));
        cudaMemcpy(Ch, C, N*N*sizeof(int), cudaMemcpyDeviceToHost);

        cout << dur_sec << endl;
        float tflops = (2*N*N*N) / dur_sec / 1e12;
        cout << "TFLOPS: " << tflops << endl;
    }

    cout << "Coalesced implementation" << endl;
    for (int N = (1<<7); N <= (1<<9); N <<= 1){
        int blks = ceil_div(N, TR_BLK);
        dim3 num_blocks (blks, blks), tiles (TR_BLK, TR_BLK);
        auto start = chrono::steady_clock::now();

        mat_mul_coalesced<<<num_blocks, tiles>>> (A, B, C, N);
        cudaDeviceSynchronize();
        
        auto end = chrono::steady_clock::now();
        auto duration = chrono::duration_cast<chrono::nanoseconds>(end-start);
        float dur_sec = static_cast<int>(duration.count()) / 1e9;
        int* Ch;
        cudaMallocHost(&Ch, N*N*sizeof(int));
        cudaMemcpy(Ch, C, N*N*sizeof(int), cudaMemcpyDeviceToHost);

        cout << dur_sec << endl;
        float tflops = (2*N*N*N) / dur_sec / 1e12;
        cout << "TFLOPS: " << tflops << endl;
    }

    return 0;
}