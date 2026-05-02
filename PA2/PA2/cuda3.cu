#include<bits/stdc++.h>
#include<cuda_runtime.h>
#include<cublas_v2.h>
using namespace std;

#define TILE 32

__global__ void matrixMul(float *A, float *B, float *C, int N) {
    int row = blockIdx.x * TILE + (threadIdx.x/TILE);
    int col = blockIdx.y * TILE + (threadIdx.x%TILE);
    // printf("Thread (%d, %d) in block (%d, %d) computes C[%d][%d]\n", threadIdx.x, threadIdx.y, blockIdx.x, blockIdx.y, row, col);
    float sum = 0.0f;

    if (row < N && col < N) {
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main(int argc, char *argv[]) {
    srand(0);
    int N = atoi(argv[1]);
    size_t size = N * N * sizeof(float);
    float* A = (float*)malloc(size);
    float* B = (float*)malloc(size);
    float* C = (float*)malloc(size);
    for (int i = 0; i < N * N; ++i) {
        A[i] = static_cast<float>(rand()) / RAND_MAX;
        B[i] = static_cast<float>(rand()) / RAND_MAX;
        // A[N*(i%N)+(i/N)] = static_cast<float>(rand()) / RAND_MAX;
        // B[N*(i%N)+(i/N)] = static_cast<float>(rand()) / RAND_MAX;
    }
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
    cublasHandle_t handle;
    float alpha = 1.0f, beta = 0.0f;
    cublasCreate(&handle);
        cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, N, N,
        &alpha,
        d_B, N,
        d_A, N,
        &beta,
        d_C, N
    );

    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    cublasDestroy(handle);
    for (int i = 0; i < N*N; i++){
        cout << A[i] << " ";
    }
    cout << endl;
    for (int i = 0; i < N*N; i++){
        cout << B[i] << " ";
    }
    cout << endl;
    for (int i = 0; i < N*N; i++){
        cout << C[i] << " ";
    }
    cout << endl;
}