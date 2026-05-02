#include<bits/stdc++.h>
#include<cuda_runtime.h>
using namespace std;

#define TILE 32

__global__ void matrixMul(float *A, float *B, float *C, int N) {
    int row = blockIdx.x * TILE + threadIdx.x;
    int col = blockIdx.y * TILE + threadIdx.y;
    float sum = 0.0f;

    if (row < N && col < N) {
        for (int k = 0; k < N; ++k) {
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
    }
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
    dim3 blockSize(TILE, TILE);
    dim3 gridSize((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    matrixMul<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    float diff=0;
    for (int i = 0; i < 40; i++){
        for (int j = 0; j < 40; j++){
            float sum=0;
            for (int k = 0; k < N; k++){
                sum+=A[i*N+k]*B[k*N+j];
            }
            diff+=abs(sum-C[i*N+j]);
        }
    }
    cout << diff;
    cout << endl;
}