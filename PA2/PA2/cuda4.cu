#include<bits/stdc++.h>
#include<cuda_runtime.h>
#include<cublas_v2.h>
using namespace std;

#define TILE 32

__global__ void matrixMul(float *A, float *B, float *C, int N) {
    extern __shared__ float tile[];
    float *sA=tile;
    float *sB=tile+TILE*TILE;
    int globalRow = blockIdx.x*TILE+threadIdx.x/TILE;
    int globalCol = blockIdx.y*TILE+threadIdx.x%TILE;
    float sum=0.0f;
    int localRow=threadIdx.x/TILE;
    int localCol=threadIdx.x%TILE;
    for (int i = 0; i < (N+TILE-1)/TILE; i++){
        sA[localRow*TILE+localCol] = (globalRow<N && i*TILE+localCol<N) ? A[globalRow*N+i*TILE+localCol] : 0.0f;
        sB[localRow*TILE+localCol] = (i*TILE+localRow<N && globalCol<N) ? B[(i*TILE+localRow)*N+globalCol] : 0.0f;
        __syncthreads();
        int limit=TILE;
        for (int k = 0; k<limit; k++){
            sum+=sA[localRow*TILE+k]*sB[k*TILE+localCol];
        }
        __syncthreads();
    }
    if (globalRow<N && globalCol<N){
        C[globalRow*N+globalCol]=sum;
    }
    // int row = blockIdx.x * TILE + (threadIdx.x/TILE);
    // int col = blockIdx.y * TILE + (threadIdx.x%TILE);
    // // printf("Thread (%d, %d) in block (%d, %d) computes C[%d][%d]\n", threadIdx.x, threadIdx.y, blockIdx.x, blockIdx.y, row, col);
    // float sum = 0.0f;

    // if (row < N && col < N) {
    //     for (int k = 0; k < N; ++k) {
    //         sum += A[row * N + k] * B[k * N + col];
    //     }
    //     C[row * N + col] = sum;
    // }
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
    dim3 BlockDim(TILE*TILE);
    dim3 GridDim((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    matrixMul<<<GridDim, BlockDim, 2*TILE*TILE*sizeof(float)>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    // for (int i = 0; i < N*N; i++){
    //     cout << C[i] << " ";    
    // }
    // cout << endl;
}