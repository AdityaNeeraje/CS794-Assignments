#include <iostream>
#include<bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

#define TILE 32

// __constant__ char d_message[20];

// __global__ void welcome(char* msg) {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;
//     msg[idx] = d_message[idx];
// }

float ceildiv(int a, int b){
    return (a+b-1)/b;
}

__global__ void mat_mul(float* A, float* B, float* C, int N){
    extern __shared__ float s[];
    float* sA = s;
    float* sB = s+TILE*TILE;
    int globalRow = blockIdx.y*blockDim.y + (threadIdx.x/TILE);
    int globalCol = blockIdx.x*blockDim.x + (threadIdx.x%TILE);
    int localRow = threadIdx.x/TILE;
    int localCol = threadIdx.x%TILE;
    float sum=0.0f;
    for (int i = 0; i < (N+TILE-1)/ TILE; i++){
        sA[localRow*TILE+localCol]=(globalRow<N && i*TILE+localCol < N)?A[globalRow*N + i*TILE+localCol]:0.0f;
        sB[localRow*TILE+localCol]=(globalCol<N && i*TILE+localRow < N)?B[(i*TILE+localRow)*N + globalCol]:0.0f;        
        __syncthreads();
        for (int k = 0; k < TILE; k++){
            sum+=sA[localRow*TILE+k]*sB[k*TILE+localCol];
        }
        __syncthreads();
    }
    if (globalRow < N && globalCol < N){
        C[globalRow*N+globalCol]=sum;
    }
}

int main() {
    srand(0);
    int N=1024;
    size_t size = N*N*sizeof(float);
    float* A = (float*)malloc(size);
    float* B = (float*)malloc(size);
    float* C = (float*)malloc(size);
    for (int i = 0; i < N*N; i++){
        A[i]=static_cast<float>(rand())/RAND_MAX;
        B[i]=static_cast<float>(rand())/RAND_MAX;
    }
    float *dA, *dB, *dC;
    cudaMalloc(&dA, size);
    cudaMalloc(&dB, size);
    cudaMalloc(&dC, size);
    cudaMemcpy(dA, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size, cudaMemcpyHostToDevice);
    dim3 blockSize(TILE*TILE);
    dim3 gridSize(ceildiv(N, TILE), ceildiv(N, TILE));
    mat_mul<<<gridSize, blockSize, 2*TILE*TILE*sizeof(float)>>>(dA, dB, dC, N);
    cudaMemcpy(C, dC, size, cudaMemcpyDeviceToHost);
    float diff=0;
    for (int i = 0; i < 10; i++){
        for (int j = 0; j < 10; j++){
            float sum=0;
            for (int k = 0; k < N; k++){
                sum+=A[i*N+k]*B[k*N+j];
            }
            diff+=abs(sum-C[i*N+j]);
        }
    }
    cout << diff << "\n";
}
