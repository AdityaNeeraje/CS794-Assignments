#include<bits/stdc++.h>
#include<cuda_runtime.h>
#include<cublas_v2.h>
using namespace std;

#define TILE 32
#define NELEM 1

__global__ void matrixMul(float *A, float *B, float *C, int N) {
    extern __shared__ float tile[];
    float *sA=tile;
    float *sB=tile+TILE*TILE*NELEM;
    int globalRow=(blockIdx.x*TILE+threadIdx.x/TILE)*NELEM;
    int globalCol=blockIdx.y*TILE+threadIdx.x%TILE;
    float sum[NELEM];
    int localRow=(threadIdx.x/TILE);
    int localCol=threadIdx.x%TILE;
    for (int i = 0; i < NELEM; i++){
        sum[i]=0.0f;
    }
    for (int i = 0; i < (N+TILE-1)/TILE; i++){
        sB[localRow*TILE+localCol]=(globalCol<N && i*TILE+localRow<N)?B[(i*TILE+localRow)*N+globalCol]:0.0f;
        for (int e = 0; e < NELEM; e++){
            sA[(localRow*NELEM+e)*TILE+localCol]=(globalRow+e<N && i*TILE+localCol<N)?A[(globalRow+e)*N+i*TILE+localCol]:0.0f;
        }
        __syncthreads();
        for (int k = 0; k < TILE; k++){
            float val1=sB[k*TILE+localCol];
            for (int e = 0; e < NELEM; e++){
                sum[e]+=val1*sA[(localRow*NELEM+e)*TILE+k];
            }
        }
        __syncthreads();
    }
    for (int e = 0; e < NELEM; e++){
        if (globalRow+e<N && globalCol<N){
            C[(globalRow+e)*N+globalCol]=sum[e];
        }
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
    dim3 BlockDim(TILE*TILE);
    dim3 GridDim((N + TILE*NELEM - 1) / (TILE*NELEM), (N + TILE - 1) / (TILE));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matrixMul<<<GridDim, BlockDim, (TILE*TILE*NELEM+TILE*TILE)*sizeof(float)>>>(d_A, d_B, d_C, N);
    // cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "Time: " << ms << " ms" << std::endl;
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    float diff=0;
    for (int i = 0; i < 10; i++){
        cout << C[i] << " ";
    }
    cout << "\n";
    for (int i = 0; i < 40; i++){
        for (int j = 0; j < 40; j++){
            float sum=0;
            for (int k = 0; k < N; k++){
                sum+=A[i*N+k]*B[k*N+j];
            }
            diff+=abs(sum-C[i*N+j]);
        }
    }
    std::cout << "Diff: " << diff << std::endl;
}