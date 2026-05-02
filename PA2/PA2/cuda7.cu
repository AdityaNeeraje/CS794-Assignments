#include<bits/stdc++.h>
#include<cuda_runtime.h>
using namespace std;

#define TILE 32
#define NELEM 4

__global__ void mat_mul(float* A, float* B, float* C, int N){
    extern __shared__ float s[];
    float* sA=s;
    float* sB=s+TILE*TILE*NELEM;
    int globalRow = blockIdx.y * (TILE*NELEM) + (threadIdx.x/TILE)*NELEM;
    int globalCol = blockIdx.x * (TILE*NELEM) + (threadIdx.x%TILE);
    int localRow = threadIdx.x / TILE;
    int localCol = threadIdx.x % TILE;
    float sum[NELEM][NELEM];
    for (int i = 0; i < NELEM; i++){
        for (int j = 0; j < NELEM; j++){
            sum[i][j]=0.0f;
        }
    }
    for (int i = 0; i < (N+TILE-1)/TILE; i++){
        for (int e1=0; e1<NELEM; e1++){
            sA[(localRow*NELEM+e1)*TILE+localCol]=(globalRow+e1<N && i*TILE+localCol<N) ? A[(globalRow+e1)*N+(i*TILE+localCol)] : 0.0f;
            sB[(localRow)*(TILE*NELEM)+localCol+e1*TILE]=(globalCol+e1*TILE<N && i*TILE+localRow<N) ? B[(i*TILE+localRow)*N+(globalCol+e1*TILE)] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < TILE; k++){
            for (int e1 = 0; e1 < NELEM; e1++){
                float val1=sA[(localRow*NELEM+e1)*TILE+k];
                for (int e2 = 0; e2 < NELEM; e2++){
                    sum[e1][e2]+=val1*sB[(k)*(TILE*NELEM)+localCol+e2*TILE];
                }
            }
        }
        __syncthreads();
    }
    for (int e1 = 0; e1 < NELEM; e1++){
        for (int e2 = 0; e2 < NELEM; e2++){
            if (globalRow+e1<N && globalCol+e2*TILE<N){
                C[(globalRow+e1)*N+(globalCol+e2*TILE)] = sum[e1][e2];
            }
        }
    }
}

int main(int argc, char* argv[]){
    srand(0);
    int N = atoi(argv[1]);
    size_t size = N * N * sizeof(float);
    float* A;
    cudaMallocHost(&A, size);
    float* B;
    cudaMallocHost(&B, size);
    float* C;
    cudaMallocHost(&C, size);
    for (int i = 0; i < N * N; ++i) {
        A[i]=(float)(rand()%100)/100.0f;
        B[i]=(float)(rand()%100)/100.0f;
    }
    float* d_A;
    cudaMalloc(&d_A, size);
    float* d_B;
    cudaMalloc(&d_B, size);
    float* d_C;
    cudaMalloc(&d_C, size);
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
    dim3 blockDim(TILE*TILE);
    dim3 gridDim((N+(TILE*NELEM)-1)/(TILE*NELEM), (N+(TILE*NELEM)-1)/(TILE*NELEM));
    mat_mul<<<gridDim, blockDim, 2*TILE*TILE*NELEM*sizeof(float)>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    float diff=0.0f;
    for (int i = 0; i < 100; i++){
        for (int j = 0; j < 100; j++){
            float sum=0.0f;
            for (int k = 0; k < N; k++){
                sum+=A[i*N+k]*B[k*N+j];
            }
            // diff+=abs(sum-C[i*N+j]);
            diff=max(diff, abs(sum-C[i*N+j]));
        }
    }
    cout << diff << "\n";
}