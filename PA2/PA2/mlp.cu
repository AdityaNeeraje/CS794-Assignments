#include<bits/stdc++.h>
#include<cuda_runtime.h>
using namespace std;

#define TILE 32
#define BATCH 32
#define NUM 4

__global__ void mat_mul(float* A, float* B, float* C, int N){
    int row=blockIdx.x*TILE+(threadIdx.x/TILE);
    int col=blockIdx.y*TILE+(threadIdx.x%TILE);
    int block=blockIdx.z; // Up to batch/num
    if (row<N && col<N){
        float sum=0.0f;
        for (int i = 0; i < N; i++){
            sum+=A[block*N*N+row*N+i]*B[i*N+col];
        }
        C[block*N*N+row*N+col]=sum;
    }
}

// __global__ void mat_mul(float *A, float *B, float *C, int N) {
//     int row = blockIdx.x*TILE + threadIdx.x/TILE;
//     int col = blockIdx.y*TILE + threadIdx.x%TILE;
//     float sum = 0.0f;

//     if (row < N && col < N) {
//         for (int k = 0; k < N; ++k) {
//             sum += A[row * N + k] * B[k * N + col];
//         }
//         C[row * N + col] = sum;
//     }
// }

__global__ void relu(float* A, float* B, int N){
    int row=blockIdx.x*blockDim.x+(threadIdx.x/TILE);
    int col=blockIdx.y*blockDim.y+(threadIdx.x%TILE);
    int block=blockIdx.z;
    if (row<N && col<N){
        B[block*N*N+row*N+col]=max(0.0f, A[block*N*N+row*N+col]);
    }
}

int main(int argc, char* argv[]){
    srand(0);
    int N = atoi(argv[1]);
    size_t size = N * N * sizeof(float);
    float* A;
    cudaMallocHost(&A, size*BATCH);
    float* B;
    cudaMallocHost(&B, size);
    float* C;
    cudaMallocHost(&C, size*BATCH);
    float* D;
    cudaMallocHost(&D, size*BATCH);
    // for (int i = 0; i < 32; i++){
    //     A[i]=(float*)malloc(size);
    // }
    for (int i = 0; i < N * N; ++i) {
        for (int j = 0; j < BATCH; j++){
            A[j*N*N+i] = static_cast<float>(rand()) / RAND_MAX;
        }
        B[i] = static_cast<float>(rand()) / RAND_MAX;
        // A[N*(i%N)+(i/N)] = static_cast<float>(rand()) / RAND_MAX;
        // B[N*(i%N)+(i/N)] = static_cast<float>(rand()) / RAND_MAX;
    }
    float *d_A, *d_B, *d_C, *d_D;
    cudaMalloc(&d_A, BATCH*size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, BATCH*size);
    cudaMalloc(&d_D, BATCH*size);
    // cudaMemcpy(d_A, A, size*BATCH, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
    dim3 blockDim(TILE*TILE);
    dim3 gridSize((N + TILE - 1)/TILE, (N+TILE-1)/TILE, BATCH/NUM);
    // mat_mul<<<gridSize, blockDim>>>(d_A, d_B, d_C, N);
    cudaStream_t streams[NUM];
    for (int i = 0; i < NUM; i++){
        cudaStreamCreate(&streams[i]);
    }
    for (int i = 0; i < NUM; i++){
        cudaMemcpyAsync(d_A+i*N*N*(BATCH/NUM), A+i*N*N*(BATCH/NUM), size*(BATCH/NUM), cudaMemcpyHostToDevice, streams[i]);
    }
    cudaDeviceSynchronize();
    for (int i = 0; i < NUM; i++){
        mat_mul<<<gridSize, blockDim, 0, streams[i]>>>(d_A+i*N*N*(BATCH/NUM), d_B, d_C+i*N*N*(BATCH/NUM), N);
        relu<<<gridSize, blockDim, 0, streams[i]>>>(d_C+i*N*N*(BATCH/NUM), d_D+i*N*N*(BATCH/NUM), N);
    }
    cudaDeviceSynchronize();
    cudaMemcpy(C, d_C, BATCH*size, cudaMemcpyDeviceToHost);
    cudaMemcpy(D, d_D, BATCH*size, cudaMemcpyDeviceToHost);
    float diff=0;
    for (int b = 0; b < BATCH; b++){
        for (int i = 0; i < 10; i++){
            for (int j = 0; j < 10; j++){
                float sum=0.0f;
                for (int k = 0; k < N; k++){
                    sum+=A[b*N*N+i*N+k]*B[k*N+j];
                }
                diff=max(diff, abs(sum-C[b*N*N+i*N+j]));
                diff=max(diff, abs(max((float)0, sum)-D[b*N*N+i*N+j]));
                // diff+=abs(max((float)0, sum)-D[b*N*N+i*N+j]);
                // cout << C[i*N+j] << " ";
            }
        }
    }
    // for (int i = 0; i < 10; i++){
    //     for (int j = 0; j < 10; j++){
    //         cout << A[i*N+j] <<" ";
    //     }
    // }
    // cout << "\n";
    // for (int i = 0; i < 10; i++){
    //     for (int j = 0; j < 10; j++){
    //         cout << B[i*N+j] <<" ";
    //     }
    // }
    // cout << "\n";
    // cout<<"Difference: "<<diff<<endl;
    // return 0;
    // dim3 blockDim2(TILE*TILE);
    // dim3 gridSize2((N + TILE - 1)/TILE, (N + TILE - 1)/TILE, (BATCH+4-1)/4);
    // relu<<<gridSize2, blockDim2>>>(d_C, d_D, N);
    // cudaMemcpy(D, d_D, BATCH*size, cudaMemcpyDeviceToHost);
    // for (int i = 0; i < 100; i++){
    //     diff+=abs(max(0.0f, C[i])-D[i]);
    // }
    cout<<"Difference after ReLU: "<<diff<<endl;
}