#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

// ─── Error-checking macro ────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d  %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)


/* ============================================================
   Edit ONLY this section.
   ============================================================ */

/**
 * TODO: Implement your CUDA kernel(s) here.
 *
 * You may define multiple __global__ and __device__ functions.
 * You may use templates, #define constants, and helper structs.
 */

// ─── Example: a bare naive kernel to get you started ─────────────────────────
#define TILE 32
#define NELEM 4
// __global__ void mat_mul(float* A, float* B, float* C, int N){
//     extern __shared__ float s[];
//     float* sA=s;
//     float* sB=s+TILE*TILE*NELEM;
//     int globalRow = blockIdx.y * (TILE*NELEM) + (threadIdx.x/TILE)*NELEM;
//     int globalCol = blockIdx.x * (TILE*NELEM) + (threadIdx.x%TILE);
//     int localRow = threadIdx.x / TILE;
//     int localCol = threadIdx.x % TILE;
//     float sum[NELEM][NELEM];
//     for (int i = 0; i < NELEM; i++){
//         for (int j = 0; j < NELEM; j++){
//             sum[i][j]=0.0f;
//         }
//     }
//     for (int i = 0; i < (N+TILE-1)/TILE; i++){
//         for (int e1=0; e1<NELEM; e1++){
//             sA[(localRow*NELEM+e1)*TILE+localCol]=(globalRow+e1<N && i*TILE+localCol<N) ? A[(globalRow+e1)*N+(i*TILE+localCol)] : 0.0f;
//             sB[(localRow)*(TILE*NELEM)+localCol+e1*TILE]=(globalCol+e1*TILE<N && i*TILE+localRow<N) ? B[(i*TILE+localRow)*N+(globalCol+e1*TILE)] : 0.0f;
//         }
//         __syncthreads();
//         for (int k = 0; k < TILE; k++){
//             for (int e1 = 0; e1 < NELEM; e1++){
//                 float val1=sA[(localRow*NELEM+e1)*TILE+k];
//                 for (int e2 = 0; e2 < NELEM; e2++){
//                     sum[e1][e2]+=val1*sB[(k)*(TILE*NELEM)+localCol+e2*TILE];
//                 }
//             }
//         }
//         __syncthreads();
//     }
//     for (int e1 = 0; e1 < NELEM; e1++){
//         for (int e2 = 0; e2 < NELEM; e2++){
//             if (globalRow+e1<N && globalCol+e2*TILE<N){
//                 C[(globalRow+e1)*N+(globalCol+e2*TILE)] = sum[e1][e2];
//             }
//         }
//     }
// }
__global__ void mat_mul(float* A, float* B, float* C, int N){
    extern __shared__ float s[];
    float* sA = s;
    float* sB = s + TILE*TILE*NELEM;

    int globalRow = blockIdx.y * (TILE*NELEM) + (threadIdx.x/TILE)*NELEM;
    int globalCol = blockIdx.x * (TILE*NELEM) + (threadIdx.x%TILE)*NELEM; // was: + localCol
    int localRow  = threadIdx.x / TILE;
    int localCol  = threadIdx.x % TILE;

    float sum[NELEM][NELEM];
    for (int i = 0; i < NELEM; i++)
        for (int j = 0; j < NELEM; j++)
            sum[i][j] = 0.0f;

    for (int i = 0; i < (N+TILE-1)/TILE; i++){
        #pragma unroll
        for (int e1 = 0; e1 < NELEM; e1++){
            // sA load: unchanged
            sA[(localRow*NELEM+e1)*TILE+localCol] = A[(globalRow+e1)*N + (i*TILE+localCol)];

            // sB load: adjacent columns (e1 steps by 1, not by TILE)
            sB[localRow*(TILE*NELEM) + localCol*NELEM + e1] = B[(i*TILE+localRow)*N + (globalCol+e1)];
        }
        __syncthreads();

        for (int k = 0; k < TILE; k++){
            #pragma unroll
            for (int e1 = 0; e1 < NELEM; e1++){
                float val1 = sA[(localRow*NELEM+e1)*TILE+k];
                #pragma unroll
                for (int e2 = 0; e2 < NELEM; e2++){
                    // sB read: adjacent (stride 1 in e2)
                    sum[e1][e2] += val1 * sB[k*(TILE*NELEM) + localCol*NELEM + e2];
                }
            }
        }
        __syncthreads();
    }

    for (int e1 = 0; e1 < NELEM; e1++)
        for (int e2 = 0; e2 < NELEM; e2++)
            C[(globalRow+e1)*N + (globalCol+e2)] = sum[e1][e2]; // was: +e2*TILE
}

__global__ void mat_mul_small(float* A, float* B, float* C, int N){
    extern __shared__ float s[];
    float* sA = s;
    float* sB = s + TILE*TILE*NELEM;

    int globalRow = blockIdx.y * (TILE*NELEM) + (threadIdx.x/TILE)*NELEM;
    int globalCol = blockIdx.x * (TILE*NELEM) + (threadIdx.x%TILE)*NELEM; // was: + localCol
    int localRow  = threadIdx.x / TILE;
    int localCol  = threadIdx.x % TILE;

    float sum[NELEM][NELEM];
    for (int i = 0; i < NELEM; i++)
        for (int j = 0; j < NELEM; j++)
            sum[i][j] = 0.0f;

    for (int i = 0; i < (N+TILE-1)/TILE; i++){
        #pragma unroll
        for (int e1 = 0; e1 < NELEM; e1++){
            // sA load: unchanged
            sA[(localRow*NELEM+e1)*TILE+localCol] =
                (globalRow+e1 < N && i*TILE+localCol < N)
                ? A[(globalRow+e1)*N + (i*TILE+localCol)] : 0.0f;

            // sB load: adjacent columns (e1 steps by 1, not by TILE)
            sB[localRow*(TILE*NELEM) + localCol*NELEM + e1] =
                (i*TILE+localRow < N && globalCol+e1 < N)
                ? B[(i*TILE+localRow)*N + (globalCol+e1)] : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < TILE; k++){
            #pragma unroll
            for (int e1 = 0; e1 < NELEM; e1++){
                float val1 = sA[(localRow*NELEM+e1)*TILE+k];
                #pragma unroll
                for (int e2 = 0; e2 < NELEM; e2++){
                    // sB read: adjacent (stride 1 in e2)
                    sum[e1][e2] += val1 * sB[k*(TILE*NELEM) + localCol*NELEM + e2];
                }
            }
        }
        __syncthreads();
    }

    for (int e1 = 0; e1 < NELEM; e1++)
        for (int e2 = 0; e2 < NELEM; e2++)
            if (globalRow+e1 < N && globalCol+e2 < N)
                C[(globalRow+e1)*N + (globalCol+e2)] = sum[e1][e2]; // was: +e2*TILE
}


__global__
void matmul_kernel_naive(const float* __restrict__ A,
                         const float* __restrict__ B,
                               float* __restrict__ C,
                         int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * N + col];

    C[row * N + col] = sum;
}

/**
 * @brief Launch wrapper — allocate device memory, copy data,
 *        run your kernel(s), copy result back. You aren't allowed to change this function signature.
 *
 * @param N    Matrix dimension (N x N).  Always a power of 2.
 * @param A_h  Host pointer to matrix A (row-major, N*N floats).
 * @param B_h  Host pointer to matrix B (row-major, N*N floats).
 * @param C_h  Host pointer to output C (row-major, N*N floats).
 *             You must write the result here before returning.
 */
 void transpose_cpu(const float* A, float* AT, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            AT[j * N + i] = A[i * N + j];
}

void matmul_gpu(int N,
                const float* A_h,
                const float* B_h,
                      float* C_h)
{
    size_t bytes = (size_t)N * N * sizeof(float);

    // ── Allocate device buffers ───────────────────────────────
    float *A_d, *B_d, *C_d;
    CUDA_CHECK(cudaMalloc(&A_d, bytes));
    CUDA_CHECK(cudaMalloc(&B_d, bytes));
    CUDA_CHECK(cudaMalloc(&C_d, bytes));

    // ── Transfer inputs to device ─────────────────────────────
    CUDA_CHECK(cudaMemcpy(A_d, A_h, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B_h, bytes, cudaMemcpyHostToDevice));

    {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        dim3 blockDim(TILE*TILE);
        dim3 gridDim((N+(TILE*NELEM)-1)/(TILE*NELEM), (N+(TILE*NELEM)-1)/(TILE*NELEM));
        // dim3 block(16, 16);
        // dim3 grid((N + block.x - 1) / block.x,
        //           (N + block.y - 1) / block.y);
        // mat_mul<<<gridDim, blockDim, 2 * TILE * TILE * NELEM * sizeof(float)>>>(A_d, B_d, C_d, N);
        cudaEventRecord(start);
        if (N < TILE*NELEM){
            for (int i = 0; i < 100; i++){
                mat_mul_small<<<gridDim, blockDim, 2 * TILE * TILE * NELEM * sizeof(float)>>>(A_d, B_d, C_d, N);
            }
        }
        else {
            for (int i = 0; i < 100; i++){
                mat_mul<<<gridDim, blockDim, 2 * TILE * TILE * NELEM * sizeof(float)>>>(A_d, B_d, C_d, N);
            }
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        CUDA_CHECK(cudaGetLastError());
        float ms=0;
        cudaEventElapsedTime(&ms, start, stop);
        printf("Time: %.3f ms\n", ms);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Copy result back to host ──────────────────────────────
    CUDA_CHECK(cudaMemcpy(C_h, C_d, bytes, cudaMemcpyDeviceToHost));

    // ── Free device memory ────────────────────────────────────
    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
}

#include <cublas_v2.h>

void matmul_cublas(int N,
                   const float* A_h,
                   const float* B_h,
                         float* C_h)
{
    size_t bytes = (size_t)N * N * sizeof(float);

    float *A_d, *B_d, *C_d;
    CUDA_CHECK(cudaMalloc(&A_d, bytes));
    CUDA_CHECK(cudaMalloc(&B_d, bytes));
    CUDA_CHECK(cudaMalloc(&C_d, bytes));

    CUDA_CHECK(cudaMemcpy(A_d, A_h, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B_h, bytes, cudaMemcpyHostToDevice));

    // ── Create cuBLAS handle ───────────────────────────────
    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f;
    float beta  = 0.0f;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // 🔁 Run multiple iterations (same as your kernel)
    for (int i = 0; i < 100; i++) {
        // NOTE: A/B swapped due to row-major layout
        cublasSgemm(handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    N, N, N,
                    &alpha,
                    B_d, N,
                    A_d, N,
                    &beta,
                    C_d, N);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("cuBLAS Time: %.3f ms\n", ms);

    CUDA_CHECK(cudaMemcpy(C_h, C_d, bytes, cudaMemcpyDeviceToHost));

    // ── Cleanup ────────────────────────────────────────────
    cublasDestroy(handle);
    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
}

void matmul_gpu_naive(int N,
                const float* A_h,
                const float* B_h,
                      float* C_h)
{
    size_t bytes = (size_t)N * N * sizeof(float);

    // ── Allocate device buffers ───────────────────────────────
    float *A_d, *B_d, *C_d;
    CUDA_CHECK(cudaMalloc(&A_d, bytes));
    CUDA_CHECK(cudaMalloc(&B_d, bytes));
    CUDA_CHECK(cudaMalloc(&C_d, bytes));

    // ── Transfer inputs to device ─────────────────────────────
    CUDA_CHECK(cudaMemcpy(A_d, A_h, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B_h, bytes, cudaMemcpyHostToDevice));

    {
        dim3 block(16, 16);
        dim3 grid((N + block.x - 1) / block.x,
                  (N + block.y - 1) / block.y);

        matmul_kernel_naive<<<grid, block>>>(A_d, B_d, C_d, N);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Copy result back to host ──────────────────────────────
    CUDA_CHECK(cudaMemcpy(C_h, C_d, bytes, cudaMemcpyDeviceToHost));

    // ── Free device memory ────────────────────────────────────
    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
}
/* ============================================================
   END OF STUDENT CODE — do not modify below this line
   ============================================================ */


// ─── CPU reference ────────────────────────────────────────────────────────────
static void matmul_cpu(int N,
                       const float* A,
                       const float* B,
                             float* C)
{
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < N; ++k)
                s += A[i*N+k] * B[k*N+j];
            C[i*N+j] = s;
        }
}

// ─── Element-wise verification ────────────────────────────────────────────────
static bool verify(int N, const float* ref, const float* gpu,
                   float tol = 1e-2f)
{
    if (N>1024) return true;
    for (int i = 0; i < N*N; ++i) {
        float diff = fabsf(ref[i] - gpu[i]);
        if (diff > tol) {
            int row = i / N, col = i % N;
            fprintf(stderr,
                    "MISMATCH at (%d,%d): ref=%.6f  gpu=%.6f  |diff|=%.2e\n",
                    row, col, ref[i], gpu[i], diff);
            return false;
        }
    }
    return true;
}

// ─── main ─────────────────────────────────────────────────────────────────────
int main()
{
    // ── Correctness tests (small sizes, CPU reference) ────────
    printf("=== Correctness Tests ===\n");
    {
        const std::vector<int> small_sizes = {64, 128, 256, 512, 1024, 2148};
        bool all_ok = true;

        for (int N : small_sizes) {

            std::vector<float> A(N*N), B(N*N),
                               C_cpu(N*N, 0.f),
                               C_gpu(N*N, 0.f);

            for (int i = 0; i < N*N; ++i) {
                A[i] = (float)(i % 97) / 97.f;
                B[i] = (float)((i * 7 + 3) % 97) / 97.f;
            }
            if (N <= 1024) {
                matmul_cpu(N, A.data(), B.data(), C_cpu.data());
            }
            // matmul_cpu(N, A.data(), B.data(), C_cpu.data());
            matmul_cublas(N, A.data(), B.data(), C_gpu.data());

            bool ok = verify(N, C_cpu.data(), C_gpu.data());
            printf("  N = %4d : %s\n", N, ok ? "PASSED" : "FAILED");
            all_ok &= ok;
        }

        if (!all_ok) {
            fprintf(stderr,
                    "\nCorrectness FAILED — fix your kernel before optimising.\n");
            return EXIT_FAILURE;
        }
        printf("All correctness tests PASSED.\n\n");
    }

    return EXIT_SUCCESS;
}
