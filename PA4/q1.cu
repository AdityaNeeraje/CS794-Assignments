#include<bits/stdc++.h>
#include<cuda_runtime.h>
using namespace std;

#define Br 32
#define Bc 32

__global__ void matrixMul(float *q, float* k, float* v, float* out, float* prev_maximum, float* prev_sum_exp, int B, int H, int N, int D){
    extern __shared__ float smem[];
    float* Qi = smem;
    float* Kj = smem + Br*D;
    float* Vj = Kj + Bc*D;
    float* S = Vj + Bc*D;
    int b = blockIdx.x;
    int h = blockIdx.y;
    int global_offset = b*(H*N*D) + h*(N*D);
    int lm_offset = b*(H*N) + h*N;
    int row = threadIdx.x;
    int Tc = (N + Bc - 1) / Bc;
    int Tr = (N + Br - 1) / Br;
    float scale = 1.0f / sqrtf(D);
    // float prev_maximum[Tr];
    // float prev_sum_exp[Tr];
    for (int i = 0; i < Tr; i++){
        prev_maximum[lm_offset + i*Br + row] = -FLT_MAX;
        prev_sum_exp[lm_offset + i*Br + row] = 0.0f;
    }
    for (int i = 0; i < Tr; i++){
        for (int k = 0; k < D; k++){
            out[global_offset + (i*Br + row)*D + k] = 0.0f;
        }
    }
    for (int j = 0; j < Tc; j++){
        for (int x = 0; x < D; x++){
            int kv_idx = global_offset + (j*Bc + row)*D + x;
            Kj[row*D + x] = (j*Bc + row < N) ? k[kv_idx] : 0.0f;
            Vj[row*D + x] = (j*Bc + row < N) ? v[kv_idx] : 0.0f;
        }
        __syncthreads();
        for (int i = 0; i < Tr; i++){
            for (int k = 0; k < D; k++){
                int q_idx = global_offset + (i*Br + row)*D + k;
                Qi[row*D + k] = (i*Br + row < N) ? q[q_idx] : 0.0f;
            }
            float maximum = prev_maximum[lm_offset + i*Br + row];
            for (int k =0; k < Bc; k++){
                float sum = 0.0f;
                for (int x = 0; x < D; x++){
                    sum += Qi[row*D + x] * Kj[k*D + x];;
                }
                S[row*Bc + k] = sum * scale;
                if (sum > maximum) maximum = sum;
            }
            float sum_exp = 0.0f;
            for (int k = 0; k < Bc; k++){
                S[row*Bc + k] = expf(S[row*Bc + k] - maximum);
                sum_exp += S[row*Bc + k];
            }
            float exp_val = expf(prev_maximum[lm_offset + i*Br + row] - maximum);
            for (int k = 0; k < D; k++){
                float sum = 0.0f;
                for (int l = 0; l < Bc; l++){
                    sum += S[row*Bc + l] * Vj[l*D + k];
                }
                out[global_offset + (i*Br + row)*D + k] = out[global_offset + (i*Br + row)*D + k]*exp_val + sum;
            }
            prev_sum_exp[lm_offset + i*Br + row] = prev_sum_exp[lm_offset + i*Br + row] * exp_val + sum_exp;
            prev_maximum[lm_offset + i*Br + row] = maximum;
        }
        __syncthreads();
    }
    for (int i = 0; i < Tr; i++){
        for (int k = 0; k < D; k++){
            int idx = global_offset + (i*Br + row)*D + k;
            out[idx] = (prev_sum_exp[lm_offset + i*Br + row] > 0) ? out[idx] / prev_sum_exp[lm_offset + i*Br + row] : 0.0f;
        }
    }
}

int main(int argc, char* argv[]){
    int B = 8;
    int NH = 16;
    int D = 64;
    dim3 grid(B, NH);
    dim3 block(Br);
    if (argc != 2){
        cout << "Usage: " << argv[0] << " <N>" << endl;
        return 1;
    }
    int N = atoi(argv[1]);
    size_t size = B * NH * N * D * sizeof(float);
    // prev_maximum = (float*)malloc(B * NH * N * sizeof(float));
    // prev_sum_exp = (float*)malloc(B * NH * N * sizeof(float));
    float *prev_maximum, *prev_sum_exp;
    cudaMalloc(&prev_maximum, B * NH * N * sizeof(float));
    cudaMalloc(&prev_sum_exp, B * NH * N * sizeof(float));
    float *q, *k, *v, *out;
    q = (float*)malloc(size);
    k = (float*)malloc(size);
    v = (float*)malloc(size);
    out = (float*)malloc(size);
    srand(0);
    for (int i = 0; i < B * NH * N * D; i++){
        q[i] = (float)rand() / RAND_MAX;
        k[i] = (float)rand() / RAND_MAX;
        v[i] = (float)rand() / RAND_MAX;
    }
    float *d_q, *d_k, *d_v, *d_out;
    cudaMalloc(&d_q, size);
    cudaMalloc(&d_k, size);
    cudaMalloc(&d_v, size);
    cudaMalloc(&d_out, size);
    cudaMemcpy(d_q, q, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v, size, cudaMemcpyHostToDevice);
    size_t shared_mem_size = (Br + 2*Bc)*D*sizeof(float) + Br*Bc*sizeof(float);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    matrixMul<<<grid, block, shared_mem_size>>>(d_q, d_k, d_v, d_out, prev_maximum, prev_sum_exp, B, NH, N, D);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "Time taken: " << milliseconds << " ms" << endl;
    cudaMemcpy(out, d_out, size, cudaMemcpyDeviceToHost);
    for (int i = 0; i < min(10, B * NH * N * D); i++){
        cout << out[i] << " ";
    }
    cout << endl;
    float* cpu_out = (float*)malloc(N*D*sizeof(float));
    float* cpu_o = (float*)malloc(N*N*sizeof(float));
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            float sum = 0.0f;
            for (int l = 0; l < D; l++){
                sum += q[i*D + l] * k[j*D + l];
            }
            cpu_o[i*N + j] = expf(sum / sqrtf(D));
        }
    }
    for (int i = 0; i < N; i++){
        float sum_exp = 0.0f;
        for (int j = 0; j < D; j++){
            cpu_out[i*D + j] = 0.0f;
        }
        for (int j = 0; j < N; j++){
            sum_exp += cpu_o[i*N + j];  
        }
        for (int j = 0; j < N; j++){
            float weight = (sum_exp > 0) ? cpu_o[i*N + j] / sum_exp : 0.0f;
            for (int k = 0; k < D; k++){
                cpu_out[i*D + k] += weight * v[j*D + k];
            }
        }
    }
    for (int i = 0; i < min(10, N*D); i++){
        cout << cpu_out[i] << " ";
    }
    cout << endl;
}
