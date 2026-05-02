#include<bits/stdc++.h>
#include<cuda_runtime.h>
using namespace std;

#define TILE 32

__global__ void mat_mul(float* A, float* B, float* C, float* bias, int N, int M, int K, bool transposeA=false, bool transposeB=false, bool use_bias=true){
    int row=blockIdx.x*TILE+(threadIdx.x/TILE);
    int col=blockIdx.y*TILE+(threadIdx.x%TILE);
    if (row<N && col<K){
        float sum=0.0f;
        for (int i = 0; i < M; i++){
            sum+=A[transposeA?i*N+row:row*M+i]*B[transposeB?col*M+i:i*K+col];
        }
        C[row*K+col]=sum+ (use_bias ? bias[col] : 0.0f);
    }
}

__global__ void relu(float* A, float* B, int N, int M){
    int row=blockIdx.x*TILE+(threadIdx.x/TILE);
    int col=blockIdx.y*TILE+(threadIdx.x%TILE);
    if (row<N && col<M){
        B[row*M+col]=max(0.0f, A[row*M+col]);
    }
}

__global__ void final_layer_backward(float* z, float* y, float* dz, int N, int M){
    int row=blockIdx.x*TILE+(threadIdx.x/TILE);
    int col=blockIdx.y*TILE+(threadIdx.x%TILE);
    if (row<N && col<M){
        dz[row*M+col]=2.0f*(z[row*M+col]-y[row*M+col])/(N*M);
    }
}

__global__ void bias_backward(float* dz, float* bias_grad, int N, int M){
    int col=blockIdx.x*TILE+(threadIdx.x%TILE);
    if (col<M){
        float sum=0.0f;
        for (int i = 0; i < N; i++){
            sum+=dz[i*M+col];
        }
        bias_grad[col]=sum;
    }
}

__global__ void relu_backward(float* da, float* z, float* dz, int N, int M){
    int row=blockIdx.x*TILE+(threadIdx.x/TILE);
    int col=blockIdx.y*TILE+(threadIdx.x%TILE);
    if (row<N && col<M){
        dz[row*M+col]=z[row*M+col]>0?da[row*M+col]:0.0f;
    }
}

class Layer {
    public:
    float* weights;
    float* bias;
    float* weights_grad;
    float* bias_grad;
    float* z;
    float* a;
    int batch_size;
    int in_dimension;
    int out_dimension;
    Layer(int batch_size, int In_dimension, int Out_dimension, bool is_last_layer=false){
        this->in_dimension=In_dimension;
        this->out_dimension=Out_dimension;
        this->batch_size=batch_size;
        cudaMalloc(&weights, In_dimension*Out_dimension*sizeof(float));
        cudaMalloc(&bias, Out_dimension*sizeof(float));
        cudaMalloc(&weights_grad, In_dimension*Out_dimension*sizeof(float));
        cudaMalloc(&bias_grad, Out_dimension*sizeof(float));
        cudaMalloc(&z, batch_size*Out_dimension*sizeof(float));
        // cudaMalloc(&dz, batch_size*Out_dimension*sizeof(float));
        if (!is_last_layer){
            cudaMalloc(&a, batch_size*Out_dimension*sizeof(float));
            // cudaMalloc(&da, batch_size*Out_dimension*sizeof(float));
        }
    }
    void forward(float* input, int batch_size, int In_dimension, int Out_dimension, bool is_last_layer=false){
        dim3 blockDim(TILE*TILE);
        dim3 gridSize((batch_size + TILE - 1)/TILE, (Out_dimension + TILE - 1)/TILE);
        mat_mul<<<gridSize, blockDim>>>(input, weights, z, bias, batch_size, In_dimension, Out_dimension);
        if (!is_last_layer){
            relu<<<gridSize, blockDim>>>(z, a, batch_size, Out_dimension);
        }
    }

    void backward_A(float* dz, float* W, int batch_size, int in_dimension, int out_dimension){
        dim3 blockDim(TILE*TILE);
        dim3 gridSize((batch_size + TILE - 1)/TILE, (out_dimension + TILE - 1)/TILE);
        mat_mul<<<gridSize, blockDim>>>(dz, W, a, (float*)nullptr, batch_size, in_dimension, out_dimension, false, true, false);
    }

    void backward_W(float* input, float* dz, int in_dimension, int batch_size, int out_dimension){
        dim3 blockDim(TILE*TILE);
        dim3 gridSize((in_dimension + TILE - 1)/TILE, (out_dimension + TILE - 1)/TILE);
        mat_mul<<<gridSize, blockDim>>>(input, dz, weights_grad, (float*)nullptr, in_dimension, batch_size, out_dimension, true, false, false);
    }

    void backward_bias(float* dz, int batch_size, int out_dimension){
        dim3 blockDim(TILE);
        dim3 gridSize((out_dimension + TILE - 1)/TILE);
        bias_backward<<<gridSize, blockDim>>>(dz, bias_grad, batch_size, out_dimension);
    }

    void backward_z(float* da, float* z, float* dz, int batch_size, int out_dimension){
        dim3 blockDim(TILE*TILE);
        dim3 gridSize((batch_size + TILE - 1)/TILE, (out_dimension + TILE - 1)/TILE);
        relu_backward<<<gridSize, blockDim>>>(da, z, z, batch_size, out_dimension);
    }
};

int main(int argc, char* argv[]){
    srand(0);
    int N = 1024;
    int in = 512;
    int h1 = 2048;
    int h2 = 2048;
    int h3 = 2048;
    int out = 512;
    float* input;
    float* output;
    cudaMalloc(&input, N*in*sizeof(float));
    cudaMalloc(&output, N*out*sizeof(float));
    Layer l1(N, in, h1);
    Layer l2(N, h1, h2);
    Layer l3(N, h2, h3);
    Layer l4(N, h3, out, true);
    size_t free, total;
    cudaMemGetInfo(&free, &total);
    cout << "Free memory: " << free/(1024.0*1024.0) << " MB" << endl;
    cout << "Total memory: " << total/(1024.0*1024.0) << " MB" << endl;
    cout << "Memory used: " << (total-free)/(1024.0*1024.0) << " MB" << endl;
    l1.forward(input, N, in, h1);
    l2.forward(l1.a, N, h1, h2);
    l3.forward(l2.a, N, h2, h3);
    l4.forward(l3.a, N, h3, out, true);
    dim3 blockDim(TILE*TILE);
    dim3 gridSize((N + TILE - 1)/TILE, (out + TILE - 1)/TILE);
    final_layer_backward<<<gridSize, blockDim>>>(l4.z, output, l4.z, N, out);
    l4.backward_W(l3.a, l4.z, h3, N, out);
    l4.backward_bias(l4.z, N, out);
    l3.backward_A(l4.z, l4.weights, N, out, h3);
    l3.backward_z(l3.a, l3.z, l3.z, N, h3);
    l3.backward_W(l2.a, l3.a, h2, N, h3);
    l3.backward_bias(l3.z, N, h3);
    l2.backward_A(l3.a, l3.weights, N, h3, h2);
    l2.backward_z(l2.a, l2.z, l2.z, N, h2);   
    l2.backward_W(l1.a, l2.a, h1, N, h2);
    l2.backward_bias(l2.z, N, h2);
    l1.backward_A(l2.a, l2.weights, N, h2, h1);
    l1.backward_z(l1.a, l1.z, l1.z, N, h1);
    l1.backward_W(input, l1.a, in, N, h1);
    l1.backward_bias(l1.z, N, h1);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cout << cudaGetErrorString(err) << endl;
    }
}