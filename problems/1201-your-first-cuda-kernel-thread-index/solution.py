#include <cuda_runtime.h>
#include <vector>

__global__ void index_kernel(int* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = idx;
    }
}

std::vector<int> global_thread_indices(int n) {
    std::vector<int> host_out(n > 0 ? n : 0);
    if (n <= 0) {
        return host_out;
    }

    int* dev_out = nullptr;
    cudaMalloc(&dev_out, static_cast<size_t>(n) * sizeof(int));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    index_kernel<<<blocks, threads>>>(dev_out, n);

    cudaMemcpy(host_out.data(), dev_out, static_cast<size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(dev_out);

    return host_out;
}