#include <stdio.h>
#include <cuda_runtime.h>

__device__ int count = 0;

__global__ void barrierDemo()
{
    int tid = threadIdx.x;

    
    atomicAdd(&count, 1);
    // Each thread reaches the barrier
    printf("Thread %d reached the barrier\n", tid);

    // Barrier: all threads in the block synchronize here
    __syncthreads();

    printf("Thread %d passed the barrier\n", tid);

    if (tid == 0)
    {
        printf("Total threads reached barrier = %d\n", count);
    }
}

int main()
{

    barrierDemo<<<1, 32>>>();

    cudaError_t error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        printf("CUDA Error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    return 0;
}