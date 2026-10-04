#include <stdio.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;
using namespace wmma;

#define n 64
#define tile 16

__global__ void matmul(half *a, half *b, float *c)
{
    // find output tile
    int row = blockIdx.y * tile;
    int col = blockIdx.x * tile;

    fragment<matrix_a, 16, 16, 16, half, row_major> af;
    fragment<matrix_b, 16, 16, 16, half, row_major> bf;
    fragment<accumulator, 16, 16, 16, float> cf;

    // initialize c tile
    fill_fragment(cf, 0.0f);

    // multiply four 16x16 tiles
    for (int k = 0; k < n; k += tile)
    {
        load_matrix_sync(af, a + row * n + k, n);
        load_matrix_sync(bf, b + k * n + col, n);

        mma_sync(cf, af, bf, cf);
    }

    // store result
    store_matrix_sync(c + row * n + col, cf, n, mem_row_major);
}

int main()
{
    int size = n * n;

    half *a, *b;
    float *c;

    half *da, *db;
    float *dc;

    // allocate host memory
    a = (half *)malloc(size * sizeof(half));
    b = (half *)malloc(size * sizeof(half));
    c = (float *)malloc(size * sizeof(float));

    // initialize matrices
    for (int i = 0; i < size; i++)
    {
        a[i] = __float2half(1.0f);
        b[i] = __float2half(1.0f);
    }

    // allocate gpu memory
    cudaMalloc(&da, size * sizeof(half));
    cudaMalloc(&db, size * sizeof(half));
    cudaMalloc(&dc, size * sizeof(float));

    // copy matrices to gpu
    cudaMemcpy(da, a, size * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b, size * sizeof(half), cudaMemcpyHostToDevice);

    // 4 x 4 tiles, one warp per tile
    dim3 grid(4, 4);
    dim3 block(32);

    matmul<<<grid, block>>>(da, db, dc);

    cudaDeviceSynchronize();

    // copy result back
    cudaMemcpy(c, dc, size * sizeof(float), cudaMemcpyDeviceToHost);

    // print result
    printf("c[0][0] = %f\n", c[0]);
    printf("c[63][63] = %f\n", c[63 * n + 63]);

    // free memory
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);

    free(a);
    free(b);
    free(c);

    return 0;
}