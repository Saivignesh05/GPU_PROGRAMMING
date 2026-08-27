#include <bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

__global__ void initialize(int V, int *dist)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V)
        dist[v] = (v == 0) ? 0 : INT_MAX;
}

__global__ void SSSP(int V, int *row_ptr, int *col_ind, int *weight, int *dist)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v < V && dist[v] != INT_MAX)
    {
        for (int e = row_ptr[v]; e < row_ptr[v + 1]; e++)
        {
            int u = col_ind[e];
            atomicMin(&dist[u], dist[v] + weight[e]);
        }
    }
}

__global__ void checkNegativeCycle(int V, int *row_ptr, int *col_ind, int *weight, int *dist, int *negativeCycle)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v < V && dist[v] != INT_MAX)
    {
        for (int e = row_ptr[v]; e < row_ptr[v + 1]; e++)
        {
            int u = col_ind[e];

            if (dist[v] + weight[e] < dist[u])
                atomicExch(negativeCycle, 1);
        }
    }
}

int main()
{
    ifstream f("graph.txt");

    int V, E;
    f >> V >> E;

    vector<int> row_ptr(V + 1, 0), col_ind(E), weight(E);
    vector<int> src(E), dst(E), wt(E);

    for (int i = 0; i < E; i++)
    {
        f >> src[i] >> dst[i] >> wt[i];
        row_ptr[src[i] + 1]++;
    }

    for (int i = 1; i <= V; i++)
        row_ptr[i] += row_ptr[i - 1];

    vector<int> pos = row_ptr;

    for (int i = 0; i < E; i++)
    {
        int p = pos[src[i]]++;
        col_ind[p] = dst[i];
        weight[p] = wt[i];
    }

    int *d_row_ptr, *d_col_ind, *d_weight, *d_dist, *d_negativeCycle;

    cudaMalloc(&d_row_ptr, (V + 1) * sizeof(int));
    cudaMalloc(&d_col_ind, E * sizeof(int));
    cudaMalloc(&d_weight, E * sizeof(int));
    cudaMalloc(&d_dist, V * sizeof(int));
    cudaMalloc(&d_negativeCycle, sizeof(int));

    cudaMemcpy(d_row_ptr, row_ptr.data(), (V + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_ind, col_ind.data(), E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weight, weight.data(), E * sizeof(int), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (V + threads - 1) / threads;

    initialize<<<blocks, threads>>>(V, d_dist);

    for (int i = 0; i < V - 1; i++)
        SSSP<<<blocks, threads>>>(V, d_row_ptr, d_col_ind, d_weight, d_dist);

    int negativeCycle = 0;
    cudaMemcpy(d_negativeCycle, &negativeCycle, sizeof(int), cudaMemcpyHostToDevice);

    checkNegativeCycle<<<blocks, threads>>>(V, d_row_ptr, d_col_ind, d_weight, d_dist, d_negativeCycle);

    cudaMemcpy(&negativeCycle, d_negativeCycle, sizeof(int), cudaMemcpyDeviceToHost);

    if (negativeCycle)
        cout << "Negative cycle detected\n";
    else
    {
        vector<int> dist(V);
        cudaMemcpy(dist.data(), d_dist, V * sizeof(int), cudaMemcpyDeviceToHost);

        cout << "Shortest distances from vertex 0:\n";
        for (int i = 0; i < V; i++)
            cout << i << " : " << dist[i] << endl;
    }

    cudaFree(d_row_ptr);
    cudaFree(d_col_ind);
    cudaFree(d_weight);
    cudaFree(d_dist);
    cudaFree(d_negativeCycle);

    return 0;
}