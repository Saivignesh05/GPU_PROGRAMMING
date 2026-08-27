#include <bits/stdc++.h>
using namespace std;

int main()
{
    ifstream f("graph.txt");

    int V, E;
    f >> V >> E;

    // CSR arrays
    vector<int> row_ptr(V + 1, 0);
    vector<int> col_ind(E);
    vector<int> weight(E);

    // Temporary graph storage
    vector<int> src(E), dst(E), wt(E);

    // Read graph and count edges
    for (int i = 0; i < E; i++)
    {
        f >> src[i] >> dst[i] >> wt[i];
        row_ptr[src[i] + 1]++;
    }

    // Create row_ptr
    for (int i = 1; i <= V; i++)
        row_ptr[i] += row_ptr[i - 1];

    // Fill col_ind and weight
    vector<int> pos = row_ptr;

    for (int i = 0; i < E; i++)
    {
        int p = pos[src[i]]++;

        col_ind[p] = dst[i];
        weight[p] = wt[i];
    }

    // Bellman-Ford
    vector<int> dist(V, INT_MAX);

    int source = 0;
    dist[source] = 0;

    for (int i = 0; i < V - 1; i++)
    {
        for (int u = 0; u < V; u++)
        {
            if (dist[u] == INT_MAX)
                continue;

            for (int e = row_ptr[u]; e < row_ptr[u + 1]; e++)
            {
                int v = col_ind[e];

                if (dist[u] + weight[e] < dist[v])
                    dist[v] = dist[u] + weight[e];
            }
        }
    }

    // Print distances
    cout << "Shortest distances from vertex 0:\n";

    for (int i = 0; i < V; i++)
        cout << i << " : " << dist[i] << endl;

    return 0;
}