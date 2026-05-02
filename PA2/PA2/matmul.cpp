#pragma GCC optimize("O3")
#include <bits/stdc++.h>
#include <random>
using namespace std;
int main(int argc, char* argv[]){
    int n = atoi(argv[1]);
    vector<vector<float>> a(n, vector<float>(n)), b(n, vector<float>(n));
    for(int i = 0; i < n; i++){
        for(int j = 0; j < n; j++){
            a[i][j] = (float)rand() / RAND_MAX;
            b[i][j] = (float)rand() / RAND_MAX;
        }
    }
    vector<vector<float>> c(n, vector<float>(n));
    for(int i = 0; i < n; i++){
        for(int j = 0; j < n; j++){
            float sum = 0;
            for(int k = 0; k < n; k++){
                sum += a[i][k] * b[k][j];
            }
            c[i][j] = sum;
        }
    }
}