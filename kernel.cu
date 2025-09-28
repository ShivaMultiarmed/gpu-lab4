#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <iostream>

using namespace std;

#define BLOCK_SIDE 32

float randomNumber(float min, float max) {
    return rand() % (int)(max - min) + min;
}

void initializeMatrix(float* matrix, int w, int h) {
    for (int i = 0; i < w * h; i++) {
        matrix[i] = randomNumber(1, 10);
    }
}

void printMatrix(float* matrix, int w, int h) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            cout << matrix[i * w + j] << "\t";
        }
        cout << endl;
    }
    cout << endl;
}

__global__ void transpose(float* a, int w, int h, float* b) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < h && col < w) {
        b[col * h + row] = a[row * w + col];
    }
}

__global__ void transposeWithSharedMemory(float* a, int w, int h, float* b) {
    __shared__ float tile_a[BLOCK_SIDE][BLOCK_SIDE], tile_b[BLOCK_SIDE][BLOCK_SIDE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < h && col < w) {
        tile_a[threadIdx.y][threadIdx.x] = a[row * w + col];
    }

    __syncthreads();

    if (row < max(h, w) && col < max(h, w)) {
        tile_b[threadIdx.x][threadIdx.y] = tile_a[threadIdx.y][threadIdx.x];
    }

    __syncthreads();

    row = blockIdx.x * blockDim.x + threadIdx.x;
    col = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < h && row < w) {
        b[row * h + col] = tile_b[threadIdx.x][threadIdx.y];
    }
}

__global__ void transposeWithoutConflict(float* a, int w, int h, float* b) {
    __shared__ float tile_a[BLOCK_SIDE][BLOCK_SIDE + 1], tile_b[BLOCK_SIDE][BLOCK_SIDE + 1];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < h && col < w) {
        tile_a[threadIdx.y][threadIdx.x] = a[row * w + col];
    }
    
    __syncthreads();

    if (row < max(h, w) && col < max(h, w)) {
        tile_b[threadIdx.x][threadIdx.y] = tile_a[threadIdx.y][threadIdx.x];
    }

    __syncthreads();

    row = blockIdx.x * blockDim.x + threadIdx.x;
    col = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < h && row < w) {
        b[row * h + col] = tile_b[threadIdx.x][threadIdx.y];
    }
}



void printUsage() {
    cout << "Использование:" << endl;
    #if defined(_WIN32) || defined(_WIN64)
        cout << "Lab4.exe";
    #else
        cout << "./Lab4";
    #endif
    cout << endl << "-w, --width <columns>" << endl
    << "-h, --height <rows>" << endl
    << "    --no-shared-memory" << endl 
    << "    --shared-memory" << endl
    << "    --no-conflict" << endl 
    << "-v, --verbose" << endl;
}

enum MemoryStrategy {
    NO_SH_MEM,
    SH_MEM,
    NO_CONFL
};

int main(int argc, char** argv) {
    if (argc < 5 || argc > 7) {
        printUsage();
        return 1;
    }
    int cols, rows;
    bool verbose = false;
    MemoryStrategy strategy = NO_SH_MEM;
    for (int i = 1; i < argc; i++) {
        string arg = string(argv[i]);
        if (arg == "-w" || arg == "--width") {
            cols = stoi(argv[i + 1]);
            i++;
        } else if (arg == "-h" || arg == "--height") {
            rows = stoi(argv[i + 1]);
            i++;
        } else if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        } else if (arg == "--shared-memory") {
            strategy = SH_MEM;
        } else if (arg == "--no-conflict") {
            strategy = NO_CONFL;
        } else if (arg != "--no-shared-memory") {
            printUsage();
            return 1;
        }
    }
    srand(time(NULL));
    
    float *x = new float[cols * rows], * y = new float[rows * cols];
    initializeMatrix(x, cols, rows);
    if (verbose) {
        printMatrix(x, cols, rows);
    }

    float* x_d, * y_d;
    cudaMalloc(&x_d, cols * rows * sizeof(float));
    cudaMalloc(&y_d, cols * rows * sizeof(float));
    cudaMemcpy(x_d, x, cols * rows * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start);

    dim3 blockSize(BLOCK_SIDE, BLOCK_SIDE);
    dim3 gridSize((cols + BLOCK_SIDE - 1) / BLOCK_SIDE, (rows + BLOCK_SIDE - 1) / BLOCK_SIDE);

    switch(strategy) {
        case SH_MEM:
            transposeWithSharedMemory << <gridSize, blockSize >> > (x_d, cols, rows, y_d);
        break;
        case NO_CONFL:
            transposeWithoutConflict << <gridSize, blockSize >> > (x_d, cols, rows, y_d);
        break;
        default: 
            transpose << <gridSize, blockSize >> > (x_d, cols, rows, y_d);
        break;
    }

    cudaDeviceSynchronize();

    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float millis;
    cudaEventElapsedTime(&millis, start, end);
    
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    cudaMemcpy(y, y_d, rows * cols * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(x_d);
    cudaFree(y_d);

    if (verbose) {
        printMatrix(y, rows, cols);
    }
    
    cout << "Вычислено за " << millis << " мс" << endl;
 
    delete[] x;
    delete[] y;
    return 0;
}