#include <stdio.h>
#include "support.h"

#define TILE_SIZE 32

__global__ void matrix_multiply_tiled(float* A, float* B, float* C, int matArow, int matAcol, int matBcol){

    /* Add your tiled kernel code here */
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float value = 0.0f;

    for (int t = 0; t < (matAcol + TILE_SIZE - 1) / TILE_SIZE; t++){
        // Load tiles into shared memory
        if (t * TILE_SIZE + threadIdx.x < matAcol && row < matArow)
            tile_A[threadIdx.y][threadIdx.x] = A[row * matAcol + t * TILE_SIZE + threadIdx.x];
        else
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (t * TILE_SIZE + threadIdx.y < matAcol && col < matBcol)
            tile_B[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * matBcol + col];
        else
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // Compute partial product
        for (int k = 0; k < TILE_SIZE; k++){
            value += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        __syncthreads();
    }
    
    if (col < matBcol && row < matArow){
        C[row * matBcol + col] = value;
    }

}

int main(int argc, char **argv){
    Timer timer;
    cudaError_t cuda_ret;

    // Initialize host variables ----------------------------------------------

    printf("\nSetting up the problem...");
    fflush(stdout);
    startTime(&timer);

    float *A_h, *B_h, *C_h;
    float *A_d, *B_d, *C_d;
    size_t A_size, B_size, C_size;
    unsigned matArow, matAcol;
    unsigned matBrow, matBcol;
    dim3 dim_grid, dim_block;

    if (argc == 1){
        matArow = 1000;
        matAcol = matBrow = 1000;
        matBcol = 1000;
    }
    else if (argc == 2){
        matArow = atoi(argv[1]);
        matAcol = matBrow = atoi(argv[1]);
        matBcol = atoi(argv[1]);
    }
    else if (argc == 4){
        matArow = atoi(argv[1]);
        matAcol = matBrow = atoi(argv[2]);
        matBcol = atoi(argv[3]);
    }
    else{
        printf("\n    Invalid input parameters!"
               "\n    Usage: ./matmult-tiled                # All matrices are 1000 x 1000"
               "\n    Usage: ./matmult-tiled <m>            # All matrices are m x m"
               "\n    Usage: ./matmult-tiled <m> <k> <n>    # A: m x k, B: k x n, C: m x n"
               "\n");
        exit(0);
    }

    A_size = matArow * matAcol;
    B_size = matBrow * matBcol;
    C_size = matArow * matBcol;

    A_h = (float *)malloc(sizeof(float) * A_size);
    for (unsigned int i = 0; i < A_size; i++){
        A_h[i] = (rand() % 100) / 100.00;
    }

    B_h = (float *)malloc(sizeof(float) * B_size);
    for (unsigned int i = 0; i < B_size; i++){
        B_h[i] = (rand() % 100) / 100.00;
    }

    C_h = (float *)malloc(sizeof(float) * C_size);

    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));
    printf("    A: %u x %u\n    B: %u x %u\n    C: %u x %u\n", matArow, matAcol,
           matBrow, matBcol, matArow, matBcol);

    // Allocate device variables ----------------------------------------------

    printf("Allocating device variables...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to allocate device memory
        Do not forget to check for errors */
    
    cuda_ret = cudaMalloc(&A_d, sizeof(float) * A_size);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA malloc failed for A_d: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }

    cuda_ret = cudaMalloc(&B_d, sizeof(float) * B_size);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA malloc failed for B_d: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }

    cuda_ret = cudaMalloc(&C_d, sizeof(float) * C_size);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA malloc failed for C_d: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }


    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Copy host variables to device ------------------------------------------

    printf("Copying data from host to device...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to copy host variables to device
        Do not forget to check for errors */
    cuda_ret = cudaMemcpy(A_d, A_h, sizeof(float) * A_size, cudaMemcpyHostToDevice);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA memcpy failed for A_d: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }

    cuda_ret = cudaMemcpy(B_d, B_h, sizeof(float) * B_size, cudaMemcpyHostToDevice);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA memcpy failed for B_d: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }

    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Launch kernel ----------------------------------------------------------
    
    printf("Launching kernel...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to set size and call your kernel
        Do not forget to check for errors */
    
    dim_block = dim3(TILE_SIZE, TILE_SIZE); // Set block dim as tile dim, square shape.
    dim_grid = dim3((matBcol + TILE_SIZE - 1) / TILE_SIZE, (matArow + TILE_SIZE - 1) / TILE_SIZE); // Grid dim to cover the whole output matrix, shape depends on output matrix size.
    matrix_multiply_tiled<<<dim_grid, dim_block>>>(A_d, B_d, C_d, matArow, matAcol, matBcol);
    cuda_ret = cudaGetLastError();
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch failed: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }


    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Copy device variables from device to host ------------------------------

    printf("Copying data from device to host...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to copy devide variables back to host
        Do not forget to check for errors */
    cuda_ret = cudaMemcpy(C_h, C_d, sizeof(float) * C_size, cudaMemcpyDeviceToHost);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "CUDA memcpy failed for C_h: %s\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }

    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Free device memory ----------------------------------------------------

    /* Add here your code to free device memory if you did not use CudaMallocManaged */    
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);

    // Verify correctness -----------------------------------------------------

    /* Uncommend the next lines to check with the CPU if your multiplication is working for small matrices */
    printf("Verifying results...");
    fflush(stdout);
    verify(A_h, B_h, C_h, matArow, matAcol, matBcol);

    // Free host memory ------------------------------------------------------------

    free(A_h);
    free(B_h);
    free(C_h);

    return 0;
}