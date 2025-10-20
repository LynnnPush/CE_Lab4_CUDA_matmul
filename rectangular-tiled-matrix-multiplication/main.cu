#include <stdio.h>
#include "support.h"

#define TILE_SIZE 32

__global__ void matrix_multiply_tiled(float* A, float* B, float* C, int matArow, int matAcol, int matBcol){

/* Add your tiled kernel code here */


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


    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Copy host variables to device ------------------------------------------

    printf("Copying data from host to device...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to copy host variables to device
        Do not forget to check for errors */


    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Launch kernel ----------------------------------------------------------
    
    printf("Launching kernel...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to set size and call your kernel
        Do not forget to check for errors */


    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Copy device variables from device to host ------------------------------

    printf("Copying data from device to host...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to copy devide variables back to host
        Do not forget to check for errors */


    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Free device memory ----------------------------------------------------

    /* Add here your code to free device memory if you did not use CudaMallocManaged */    
    

    // Verify correctness -----------------------------------------------------

    /* Uncommend the next lines to check with the CPU if your multiplication is working for small matrices */
    // printf("Verifying results...");
    // fflush(stdout);
    // verify(A_h, B_h, C_h, matArow, matAcol, matBcol);

    // Free host memory ------------------------------------------------------------

    free(A_h);
    free(B_h);
    free(C_h);

    return 0;
}