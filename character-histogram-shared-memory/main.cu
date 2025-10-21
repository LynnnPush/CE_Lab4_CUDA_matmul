#include "support.h"

#define BLOCK_SIZE 1024

const int N_BINS = 7;
const int N_LETTERS_PER_BIN = 4; 

__global__ void histogram(char *input_d, int *result, int N){
    /* Global memory version*/
    // int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (global_idx < N) {
    //     char c = input_d[global_idx];
    //     if (c >= 'a' && c <= 'z') { 
    //         int bin_index = (c - 'a') / N_LETTERS_PER_BIN;  
    //         atomicAdd(&result[bin_index], 1); // Prevent other threads accessing the same memory location simultaneously
    //     }
    // }


    /* Shared memory version*/
    // Shared memory bins
    __shared__ int bins_s[N_BINS];

    int tid = threadIdx.x;
    if (tid < N_BINS) {
        bins_s[tid] = 0;
    }
    __syncthreads();

    // Shared memory input
    __shared__ int input_s[BLOCK_SIZE];
    int global_idx = blockIdx.x * blockDim.x + tid;
    if (global_idx < N) {
        input_s[tid] = input_d[global_idx];
    } else {
        input_s[tid] = 0;
    }
    __syncthreads();
    
    // Each thread processes one character from shared memory input
    char c = input_s[tid];
    if (c >= 'a' && c <= 'z') { 
        int bin_index = (c - 'a') / N_LETTERS_PER_BIN;
        atomicAdd(&bins_s[bin_index], 1); // Prevent other threads accessing the same memory location simultaneously
    }
    __syncthreads();

    // Write results from shared memory bins to global memory result
    if (tid < N_BINS) {
        atomicAdd(&result[tid], bins_s[tid]);
    }

}

int main(){
    Timer timer;
    cudaError_t cuda_ret;

    // Initialize host variables ----------------------------------------------

    printf("\nSetting up the problem...");
    fflush(stdout);
    startTime(&timer);

    const char *phrase = "programming massively parallel processors";
    int repeat_count = 100000;
    int phrase_len = strlen(phrase);
    int N = phrase_len * repeat_count;

    int bytes_input = N * sizeof(char);
    size_t bytes_bins = N_BINS * sizeof(int);

    char *input_h = (char *)malloc(bytes_input);
    int *bins_h = (int *)malloc(bytes_bins);

    for (int i = 0; i < repeat_count; i++) {
        memcpy(input_h + i * phrase_len, phrase, phrase_len);
    }
    memset(bins_h, 0, bytes_bins);

    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Allocate device variables ----------------------------------------------

    printf("Allocating device variables...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to allocate device memory
        Do not forget to check for errors */
    char *input_d;
    int *bins_d;
    cuda_ret = cudaMalloc((void**)&input_d, bytes_input);
    if (cuda_ret != cudaSuccess) {  
        fprintf(stderr, "Failed to allocate device memory for input_d (error code %s)!\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }
    cuda_ret = cudaMalloc((void**)&bins_d, bytes_bins);
    if (cuda_ret != cudaSuccess) {  
        fprintf(stderr, "Failed to allocate device memory for bins_d (error code %s)!\n", cudaGetErrorString(cuda_ret));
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

    cuda_ret = cudaMemcpy(input_d, input_h, bytes_input, cudaMemcpyHostToDevice);
    if (cuda_ret != cudaSuccess) {  
        fprintf(stderr, "Failed to copy input_h to input_d (error code %s)!\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }
    cuda_ret = cudaMemcpy(bins_d, bins_h, bytes_bins, cudaMemcpyHostToDevice);
    if (cuda_ret != cudaSuccess) {  
        fprintf(stderr, "Failed to copy bins_h to bins_d (error code %s)!\n", cudaGetErrorString(cuda_ret));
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
    dim3 dim_grid, dim_block;
    int block_size_used;

    block_size_used = phrase_len; // Test: overwite block size as phrase length to see the effect
    // block_size_used = BLOCK_SIZE; // Use defined block size
    dim_block = dim3(block_size_used);
    dim_grid = dim3((N + block_size_used - 1) / block_size_used);
    histogram<<<dim_grid, dim_block>>>(input_d, bins_d, N);
    cuda_ret = cudaGetLastError();
    if (cuda_ret != cudaSuccess) {  
        fprintf(stderr, "Failed to launch histogram kernel (error code %s)!\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }
    
    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Copy results from device to host ---------------------------------------
    
    printf("Copying results from device to host...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to copy devide variables back to host
        Do not forget to check for errors */
    cuda_ret = cudaMemcpy(bins_h, bins_d, bytes_bins, cudaMemcpyDeviceToHost);
    if (cuda_ret != cudaSuccess) {  
        fprintf(stderr, "Failed to copy bins_d to bins_h (error code %s)!\n", cudaGetErrorString(cuda_ret));
        exit(EXIT_FAILURE);
    }

    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Free device memory -----------------------------------------------------
    
    /* Add here your code to free device memory if you did not use CudaMallocManaged */
    cudaFree(input_d);
    cudaFree(bins_d);

    // Verify correctness -----------------------------------------------------

    const char *bin_labels[] = {"a-d", "e-h", "i-l", "m-p", "q-t", "u-x", "y-z"};
    for (int i = 0; i < N_BINS; i++) {
        printf("bins[%s] = %d\n", bin_labels[i], bins_h[i]);
    }

    printf("Verifying results...");
    fflush(stdout);
    verify_histogram(input_h, bins_h, N, N_BINS, N_LETTERS_PER_BIN);

    // Free host memory ------------------------------------------------------------

    free(input_h);
    free(bins_h);

    return 0;
}