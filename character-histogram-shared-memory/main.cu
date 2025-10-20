#include "support.h"

const int N_BINS = 7;
const int N_LETTERS_PER_BIN = 4; 

__global__ void histogram(char *input_d, int *result, int N){
    
    /* Add your kernel code here */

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

    // Copy results from device to host ---------------------------------------
    
    printf("Copying results from device to host...");
    fflush(stdout);
    startTime(&timer);

    /* Add your code here to copy devide variables back to host
        Do not forget to check for errors */

    stopTime(&timer);
    printf("%f ms\n", elapsedTime(timer));

    // Free device memory -----------------------------------------------------
    
    /* Add here your code to free device memory if you did not use CudaMallocManaged */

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