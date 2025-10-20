#include "support.h"

void verify_histogram(char *input, int *computed_bins, int N, int N_BINS, int N_LETTERS_PER_BIN) {
    int expected_bins[N_BINS] = {0};

    // Calculate expected histogram
    for (int i = 0; i < N; i++) {
        char c = input[i];
        if (c >= 'a' && c <= 'z') {
            int bin_index = (c - 'a') / N_LETTERS_PER_BIN;
            expected_bins[bin_index]++;
        }
    }

    // Compare expected histogram with computed histogram
    for (int i = 0; i < N_BINS; i++) {
        if (expected_bins[i] != computed_bins[i]) {
            printf("TEST FAILED\n\n");
            return;
        }
    }
    printf("TEST PASSED\n\n");
}

void startTime(Timer* timer) {
    gettimeofday(&(timer->startTime), NULL);
}

void stopTime(Timer* timer) {
    gettimeofday(&(timer->endTime), NULL);
}

float elapsedTime(Timer timer) {
    return ((float) ((timer.endTime.tv_sec - timer.startTime.tv_sec) * 1.0e3 \
                + (timer.endTime.tv_usec - timer.startTime.tv_usec)/1.0e3));
}