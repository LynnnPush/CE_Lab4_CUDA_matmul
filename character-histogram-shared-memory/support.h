#include <sys/time.h>
#include <stdio.h>

typedef struct {
    struct timeval startTime;
    struct timeval endTime;
} Timer;

void verify_histogram(char *input, int *computed_bins, int N, int N_BINS, int N_LETTERS_PER_BIN);
void startTime(Timer* timer);
void stopTime(Timer* timer);
float elapsedTime(Timer timer);