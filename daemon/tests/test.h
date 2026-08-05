#ifndef EBPF_TELEM_TEST_H
#define EBPF_TELEM_TEST_H

#include <stdio.h>

static int g_failures;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

#define RUN_TEST(name)                    \
    do {                                  \
        printf("  %-40s ", #name);        \
        int before = g_failures;          \
        name();                           \
        if (g_failures == before)         \
            printf("ok\n");               \
        else                              \
            printf("FAILED\n");           \
    } while (0)

#define TEST_MAIN()                                                          \
    int main(void)                                                           \
    {                                                                        \
        printf("%s\n", __FILE__);                                            \
        return g_failures == 0 ? 0 : 1;                                      \
    }

#endif
