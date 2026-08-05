#include "log.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_level = LOG_INFO;

void log_set_level(int level)
{
    g_level = level;
}

void log_init(void)
{
    const char *e = getenv("EBPF_TELEM_LOG");
    if (e == NULL) {
        e = getenv("RUST_LOG");
    }
    if (e == NULL) {
        return;
    }
    if (strstr(e, "debug") != NULL) {
        log_set_level(LOG_DEBUG);
    } else if (strstr(e, "info") != NULL) {
        log_set_level(LOG_INFO);
    } else if (strstr(e, "warn") != NULL) {
        log_set_level(LOG_WARN);
    } else if (strstr(e, "error") != NULL) {
        log_set_level(LOG_ERROR);
    }
}

static const char *level_name(int level)
{
    switch (level) {
    case LOG_ERROR:
        return "ERROR";
    case LOG_WARN:
        return "WARN";
    case LOG_INFO:
        return "INFO";
    case LOG_DEBUG:
        return "DEBUG";
    default:
        return "?";
    }
}

void log_msg(int level, const char *fmt, ...)
{
    if (level > g_level) {
        return;
    }

    char ts[32];
    time_t now = time(NULL);
    struct tm tm_now;
    localtime_r(&now, &tm_now);
    strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", &tm_now);

    fprintf(stderr, "%s %-5s ", ts, level_name(level));
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    fflush(stderr);
}
