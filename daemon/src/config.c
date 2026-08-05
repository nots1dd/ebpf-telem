#include "config.h"

#include "log.h"

#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum value_kind {
    VAL_DOUBLE,
    VAL_U64,
    VAL_U32,
};

typedef struct {
    const char *section;
    const char *key;
    size_t member_offset;
    enum value_kind kind;
} config_field;

#define FIELD(section, key, member, kind) \
    { section, key, offsetof(config, member), kind }

static const config_field FIELDS[] = {
    FIELD("polling", "ebpf_interval_ms", polling.ebpf_interval_ms, VAL_U64),
    FIELD("polling", "cupti_interval_ms", polling.cupti_interval_ms, VAL_U64),
    FIELD("polling", "nvml_interval_ms", polling.nvml_interval_ms, VAL_U64),
    FIELD("filter", "ema_alpha", filter.ema_alpha, VAL_DOUBLE),
    FIELD("filter", "enter_dwell_cycles", filter.enter_dwell_cycles, VAL_U32),
    FIELD("filter", "exit_dwell_cycles", filter.exit_dwell_cycles, VAL_U32),
    FIELD("thresholds", "cpu_cache_starved_enter_pct", thresholds.cpu_cache_starved_enter_pct,
          VAL_DOUBLE),
    FIELD("thresholds", "cpu_cache_starved_exit_pct", thresholds.cpu_cache_starved_exit_pct,
          VAL_DOUBLE),
    FIELD("thresholds", "gpu_l2_thrashed_enter_pct", thresholds.gpu_l2_thrashed_enter_pct,
          VAL_DOUBLE),
    FIELD("thresholds", "gpu_l2_thrashed_exit_pct", thresholds.gpu_l2_thrashed_exit_pct,
          VAL_DOUBLE),
    FIELD("thresholds", "vram_saturated_enter_pct", thresholds.vram_saturated_enter_pct,
          VAL_DOUBLE),
    FIELD("thresholds", "vram_saturated_exit_pct", thresholds.vram_saturated_exit_pct,
          VAL_DOUBLE),
};

#define NFIELDS (sizeof(FIELDS) / sizeof(FIELDS[0]))

static char *trim(char *s)
{
    while (*s == ' ' || *s == '\t') {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                       s[len - 1] == '\r' || s[len - 1] == '\n')) {
        s[--len] = '\0';
    }
    return s;
}

static int parse_value(const config_field *f, char *val, void *field_ptr)
{
    char *end = NULL;
    errno = 0;

    switch (f->kind) {
    case VAL_DOUBLE: {
        double v = strtod(val, &end);
        if (errno != 0 || end == val || *end != '\0') {
            return -1;
        }
        *(double *)field_ptr = v;
        return 0;
    }
    case VAL_U64: {
        unsigned long long v = strtoull(val, &end, 10);
        if (errno != 0 || end == val || *end != '\0') {
            return -1;
        }
        *(unsigned long long *)field_ptr = v;
        return 0;
    }
    case VAL_U32: {
        unsigned long v = strtoul(val, &end, 10);
        if (errno != 0 || end == val || *end != '\0' || v > 0xffffffffu) {
            return -1;
        }
        *(unsigned int *)field_ptr = (unsigned int)v;
        return 0;
    }
    }
    return -1;
}

static int apply_field(const char *section, const char *key, const char *val, config *cfg)
{
    for (size_t i = 0; i < NFIELDS; i++) {
        const config_field *f = &FIELDS[i];
        if (strcmp(f->section, section) == 0 && strcmp(f->key, key) == 0) {
            void *field_ptr = (char *)cfg + f->member_offset;
            if (parse_value(f, (char *)val, field_ptr) != 0) {
                LOG_WARN("config: invalid value for %s.%s: '%s'", section, key, val);
                return -1;
            }
            return 0;
        }
    }
    LOG_DEBUG("config: ignoring unknown key %s.%s", section, key);
    return 0;
}

int config_load(config *cfg, const char *path)
{
    memset(cfg, 0, sizeof(*cfg));

    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        LOG_ERROR("failed to open config %s: %s", path, strerror(errno));
        return -1;
    }

    char line[1024];
    char section[64] = "";
    int rc = 0;

    while (fgets(line, sizeof(line), fp) != NULL) {
        char *p = trim(line);
        if (*p == '\0' || *p == '#') {
            continue;
        }
        if (*p == '[') {
            char *close = strchr(p, ']');
            if (close == NULL) {
                LOG_WARN("config: malformed section header: %s", p);
                continue;
            }
            *close = '\0';
            char *name = trim(p + 1);
            if (strlen(name) >= sizeof(section)) {
                LOG_WARN("config: section name too long: %s", name);
                continue;
            }
            strncpy(section, name, sizeof(section) - 1);
            section[sizeof(section) - 1] = '\0';
            continue;
        }

        char *eq = strchr(p, '=');
        if (eq == NULL) {
            continue;
        }
        *eq = '\0';
        char *key = trim(p);
        char *val = trim(eq + 1);
        char *comment = strchr(val, '#');
        if (comment != NULL) {
            *comment = '\0';
            val = trim(val);
        }
        if (*key == '\0' || *val == '\0') {
            continue;
        }
        if (apply_field(section, key, val, cfg) != 0) {
            rc = -1;
        }
    }

    fclose(fp);

    if (cfg->polling.ebpf_interval_ms == 0) {
        LOG_ERROR("config: [polling] ebpf_interval_ms missing or zero");
        return -1;
    }
    if (cfg->filter.ema_alpha <= 0.0 || cfg->filter.ema_alpha > 1.0) {
        LOG_ERROR("config: [filter] ema_alpha must be in (0, 1]");
        return -1;
    }
    if (cfg->filter.enter_dwell_cycles == 0) {
        LOG_ERROR("config: [filter] enter_dwell_cycles must be > 0");
        return -1;
    }

    return rc;
}
