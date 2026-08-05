#ifndef EBPF_TELEM_FILTER_H
#define EBPF_TELEM_FILTER_H

typedef struct {
    double alpha;
    double value;
    int initialized;
} ema_filter;

typedef struct {
    double enter_threshold;
    double exit_threshold;
    int active;
    int inverted;
} hysteresis;

typedef struct {
    unsigned int enter_dwell_cycles;
    unsigned int exit_dwell_cycles;
    unsigned int active_cycles;
    unsigned int inactive_cycles;
    int confirmed;
} dwell_timer;

typedef struct {
    ema_filter ema;
    hysteresis hysteresis;
    dwell_timer dwell;
} filter_pipeline;

void ema_filter_init(ema_filter *f, double alpha);
double ema_filter_update(ema_filter *f, double raw);
double ema_filter_value(const ema_filter *f);

void hysteresis_init(hysteresis *h, double enter, double exit, int inverted);
int hysteresis_update(hysteresis *h, double smoothed);
int hysteresis_is_active(const hysteresis *h);

void dwell_timer_init(dwell_timer *d, unsigned int enter_dwell, unsigned int exit_dwell);
int dwell_timer_update(dwell_timer *d, int condition_active);
int dwell_timer_is_confirmed(const dwell_timer *d);

void filter_pipeline_init(filter_pipeline *p, double alpha, double enter, double exit,
                          unsigned int enter_dwell, unsigned int exit_dwell, int inverted);
int filter_pipeline_update(filter_pipeline *p, double raw);

#endif
