#include "filter.h"

void ema_filter_init(ema_filter *f, double alpha)
{
    f->alpha = alpha;
    f->value = 0.0;
    f->initialized = 0;
}

double ema_filter_update(ema_filter *f, double raw)
{
    if (!f->initialized) {
        f->value = raw;
        f->initialized = 1;
        return raw;
    }
    f->value = f->alpha * raw + (1.0 - f->alpha) * f->value;
    return f->value;
}

double ema_filter_value(const ema_filter *f)
{
    return f->value;
}

void hysteresis_init(hysteresis *h, double enter, double exit, int inverted)
{
    h->enter_threshold = enter;
    h->exit_threshold = exit;
    h->active = 0;
    h->inverted = inverted;
}

int hysteresis_update(hysteresis *h, double smoothed)
{
    int prev = h->active;
    if (h->inverted) {
        if (h->active) {
            if (smoothed >= h->exit_threshold) {
                h->active = 0;
            }
        } else if (smoothed <= h->enter_threshold) {
            h->active = 1;
        }
    } else if (h->active) {
        if (smoothed <= h->exit_threshold) {
            h->active = 0;
        }
    } else if (smoothed >= h->enter_threshold) {
        h->active = 1;
    }
    return h->active != prev;
}

int hysteresis_is_active(const hysteresis *h)
{
    return h->active;
}

void dwell_timer_init(dwell_timer *d, unsigned int enter_dwell, unsigned int exit_dwell)
{
    d->enter_dwell_cycles = enter_dwell;
    d->exit_dwell_cycles = exit_dwell;
    d->active_cycles = 0;
    d->inactive_cycles = 0;
    d->confirmed = 0;
}

int dwell_timer_update(dwell_timer *d, int condition_active)
{
    if (condition_active) {
        d->inactive_cycles = 0;
        d->active_cycles++;
        if (d->active_cycles >= d->enter_dwell_cycles) {
            d->confirmed = 1;
        }
    } else {
        d->active_cycles = 0;
        if (d->confirmed) {
            d->inactive_cycles++;
            if (d->inactive_cycles >= d->exit_dwell_cycles) {
                d->confirmed = 0;
                d->inactive_cycles = 0;
            }
        } else {
            d->inactive_cycles = 0;
        }
    }
    return d->confirmed;
}

int dwell_timer_is_confirmed(const dwell_timer *d)
{
    return d->confirmed;
}

void filter_pipeline_init(filter_pipeline *p, double alpha, double enter, double exit,
                          unsigned int enter_dwell, unsigned int exit_dwell, int inverted)
{
    ema_filter_init(&p->ema, alpha);
    hysteresis_init(&p->hysteresis, enter, exit, inverted);
    dwell_timer_init(&p->dwell, enter_dwell, exit_dwell);
}

int filter_pipeline_update(filter_pipeline *p, double raw)
{
    double smoothed = ema_filter_update(&p->ema, raw);
    hysteresis_update(&p->hysteresis, smoothed);
    return dwell_timer_update(&p->dwell, hysteresis_is_active(&p->hysteresis));
}
