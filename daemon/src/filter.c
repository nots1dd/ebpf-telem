#include "filter.h"

void ema_init(ema_t* e, double alpha)
{
  e->alpha       = alpha;
  e->value       = 0.0;
  e->initialized = 0;
}

double ema_update(ema_t* e, double x)
{
  if (!e->initialized)
  {
    e->value       = x;
    e->initialized = 1;
  }
  else
  {
    e->value = e->alpha * x + (1.0 - e->alpha) * e->value;
  }
  return e->value;
}

void hyst_init(hyst_t* h, double enter, double exit, int inverted)
{
  h->enter    = enter;
  h->exit     = exit;
  h->inverted = inverted;
  h->active   = 0;
}

int hyst_update(hyst_t* h, double v)
{
  if (!h->inverted)
  {
    if (!h->active && v >= h->enter)
      h->active = 1;
    else if (h->active && v < h->exit)
      h->active = 0;
  }
  else
  {
    if (!h->active && v <= h->enter)
      h->active = 1;
    else if (h->active && v > h->exit)
      h->active = 0;
  }
  return h->active;
}

void dwell_init(dwell_t* d, int enter_cycles, int exit_cycles)
{
  d->enter_cycles = enter_cycles;
  d->exit_cycles  = exit_cycles;
  d->count        = 0;
  d->on           = 0;
}

int dwell_update(dwell_t* d, int cond)
{
  if (!d->on)
  {
    if (cond)
    {
      if (++d->count >= d->enter_cycles)
      {
        d->on    = 1;
        d->count = 0;
      }
    }
    else
    {
      d->count = 0;
    }
  }
  else
  {
    if (!cond)
    {
      if (++d->count >= d->exit_cycles)
      {
        d->on    = 0;
        d->count = 0;
      }
    }
    else
    {
      d->count = 0;
    }
  }
  return d->on;
}

void filter_init(filter_t* f, double alpha, double enter, double exit, int inverted,
                 int enter_cycles, int exit_cycles)
{
  ema_init(&f->ema, alpha);
  hyst_init(&f->hyst, enter, exit, inverted);
  dwell_init(&f->dwell, enter_cycles, exit_cycles);
}

int filter_update(filter_t* f, double x)
{
  double v    = ema_update(&f->ema, x);
  int    cond = hyst_update(&f->hyst, v);

  return dwell_update(&f->dwell, cond);
}
