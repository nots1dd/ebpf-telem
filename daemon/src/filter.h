#ifndef FILTER_H
#define FILTER_H

/*
 * Filtering pipeline per DESIGN.md section 4:
 *   raw metric -> EMA -> hysteresis (deadband) -> dwell timer -> confirmed
 * Each metric owns an independent filter_t; the state machine combines the
 * confirmed outputs.
 */

typedef struct
{
  double alpha;
  double value;
  int    initialized;
} ema_t;

void ema_init(ema_t* e, double alpha);
/* First sample initializes the EMA to the sample value. */
double ema_update(ema_t* e, double x);

typedef struct
{
  double enter;
  double exit;
  int    inverted; /* 0: enter when v >= enter, exit when v < exit.
                      1: enter when v <= enter, exit when v > exit. */
  int active;
} hyst_t;

void hyst_init(hyst_t* h, double enter, double exit, int inverted);
int  hyst_update(hyst_t* h, double v);

typedef struct
{
  int enter_cycles;
  int exit_cycles;
  int count;
  int on;
} dwell_t;

void dwell_init(dwell_t* d, int enter_cycles, int exit_cycles);
/* cond=1 must hold for enter_cycles consecutive calls to switch on;
 * cond=0 must hold for exit_cycles consecutive calls to switch off. */
int dwell_update(dwell_t* d, int cond);

typedef struct
{
  ema_t   ema;
  hyst_t  hyst;
  dwell_t dwell;
} filter_t;

void filter_init(filter_t* f, double alpha, double enter, double exit, int inverted,
                 int enter_cycles, int exit_cycles);
/* Returns 1 while the pipeline output is confirmed on. */
int filter_update(filter_t* f, double x);

/*
 * Qualified-level gate: hysteresis levels + asymmetric dwell in one
 * primitive. Passes only after v >= enter for enter_cycles CONSECUTIVE
 * updates (counter resets the moment v drops below enter). Once passing,
 * stays passing until v < exit for exit_cycles consecutive updates (the
 * deadband between exit and enter keeps the gate open). Used for the
 * state-1 watched-CPU gate: GPU prompt bursts spike ~220% for < 500 ms,
 * CPU-inference decode sustains 200-400% for seconds.
 */
typedef struct
{
  double enter;
  double exit;
  int    enter_cycles;
  int    exit_cycles;
  int    enter_cnt;
  int    exit_cnt;
  int    on;
} gate_t;

void gate_init(gate_t* g, double enter, double exit, int enter_cycles, int exit_cycles);
int  gate_update(gate_t* g, double v);

#endif /* FILTER_H */
