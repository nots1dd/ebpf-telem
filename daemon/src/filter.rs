pub struct EmaFilter {
    alpha: f64,
    value: f64,
    initialized: bool,
}

impl EmaFilter {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            value: 0.0,
            initialized: false,
        }
    }

    pub fn update(&mut self, raw: f64) -> f64 {
        if !self.initialized {
            self.value = raw;
            self.initialized = true;
            return raw;
        }
        self.value = self.alpha * raw + (1.0 - self.alpha) * self.value;
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

pub struct Hysteresis {
    enter_threshold: f64,
    exit_threshold: f64,
    active: bool,
}

impl Hysteresis {
    pub fn new(enter: f64, exit: f64) -> Self {
        Self {
            enter_threshold: enter,
            exit_threshold: exit,
            active: false,
        }
    }

    pub fn update(&mut self, smoothed: f64) -> bool {
        let prev = self.active;
        if self.active {
            if smoothed <= self.exit_threshold {
                self.active = false;
            }
        } else {
            if smoothed >= self.enter_threshold {
                self.active = true;
            }
        }
        self.active != prev
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
}

pub struct DwellTimer {
    dwell_cycles: u32,
    condition_cycles: u32,
    confirmed: bool,
}

impl DwellTimer {
    pub fn new(dwell_cycles: u32) -> Self {
        Self {
            dwell_cycles,
            condition_cycles: 0,
            confirmed: false,
        }
    }

    pub fn update(&mut self, condition_active: bool) -> bool {
        let was_confirmed = self.confirmed;
        if condition_active {
            self.condition_cycles += 1;
            if self.condition_cycles >= self.dwell_cycles {
                self.confirmed = true;
            }
        } else {
            self.condition_cycles = 0;
            self.confirmed = false;
        }
        self.confirmed && !was_confirmed
    }

    pub fn is_confirmed(&self) -> bool {
        self.confirmed
    }
}

pub struct FilterPipeline {
    pub ema: EmaFilter,
    pub hysteresis: Hysteresis,
    pub dwell: DwellTimer,
}

impl FilterPipeline {
    pub fn new(alpha: f64, enter: f64, exit: f64, dwell_cycles: u32) -> Self {
        Self {
            ema: EmaFilter::new(alpha),
            hysteresis: Hysteresis::new(enter, exit),
            dwell: DwellTimer::new(dwell_cycles),
        }
    }

    pub fn update(&mut self, raw: f64) -> bool {
        let smoothed = self.ema.update(raw);
        self.hysteresis.update(smoothed);
        self.dwell.update(self.hysteresis.is_active())
    }
}
