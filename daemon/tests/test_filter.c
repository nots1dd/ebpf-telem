#include "filter.h"
#include "test.h"

static void test_ema_converges_to_steady_state(void)
{
    ema_filter f;
    ema_filter_init(&f, 0.3);
    for (int i = 0; i < 100; i++) {
        ema_filter_update(&f, 50.0);
    }
    CHECK(ema_filter_value(&f) - 50.0 < 0.01);
}

static void test_ema_smooths_spike(void)
{
    ema_filter f;
    ema_filter_init(&f, 0.3);
    for (int i = 0; i < 10; i++) {
        ema_filter_update(&f, 10.0);
    }
    double after_spike = ema_filter_update(&f, 100.0);
    CHECK(after_spike < 100.0);
    CHECK(after_spike > 10.0);
}

static void test_hysteresis_enter_exit(void)
{
    hysteresis h;
    hysteresis_init(&h, 35.0, 15.0, 0);
    CHECK(!hysteresis_is_active(&h));

    hysteresis_update(&h, 20.0);
    CHECK(!hysteresis_is_active(&h));

    hysteresis_update(&h, 36.0);
    CHECK(hysteresis_is_active(&h));

    hysteresis_update(&h, 25.0);
    CHECK(hysteresis_is_active(&h));

    hysteresis_update(&h, 14.0);
    CHECK(!hysteresis_is_active(&h));
}

static void test_hysteresis_deadband(void)
{
    hysteresis h;
    hysteresis_init(&h, 35.0, 15.0, 0);
    hysteresis_update(&h, 36.0);
    CHECK(hysteresis_is_active(&h));

    for (int x = 16; x < 35; x++) {
        hysteresis_update(&h, (double)x);
        CHECK(hysteresis_is_active(&h));
    }
}

static void test_inverted_hysteresis_enter_exit(void)
{
    hysteresis h;
    hysteresis_init(&h, 20.0, 50.0, 1);
    CHECK(!hysteresis_is_active(&h));

    hysteresis_update(&h, 70.0);
    CHECK(!hysteresis_is_active(&h));

    hysteresis_update(&h, 19.0);
    CHECK(hysteresis_is_active(&h));

    hysteresis_update(&h, 40.0);
    CHECK(hysteresis_is_active(&h));

    hysteresis_update(&h, 51.0);
    CHECK(!hysteresis_is_active(&h));
}

static void test_dwell_timer_requires_sustained_condition(void)
{
    dwell_timer d;
    dwell_timer_init(&d, 3, 5);

    CHECK(!dwell_timer_update(&d, 1));
    CHECK(!dwell_timer_update(&d, 1));
    CHECK(dwell_timer_update(&d, 1));
}

static void test_dwell_timer_resets_on_false(void)
{
    dwell_timer d;
    dwell_timer_init(&d, 3, 5);

    dwell_timer_update(&d, 1);
    dwell_timer_update(&d, 1);
    dwell_timer_update(&d, 0);
    CHECK(!dwell_timer_is_confirmed(&d));

    CHECK(!dwell_timer_update(&d, 1));
    CHECK(!dwell_timer_update(&d, 1));
    CHECK(dwell_timer_update(&d, 1));
}

static void test_dwell_timer_exit_requires_clear_period(void)
{
    dwell_timer d;
    dwell_timer_init(&d, 1, 3);

    CHECK(dwell_timer_update(&d, 1));

    CHECK(dwell_timer_update(&d, 0));
    CHECK(dwell_timer_update(&d, 0));
    CHECK(!dwell_timer_update(&d, 0));

    CHECK(dwell_timer_update(&d, 1));
    CHECK(dwell_timer_update(&d, 0));
    CHECK(dwell_timer_update(&d, 0));
    CHECK(!dwell_timer_update(&d, 0));
}

static void test_filter_pipeline_full(void)
{
    filter_pipeline p;
    filter_pipeline_init(&p, 0.3, 35.0, 15.0, 3, 5, 0);

    for (int i = 0; i < 10; i++) {
        CHECK(!filter_pipeline_update(&p, 10.0));
    }

    int triggered = 0;
    for (int i = 0; i < 10; i++) {
        if (filter_pipeline_update(&p, 40.0)) {
            triggered = 1;
            break;
        }
    }
    CHECK(triggered);
}

int main(void)
{
    RUN_TEST(test_ema_converges_to_steady_state);
    RUN_TEST(test_ema_smooths_spike);
    RUN_TEST(test_hysteresis_enter_exit);
    RUN_TEST(test_hysteresis_deadband);
    RUN_TEST(test_inverted_hysteresis_enter_exit);
    RUN_TEST(test_dwell_timer_requires_sustained_condition);
    RUN_TEST(test_dwell_timer_resets_on_false);
    RUN_TEST(test_dwell_timer_exit_requires_clear_period);
    RUN_TEST(test_filter_pipeline_full);
    return g_failures == 0 ? 0 : 1;
}
