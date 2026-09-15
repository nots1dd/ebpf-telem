/*
 * Unit tests for the PID exclusion file parser (docs/INTERFACES.md §3a):
 * missing file = empty set, malformed lines tolerated, normal roundtrip.
 */
#include "../src/pidfile.h"

#include <stdio.h>
#include <stdlib.h>

static int g_fail;
static int g_total_fail;

#define CHECK(cond)                                            \
  do                                                           \
  {                                                            \
    if (!(cond))                                               \
    {                                                          \
      printf("  FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
      g_fail = 1;                                              \
    }                                                          \
  } while (0)

#define RUN(t)                                       \
  do                                                 \
  {                                                  \
    g_fail = 0;                                      \
    t();                                             \
    printf("%s %s\n", g_fail ? "FAIL" : "PASS", #t); \
    if (g_fail)                                      \
      g_total_fail++;                                \
  } while (0)

#define TDIR "/tmp/ebpf-telem-test-pidfile"

static void write_file(const char* name, const char* content)
{
  char  path[256];
  FILE* f;

  snprintf(path, sizeof(path), "%s/%s", TDIR, name);
  f = fopen(path, "w");
  if (f)
  {
    fputs(content, f);
    fclose(f);
  }
}

static void load_into(pidset_t* ps, const char* name)
{
  char path[256];

  snprintf(path, sizeof(path), "%s/%s", TDIR, name);
  CHECK(pidset_load(ps, path) == 0);
}

static void test_pidfile_missing_is_empty(void)
{
  pidset_t ps;

  load_into(&ps, "does-not-exist");
  CHECK(ps.n == 0);
  CHECK(pidset_contains(&ps, 1234) == 0);
  pidset_free(&ps);
}

static void test_pidfile_normal_roundtrip(void)
{
  pidset_t ps;

  write_file("normal", "1234\n5678\n90\n");
  load_into(&ps, "normal");
  CHECK(ps.n == 3);
  CHECK(pidset_contains(&ps, 1234) == 1);
  CHECK(pidset_contains(&ps, 5678) == 1);
  CHECK(pidset_contains(&ps, 90) == 1);
  CHECK(pidset_contains(&ps, 91) == 0);
  pidset_free(&ps);
}

static void test_pidfile_malformed_lines_skipped(void)
{
  pidset_t ps;

  write_file("malformed", "1234\ngarbage\n\n-5\n0\n12x\n  \n5678 \n");
  load_into(&ps, "malformed");
  CHECK(ps.n == 2); /* only 1234 and 5678 survive */
  CHECK(pidset_contains(&ps, 1234) == 1);
  CHECK(pidset_contains(&ps, 5678) == 1);
  CHECK(pidset_contains(&ps, 0) == 0);
  pidset_free(&ps);
}

static void test_pidfile_empty_file_is_empty(void)
{
  pidset_t ps;

  write_file("empty", "");
  load_into(&ps, "empty");
  CHECK(ps.n == 0);
  pidset_free(&ps);
}

int main(void)
{
  char cmd[256];

  snprintf(cmd, sizeof(cmd), "mkdir -p %s", TDIR);
  if (system(cmd) != 0)
    return 2;

  RUN(test_pidfile_missing_is_empty);
  RUN(test_pidfile_normal_roundtrip);
  RUN(test_pidfile_malformed_lines_skipped);
  RUN(test_pidfile_empty_file_is_empty);

  printf("test_pidfile: %d failures\n", g_total_fail);
  return g_total_fail ? 1 : 0;
}
