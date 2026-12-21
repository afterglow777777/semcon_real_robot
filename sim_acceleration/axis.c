// The small loops of axis.py and arm.py. Build: gcc -O3 -shared -fPIC -o
// libaxis.so axis.c -lm
#include <math.h>
#include <stdint.h>
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
// nodes still to go from every cell, INFINITY where the end cannot be reached
// any more
void axis_value(const uint8_t *F, int n, int m, float *V) {
  for (int i = n - 1; i >= 0; i--)
    for (int j = m - 1; j >= 0; j--) {
      long k = (long)i * m + j;
      float b = INFINITY;
      if (!F[k]) {
        V[k] = INFINITY;
        continue;
      }
      if (i == n - 1 && j == m - 1) {
        V[k] = 0;
        continue;
      }
      // both at once only when either may also go alone: one of them can get
      // stuck half way
      if (i + 1 < n && j + 1 < m && F[k + m] && F[k + 1])
        b = MIN(b, V[k + m + 1]);
      if (i + 1 < n)
        b = MIN(b, V[k + m]);
      if (j + 1 < m)
        b = MIN(b, V[k + 1]);
      V[k] = b + 1;
    }
}
static float near_(const float *V, int n, int m, double x, double y) {
  return V[(long)MIN((int)(x + .5), n - 1) * m + MIN((int)(y + .5), m - 1)];
}
static double at(const float *V, int n, int m, double x, double y) {
  int i = MIN((int)x, n - 1), j = MIN((int)y, m - 1), k = MIN(i + 1, n - 1),
      l = MIN(j + 1, m - 1);
  double a = x - i, b = y - j, v = near_(V, n, m, x, y);
  if (isinf(v))
    return v;
  double p = V[(long)i * m + j], q = V[(long)k * m + j], r = V[(long)i * m + l],
         s = V[(long)k * m + l];
  if (isinf(p) || isinf(q) || isinf(r) || isinf(s))
    return v;
  return (1 - a) * (1 - b) * p + a * (1 - b) * q + (1 - a) * b * r + a * b * s;
}
// One tick: the accelerations whose stop point has the least time to go.
// Returns 0 when no choice is admissible.
int axis_step(const float *V, int n, int m, double *x, double *v,
              const double *gate, double dt, double vmax, double acc) {
  double best = INFINITY, bx[2] = {x[0], x[1]}, bv[2] = {0, 0};
  int found = 0;
  for (int p = 1; p >= -1; p--)
    for (int r = 1; r >= -1; r--) {
      double w0 = MIN(MAX(v[0] + p * acc * dt, 0), vmax),
             w1 = MIN(MAX(v[1] + r * acc * dt, 0), vmax);
      double y0 = x[0] + (v[0] + w0) / 2 * dt, y1 = x[1] + (v[1] + w1) / 2 * dt,
             n0 = y0, n1 = y1, u0 = w0, u1 = w1;
      int good = 1;
      while (u0 > 0 || u1 > 0) { // both brake as hard as they may
        double a0 = MAX(u0 - acc * dt, 0), a1 = MAX(u1 - acc * dt, 0);
        y0 += (u0 + a0) / 2 * dt;
        y1 += (u1 + a1) / 2 * dt;
        u0 = a0;
        u1 = a1;
      }
      if (y0 > n - 1 + 1e-6 || y1 > m - 1 + 1e-6)
        continue;
      // Either arm may get stuck anywhere on its way to the stop point, so the
      // whole rectangle has to be free.
      for (int i = (int)(x[0] + .5); i <= (int)(y0 + .5) && good; i++)
        for (int j = (int)(x[1] + .5); j <= (int)(y1 + .5); j++)
          if (isinf(V[(long)MIN(i, n - 1) * m + MIN(j, m - 1)])) {
            good = 0;
            break;
          }
      if (!good || y0 > MAX(gate[0], x[0]) + 1e-6 ||
          y1 > MAX(gate[1], x[1]) + 1e-6)
        continue;
      double c = at(V, n, m, y0, y1) - 1e-3 * (y0 + y1);
      if (c < best - 1e-9) {
        best = c;
        bx[0] = n0;
        bx[1] = n1;
        bv[0] = w0;
        bv[1] = w1;
        found = 1;
      }
    }
  if (found) {
    x[0] = bx[0];
    x[1] = bx[1];
    v[0] = bv[0];
    v[1] = bv[1];
  }
  return found;
}
// Apply step until the end. Returns the ticks used, negative when it does not
// arrive.
int axis_rollout(const float *V, int n, int m, double *X, int limit, double dt,
                 double vmax, double acc) {
  double x[2] = {0, 0}, v[2] = {0, 0}, g[2] = {INFINITY, INFINITY};
  for (int k = 0; k < limit; k++) {
    X[2 * k] = x[0];
    X[2 * k + 1] = x[1];
    if (n - 1 - x[0] < .05 && m - 1 - x[1] < .05)
      return k + 1;
    if (!axis_step(V, n, m, x, v, g, dt, vmax, acc))
      return -k - 1;
  }
  return -limit;
}
// squared speed along a path q(u), from rest to rest: |q' s'| <= vel and |q'
// s'' + q'' s'^2| <= acc for every joint
void axis_profile(const double *a, const double *b, const double *vel,
                  double acc, double h, int n, int dof, double *z) {
  for (int k = 0; k < n; k++) {
    z[k] = INFINITY;
    for (int j = 0; j < dof; j++) {
      double p = fabs(a[k * dof + j]) + 1e-9, q = fabs(b[k * dof + j]) + 1e-9;
      z[k] = MIN(z[k], MIN(vel[j] * vel[j] / (p * p), .9 * acc / q));
    }
  }
  z[0] = z[n - 1] = 0;
  for (int dir = 1; dir >= -1; dir -= 2)
    for (int k = dir > 0 ? 0 : n - 1; dir > 0 ? k < n - 1 : k > 0; k += dir) {
      double g = INFINITY;
      for (int j = 0; j < dof; j++)
        g = MIN(g, (acc - fabs(b[k * dof + j]) * z[k]) /
                       (fabs(a[k * dof + j]) + 1e-9));
      z[k + dir] = MIN(z[k + dir], z[k] + 2 * h * g);
    }
}
