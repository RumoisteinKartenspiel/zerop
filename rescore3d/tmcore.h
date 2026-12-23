// shared by tmr.cpp and zresc.cpp: TM-score superposition of an alignment and TM-align's dynamic programming, vectorised
#pragma once
struct Chain { int L = 0; const float *x = 0, *y = 0, *z = 0; vector<float> own; void set(const char* c, int l) { L = l; own.resize(3 * (size_t)l); memcpy(own.data(), c, 12 * (size_t)l); x = own.data(); y = x + l; z = y + l; } };
struct Rot { float r[9], t[3]; };
static inline float d0of(int L) { return L <= 21 ? 0.5f : max(0.5f, 1.24f * cbrtf(L - 15.f) - 1.8f); }

// weighted Kabsch: finds R,t with R*a+t ~ b; quaternion of the largest eigenvalue (Newton on the characteristic polynomial, Theobald 2005)
static bool fit(const float* ax, const float* ay, const float* az, const float* bx, const float* by, const float* bz, const float* w, int n, Rot& o) {
  float W = 0, cax = 0, cay = 0, caz = 0, cbx = 0, cby = 0, cbz = 0, xx = 0, xy = 0, xz = 0, yx = 0, yy = 0, yz = 0, zx = 0, zy = 0, zz = 0, ga = 0, gb = 0;
  const float ox = ax[0], oy = ay[0], oz = az[0], px = bx[0], py = by[0], pz = bz[0];   // local origin for float accuracy
#pragma omp simd reduction(+ : W, cax, cay, caz, cbx, cby, cbz, xx, xy, xz, yx, yy, yz, zx, zy, zz, ga, gb)
  for (int i = 0; i < n; ++i) { float a = ax[i] - ox, b = ay[i] - oy, c = az[i] - oz, d = bx[i] - px, e = by[i] - py, f = bz[i] - pz, v = w[i]; W += v; cax += v * a; cay += v * b; caz += v * c; cbx += v * d; cby += v * e; cbz += v * f;
    xx += v * a * d; xy += v * a * e; xz += v * a * f; yx += v * b * d; yy += v * b * e; yz += v * b * f; zx += v * c * d; zy += v * c * e; zz += v * c * f; ga += v * (a * a + b * b + c * c); gb += v * (d * d + e * e + f * f); }
  if (!(W > 1e-6f)) return false;
  double iw = 1. / W, Ax = cax * iw, Ay = cay * iw, Az = caz * iw, Bx = cbx * iw, By = cby * iw, Bz = cbz * iw;
  double Sxx = xx - W * Ax * Bx, Sxy = xy - W * Ax * By, Sxz = xz - W * Ax * Bz, Syx = yx - W * Ay * Bx, Syy = yy - W * Ay * By, Syz = yz - W * Ay * Bz, Szx = zx - W * Az * Bx, Szy = zy - W * Az * By, Szz = zz - W * Az * Bz;
  double E0 = .5 * (ga - W * (Ax * Ax + Ay * Ay + Az * Az) + gb - W * (Bx * Bx + By * By + Bz * Bz)); if (!(E0 > 1e-9)) return false;
  double K[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx}, {0, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz}, {0, 0, -Sxx + Syy - Szz, Syz + Szy}, {0, 0, 0, -Sxx - Syy + Szz}};
  for (int i = 0; i < 4; ++i) for (int j = 0; j < i; ++j) K[i][j] = K[j][i];
  double c2 = 0; for (int i = 0; i < 9; ++i) c2 += 0; c2 = -2 * (Sxx * Sxx + Sxy * Sxy + Sxz * Sxz + Syx * Syx + Syy * Syy + Syz * Syz + Szx * Szx + Szy * Szy + Szz * Szz);
  double c1 = -8 * (Sxx * (Syy * Szz - Syz * Szy) - Sxy * (Syx * Szz - Syz * Szx) + Sxz * (Syx * Szy - Syy * Szx));
  auto m2 = [&](int a, int b, int c, int d) { return K[a][c] * K[b][d] - K[a][d] * K[b][c]; };
  double c0 = m2(0, 1, 0, 1) * m2(2, 3, 2, 3) - m2(0, 1, 0, 2) * m2(2, 3, 1, 3) + m2(0, 1, 0, 3) * m2(2, 3, 1, 2) + m2(0, 1, 1, 2) * m2(2, 3, 0, 3) - m2(0, 1, 1, 3) * m2(2, 3, 0, 2) + m2(0, 1, 2, 3) * m2(2, 3, 0, 1);
  double l = E0; for (int i = 0; i < 50; ++i) { double l2 = l * l, b = (l2 + c2) * l, a = b + c1, dd = 2 * l2 * l + b + a; if (dd == 0) break; double s = (a * l + c0) / dd; l -= s; if (fabs(s) < 1e-7 * fabs(l)) break; }
  for (int i = 0; i < 4; ++i) K[i][i] -= l;
  double q[4], best = 0;   // eigenvector: the largest column of the adjugate
  for (int c = 0; c < 4; ++c) { double v[4]; int R[3], k = 0; for (int i = 0; i < 4; ++i) if (i != c) R[k++] = i;
    for (int j = 0; j < 4; ++j) { int C[3]; k = 0; for (int i = 0; i < 4; ++i) if (i != j) C[k++] = i;
      double m = K[R[0]][C[0]] * m2(R[1], R[2], C[1], C[2]) - K[R[0]][C[1]] * m2(R[1], R[2], C[0], C[2]) + K[R[0]][C[2]] * m2(R[1], R[2], C[0], C[1]); v[j] = ((c + j) & 1) ? -m : m; }
    double s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]; if (s > best) { best = s; memcpy(q, v, sizeof q); } }
  if (!(best > 0)) return false;
  double s = 1 / sqrt(best), a = q[0] * s, b = q[1] * s, c = q[2] * s, d = q[3] * s;
  double M[9] = {a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c), 2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b), 2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d};
  Ax += ox; Ay += oy; Az += oz; Bx += px; By += py; Bz += pz; for (int i = 0; i < 9; ++i) o.r[i] = (float)M[i];
  o.t[0] = (float)(Bx - M[0] * Ax - M[1] * Ay - M[2] * Az); o.t[1] = (float)(By - M[3] * Ax - M[4] * Ay - M[5] * Az); o.t[2] = (float)(Bz - M[6] * Ax - M[7] * Ay - M[8] * Az); return true;
}
struct Buf { vector<float> a[6], w, best; vector<float> row, S; vector<uint8_t> dir; vector<int> qi, ti; };
static float tmw(Buf& b, int n, const Rot& R, float id2, float* w) {   // sum of 1/(1+d2/d0^2); w = its square per pair
  const float *ax = b.a[0].data(), *ay = b.a[1].data(), *az = b.a[2].data(), *bx = b.a[3].data(), *by = b.a[4].data(), *bz = b.a[5].data(); float s = 0;
#pragma omp simd reduction(+ : s)
  for (int i = 0; i < n; ++i) { float dx = R.r[0] * ax[i] + R.r[1] * ay[i] + R.r[2] * az[i] + R.t[0] - bx[i], dy = R.r[3] * ax[i] + R.r[4] * ay[i] + R.r[5] * az[i] + R.t[1] - by[i], dz = R.r[6] * ax[i] + R.r[7] * ay[i] + R.r[8] * az[i] + R.t[2] - bz[i];
    float v = 1.f / (1.f + (dx * dx + dy * dy + dz * dz) * id2); s += v; w[i] = v * v; }
  return s;
}
static void load(Buf& b, const Chain& q, const Chain& t) {
  int n = b.qi.size(); for (auto& v : b.a) if ((int)v.size() < n) v.resize(n + 64); if ((int)b.w.size() < n) b.w.resize(n + 64);
  for (int i = 0; i < n; ++i) { int j = b.qi[i], k = b.ti[i]; b.a[0][i] = t.x[k]; b.a[1][i] = t.y[k]; b.a[2][i] = t.z[k]; b.a[3][i] = q.x[j]; b.a[4][i] = q.y[j]; b.a[5][i] = q.z[j]; }
}
static float climb(Buf& b, int n, float id2, Rot& R, int it, float s0) {   // fixed-point iteration from R (weights already in b.w)
  float best = s0; Rot c;
  for (int i = 0; i < it; ++i) { if (!fit(b.a[0].data(), b.a[1].data(), b.a[2].data(), b.a[3].data(), b.a[4].data(), b.a[5].data(), b.w.data(), n, c)) break; float s = tmw(b, n, c, id2, b.w.data()); if (s > best) { bool stop = s < best * 1.001f; best = s; R = c; if (stop) break; } else break; }
  return best;
}
static float superpose(Buf& b, float id2, Rot& R, int seeds) {   // seeds: 0 all pairs; 1 + halves; 2 + quarters
  int n = b.qi.size(); if (n < 3) return 0; float best = 0; vector<float>& one = b.best; if ((int)one.size() < n) one.assign(n + 64, 1.f);
  for (int lev = 0; lev <= seeds; ++lev) { int m = n >> lev; if (lev && m < 8) break; int step = lev ? max(1, m / 2) : n;
    for (int s = 0; s + m <= n; s += step) { Rot c; if (!fit(&b.a[0][s], &b.a[1][s], &b.a[2][s], &b.a[3][s], &b.a[4][s], &b.a[5][s], one.data(), m, c)) continue; float v = tmw(b, n, c, id2, b.w.data()); v = climb(b, n, id2, c, 12, v); if (v > best) { best = v; R = c; } } }
  return best;
}
static void realign(Buf& b, const Chain& q, const Chain& t, const Rot& R, float id2) {   // TM-align's dynamic programming (gap opening -0.6, extension 0, end gaps free), by antidiagonals
  const bool sw = q.L < t.L; const int n = sw ? t.L : q.L, m = sw ? q.L : t.L;   // columns j = shorter chain
  const int W = m + 24; b.S.resize(6 * (size_t)(n + 24) + 10 * (size_t)W); float *X = b.S.data(), *Y = X + n + 24, *Z = Y + n + 24, *U = Z + n + 24, *V = U + W, *G = V + W, *h0 = G + W, *h1 = h0 + W, *h2 = h1 + W, *p1 = h2 + W, *p0 = p1 + W;
  auto put = [&](const Chain& a, bool rot, bool rev, float* x, float* y, float* z) { const int L = a.L;
#pragma omp simd
    for (int j = 0; j < L; ++j) { const int k = rev ? L - 1 - j : j; const float u = a.x[k], v = a.y[k], w = a.z[k]; x[j] = rot ? R.r[0] * u + R.r[1] * v + R.r[2] * w + R.t[0] : u; y[j] = rot ? R.r[3] * u + R.r[4] * v + R.r[5] * w + R.t[1] : v; z[j] = rot ? R.r[6] * u + R.r[7] * v + R.r[8] * w + R.t[2] : w; } };
  put(sw ? t : q, sw, true, X, Y, Z); put(sw ? q : t, !sw, false, U, V, G);   // rows reversed, so both run forward along an antidiagonal
  const float go = 0.6f; b.dir.resize((size_t)(n + m + 1) * W); for (int j = 0; j <= m; ++j) h0[j] = h1[j] = h2[j] = p0[j] = p1[j] = 0;
  for (int d = 2; d <= n + m; ++d) { const int lo = max(1, d - n), hi = min(m, d - 1); uint8_t* D = &b.dir[(size_t)d * W]; const float *x = X + (n - d), *y = Y + (n - d), *z = Z + (n - d);   // row i = d - j has reversed index n - d + j
    h1[0] = 0; p1[0] = 0; if (d - 1 <= m) { h1[d - 1] = 0; p1[d - 1] = 0; } if (d - 2 <= m) h2[d - 2] = 0; h2[0] = 0;
#pragma omp simd
    for (int j = lo; j <= hi; ++j) { const float dx = x[j] - U[j - 1], dy = y[j] - V[j - 1], dz = z[j] - G[j - 1], h = h2[j - 1] + 1.f / (1.f + (dx * dx + dy * dy + dz * dz) * id2), v = h1[j] - p1[j], l = h1[j - 1] - p1[j - 1], g = v >= l ? v : l;
      h0[j] = h >= g ? h : g; p0[j] = h >= g ? go : 0.f; D[j] = h >= g ? 0 : (v >= l ? 1 : 2); }
    float* r = h2; h2 = h1; h1 = h0; h0 = r; swap(p0, p1); }
  b.qi.clear(); b.ti.clear(); int i = n, j = m; while (i > 0 && j > 0) { uint8_t k = b.dir[(size_t)(i + j) * W + j]; if (k == 0) { --i; --j; b.qi.push_back(sw ? j : i); b.ti.push_back(sw ? i : j); } else if (k == 1) --i; else --j; }
  reverse(b.qi.begin(), b.qi.end()); reverse(b.ti.begin(), b.ti.end());
}
