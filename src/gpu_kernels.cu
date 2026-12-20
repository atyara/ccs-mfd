// CUDA kernels of the ccs-dpd GPU backend (compiled at run time with NVRTC).
// Mirrors the CPU engine: cell-sorted particles (counting sort every step),
// full-shell DPD pair forces with the symmetric counter-based hash RNG, harmonic
// bonds, damped/capped electrostatics on a coarse grid of charged fragments or the mesh
// Ewald sum of Gaussian charge clouds,
// Groot–Warren modified velocity Verlet with the final kick fused into the drift.
//
// Particle layout (sorted order):
//   pos  float4 (x, y, z, type bits)    vel float4 (vx, vy, vz, id bits)
//   frc  float4 (fx, fy, fz, -)         vt  float4 (predicted v, id bits)

typedef unsigned int u32;
#define SQRT3 1.7320508f
#define BLOCK 128
#define MAXT 32   // = forcefield::MAX_TYPES

__device__ __forceinline__ u32 lowbias32(u32 x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float wrapf(float x, float l) {
    if (x >= l) x -= l; else if (x < 0.f) x += l;
    if (x >= l || x < 0.f) { x = x - l * floorf(x / l); if (x >= l || x < 0.f) x = 0.f; }
    return x;
}

__device__ __forceinline__ u32 cell_of(float x, float y, float z, int nx, int ny, int nz, float icx, float icy, float icz) {
    int ix = min((int)(x * icx), nx - 1);
    int iy = min((int)(y * icy), ny - 1);
    int iz = min((int)(z * icz), nz - 1);
    return (u32)((iz * ny + iy) * nx + ix);
}

// External probe of one species. U = A(t) (1 - r^2/R^2)^2 for r < R, else 0.
// The field acts only on the dynamics. The pressure estimator uses internal forces.
extern "C" __global__ void local_pulse(int n, int type, const float4* pos, float4* force,
                                       float lx, float ly, float lz, float cx, float cy, float cz,
                                       float inv_r2, float amplitude) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || __float_as_int(pos[i].w) != type) return;
    float x = pos[i].x - cx, y = pos[i].y - cy, z = pos[i].z - cz;
    x -= lx * nearbyintf(x / lx);
    y -= ly * nearbyintf(y / ly);
    z -= lz * nearbyintf(z / lz);
    float u = 1.f - inv_r2 * (x*x + y*y + z*z);
    if (u <= 0.f) return;
    float scale = 4.f * amplitude * inv_r2 * u;
    force[i].x += scale * x;
    force[i].y += scale * y;
    force[i].z += scale * z;
}

// ---------------------------------------------------------------- integration

// Reflecting walls at z = 0 and z = lz (non-periodic z): mirror the position, flip v_z.
__device__ __forceinline__ float reflectf(float z, float l, float& vz) {
    if (z < 0.f) { z = -z; vz = -vz; }
    if (z >= l) { z = 2.f * l - z; vz = -vz; }
    return fminf(fmaxf(z, 0.f), l * 0.9999999f);
}

// frozen: one byte per bead id; frozen beads keep their position and have zero velocity.
extern "C" __global__ void kick_drift_bin(int n, float4* pos, float4* vel, const float4* frc, const float4* fnew,
                                          const float* inv_mass, float dt, int do_kick, float lx, float ly, float lz,
                                          int nx, int ny, int nz, float icx, float icy, float icz, u32* cell, u32* count,
                                          int wallz, const unsigned char* frozen) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos[i];
    float im = inv_mass[__float_as_int(p.w)];
    float4 f;
    if (do_kick) {
        float4 v = vel[i];
        float4 fo = frc[i];
        f = fnew[i];
        float c = 0.5f * dt * im;
        v.x += c * (fo.x + f.x); v.y += c * (fo.y + f.y); v.z += c * (fo.z + f.z);
        vel[i] = v;
    } else {
        f = frc[i];
    }
    if (dt > 0.f) {
        float4 v = vel[i];
        if (frozen[__float_as_uint(v.w)]) {
            v.x = 0.f; v.y = 0.f; v.z = 0.f;
            vel[i] = v;
        } else {
            float h = 0.5f * dt * dt * im;
            p.x = wrapf(p.x + dt * v.x + h * f.x, lx);
            p.y = wrapf(p.y + dt * v.y + h * f.y, ly);
            float z = p.z + dt * v.z + h * f.z;
            if (wallz) {
                float vz = v.z;
                z = reflectf(z, lz, vz);
                if (vz != v.z) { v.z = vz; vel[i] = v; }
            } else {
                z = wrapf(z, lz);
            }
            p.z = z;
            pos[i] = p;
        }
    }
    u32 c = cell_of(p.x, p.y, p.z, nx, ny, nz, icx, icy, icz);
    cell[i] = c;
    atomicAdd(&count[c], 1u);
}

extern "C" __global__ void kick(int n, const float4* pos, float4* vel, const float4* frc, const float4* fnew,
                                const float* inv_mass, float hdt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float im = inv_mass[__float_as_int(pos[i].w)];
    float4 v = vel[i];
    float4 a = frc[i], b = fnew[i];
    float c = hdt * im;
    v.x += c * (a.x + b.x); v.y += c * (a.y + b.y); v.z += c * (a.z + b.z);
    vel[i] = v;
}

// ---------------------------------------------------------------- exclusive scan

extern "C" __global__ void scan_blocks(int n, const u32* in, u32* out, u32* bsum) {
    __shared__ u32 s[1024];
    int tid = threadIdx.x;
    int i = blockIdx.x * 1024 + tid;
    u32 v = (i < n) ? in[i] : 0u;
    s[tid] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        u32 t = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += t;
        __syncthreads();
    }
    if (i < n) out[i] = s[tid] - v;
    if (tid == 1023) bsum[blockIdx.x] = s[1023];
}

extern "C" __global__ void scan_bsum(int nb, u32* bsum) {
    __shared__ u32 s[1024];
    int tid = threadIdx.x;
    u32 v = (tid < nb) ? bsum[tid] : 0u;
    s[tid] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        u32 t = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += t;
        __syncthreads();
    }
    if (tid < nb) bsum[tid] = s[tid] - v;
}

extern "C" __global__ void scan_add(int n, u32* start, const u32* bsum, u32* cursor, u32 total) {
    int i = blockIdx.x * 1024 + threadIdx.x;
    if (i < n) {
        u32 v = start[i] + bsum[blockIdx.x];
        start[i] = v;
        cursor[i] = v;
    }
    if (i == 0) start[n] = total;
}

// ---------------------------------------------------------------- sorting

extern "C" __global__ void scatter(int n, const u32* cell, u32* cursor, u32* perm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 slot = atomicAdd(&cursor[cell[i]], 1u);
    perm[slot] = (u32)i;
}

// Deterministic order inside a cell: ascending previous index.
extern "C" __global__ void cell_sort(int ncell, const u32* start, u32* perm) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) return;
    u32 s = start[c], e = start[c + 1];
    for (u32 a = s + 1; a < e; ++a) {
        u32 v = perm[a];
        u32 k = a;
        while (k > s && perm[k - 1] > v) { perm[k] = perm[k - 1]; --k; }
        perm[k] = v;
    }
}

extern "C" __global__ void gather(int n, const u32* perm, const float4* pos, const float4* vel, const float4* frc,
                                  float4* pos2, float4* vel2, float4* frc2, float4* vt, u32* idx_of,
                                  const float* inv_mass, float ldt, const unsigned char* frozen) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 o = perm[k];
    float4 p = pos[o], v = vel[o], f = frc[o];
    pos2[k] = p; vel2[k] = v; frc2[k] = f;
    // a frozen bead is at rest for the thermostat too (no predicted velocity)
    float c = frozen[__float_as_uint(v.w)] ? 0.f : ldt * inv_mass[__float_as_int(p.w)];
    vt[k] = make_float4(v.x + c * f.x, v.y + c * f.y, v.z + c * f.z, v.w);
    idx_of[__float_as_uint(v.w)] = (u32)k;
}

// ---------------------------------------------------------------- pair + bond forces

template <bool VIRIAL>
__device__ __forceinline__ void pair_impl(int n, const float4* __restrict__ pos, const float4* __restrict__ vt,
                                          const u32* __restrict__ start, int nx, int ny, int nz, float icx, float icy,
                                          float icz, float lx, float ly, float lz, const float* __restrict__ atab,
                                          float gamma, float sigdt, u32 key, const u32* __restrict__ bstart,
                                          const u32* __restrict__ bpartner, const u32* __restrict__ idx_of,
                                          const float* __restrict__ bkk, const float* __restrict__ br0,
                                          float4* __restrict__ fout, double* vir) {
    // atab: a_ij followed by the friction factors s_ij (gamma_ij = gamma s_ij^2, sigma_ij = sigma s_ij)
    __shared__ float sa[2 * MAXT * MAXT];
    for (int t = threadIdx.x; t < 2 * MAXT * MAXT; t += blockDim.x) { sa[t] = atab[t]; }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // diagonal virial (conservative, bond) and energies, only with VIRIAL
    float wcx = 0.f, wcy = 0.f, wcz = 0.f, uc = 0.f, wbx = 0.f, wby = 0.f, wbz = 0.f, ub = 0.f;
    if (i < n) {
        float4 pi = pos[i];
        float4 vi = vt[i];
        int ti = __float_as_int(pi.w);
        u32 idi = __float_as_uint(vi.w);
        const float* arow = sa + ti * MAXT;
        const float* grow = sa + MAXT * MAXT + ti * MAXT;
        int cx = min((int)(pi.x * icx), nx - 1);
        int cy = min((int)(pi.y * icy), ny - 1);
        int cz = min((int)(pi.z * icz), nz - 1);
        float fx = 0.f, fy = 0.f, fz = 0.f;
        for (int dz = -1; dz <= 1; ++dz) {
            int zz = cz + dz; float sz = 0.f;
            if (zz < 0) { zz += nz; sz = -lz; } else if (zz >= nz) { zz -= nz; sz = lz; }
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = cy + dy; float sy = 0.f;
                if (yy < 0) { yy += ny; sy = -ly; } else if (yy >= ny) { yy -= ny; sy = ly; }
                int row = (zz * ny + yy) * nx;
                int nr; u32 a0[2], a1[2]; float sx[2];
                if (cx == 0) {
                    a0[0] = start[row + nx - 1]; a1[0] = start[row + nx]; sx[0] = -lx;
                    a0[1] = start[row]; a1[1] = start[row + 2]; sx[1] = 0.f; nr = 2;
                } else if (cx == nx - 1) {
                    a0[0] = start[row + nx - 2]; a1[0] = start[row + nx]; sx[0] = 0.f;
                    a0[1] = start[row]; a1[1] = start[row + 1]; sx[1] = lx; nr = 2;
                } else {
                    a0[0] = start[row + cx - 1]; a1[0] = start[row + cx + 2]; sx[0] = 0.f; nr = 1;
                }
                for (int r = 0; r < nr; ++r) {
                    float xs = pi.x - sx[r], ys = pi.y - sy, zs = pi.z - sz;
                    for (u32 j = a0[r]; j < a1[r]; ++j) {
                        float4 pj = pos[j];
                        float ddx = xs - pj.x, ddy = ys - pj.y, ddz = zs - pj.z;
                        float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                        if (r2 < 1.f && r2 > 1e-10f) {
                            float4 vj = vt[j];
                            float inv = rsqrtf(r2);
                            float rr = r2 * inv;
                            float w = 1.f - rr;
                            int tj = __float_as_int(pj.w);
                            float a = arow[tj];
                            float gs = grow[tj];
                            float rv = (ddx * (vi.x - vj.x) + ddy * (vi.y - vj.y) + ddz * (vi.z - vj.z)) * inv;
                            u32 idj = __float_as_uint(vj.w);
                            u32 lo = min(idi, idj), hi = max(idi, idj);
                            u32 h = lowbias32(lowbias32(lo ^ key) ^ hi);
                            float zeta = (float)(h >> 8) * (2.f * SQRT3 / 16777216.f) - SQRT3;
                            float fs = w * (a - gamma * gs * gs * w * rv + sigdt * gs * zeta) * inv;
                            fx += fs * ddx; fy += fs * ddy; fz += fs * ddz;
                            if (VIRIAL) {
                                float fc = a * w * inv;
                                wcx += fc * ddx * ddx; wcy += fc * ddy * ddy; wcz += fc * ddz * ddz;
                                uc += 0.5f * a * w * w;
                            }
                        }
                    }
                }
            }
        }
        u32 b0 = bstart[idi], b1 = bstart[idi + 1];
        for (u32 b = b0; b < b1; ++b) {
            float4 pj = pos[idx_of[bpartner[b]]];
            float r0b = br0[b], bk = bkk[b];
            float ddx = pi.x - pj.x, ddy = pi.y - pj.y, ddz = pi.z - pj.z;
            ddx -= lx * rintf(ddx / lx); ddy -= ly * rintf(ddy / ly); ddz -= lz * rintf(ddz / lz);
            float fs;
            if (r0b == 0.f) {
                fs = -bk;
                if (VIRIAL) { float r2 = ddx * ddx + ddy * ddy + ddz * ddz; ub += 0.5f * bk * r2; }
            } else {
                float r = fmaxf(sqrtf(ddx * ddx + ddy * ddy + ddz * ddz), 1e-6f);
                fs = -bk * (r - r0b) / r;
                if (VIRIAL) { float e = r - r0b; ub += 0.5f * bk * e * e; }
            }
            if (VIRIAL) { wbx += fs * ddx * ddx; wby += fs * ddy * ddy; wbz += fs * ddz * ddz; }
            fx += fs * ddx; fy += fs * ddy; fz += fs * ddz;
        }
        fout[i] = make_float4(fx, fy, fz, 0.f);
    }
    if (VIRIAL) {
        // pairs/bonds are counted from both sides -> halve on the host
        // vir = [W_c,xx, W_c,yy, W_c,zz, U_c, W_b,xx, W_b,yy, W_b,zz, U_b]
        __shared__ double red[8][BLOCK];
        red[0][threadIdx.x] = wcx; red[1][threadIdx.x] = wcy; red[2][threadIdx.x] = wcz; red[3][threadIdx.x] = uc;
        red[4][threadIdx.x] = wbx; red[5][threadIdx.x] = wby; red[6][threadIdx.x] = wbz; red[7][threadIdx.x] = ub;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s)
                for (int q = 0; q < 8; ++q) red[q][threadIdx.x] += red[q][threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            for (int q = 0; q < 8; ++q) atomicAdd(&vir[q], red[q][0]);
    }
}

extern "C" __global__ void pair_forces(int n, const float4* pos, const float4* vt, const u32* start, int nx, int ny,
                                       int nz, float icx, float icy, float icz, float lx, float ly, float lz,
                                       const float* atab, float gamma, float sigdt, u32 key, const u32* bstart,
                                       const u32* bpartner, const u32* idx_of, const float* bkk, const float* br0,
                                       float4* fout, double* vir) {
    pair_impl<false>(n, pos, vt, start, nx, ny, nz, icx, icy, icz, lx, ly, lz, atab, gamma, sigdt, key, bstart,
                     bpartner, idx_of, bkk, br0, fout, vir);
}

extern "C" __global__ void pair_forces_virial(int n, const float4* pos, const float4* vt, const u32* start, int nx,
                                              int ny, int nz, float icx, float icy, float icz, float lx, float ly,
                                              float lz, const float* atab, float gamma, float sigdt, u32 key,
                                              const u32* bstart, const u32* bpartner, const u32* idx_of,
                                              const float* bkk, const float* br0, float4* fout, double* vir) {
    pair_impl<true>(n, pos, vt, start, nx, ny, nz, icx, icy, icz, lx, ly, lz, atab, gamma, sigdt, key, bstart,
                    bpartner, idx_of, bkk, br0, fout, vir);
}

// ---------------------------------------------------------------- chains: excluded pairs, bending terms
// (chain.rs; launched only when the topology has such terms, after the pair kernel)

#define ANGLE_NT 129   // = chain::ANGLE_NT

// Force on the outer bead a of a bonded triple a-c-b with u = r_a - r_c, v = r_b - r_c and the
// table tab of U(cos theta): returns dU/dcos and writes the forces on a and b and the energy.
__device__ __forceinline__ void bend_forces(const float* tab, float ux, float uy, float uz, float vx, float vy, float vz,
                                            float* fa, float* fb, float* energy) {
    float uu = fmaxf(ux * ux + uy * uy + uz * uz, 1e-12f), vv = fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f);
    float inv = rsqrtf(uu * vv);
    float c = (ux * vx + uy * vy + uz * vz) * inv;
    float x = fminf(fmaxf((c + 1.f) * 0.5f * (ANGLE_NT - 1), 0.f), (float)(ANGLE_NT - 1));
    int k = min((int)x, ANGLE_NT - 2);
    float t = x - (float)k;
    float g0 = tab[k], g1 = tab[k + 1];
    float g = g0 + t * (g1 - g0);
    *energy = tab[ANGLE_NT + k] + (2.f / (ANGLE_NT - 1)) * t * (g0 + 0.5f * t * (g1 - g0));
    fa[0] = -g * (vx * inv - c * ux / uu); fa[1] = -g * (vy * inv - c * uy / uu); fa[2] = -g * (vz * inv - c * uz / uu);
    fb[0] = -g * (ux * inv - c * vx / vv); fb[1] = -g * (uy * inv - c * vy / vv); fb[2] = -g * (uz * inv - c * vz / vv);
}

// bex: per CSR bond entry, 1 = the conservative repulsion of the pair is taken out.
// astart / aent: per bead id the bending terms it is part of (chain::angle_csr).
// vir as in pair_forces_virial (the host halves): the excluded pairs go to the conservative
// part, the bending terms to the bonded part (the centre bead books the whole term twice).
extern "C" __global__ void chain_forces(int n, const float4* pos, const float4* vt, const u32* idx_of, float lx, float ly,
                                        float lz, const float* atab, const u32* bstart, const u32* bpartner,
                                        const float* bex, int has_ex, const u32* astart, const u32* aent,
                                        const float* btab, int has_bend, float4* fout, double* vir, int want) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 pi = pos[i];
    int ti = __float_as_int(pi.w);
    u32 idi = __float_as_uint(vt[i].w);
    float fx = 0.f, fy = 0.f, fz = 0.f;
    float wc[4] = {0.f, 0.f, 0.f, 0.f}, wb[4] = {0.f, 0.f, 0.f, 0.f};
    bool any = false;
    if (has_ex) {
        u32 b0 = bstart[idi], b1 = bstart[idi + 1];
        for (u32 b = b0; b < b1; ++b) {
            if (bex[b] == 0.f) continue;
            float4 pj = pos[idx_of[bpartner[b]]];
            float ddx = pi.x - pj.x, ddy = pi.y - pj.y, ddz = pi.z - pj.z;
            ddx -= lx * rintf(ddx / lx); ddy -= ly * rintf(ddy / ly); ddz -= lz * rintf(ddz / lz);
            float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (r2 >= 1.f || r2 <= 1e-10f) continue;
            float r = sqrtf(r2);
            float a = atab[ti * MAXT + __float_as_int(pj.w)];
            float fs = -a * (1.f - r) / r;
            fx += fs * ddx; fy += fs * ddy; fz += fs * ddz;
            wc[0] += fs * ddx * ddx; wc[1] += fs * ddy * ddy; wc[2] += fs * ddz * ddz;
            wc[3] -= 0.5f * a * (1.f - r) * (1.f - r);
            any = true;
        }
    }
    if (has_bend) {
        u32 e0 = astart[idi], e1 = astart[idi + 1];
        for (u32 e = e0; e < e1; ++e) {
            u32 code = aent[3 * e + 2];
            float4 p1 = pos[idx_of[aent[3 * e]]], p2 = pos[idx_of[aent[3 * e + 1]]];
            const float* tab = btab + (size_t)(code >> 1) * (2 * ANGLE_NT);
            float fa[3], fb[3], en;
            if ((code & 1u) == 0u) {
                // centre: partners are the two outer beads
                float ux = p1.x - pi.x, uy = p1.y - pi.y, uz = p1.z - pi.z;
                float vx = p2.x - pi.x, vy = p2.y - pi.y, vz = p2.z - pi.z;
                ux -= lx * rintf(ux / lx); uy -= ly * rintf(uy / ly); uz -= lz * rintf(uz / lz);
                vx -= lx * rintf(vx / lx); vy -= ly * rintf(vy / ly); vz -= lz * rintf(vz / lz);
                bend_forces(tab, ux, uy, uz, vx, vy, vz, fa, fb, &en);
                fx -= fa[0] + fb[0]; fy -= fa[1] + fb[1]; fz -= fa[2] + fb[2];
                wb[0] += 2.f * (ux * fa[0] + vx * fb[0]); wb[1] += 2.f * (uy * fa[1] + vy * fb[1]);
                wb[2] += 2.f * (uz * fa[2] + vz * fb[2]); wb[3] += 2.f * en;
                any = true;
            } else {
                // outer bead: partner 1 is the centre, partner 2 the other outer bead
                float ux = pi.x - p1.x, uy = pi.y - p1.y, uz = pi.z - p1.z;
                float vx = p2.x - p1.x, vy = p2.y - p1.y, vz = p2.z - p1.z;
                ux -= lx * rintf(ux / lx); uy -= ly * rintf(uy / ly); uz -= lz * rintf(uz / lz);
                vx -= lx * rintf(vx / lx); vy -= ly * rintf(vy / ly); vz -= lz * rintf(vz / lz);
                bend_forces(tab, ux, uy, uz, vx, vy, vz, fa, fb, &en);
                fx += fa[0]; fy += fa[1]; fz += fa[2];
            }
        }
    }
    if (fx != 0.f || fy != 0.f || fz != 0.f) {
        float4 f = fout[i];
        f.x += fx; f.y += fy; f.z += fz;
        fout[i] = f;
    }
    if (want && any) {
        for (int q = 0; q < 4; ++q) {
            if (wc[q] != 0.f) atomicAdd(&vir[q], (double)wc[q]);
            if (wb[q] != 0.f) atomicAdd(&vir[4 + q], (double)wb[q]);
        }
    }
}

// ---------------------------------------------------------------- electrostatics

extern "C" __global__ void elec_bin(int m, const u32* ch_ids, const float* ch_q, const u32* idx_of, const float4* pos,
                                    int gx, int gy, int gz, float igx, float igy, float igz, u32* ch_cell,
                                    u32* ch_count, float4* ch_pos, u32* ch_k) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    u32 k = idx_of[ch_ids[s]];
    float4 p = pos[k];
    u32 c = cell_of(p.x, p.y, p.z, gx, gy, gz, igx, igy, igz);
    ch_cell[s] = c;
    atomicAdd(&ch_count[c], 1u);
    ch_pos[s] = make_float4(p.x, p.y, p.z, ch_q[s]);
    ch_k[s] = k;
}

__device__ __forceinline__ float elec_force(float qq, float r, float expo, float rdamp, float cdamp, float fmax) {
    float rk = (expo == 2.f) ? r * r : powf(r, expo);
    float f = qq / rk;
    if (r <= rdamp) f *= cdamp;
    return fminf(fmaxf(f, -fmax), fmax);
}

// One warp per charged fragment: the lanes share the candidates of the 27-cell stencil
// (3 x-adjacent cells form one contiguous run of the sorted list, as in the pair kernel)
// and the forces are reduced with shuffles. Launch with m * 32 threads.
__device__ __forceinline__ void elec_pair(float4 p, float4 q, float sx, float sy, float sz, float rc2, float coupling,
                                          float expo, float rdamp, float cdamp, float fmax, float& ax, float& ay,
                                          float& az, float& wx, float& wy, float& wz) {
    float ex = p.x - (q.x + sx), ey = p.y - (q.y + sy), ez = p.z - (q.z + sz);
    float r2 = ex * ex + ey * ey + ez * ez;
    if (r2 < rc2 && r2 > 1e-12f) {
        float r = sqrtf(r2);
        float f = elec_force(coupling * p.w * q.w, r, expo, rdamp, cdamp, fmax) / r;
        ax += f * ex; ay += f * ey; az += f * ez; wx += f * ex * ex; wy += f * ey * ey; wz += f * ez * ez;
    }
}

extern "C" __global__ void elec_forces(int m, int brute, const float4* ch_pos, const u32* ch_cell, const u32* ch_start,
                                       const u32* ch_sorted, const u32* ch_k, int gx, int gy, int gz, float lx,
                                       float ly, float lz, float coupling, float expo, float rdamp, float cdamp,
                                       float fmax, float rcut, float4* fnew, double* vir, int want_vir) {
    int s = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // uniform within a warp
    int lane = threadIdx.x & 31;
    float ax = 0.f, ay = 0.f, az = 0.f, wx = 0.f, wy = 0.f, wz = 0.f;
    if (s < m) {
        float4 p = ch_pos[s];
        float rc2 = rcut * rcut;
        if (brute) {
            for (int b = lane; b < m; b += 32) {
                if (b == s) continue;
                float4 q = ch_pos[b];
                float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
                float sx = lx * rintf(dx / lx), sy = ly * rintf(dy / ly), sz = lz * rintf(dz / lz);
                elec_pair(p, q, sx, sy, sz, rc2, coupling, expo, rdamp, cdamp, fmax, ax, ay, az, wx, wy, wz);
            }
        } else {
            u32 c = ch_cell[s];
            int cx = c % gx, cy = (c / gx) % gy, cz = c / (gx * gy);
            for (int dz = -1; dz <= 1; ++dz) {
                int zz = cz + dz; float sz = 0.f;
                if (zz < 0) { zz += gz; sz = -lz; } else if (zz >= gz) { zz -= gz; sz = lz; }
                for (int dy = -1; dy <= 1; ++dy) {
                    int yy = cy + dy; float sy = 0.f;
                    if (yy < 0) { yy += gy; sy = -ly; } else if (yy >= gy) { yy -= gy; sy = ly; }
                    int row = (zz * gy + yy) * gx;
                    int nr; u32 a0[2], a1[2]; float sxr[2];
                    if (cx == 0) {
                        a0[0] = ch_start[row + gx - 1]; a1[0] = ch_start[row + gx]; sxr[0] = -lx;
                        a0[1] = ch_start[row]; a1[1] = ch_start[row + 2]; sxr[1] = 0.f; nr = 2;
                    } else if (cx == gx - 1) {
                        a0[0] = ch_start[row + gx - 2]; a1[0] = ch_start[row + gx]; sxr[0] = 0.f;
                        a0[1] = ch_start[row]; a1[1] = ch_start[row + 1]; sxr[1] = lx; nr = 2;
                    } else {
                        a0[0] = ch_start[row + cx - 1]; a1[0] = ch_start[row + cx + 2]; sxr[0] = 0.f; nr = 1;
                    }
                    for (int r = 0; r < nr; ++r) {
                        for (u32 o = a0[r] + lane; o < a1[r]; o += 32) {
                            u32 b = ch_sorted[o];
                            if ((int)b == s) continue;
                            elec_pair(p, ch_pos[b], sxr[r], sy, sz, rc2, coupling, expo, rdamp, cdamp, fmax, ax, ay, az, wx, wy, wz);
                        }
                    }
                }
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ax += __shfl_down_sync(0xffffffffu, ax, off);
        ay += __shfl_down_sync(0xffffffffu, ay, off);
        az += __shfl_down_sync(0xffffffffu, az, off);
        wx += __shfl_down_sync(0xffffffffu, wx, off);
        wy += __shfl_down_sync(0xffffffffu, wy, off);
        wz += __shfl_down_sync(0xffffffffu, wz, off);
    }
    if (lane == 0 && s < m) {
        u32 k = ch_k[s];
        float4 f = fnew[k];
        f.x += ax; f.y += ay; f.z += az;
        fnew[k] = f;
    }
    if (want_vir) {
        // vir = diagonal [W_xx, W_yy, W_zz] (pairs counted from both sides -> halve on the host)
        __shared__ double red[3][BLOCK / 32];
        int w = threadIdx.x >> 5;
        if (lane == 0) { red[0][w] = wx; red[1][w] = wy; red[2][w] = wz; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int q = 0; q < 3; ++q) {
                double t = 0.0;
                for (int j = 0; j < BLOCK / 32; ++j) t += red[q][j];
                atomicAdd(&vir[q], t);
            }
        }
    }
}

// ---------------------------------------------------------------- barostat

// Affine scaling of all positions to the new box (lx, ly, lz are the new lengths).
extern "C" __global__ void scale_pos(int n, float4* pos, float sx, float sy, float sz, float lx, float ly, float lz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos[i];
    p.x = wrapf(p.x * sx, lx);
    p.y = wrapf(p.y * sy, ly);
    p.z = wrapf(p.z * sz, lz);
    pos[i] = p;
}

// ---------------------------------------------------------------- minimisation

// Steepest descent step: displacement 0.01 per unit force, capped at max_disp.
extern "C" __global__ void min_move(int n, float4* pos, const float4* f, float max_disp, float lx, float ly, float lz,
                                    int wallz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos[i];
    float4 g = f[i];
    float fm = sqrtf(g.x * g.x + g.y * g.y + g.z * g.z);
    float s = (fm * 0.01f > max_disp) ? max_disp / fm : 0.01f;
    p.x = wrapf(p.x + s * g.x, lx);
    p.y = wrapf(p.y + s * g.y, ly);
    if (wallz) { float vz = 0.f; p.z = reflectf(p.z + s * g.z, lz, vz); }
    else p.z = wrapf(p.z + s * g.z, lz);
    pos[i] = p;
}

// ---------------------------------------------------------------- diagnostics

extern "C" __global__ void kinetic(int n, const float4* pos, const float4* vel, const float* mass, double* out) {
    __shared__ double red[4][BLOCK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    if (i < n) {
        float m = mass[__float_as_int(pos[i].w)];
        float4 v = vel[i];
        e = 0.5 * m * (v.x * v.x + v.y * v.y + v.z * v.z);
        px = m * v.x; py = m * v.y; pz = m * v.z;
    }
    red[0][threadIdx.x] = e; red[1][threadIdx.x] = px; red[2][threadIdx.x] = py; red[3][threadIdx.x] = pz;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            for (int q = 0; q < 4; ++q) red[q][threadIdx.x] += red[q][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int q = 0; q < 4; ++q) atomicAdd(&out[q], red[q][0]);
}

// ---------------------------------------------------------------- Gaussian-charge Ewald sum on a mesh
// Smooth particle mesh Ewald (Essmann et al. 1995) for the reciprocal sum, which for Gaussian
// charge clouds of width sigma (alpha = 1 / 2 sigma) is the whole interaction. Mesh layout:
// index (ix * ky + iy) * kz + iz; half spectrum (kx, ky, kz / 2 + 1) after the real-to-complex
// transform.

#define PME_ORDER 6
struct cplx { float x, y; };

// th[j]: weight of mesh point floor(u) - PME_ORDER + 1 + j for the fractional part w of u;
// dth: derivative with respect to u.
__device__ __forceinline__ void pme_bspline(float w, float* th, float* dth) {
    th[PME_ORDER - 1] = 0.f; th[1] = w; th[0] = 1.f - w;
    for (int k = 3; k < PME_ORDER; ++k) {
        float div = 1.f / (k - 1);
        th[k - 1] = div * w * th[k - 2];
        for (int l = 1; l <= k - 2; ++l) th[k - l - 1] = div * ((w + l) * th[k - l - 2] + (k - l - w) * th[k - l - 1]);
        th[0] = div * (1.f - w) * th[0];
    }
    dth[0] = -th[0];
    for (int k = 1; k < PME_ORDER; ++k) dth[k] = th[k - 1] - th[k];
    float div = 1.f / (PME_ORDER - 1);
    th[PME_ORDER - 1] = div * w * th[PME_ORDER - 2];
    for (int l = 1; l <= PME_ORDER - 2; ++l)
        th[PME_ORDER - l - 1] = div * ((w + l) * th[PME_ORDER - l - 2] + (PME_ORDER - l - w) * th[PME_ORDER - l - 1]);
    th[0] = div * (1.f - w) * th[0];
}

__device__ __forceinline__ int pme_wrap(int i, int k) {
    i %= k;
    return i < 0 ? i + k : i;
}

// Charges onto the mesh; acc[0] += q z (dipole moment along z for the slab correction).
extern "C" __global__ void pme_spread(int m, const float4* ch_pos, int kx, int ky, int kz, float sx, float sy, float sz,
                                      float* mesh, double* acc) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    float4 p = ch_pos[s];
    float ux = p.x * sx, uy = p.y * sy, uz = p.z * sz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    float wx[PME_ORDER], wy[PME_ORDER], wz[PME_ORDER], d[PME_ORDER];
    pme_bspline(ux - fx, wx, d);
    pme_bspline(uy - fy, wy, d);
    pme_bspline(uz - fz, wz, d);
    int ix = (int)fx - PME_ORDER + 1, iy = (int)fy - PME_ORDER + 1, iz = (int)fz - PME_ORDER + 1;
    for (int a = 0; a < PME_ORDER; ++a) {
        int gx = pme_wrap(ix + a, kx);
        for (int b = 0; b < PME_ORDER; ++b) {
            int gy = pme_wrap(iy + b, ky);
            float qw = p.w * wx[a] * wy[b];
            for (int c = 0; c < PME_ORDER; ++c) {
                int gz = pme_wrap(iz + c, kz);
                atomicAdd(&mesh[((size_t)gx * ky + gy) * kz + gz], qw * wz[c]);
            }
        }
    }
    atomicAdd(&acc[0], (double)p.w * (double)p.z);
}

// Multiply the transformed charge mesh with the influence function
// pref exp(-k^2 sigma^2) / k^2 * |b|^2 (pref = 4 pi Gamma / V). With want_vir:
// vir[0..3] += W_aa, vir[3] += energy.
extern "C" __global__ void pme_convolve(int kx, int ky, int kz, cplx* cm, const float* bx, const float* by,
                                        const float* bz, float lx, float ly, float lz, float pref, float sig2,
                                        int want_vir, double* vir) {
    const float TWO_PI = 6.2831853f;
    int nzh = kz / 2 + 1;
    size_t total = (size_t)kx * ky * nzh;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0.f, wxx = 0.f, wyy = 0.f, wzz = 0.f;
    if (idx < total) {
        int iz = (int)(idx % nzh);
        int iy = (int)((idx / nzh) % ky);
        int ix = (int)(idx / ((size_t)nzh * ky));
        float qx = TWO_PI * (ix <= kx / 2 ? ix : ix - kx) / lx;
        float qy = TWO_PI * (iy <= ky / 2 ? iy : iy - ky) / ly;
        float qz = TWO_PI * iz / lz;
        float k2 = qx * qx + qy * qy + qz * qz;
        float c = 0.f;
        if (ix | iy | iz) c = pref * expf(-k2 * sig2) / k2 * bx[ix] * by[iy] * bz[iz];
        cplx v = cm[idx];
        if (want_vir && c != 0.f) {
            float wgt = (iz == 0 || 2 * iz == kz) ? 1.f : 2.f;
            e = 0.5f * c * (v.x * v.x + v.y * v.y) * wgt;
            float g = 2.f * (1.f / k2 + sig2);
            wxx = e * (1.f - g * qx * qx); wyy = e * (1.f - g * qy * qy); wzz = e * (1.f - g * qz * qz);
        }
        v.x *= c; v.y *= c;
        cm[idx] = v;
    }
    if (want_vir) {
        double de = e, dx = wxx, dy = wyy, dz = wzz;
        for (int off = 16; off > 0; off >>= 1) {
            de += __shfl_down_sync(0xffffffffu, de, off);
            dx += __shfl_down_sync(0xffffffffu, dx, off);
            dy += __shfl_down_sync(0xffffffffu, dy, off);
            dz += __shfl_down_sync(0xffffffffu, dz, off);
        }
        if ((threadIdx.x & 31) == 0 && de != 0.0) {
            atomicAdd(&vir[0], dx); atomicAdd(&vir[1], dy); atomicAdd(&vir[2], dz); atomicAdd(&vir[3], de);
        }
    }
}

// Forces from the potential mesh (analytic derivative of the B-splines) into fbuf;
// acc[1..4] += sum of the forces. slab_pref = 4 pi Gamma / V of the extended box (0: periodic
// in z): dipole and net-charge correction F_z = -slab_pref q (M_z - Q z).
extern "C" __global__ void pme_gather(int m, const float4* ch_pos, int kx, int ky, int kz, float sx, float sy, float sz,
                                      const float* mesh, float slab_pref, float qtot, float4* fbuf, double* acc) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    float4 p = ch_pos[s];
    float ux = p.x * sx, uy = p.y * sy, uz = p.z * sz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    float wx[PME_ORDER], wy[PME_ORDER], wz[PME_ORDER], dx[PME_ORDER], dy[PME_ORDER], dz[PME_ORDER];
    pme_bspline(ux - fx, wx, dx);
    pme_bspline(uy - fy, wy, dy);
    pme_bspline(uz - fz, wz, dz);
    int ix = (int)fx - PME_ORDER + 1, iy = (int)fy - PME_ORDER + 1, iz = (int)fz - PME_ORDER + 1;
    float gxs = 0.f, gys = 0.f, gzs = 0.f;
    for (int a = 0; a < PME_ORDER; ++a) {
        int gx = pme_wrap(ix + a, kx);
        for (int b = 0; b < PME_ORDER; ++b) {
            int gy = pme_wrap(iy + b, ky);
            float tx = 0.f, tz = 0.f;   // sum over c of w_z phi and of dw_z phi
            for (int c = 0; c < PME_ORDER; ++c) {
                float phi = mesh[((size_t)gx * ky + gy) * kz + pme_wrap(iz + c, kz)];
                tx += wz[c] * phi; tz += dz[c] * phi;
            }
            gxs += dx[a] * wy[b] * tx; gys += wx[a] * dy[b] * tx; gzs += wx[a] * wy[b] * tz;
        }
    }
    float f0 = -p.w * sx * gxs, f1 = -p.w * sy * gys, f2 = -p.w * sz * gzs;
    if (slab_pref != 0.f) f2 -= slab_pref * p.w * ((float)acc[0] - qtot * p.z);
    fbuf[s] = make_float4(f0, f1, f2, 0.f);
    atomicAdd(&acc[1], (double)f0); atomicAdd(&acc[2], (double)f1); atomicAdd(&acc[3], (double)f2);
}

// Add the mesh forces without their mean (the analytic derivative does not conserve momentum
// exactly) to the force array.
extern "C" __global__ void pme_apply(int m, const float4* fbuf, const double* acc, const u32* ch_k, float4* fnew) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    float inv = 1.f / m;
    float4 g = fbuf[s];
    u32 k = ch_k[s];
    float4 f = fnew[k];
    f.x += g.x - (float)acc[1] * inv; f.y += g.y - (float)acc[2] * inv; f.z += g.z - (float)acc[3] * inv;
    fnew[k] = f;
}

// ---------------------------------------------------------------- electrostatics with the local permittivity
// Born energy of the charged beads in the medium around them and their interaction with the mean
// of their permittivities (born.rs). Three kernels, one warp per charged bead each:
//   born_shells  sums the weights of the neighbours in the two shells (r < 1, 1 < r < 2):
//                state = (eps_1, eps_2, S_1, S_2), s_eff = f / eps_1 + (1 - f) / eps_2
//   born_pairs   (pair term) the other charged beads within r_cut from the grid of charged beads:
//                pair energy and force on the bead, a = dU_pairs / ds_i
//   born_forces  forces through the shells onto the neighbours (atomic adds: two ions can share a
//                neighbour) and the bead
// tab rows (MAXT each): permittivity, Born energy of shell 1 and of shell 2, f. Distances by
// minimum image (box of at least 4 r_c; without periodicity in z the caller passes a huge lz).
// With want_vir: vir[0..3] += W_aa, vir[3] += energy. Launch each with m * 32 threads.

#define BORN_W2 (16.f / 81.f)

__device__ __forceinline__ float warp_sum(float v) {
    // every lane gets the same sum (the additions commute)
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// The row of cells of this lane within 2 r_c of the bead at pi: lane l takes row (y0 + l % ry,
// z0 + l / ry) of the up to 5 x 5 rows and the cells x0..x1 of it that are within reach. A cell
// is at least r_c wide; an axis with fewer than five cells is taken whole. False: no row.
__device__ __forceinline__ bool born_row(float4 pi, int lane, int nx, int ny, int nz, float icx, float icy, float icz,
                                         int& row, int& x0, int& x1) {
    int cx = min((int)(pi.x * icx), nx - 1);
    int cy = min((int)(pi.y * icy), ny - 1);
    int cz = min((int)(pi.z * icz), nz - 1);
    x0 = nx >= 5 ? cx - 2 : 0; x1 = nx >= 5 ? cx + 2 : nx - 1;
    int y0 = ny >= 5 ? cy - 2 : 0, ry = ny >= 5 ? 5 : ny;
    int z0 = nz >= 5 ? cz - 2 : 0, rz = nz >= 5 ? 5 : nz;
    if (lane >= ry * rz) return false;
    int yy = y0 + lane % ry, zz = z0 + lane / ry;
    // rem = (2 r_c)^2 minus the squared distance of the bead to this row; along x only the
    // cells within sqrt(rem)
    float rem = 4.f;
    if (ny >= 5) { float lo = yy / icy - pi.y, hi = lo + 1.f / icy, d = fmaxf(fmaxf(lo, -hi), 0.f); rem -= d * d; }
    if (nz >= 5) { float lo = zz / icz - pi.z, hi = lo + 1.f / icz, d = fmaxf(fmaxf(lo, -hi), 0.f); rem -= d * d; }
    if (rem <= 0.f) return false;
    if (nx >= 5) {
        float xr = sqrtf(rem);
        x0 = max(x0, (int)floorf((pi.x - xr) * icx));
        x1 = min(x1, (int)floorf((pi.x + xr) * icx));
    }
    yy = yy < 0 ? yy + ny : (yy >= ny ? yy - ny : yy);
    zz = zz < 0 ? zz + nz : (zz >= nz ? zz - nz : zz);
    row = (zz * ny + yy) * nx;
    return true;
}

extern "C" __global__ void born_shells(int m, const u32* ch_k, const float4* pos, const u32* start, int nx, int ny,
                                       int nz, float icx, float icy, float icz, float lx, float ly, float lz,
                                       const float* tab, float inv_eps_ref, float4* state, float* s_eff) {
    int s = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // uniform within a warp
    int lane = threadIdx.x & 31;
    if (s >= m) return;
    u32 k = ch_k[s];
    float4 pi = pos[k];
    int row, x0, x1;
    bool act = born_row(pi, lane, nx, ny, nz, icx, icy, icz, row, x0, x1);
    float ilx = 1.f / lx, ily = 1.f / ly, ilz = 1.f / lz;
    float s1 = 0.f, e1 = 0.f, s2 = 0.f, e2 = 0.f;
    if (act) {
        for (int ax = x0; ax <= x1; ++ax) {
            int c = row + (ax < 0 ? ax + nx : (ax >= nx ? ax - nx : ax));
            u32 j1 = start[c + 1];
            for (u32 j = start[c]; j < j1; ++j) {
                if (j == k) continue;
                float4 pj = pos[j];
                float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                dx -= lx * rintf(dx * ilx); dy -= ly * rintf(dy * ily); dz -= lz * rintf(dz * ilz);
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= 4.f) continue;
                float ej = tab[__float_as_int(pj.w)];
                if (r2 < 1.f) {
                    float a = 1.f - r2 * r2; a *= a;
                    s1 += a; e1 += a * ej;
                } else {
                    float a = (r2 - 1.f) * (4.f - r2); a *= BORN_W2 * a;
                    s2 += a; e2 += a * ej;
                }
            }
        }
    }
    s1 = warp_sum(s1); e1 = warp_sum(e1); s2 = warp_sum(s2); e2 = warp_sum(e2);
    if (lane == 0) {
        // an empty shell counts as the reference medium
        float er = 1.f / inv_eps_ref;
        float ep1 = s1 > 1e-6f ? e1 / s1 : er, ep2 = s2 > 1e-6f ? e2 / s2 : er;
        float f = tab[3 * MAXT + __float_as_int(pi.w)];
        state[s] = make_float4(ep1, ep2, s1, s2);
        s_eff[s] = f / ep1 + (1.f - f) / ep2;
    }
}

// Pair term of the charged bead at p (inverse permittivity si) with the one at q (sj) shifted by
// (sx, sy, sz): accumulates the energy, the force on p, its virial and a = dP / ds_i.
__device__ __forceinline__ void born_pair(float4 p, float si, float4 q, float sj, float sx, float sy, float sz,
                                          float coupling, float sigma, float uo, float uc, float w, float& a,
                                          float& fx, float& fy, float& fz, float& wx, float& wy, float& wz,
                                          float& e) {
    float dx = p.x - (q.x + sx), dy = p.y - (q.y + sy), dz = p.z - (q.z + sz);
    float u = dx * dx + dy * dy + dz * dz;
    if (u >= uc) return;
    float sp = sigma * 1.7724539f;  // sigma sqrt(pi)
    float s2i = 1.f / (sigma * sigma);
    // cloud kernel K = erf(r / 2 sigma) / r and K' / r (series below r^2 = 0.01)
    float kk, kr;
    if (u < 0.01f) {
        kk = (1.f - u * s2i * (1.f / 12.f) + u * u * s2i * s2i * (1.f / 160.f)) / sp;
        kr = (-s2i * (1.f / 6.f) + u * s2i * s2i * (1.f / 40.f)) / sp;
    } else {
        float r = sqrtf(u);
        kk = erff(0.5f * r / sigma) / r;
        kr = (expf(-0.25f * u * s2i) / sp - kk) / u;
    }
    float sw = 1.f, dsw = 0.f;
    if (u > uo) {
        float d = uc - uo, inv = 1.f / (d * d * d);
        sw = (uc - u) * (uc - u) * (uc + 2.f * u - 3.f * uo) * inv;
        dsw = -6.f * (uc - u) * (u - uo) * inv;
    }
    float qq = coupling * p.w * q.w;
    float sum = si + sj, diff = 2.f * si * sj / sum - w;
    float ek = qq * sw * kk;
    e += ek * diff;
    // g = (dP / dr) / r; the force on p is -g d
    float g = qq * diff * (2.f * dsw * kk + sw * kr);
    fx -= g * dx; fy -= g * dy; fz -= g * dz;
    wx -= g * dx * dx; wy -= g * dy * dy; wz -= g * dz * dz;
    a += ek * 2.f * sj * sj / (sum * sum);
}

extern "C" __global__ void born_pairs(int m, int brute, const float4* ch_pos, const u32* ch_cell, const u32* ch_start,
                                      const u32* ch_sorted, const u32* ch_k, int gx, int gy, int gz, float lx, float ly,
                                      float lz, const float* s_eff, float coupling, float sigma, float r_on,
                                      float r_cut, float w, float* a_out, float4* fout, double* vir, int want_vir) {
    int s = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // uniform within a warp
    int lane = threadIdx.x & 31;
    if (s >= m) return;
    float4 p = ch_pos[s];
    float si = s_eff[s];
    float uo = r_on * r_on, uc = r_cut * r_cut;
    float a = 0.f, fx = 0.f, fy = 0.f, fz = 0.f, wx = 0.f, wy = 0.f, wz = 0.f, e = 0.f;
    if (brute) {
        for (int b = lane; b < m; b += 32) {
            if (b == s) continue;
            float4 q = ch_pos[b];
            float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
            born_pair(p, si, q, s_eff[b], lx * rintf(dx / lx), ly * rintf(dy / ly), lz * rintf(dz / lz), coupling, sigma,
                      uo, uc, w, a, fx, fy, fz, wx, wy, wz, e);
        }
    } else {
        // 27 cells of the grid of charged beads (3 x-adjacent cells form one run of the sorted list)
        u32 c = ch_cell[s];
        int cx = c % gx, cy = (c / gx) % gy, cz = c / (gx * gy);
        for (int dz = -1; dz <= 1; ++dz) {
            int zz = cz + dz; float sz = 0.f;
            if (zz < 0) { zz += gz; sz = -lz; } else if (zz >= gz) { zz -= gz; sz = lz; }
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = cy + dy; float sy = 0.f;
                if (yy < 0) { yy += gy; sy = -ly; } else if (yy >= gy) { yy -= gy; sy = ly; }
                int row = (zz * gy + yy) * gx;
                int nr; u32 a0[2], a1[2]; float sxr[2];
                if (cx == 0) {
                    a0[0] = ch_start[row + gx - 1]; a1[0] = ch_start[row + gx]; sxr[0] = -lx;
                    a0[1] = ch_start[row]; a1[1] = ch_start[row + 2]; sxr[1] = 0.f; nr = 2;
                } else if (cx == gx - 1) {
                    a0[0] = ch_start[row + gx - 2]; a1[0] = ch_start[row + gx]; sxr[0] = 0.f;
                    a0[1] = ch_start[row]; a1[1] = ch_start[row + 1]; sxr[1] = lx; nr = 2;
                } else {
                    a0[0] = ch_start[row + cx - 1]; a1[0] = ch_start[row + cx + 2]; sxr[0] = 0.f; nr = 1;
                }
                for (int r = 0; r < nr; ++r) {
                    for (u32 o = a0[r] + lane; o < a1[r]; o += 32) {
                        u32 b = ch_sorted[o];
                        if ((int)b == s) continue;
                        born_pair(p, si, ch_pos[b], s_eff[b], sxr[r], sy, sz, coupling, sigma, uo, uc, w, a, fx, fy, fz,
                                  wx, wy, wz, e);
                    }
                }
            }
        }
    }
    a = warp_sum(a); fx = warp_sum(fx); fy = warp_sum(fy); fz = warp_sum(fz);
    if (want_vir) { wx = warp_sum(wx); wy = warp_sum(wy); wz = warp_sum(wz); e = warp_sum(e); }
    if (lane == 0) {
        a_out[s] = a;
        u32 k = ch_k[s];
        atomicAdd(&fout[k].x, fx); atomicAdd(&fout[k].y, fy); atomicAdd(&fout[k].z, fz);
        if (want_vir) {
            // every pair is counted from both sides
            atomicAdd(&vir[0], 0.5 * (double)wx); atomicAdd(&vir[1], 0.5 * (double)wy); atomicAdd(&vir[2], 0.5 * (double)wz);
            atomicAdd(&vir[3], 0.5 * (double)e);
        }
    }
}

extern "C" __global__ void born_forces(int m, const u32* ch_k, const float4* pos, const u32* start, int nx, int ny,
                                       int nz, float icx, float icy, float icz, float lx, float ly, float lz,
                                       const float* tab, float inv_eps_ref, const float4* state, const float* a_in,
                                       int use_a, float4* fout, double* vir, int want_vir) {
    int s = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // uniform within a warp
    int lane = threadIdx.x & 31;
    if (s >= m) return;
    u32 k = ch_k[s];
    float4 pi = pos[k];
    int ti = __float_as_int(pi.w);
    float b1 = tab[MAXT + ti], b2 = tab[2 * MAXT + ti], f = tab[3 * MAXT + ti];
    float4 st = state[s];
    float ep1 = st.x, ep2 = st.y;
    float a = use_a ? a_in[s] : 0.f;
    // dU / d eps_k = -c_k S_k
    float c1 = st.z > 1e-6f ? (b1 + a * f) / (ep1 * ep1 * st.z) : 0.f;
    float c2 = st.w > 1e-6f ? (b2 + a * (1.f - f)) / (ep2 * ep2 * st.w) : 0.f;
    float fx = 0.f, fy = 0.f, fz = 0.f, wx = 0.f, wy = 0.f, wz = 0.f;
    if (c1 != 0.f || c2 != 0.f) {
        int row, x0, x1;
        bool act = born_row(pi, lane, nx, ny, nz, icx, icy, icz, row, x0, x1);
        float ilx = 1.f / lx, ily = 1.f / ly, ilz = 1.f / lz;
        if (act) {
            for (int ax = x0; ax <= x1; ++ax) {
                int c = row + (ax < 0 ? ax + nx : (ax >= nx ? ax - nx : ax));
                u32 j1 = start[c + 1];
                for (u32 j = start[c]; j < j1; ++j) {
                    if (j == k) continue;
                    float4 pj = pos[j];
                    float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                    dx -= lx * rintf(dx * ilx); dy -= ly * rintf(dy * ily); dz -= lz * rintf(dz * ilz);
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= 4.f) continue;
                    float ej = tab[__float_as_int(pj.w)];
                    // g = (dU / dr) / r
                    float g = (r2 < 1.f) ? c1 * (ej - ep1) * 8.f * r2 * (1.f - r2 * r2)
                                         : -c2 * (ej - ep2) * BORN_W2 * 4.f * (r2 - 1.f) * (4.f - r2) * (5.f - 2.f * r2);
                    if (g != 0.f) {
                        float gx = g * dx, gy = g * dy, gz = g * dz;
                        fx -= gx; fy -= gy; fz -= gz;
                        wx -= gx * dx; wy -= gy * dy; wz -= gz * dz;
                        atomicAdd(&fout[j].x, gx); atomicAdd(&fout[j].y, gy); atomicAdd(&fout[j].z, gz);
                    }
                }
            }
        }
        fx = warp_sum(fx); fy = warp_sum(fy); fz = warp_sum(fz);
        if (want_vir) { wx = warp_sum(wx); wy = warp_sum(wy); wz = warp_sum(wz); }
    }
    if (lane == 0) {
        atomicAdd(&fout[k].x, fx); atomicAdd(&fout[k].y, fy); atomicAdd(&fout[k].z, fz);
        if (want_vir) {
            atomicAdd(&vir[0], (double)wx); atomicAdd(&vir[1], (double)wy); atomicAdd(&vir[2], (double)wz);
            atomicAdd(&vir[3], (double)(b1 * (1.f / ep1 - inv_eps_ref) + b2 * (1.f / ep2 - inv_eps_ref)));
        }
    }
}

// ---------------------------------------------------------------- long-range sum with the local permittivity
// div(eps grad phi) = -4 pi rho on the mesh of the Ewald sum (dielectric.rs has the equations):
//   eps_spread, eps_nodes, eps_faces   permittivity of the nodes from all beads (cubic B-splines) and of the faces
//   eps_charge_k                       filter of the spread charges -> right-hand side 4 pi Q / dV
//   eps_residual, eps_pre_k, eps_pre_out, eps_dir, eps_apply, eps_step
//                                      conjugate gradients, preconditioned with s L^-1 s, s = eps^-a per node
//   eps_field, eps_bead_forces         dU / d eps of the nodes and the forces on all beads through it
//   eps_phi_k, eps_gather, eps_add     potential through the filter, forces on the charges, net force removed
// Mesh layout as above; all mesh kernels run with blocks of 256 threads. The scalars of the solver stay on
// the device: sc = (E_0, r_E, p_E) of the uniform field of a slab, hist = sums of every iteration:
//   hist[0] |rhs|^2, hist[1] c = sum of eps on the z faces, hist[2] b . phi, hist[3] right-hand side of E_0,
//   hist[4 + 5 it + ...]: 0 r.z, 1 p.Ap, 2 b.p, 3 |r|^2 before iteration it, 4 sum of phi before iteration it

#define EPS_PI 3.14159265f
#define H_BB 0
#define H_C 1
#define H_BPHI 2
#define H_SLOT(it, j) (4 + 5 * (it) + (j))
#define H_RZ 0
#define H_PAP 1
#define H_BP 2
#define H_RR 3
#define H_PS 4

// Sum of v over the block, added to *out by one thread (ws: 8 doubles of shared memory per sum).
__device__ __forceinline__ void reduce_add(double v, double* ws, double* out) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int j = 0; j < (int)(blockDim.x >> 5); ++j) t += ws[j];
        if (t != 0.0) atomicAdd(out, t);
    }
}

// Cubic B-spline: weights of the nodes floor(u) - 4 + j (the same shift against the bead as the
// splines of the charges) and their derivatives with respect to u.
__device__ __forceinline__ void eps_bspline(float w, float* th, float* dth) {
    float w2 = w * w, w3 = w2 * w, v = 1.f - w;
    th[0] = v * v * v * (1.f / 6.f);
    th[1] = (3.f * w3 - 6.f * w2 + 4.f) * (1.f / 6.f);
    th[2] = (-3.f * w3 + 3.f * w2 + 3.f * w + 1.f) * (1.f / 6.f);
    th[3] = w3 * (1.f / 6.f);
    dth[0] = -0.5f * v * v;
    dth[1] = 1.5f * w2 - 2.f * w;
    dth[2] = -1.5f * w2 + w + 0.5f;
    dth[3] = 0.5f * w2;
}

// Weights and permittivity of all beads onto the nodes.
extern "C" __global__ void eps_spread(int n, const float4* pos, const float* tab, int kx, int ky, int kz, float sx,
                                      float sy, float sz, float* num, float* den) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos[i];
    float e = tab[__float_as_int(p.w)];
    float ux = p.x * sx, uy = p.y * sy, uz = p.z * sz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    float wx[4], wy[4], wz[4], d[4];
    eps_bspline(ux - fx, wx, d);
    eps_bspline(uy - fy, wy, d);
    eps_bspline(uz - fz, wz, d);
    int ix = (int)fx - 4, iy = (int)fy - 4, iz = (int)fz - 4;
    for (int a = 0; a < 4; ++a) {
        int gx = pme_wrap(ix + a, kx);
        for (int b = 0; b < 4; ++b) {
            int gy = pme_wrap(iy + b, ky);
            float w = wx[a] * wy[b];
            for (int c = 0; c < 4; ++c) {
                size_t g = ((size_t)gx * ky + gy) * kz + pme_wrap(iz + c, kz);
                float ww = w * wz[c];
                atomicAdd(&den[g], ww);
                atomicAdd(&num[g], ww * e);
            }
        }
    }
}

// num -> permittivity of the node, den -> 1 / (sum of the weights); wbg: weight of the background ebg.
extern "C" __global__ void eps_nodes(int nm, float* num, float* den, float wbg, float ebg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nm) return;
    float inv = 1.f / (wbg + den[i]);
    num[i] = (wbg * ebg + num[i]) * inv;
    den[i] = inv;
}

struct eps_nb { size_t xp, xm, yp, ym, zp, zm; };

__device__ __forceinline__ eps_nb eps_neighbours(size_t idx, int kx, int ky, int kz) {
    int iz = (int)(idx % kz);
    int iy = (int)((idx / kz) % ky);
    int ix = (int)(idx / ((size_t)kz * ky));
    size_t sx = (size_t)ky * kz, sy = (size_t)kz;
    eps_nb n;
    n.xp = ix == kx - 1 ? idx - (size_t)(kx - 1) * sx : idx + sx;
    n.xm = ix == 0 ? idx + (size_t)(kx - 1) * sx : idx - sx;
    n.yp = iy == ky - 1 ? idx - (size_t)(ky - 1) * sy : idx + sy;
    n.ym = iy == 0 ? idx + (size_t)(ky - 1) * sy : idx - sy;
    n.zp = iz == kz - 1 ? idx - (size_t)(kz - 1) : idx + 1;
    n.zm = iz == 0 ? idx + (size_t)(kz - 1) : idx - 1;
    return n;
}

// Faces towards larger indices: harmonic mean of the two nodes. hist[H_C] += sum of the z faces.
// sq = eps^-a of the node (scaling of the preconditioner).
extern "C" __global__ void eps_faces(int kx, int ky, int kz, const float* epc, float* ex, float* ey, float* ez,
                                     float* sq, float expo, double* hist) {
    __shared__ double w0[8];
    size_t total = (size_t)kx * ky * kz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double c = 0.0;
    if (idx < total) {
        eps_nb n = eps_neighbours(idx, kx, ky, kz);
        float e = epc[idx], a = epc[n.xp], b = epc[n.yp], d = epc[n.zp];
        ex[idx] = 2.f * e * a / (e + a);
        ey[idx] = 2.f * e * b / (e + b);
        float z = 2.f * e * d / (e + d);
        ez[idx] = z;
        sq[idx] = powf(e, -expo);
        c = z;
    }
    reduce_add(c, w0, &hist[H_C]);
}

// Eigenvalue of the stencil for eps = 1 (parts per axis) and the wave vector of a mode of the half spectrum.
__device__ __forceinline__ void eps_mode(size_t idx, int kx, int ky, int kz, float lx, float ly, float lz, float hx2,
                                         float hy2, float hz2, int& ix, int& iy, int& iz, float* q2, float* kf) {
    int nzh = kz / 2 + 1;
    iz = (int)(idx % nzh);
    iy = (int)((idx / nzh) % ky);
    ix = (int)(idx / ((size_t)nzh * ky));
    const float TWO_PI = 6.2831853f;
    float qx = TWO_PI * (ix <= kx / 2 ? ix : ix - kx) / lx;
    float qy = TWO_PI * (iy <= ky / 2 ? iy : iy - ky) / ly;
    float qz = TWO_PI * iz / lz;
    q2[0] = qx * qx; q2[1] = qy * qy; q2[2] = qz * qz;
    float s0 = sinf(EPS_PI * ix / kx), s1 = sinf(EPS_PI * iy / ky), s2 = sinf(EPS_PI * iz / kz);
    kf[0] = 4.f * s0 * s0 * hx2; kf[1] = 4.f * s1 * s1 * hy2; kf[2] = 4.f * s2 * s2 * hz2;
}

// Transformed spread charges: copy to cq (for the virial), then times scale D(k) (scale = 4 pi / (dV N)).
extern "C" __global__ void eps_charge_k(int kx, int ky, int kz, cplx* cm, cplx* cq, const float* bx, const float* by,
                                        const float* bz, float lx, float ly, float lz, float hx2, float hy2, float hz2,
                                        float sig2, float scale) {
    size_t total = (size_t)kx * ky * (kz / 2 + 1);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ix, iy, iz; float q2[3], kf[3];
    eps_mode(idx, kx, ky, kz, lx, ly, lz, hx2, hy2, hz2, ix, iy, iz, q2, kf);
    cplx v = cm[idx];
    cq[idx] = v;
    float d = 0.f;
    if (ix | iy | iz) {
        float k2 = q2[0] + q2[1] + q2[2];
        d = scale * expf(-0.5f * k2 * sig2) * sqrtf(bx[ix] * by[iy] * bz[iz] * (kf[0] + kf[1] + kf[2]) / k2);
    }
    v.x *= d; v.y *= d;
    cm[idx] = v;
}

// Inverse of the stencil for eps = 1 (k0 for the constant mode), with the factor 1 / N of the transform.
extern "C" __global__ void eps_pre_k(int kx, int ky, int kz, cplx* cm, float hx2, float hy2, float hz2, float k0,
                                     float inv_n) {
    size_t total = (size_t)kx * ky * (kz / 2 + 1);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ix, iy, iz; float q2[3], kf[3];
    eps_mode(idx, kx, ky, kz, 1.f, 1.f, 1.f, hx2, hy2, hz2, ix, iy, iz, q2, kf);
    float k = (ix | iy | iz) ? kf[0] + kf[1] + kf[2] : k0;
    float c = inv_n / k;
    cplx v = cm[idx];
    v.x *= c; v.y *= c;
    cm[idx] = v;
}

// (A f)_m for the field f; b_m = (eps_z[m] - eps_z[m - z]) / h_z is returned in b.
__device__ __forceinline__ float eps_stencil(size_t idx, const eps_nb& n, const float* ex, const float* ey,
                                             const float* ez, const float* f, float hx2, float hy2, float hz2,
                                             float hzi, float& b) {
    float c = f[idx];
    float ezp = ez[idx], ezm = ez[n.zm];
    b = (ezp - ezm) * hzi;
    return (ex[idx] * (c - f[n.xp]) + ex[n.xm] * (c - f[n.xm])) * hx2
         + (ey[idx] * (c - f[n.yp]) + ey[n.ym] * (c - f[n.ym])) * hy2
         + (ezp * (c - f[n.zp]) + ezm * (c - f[n.zm])) * hz2;
}

// Start of a solution from the last ones: phi <- c0 phi + c1 o1 + c2 o2, o2 <- o1, o1 <- phi (the
// same for E_0 with sc[3], sc[4]).
extern "C" __global__ void eps_predict(int nm, float* phi, float* o1, float* o2, double* sc,
                                       float c0, float c1, float c2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nm) {
        float a = phi[idx], b = o1[idx];
        phi[idx] = c0 * a + c1 * b + c2 * o2[idx];
        o2[idx] = b;
        o1[idx] = a;
    }
    if (idx == 0) {
        double a = sc[0], b = sc[3];
        sc[0] = (double)c0 * a + (double)c1 * b + (double)c2 * sc[4];
        sc[4] = b;
        sc[3] = a;
    }
}

// r = rhs - (A phi + E_0 b), with rhs in mesh; mesh <- s r for the preconditioner.
extern "C" __global__ void eps_residual(int kx, int ky, int kz, float hx2, float hy2, float hz2, float hzi,
                                        const float* ex, const float* ey, const float* ez, const float* sq,
                                        const float* phi, float* mesh, float* r, const double* sc, double* hist,
                                        int slab) {
    __shared__ double w0[8], w1[8], w2[8];
    size_t total = (size_t)kx * ky * kz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double bb = 0.0, rr = 0.0, bp = 0.0;
    if (idx < total) {
        eps_nb n = eps_neighbours(idx, kx, ky, kz);
        float b;
        float a = eps_stencil(idx, n, ex, ey, ez, phi, hx2, hy2, hz2, hzi, b);
        float rhs = mesh[idx];
        float res = rhs - a;
        if (slab) { res -= (float)sc[0] * b; bp = (double)b * phi[idx]; }
        r[idx] = res;
        mesh[idx] = res * sq[idx];
        bb = (double)rhs * rhs; rr = (double)res * res;
    }
    reduce_add(bb, w0, &hist[H_BB]);
    reduce_add(rr, w1, &hist[H_SLOT(0, H_RR)]);
    reduce_add(bp, w2, &hist[H_BPHI]);
}

// z = s mesh (in place), hist[r.z of it] += r . z. Slab: at it = 0 the residual of the equation
// of E_0, r_E = mzfac M_z - (b . phi + c E_0), with M_z = acc[0].
extern "C" __global__ void eps_pre_out(int nm, float* mesh, const float* sq, const float* r, double* sc,
                                       double* hist, const double* acc, double mzfac, int it, int slab) {
    __shared__ double w0[8];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double rz = 0.0;
    if (idx < nm) {
        float z = mesh[idx] * sq[idx];
        mesh[idx] = z;
        rz = (double)z * r[idx];
    }
    if (slab && idx == 0) {
        double c = hist[H_C];
        if (it == 0) {
            hist[3] = mzfac * acc[0];
            sc[1] = hist[3] - (hist[H_BPHI] + c * sc[0]);
            hist[H_SLOT(0, H_RR)] += sc[1] * sc[1] / c;   // no other thread writes this slot here
        }
        rz += sc[1] * sc[1] / c;
    }
    reduce_add(rz, w0, &hist[H_SLOT(it, H_RZ)]);
}

// p = z + beta p.
extern "C" __global__ void eps_dir(int nm, const float* mesh, float* p, double* sc, const double* hist, int it,
                                   int slab) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nm) return;
    float beta = 0.f;
    if (it > 0) {
        double o = hist[H_SLOT(it - 1, H_RZ)];
        beta = o > 0.0 ? (float)(hist[H_SLOT(it, H_RZ)] / o) : 0.f;
    }
    p[idx] = it > 0 ? mesh[idx] + beta * p[idx] : mesh[idx];
    if (slab && idx == 0) sc[2] = sc[1] / hist[H_C] + (it > 0 ? (double)beta * sc[2] : 0.0);
}

// ap = A p + p_E b; sums p . ap and b . p.
extern "C" __global__ void eps_apply(int kx, int ky, int kz, float hx2, float hy2, float hz2, float hzi,
                                     const float* ex, const float* ey, const float* ez, const float* p, float* ap,
                                     const double* sc, double* hist, int it, int slab) {
    __shared__ double w0[8], w1[8];
    size_t total = (size_t)kx * ky * kz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double pap = 0.0, bp = 0.0;
    if (idx < total) {
        eps_nb n = eps_neighbours(idx, kx, ky, kz);
        float b;
        float a = eps_stencil(idx, n, ex, ey, ez, p, hx2, hy2, hz2, hzi, b);
        if (slab) { a += (float)sc[2] * b; bp = (double)b * p[idx]; }
        ap[idx] = a;
        pap = (double)a * p[idx];
    }
    reduce_add(pap, w0, &hist[H_SLOT(it, H_PAP)]);
    reduce_add(bp, w1, &hist[H_SLOT(it, H_BP)]);
}

// phi += alpha p - shift, r -= alpha ap, mesh <- s r; sums |r|^2 and phi for the next slot.
// A solution whose residual is within the tolerance (|r|^2 <= tol2 |rhs|^2) stays as it is: the
// iterations that were planned beyond it change nothing (in single precision they would not
// improve a solution at the rounding error, and can spoil it).
extern "C" __global__ void eps_step(int nm, const float* p, const float* ap, float* phi, float* r, float* mesh,
                                    const float* sq, double* sc, double* hist, float shift, double tol2, int it,
                                    int slab) {
    __shared__ double w0[8], w1[8];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double rz = hist[H_SLOT(it, H_RZ)], den = hist[H_SLOT(it, H_PAP)], pe = 0.0, ape = 0.0;
    double nrm = hist[H_BB];
    if (slab) {
        pe = sc[2]; ape = hist[H_SLOT(it, H_BP)] + hist[H_C] * pe; den += pe * ape;
        if (hist[H_C] > 0.0) nrm += hist[3] * hist[3] / hist[H_C];
    }
    bool done = hist[H_SLOT(it, H_RR)] <= tol2 * nrm;
    float alpha = (!done && den > 0.0) ? (float)(rz / den) : 0.f;
    double rr = 0.0, ps = 0.0;
    if (idx < nm) {
        float f = phi[idx] + alpha * p[idx] - shift;
        phi[idx] = f;
        float res = r[idx] - alpha * ap[idx];
        r[idx] = res;
        mesh[idx] = res * sq[idx];
        rr = (double)res * res; ps = f;
    }
    if (slab && idx == 0) {
        sc[0] += (double)alpha * pe;
        double re = sc[1] - (double)alpha * ape;
        sc[1] = re;
        rr += re * re / hist[H_C];
    }
    reduce_add(rr, w0, &hist[H_SLOT(it + 1, H_RR)]);
    reduce_add(ps, w1, &hist[H_SLOT(it + 1, H_PS)]);
}

// dU / d eps of every node from the field on its six faces, divided by the sum of the weights of the node:
// ga = (dU / d eps) / W, gb = ga eps (pref = Gamma_0 dV / 8 pi). mesh <- phi (for the transform).
// With want_vir: vir[3 + d] += -pref sum over the faces normal to d of eps E^2.
extern "C" __global__ void eps_field(int kx, int ky, int kz, float hxi, float hyi, float hzi, const float* ex,
                                     const float* ey, const float* ez, const float* epc, const float* iden,
                                     const float* phi, const double* sc, float* ga, float* gb, float* mesh,
                                     float pref, int slab, int want_vir, double* vir) {
    __shared__ double w0[8], w1[8], w2[8];
    size_t total = (size_t)kx * ky * kz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    if (idx < total) {
        eps_nb n = eps_neighbours(idx, kx, ky, kz);
        float f = phi[idx];
        float e0 = slab ? (float)sc[0] : 0.f;
        float gxp = (phi[n.xp] - f) * hxi, gxm = (f - phi[n.xm]) * hxi;
        float gyp = (phi[n.yp] - f) * hyi, gym = (f - phi[n.ym]) * hyi;
        float gzp = e0 - (phi[n.zp] - f) * hzi, gzm = e0 - (f - phi[n.zm]) * hzi;
        float exp_ = ex[idx], exm_ = ex[n.xm], eyp_ = ey[idx], eym_ = ey[n.ym], ezp_ = ez[idx], ezm_ = ez[n.zm];
        gxp *= gxp; gxm *= gxm; gyp *= gyp; gym *= gym; gzp *= gzp; gzm *= gzm;
        float s = gxp * exp_ * exp_ + gxm * exm_ * exm_ + gyp * eyp_ * eyp_ + gym * eym_ * eym_
                + gzp * ezp_ * ezp_ + gzm * ezm_ * ezm_;
        float ec = epc[idx];
        float a = -pref * s / (2.f * ec * ec) * iden[idx];
        ga[idx] = a;
        gb[idx] = a * ec;
        mesh[idx] = f;
        if (want_vir) { tx = -(double)pref * exp_ * gxp; ty = -(double)pref * eyp_ * gyp; tz = -(double)pref * ezp_ * gzp; }
    }
    if (want_vir) {
        reduce_add(tx, w0, &vir[3]);
        reduce_add(ty, w1, &vir[4]);
        reduce_add(tz, w2, &vir[5]);
    }
}

// Force on every bead through the permittivity: F_j = -sum_m (eps_j ga_m - gb_m) grad w_m(r_j), added to
// fout; accf[0..3] += sum of these forces.
extern "C" __global__ void eps_bead_forces(int n, const float4* pos, const float* tab, int kx, int ky, int kz,
                                           float sx, float sy, float sz, const float* ga, const float* gb,
                                           float4* fout, double* accf) {
    __shared__ double w0[8], w1[8], w2[8];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double ax = 0.0, ay = 0.0, az = 0.0;
    if (i < n) {
        float4 p = pos[i];
        float e = tab[__float_as_int(p.w)];
        float ux = p.x * sx, uy = p.y * sy, uz = p.z * sz;
        float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
        float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
        eps_bspline(ux - fx, wx, dx);
        eps_bspline(uy - fy, wy, dy);
        eps_bspline(uz - fz, wz, dz);
        int ix = (int)fx - 4, iy = (int)fy - 4, iz = (int)fz - 4;
        float gxs = 0.f, gys = 0.f, gzs = 0.f;
        for (int a = 0; a < 4; ++a) {
            int gx = pme_wrap(ix + a, kx);
            for (int b = 0; b < 4; ++b) {
                int gy = pme_wrap(iy + b, ky);
                float t = 0.f, tz = 0.f;
                for (int c = 0; c < 4; ++c) {
                    size_t g = ((size_t)gx * ky + gy) * kz + pme_wrap(iz + c, kz);
                    float v = e * ga[g] - gb[g];
                    t += wz[c] * v; tz += dz[c] * v;
                }
                gxs += dx[a] * wy[b] * t; gys += wx[a] * dy[b] * t; gzs += wx[a] * wy[b] * tz;
            }
        }
        float f0 = -sx * gxs, f1 = -sy * gys, f2 = -sz * gzs;
        float4 f = fout[i];
        f.x += f0; f.y += f1; f.z += f2;
        fout[i] = f;
        ax = f0; ay = f1; az = f2;
    }
    reduce_add(ax, w0, &accf[0]);
    reduce_add(ay, w1, &accf[1]);
    reduce_add(az, w2, &accf[2]);
}

// Transformed potential times scale D(k) (scale = Gamma_0 / N). With want_vir the part of the virial
// from the filter: vir[a] += scale sum_k D Re[S phi*] (k_a^2 sigma^2 + k_a^2 / k^2 - K_a / K).
extern "C" __global__ void eps_phi_k(int kx, int ky, int kz, cplx* cm, const cplx* cq, const float* bx,
                                     const float* by, const float* bz, float lx, float ly, float lz, float hx2,
                                     float hy2, float hz2, float sig2, float scale, int want_vir, double* vir) {
    __shared__ double w0[8], w1[8], w2[8];
    size_t total = (size_t)kx * ky * (kz / 2 + 1);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    if (idx < total) {
        int ix, iy, iz; float q2[3], kf[3];
        eps_mode(idx, kx, ky, kz, lx, ly, lz, hx2, hy2, hz2, ix, iy, iz, q2, kf);
        cplx v = cm[idx];
        float d = 0.f;
        if (ix | iy | iz) {
            float k2 = q2[0] + q2[1] + q2[2], kk = kf[0] + kf[1] + kf[2];
            d = scale * expf(-0.5f * k2 * sig2) * sqrtf(bx[ix] * by[iy] * bz[iz] * kk / k2);
            if (want_vir) {
                cplx s = cq[idx];
                float wgt = (iz == 0 || 2 * iz == kz) ? 1.f : 2.f;
                double t = (double)d * wgt * ((double)s.x * v.x + (double)s.y * v.y);
                vx = t * (q2[0] * sig2 + q2[0] / k2 - kf[0] / kk);
                vy = t * (q2[1] * sig2 + q2[1] / k2 - kf[1] / kk);
                vz = t * (q2[2] * sig2 + q2[2] / k2 - kf[2] / kk);
            }
        }
        v.x *= d; v.y *= d;
        cm[idx] = v;
    }
    if (want_vir) {
        reduce_add(vx, w0, &vir[0]);
        reduce_add(vy, w1, &vir[1]);
        reduce_add(vz, w2, &vir[2]);
    }
}

// Forces on the charges from the filtered potential (mesh = Gamma_0 phi~) into fbuf; slab: + Gamma_0 q E_0
// along z. accf[0..3] += sum of the forces; with want_vir vir[6] += (1/2) sum q phi~.
extern "C" __global__ void eps_gather(int m, const float4* ch_pos, int kx, int ky, int kz, float sx, float sy,
                                      float sz, const float* mesh, const double* sc, float gamma0, int slab,
                                      float4* fbuf, double* accf, int want_vir, double* vir) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    float4 p = ch_pos[s];
    float ux = p.x * sx, uy = p.y * sy, uz = p.z * sz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    float wx[PME_ORDER], wy[PME_ORDER], wz[PME_ORDER], dx[PME_ORDER], dy[PME_ORDER], dz[PME_ORDER];
    pme_bspline(ux - fx, wx, dx);
    pme_bspline(uy - fy, wy, dy);
    pme_bspline(uz - fz, wz, dz);
    int ix = (int)fx - PME_ORDER + 1, iy = (int)fy - PME_ORDER + 1, iz = (int)fz - PME_ORDER + 1;
    float gxs = 0.f, gys = 0.f, gzs = 0.f, pot = 0.f;
    for (int a = 0; a < PME_ORDER; ++a) {
        int gx = pme_wrap(ix + a, kx);
        for (int b = 0; b < PME_ORDER; ++b) {
            int gy = pme_wrap(iy + b, ky);
            float tx = 0.f, tz = 0.f;
            for (int c = 0; c < PME_ORDER; ++c) {
                float phi = mesh[((size_t)gx * ky + gy) * kz + pme_wrap(iz + c, kz)];
                tx += wz[c] * phi; tz += dz[c] * phi;
            }
            gxs += dx[a] * wy[b] * tx; gys += wx[a] * dy[b] * tx; gzs += wx[a] * wy[b] * tz;
            pot += wx[a] * wy[b] * tx;
        }
    }
    float f0 = -p.w * sx * gxs, f1 = -p.w * sy * gys, f2 = -p.w * sz * gzs;
    if (slab) f2 += gamma0 * p.w * (float)sc[0];
    fbuf[s] = make_float4(f0, f1, f2, 0.f);
    atomicAdd(&accf[0], (double)f0); atomicAdd(&accf[1], (double)f1); atomicAdd(&accf[2], (double)f2);
    if (want_vir) atomicAdd(&vir[6], 0.5 * (double)p.w * (double)pot);
}

// Add the forces on the charges. The mesh does not conserve momentum exactly: the net force (on the
// charges and through the permittivity) is taken from the charged beads, as in pme_apply (spread
// over all beads it would be lost in the rounding of their pair forces).
extern "C" __global__ void eps_add(int m, const float4* fbuf, const u32* ch_k, const double* accf, float4* fout) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    float inv = 1.f / m;
    float4 g = fbuf[s];
    u32 k = ch_k[s];
    float4 f = fout[k];
    f.x += g.x - (float)accf[0] * inv; f.y += g.y - (float)accf[1] * inv; f.z += g.z - (float)accf[2] * inv;
    fout[k] = f;
}
