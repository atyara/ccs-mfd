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
    __shared__ float sa[MAXT * MAXT];
    for (int t = threadIdx.x; t < MAXT * MAXT; t += blockDim.x) { sa[t] = atab[t]; }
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
                            float a = arow[__float_as_int(pj.w)];
                            float rv = (ddx * (vi.x - vj.x) + ddy * (vi.y - vj.y) + ddz * (vi.z - vj.z)) * inv;
                            u32 idj = __float_as_uint(vj.w);
                            u32 lo = min(idi, idj), hi = max(idi, idj);
                            u32 h = lowbias32(lowbias32(lo ^ key) ^ hi);
                            float zeta = (float)(h >> 8) * (2.f * SQRT3 / 16777216.f) - SQRT3;
                            float fs = w * (a - gamma * w * rv + sigdt * zeta) * inv;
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
