// The shape constants reflect Qwen4's B8 verification layout, not a GPU model.
// Warp reductions mirror the original tile LSE. Keep subtraction explicitly
// rounded: contracting division/subtraction changes the top-p boundary.
// One launch, no cooperative grid or host round trip. A warp owns the
// original 1024-way interleaved tile. The last CTA of a row finishes it.
using U = unsigned int;
using Key = unsigned long long;
constexpr U FULL = 0xffffffffu;
constexpr int NT = 243, V = 248320, W = 8, G = (NT + W - 1) / W;
__device__ inline float neg_inf() { return __int_as_float(0xff800000); }
__device__ inline float fast_exp(float a) {
  float v;
  a *= 1.4426950408889634f;
  asm("ex2.approx.f32 %0, %1;" : "=f"(v) : "f"(a));
  return v;
}
__device__ inline float fast_div(float a, float b) {
  float v;
  asm("div.full.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
  return v;
}
__device__ inline float wmax(float a) {
#pragma unroll
  for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(FULL, a, i));
  return a;
}
__device__ inline float wsum(float a) {
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(FULL, a, i);
  return a;
}
__device__ inline U key32(float f) {
  U u = __float_as_uint(f == 0.f ? 0.f : f);
  return u ^ ((u >> 31) ? FULL : 0x80000000u);
}
__device__ inline float unkey(U u) {
  return __uint_as_float(u ^ ((u >> 31) ? 0x80000000u : FULL));
}
template <typename T>
__device__ inline T descending(T x, T* shared, int i) {
// Total order includes the original vocabulary ID in the low word.
#pragma unroll
  for (int n = 2; n <= 256; n *= 2) {
#pragma unroll
    for (int step = n >> 1; step; step >>= 1) {
      T y;
      if (step < 32)
        y = __shfl_xor_sync(FULL, x, step);
      else {
        shared[i] = x;
        __syncthreads();
        y = shared[i ^ step];
        __syncthreads();
      }
      bool high = ((i & n) == 0) == ((i & step) == 0);
      x = (high == (x < y)) ? y : x;
    }
  }
  return x;
}
__device__ inline float lse_sum(const float* p, int row, int lane) {
  // Preserve the 4-wide aligned reductions of the 243 FP32 tile masses.
  int shift = (row * NT) & 3;
  int head = (-shift) & 3;
  float aa = (shift && lane >= shift && lane < 4) ? p[lane - shift] : 0.f;
  float bb = 0.f, cc = 0.f, dd = 0.f;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    int base = head + 4 * (lane + 32 * j);
    if (base + 3 < NT) {
      aa += p[base];
      bb += p[base + 1];
      cc += p[base + 2];
      dd += p[base + 3];
    }
  }
  int tail = NT - ((NT - head) & 3);
  if (tail + lane < NT) aa += p[tail + lane];
  return wsum(((aa + bb) + cc) + dd);
}
__device__ inline int arrive(int* counter) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
               : "=r"(old)
               : "l"(counter)
               : "memory");
  return old;
}

extern "C" __global__ void verify_row(const float* X, const float* Temps, const int* TopK,
                                      const float* TopP, const float* MinP,
                                      const unsigned char* Greedy, float* Tile, float* Peaks,
                                      int* Counters, long long* Ids, float* Raw, int* Count,
                                      float* LSE, int* Certificate, float* Boundary,
                                      float* Weights, int joint) {
  int row = blockIdx.y, req = row / 8, tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  int tile = blockIdx.x * W + warp;
  // B8 with 1,082 requests already crosses the signed 32-bit element limit.
  const float* x = X + static_cast<long long>(row) * V;
  float *ls = Tile + row * NT, *peaks = Peaks + row * NT * 8;
  float temp = fmaxf(Temps[req], 1.e-5f);
  float low = neg_inf();
  if (tile < NT) {
    float4 v[8];
    float top = low;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int g = (lane + 32 * i) * NT + tile;
      v[i] =
          (g < V / 4) ? reinterpret_cast<const float4*>(x)[g] : make_float4(low, low, low, low);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float4 u = v[i];
      float mx = wmax(fmaxf(fmaxf(u.x, u.y), fmaxf(u.z, u.w)));
      if (lane == 0) peaks[tile * 8 + i] = mx;
      top = fmaxf(top, mx);
    }
    float m = fast_div(top, temp);
    float safe = isfinite(m) ? m : 0.f;
    float partial[4];
#pragma unroll
    for (int component = 0; component < 4; component++) {
      float a[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float u = component == 0   ? v[j].x
                  : component == 1 ? v[j].y
                  : component == 2 ? v[j].z
                                   : v[j].w;
        a[j] = fast_exp(__fsub_rn(fast_div(u, temp), safe));
      }
      float p = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
#pragma unroll
      for (int d = 4; d; d >>= 1) p += __shfl_xor_sync(FULL, p, d);
      partial[component] = p;
    }
    float p = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    p += __shfl_xor_sync(FULL, p, 16);
    p += __shfl_xor_sync(FULL, p, 8);
    // A bad tile must not be discarded as if all of its values were masked.
    // Propagate it into the row certificate and leave it to the dense path.
    if (lane == 0) ls[tile] = !isfinite(p) ? -low : ((p > 0.f) ? safe + logf(p) : low);
  }
  __shared__ int last, total, n_groups, accepted, unsafe, strict_count;
  __shared__ float maxs[256], masses[256], denom, threshold;
  __shared__ int active[NT * 8];
  __shared__ Key candidates[256], scratch[256];
  __shared__ U scratch32[256];
  __syncthreads();
  if (!tid) last = arrive(Counters + row) == G - 1;
  __syncthreads();
  if (!last) return;

  // A tile maximum lower-bounds its best token. Hence the 65th maximum
  // lower-bounds the global 65th value. Revisit all subgroups that can
  // exceed it. All values equal to the bound are always excluded by
  // strict coverage, even when fewer than 65 values are above it.
  float own = tid < NT ? ls[tid] : low, local = low;
  if (tid < NT) {
#pragma unroll
    for (int j = 0; j < 8; j++) local = fmaxf(local, peaks[tid * 8 + j]);
  }
  float wm = wmax(own);
  if (lane == 0) maxs[warp] = wm;
  if (!tid) {
    n_groups = 0;
    total = 0;
    unsafe = 0;
  }
  __syncthreads();
  float big = wmax(lane < 8 ? maxs[lane] : low);
  float safe_big = isfinite(big) ? big : 0.f;
  masses[tid] = expf(own - safe_big);
  U ranked = descending<U>(key32(local), scratch32, tid);
  if (tid == 64) threshold = unkey(ranked);
  __syncthreads();
  if (!warp) {
    float sum = lse_sum(masses, row, lane);
    if (!lane) {
      denom = safe_big + logf(fmaxf(sum, 1.e-30f));
      LSE[row] = denom;
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int seg = tid + j * 256;
    bool keep = seg < NT * 8 && peaks[seg] > threshold;
    U mask = __ballot_sync(FULL, keep);
    if (mask) {
      int start = 0;
      if (!lane) start = atomicAdd(&n_groups, __popc(mask));
      start = __shfl_sync(FULL, start, 0);
      if (keep) active[start + __popc(mask & ((1u << lane) - 1))] = seg;
    }
  }
  __syncthreads();
  for (int k = warp; k < n_groups; k += 8) {
    int seg = active[k], g = (seg % 8 * 32 + lane) * NT + seg / 8;
    float4 v =
        g < V / 4 ? reinterpret_cast<const float4*>(x)[g] : make_float4(low, low, low, low);
#pragma unroll
    for (int c = 0; c < 4; c++) {
      float f = c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
      bool keep = (f > threshold);
      U mask = __ballot_sync(FULL, keep);
      if (mask) {
        int start = 0;
        if (!lane) start = atomicAdd(&total, __popc(mask));
        start = __shfl_sync(FULL, start, 0);
        int dest = start + __popc(mask & ((1u << lane) - 1));
        if (keep && dest < 256) candidates[dest] = (Key(key32(f)) << 32) | Key(~U(g * 4 + c));
      }
    }
  }
  __syncthreads();
  // A failed certificate sends the entire batch to the existing exact
  // full-vocabulary sampler. Never sample a truncated overflow buffer.
  Key pair = tid < total ? candidates[tid] : Key(0);
  pair = descending<Key>(pair, scratch, tid);
  candidates[tid] = pair;
  __syncthreads();
  if (tid < 64) {
    int id = pair ? int(~U(pair)) : 0;
    float val = pair ? unkey(U(pair >> 32)) : low;
    int t = (id / 4) % NT;
    int before = 0;
#pragma unroll 4
    for (int j = 0; j < 64; j++)
      before += int(j < tid && int((~U(candidates[j])) / 4 % NT) == t);
    maxs[tid] = before >= 8 ? val : low;
    Ids[row * 64 + tid] = id;
    masses[tid] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float bd = candidates[64] ? unkey(U(candidates[64] >> 32)) : low;
    bd = wmax(fmaxf(fmaxf(threshold, bd), fmaxf(maxs[lane], maxs[lane + 32])));
    float a = masses[lane], b = masses[lane + 32];
    float u = expf(__fdiv_rn(a, temp) - denom), v = expf(__fdiv_rn(b, temp) - denom);
    Raw[row * 64 + lane] = u;
    Raw[row * 64 + lane + 32] = v;
    maxs[lane] = u;
    maxs[lane + 32] = v;
    int n = __popc(__ballot_sync(FULL, a > bd)) + __popc(__ballot_sync(FULL, b > bd));
    float mass = wsum((a > bd ? u : 0.f) + (b > bd ? v : 0.f));
    if (!lane) {
      int k = TopK[req];
      float p = TopP[req], mp = MinP[req];
      float outside = expf(__fdiv_rn(bd, temp) - denom);
      float margin = joint ? fmaxf(1.e-5f, 4.e-6f + 2.4e-7f * fabsf(denom)) : 1.e-5f;
      bool cert = (Greedy[req] && n > 0) || (k > 0 && k <= n) ||
                  (n > 0 && p < .999999f && mass > p + margin) ||
                  (n > 0 && mp > 0.f && outside < (u * mp) * (1.f - margin)) ||
                  (n > 0 && outside == 0.f);
      Count[row] = n;
      Boundary[row] = bd;
      accepted = cert && total <= 256 && isfinite(denom) && isfinite(big) && total > 0;
      strict_count = n;
      threshold = bd;
    }
  }
  __syncthreads();
  if (joint && tid < 64) {
    float v = maxs[tid], maximum = maxs[0];
    int rank = 0;
    float above = 0.f;
#pragma unroll 8
    for (int j = 0; j < 64; j++) {
      float w = maxs[j];
      rank += int(w > v);
      above += w > v ? w : 0.f;
    }
    int k = TopK[req];
    float p = TopP[req], minp = MinP[req];
    bool valid = tid < strict_count;
    bool in_k = k <= 0 || rank < k;
    bool keep = valid && in_k && (p >= 1.f || above < p) && v >= maximum * minp;
    bool greedy = Greedy[req];
    Weights[row * 64 + tid] = (greedy ? tid == 0 : keep) ? v : 0.f;
    float slack = 4.e-6f + 2.4e-7f * fabsf(denom);
    bool near_p = (p < 1.f && fabsf(above - p) <= slack);
    bool near_m = (minp > 0.f && fabsf(v - minp * maximum) <= slack * maximum);
    bool risk = fabsf(denom) > 512.f || maximum > 1.00001f || maximum <= 0.f;
    // A strict raw-logit boundary can split a whole tie in FP32 softmax.
    // Also guard distinct adjacent scores within the retained prefix: their
    // ordering in exp(score - LSE) can differ from dense softmax. Exact
    // raw ties are safe and common with BF16 model output.
    float next = tid + 1 < strict_count ? masses[tid + 1] : threshold;
    float gap = masses[tid] - next;
    bool near_tie = keep && gap > 0.f &&
                    (gap <= slack * temp || (v > 0.f && v < 1.e-35f));
    risk |= near_tie;
    if (__any_sync(FULL, !greedy && (risk || (valid && in_k && (near_p || near_m)))) && !lane)
      atomicExch(&unsafe, 1);
  }
  __syncthreads();
  if (!tid) {
    bool ok = accepted && !unsafe;
    Certificate[row] = int(ok);
    // One writer for the first failure or the final success. The sum
    // stays negative after any failure, regardless of CTA ordering.
    int rows = gridDim.y;
    int prev = atomicAdd(Counters + rows, ok ? 1 : -rows);
    if ((!ok && prev >= 0) || (ok && prev == rows - 1)) Certificate[rows] = int(ok);
  }
}
