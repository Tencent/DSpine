"""Two Metal kernels that use packed (affine, group 64) vocabulary rows without unpacking them to memory."""

from __future__ import annotations

from typing import Optional

import mlx.core as mx

_HEADER = r"""
template <int BITS>
inline uint unpack(const device uint8_t* p, uint i) {
  if (BITS == 8) return p[i];
  if (BITS == 4) return (p[i >> 1] >> ((i & 1) * 4)) & 15u;
  const device uint8_t* q = p + (i >> 2) * 3;              // 6-bit: 4 values in 3 bytes
  uint v = uint(q[0]) | (uint(q[1]) << 8) | (uint(q[2]) << 16);
  return (v >> ((i & 3) * 6)) & 63u;
}
"""

# one simdgroup per row; lane g handles quantization group g
_DOT = r"""
  uint s = thread_position_in_grid.y;
  uint k = thread_position_in_grid.x / 32;
  uint g = thread_position_in_grid.x % 32;
  constexpr uint RB = H / 8 * BITS, GB = 8 * BITS;
  size_t id = ids[s * KN + k];
  const device uint8_t* r = (const device uint8_t*)w + id * RB + g * GB;
  float sc = float(scales[id * 32 + g]), bi = float(biases[id * 32 + g]);
  const device float* xp = x + s * H + g * 64;
  float acc = 0;
  for (uint i = 0; i < 64; ++i) acc += float(bfloat(sc * float(unpack<BITS>(r, i)) + bi)) * xp[i];
  acc = simd_sum(acc);
  if (g == 0) out[s * KN + k] = acc;
"""

# out[s, c] = sum over k in chunk c of p[s, k] * row[ids[s, k]]; a thread owns 16 of the H columns
_MIX = r"""
  uint t = thread_position_in_grid.x, c = thread_position_in_grid.y, s = thread_position_in_grid.z;
  constexpr uint RB = H / 8 * BITS;
  uint g = t / 4, o = (t % 4) * 16;
  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (uint k = c * CH; k < min((c + 1) * CH, uint(KN)); ++k) {
    float pk = p[s * KN + k];
    if (pk == 0) continue;
    size_t id = ids[s * KN + k];
    const device uint8_t* r = (const device uint8_t*)w + id * RB + g * 8 * BITS;
    float sc = float(scales[id * 32 + g]), bi = float(biases[id * 32 + g]);
    #define V4(b) float4(bfloat4(sc * float4(unpack<BITS>(r, o + b), unpack<BITS>(r, o + b + 1), \
                                             unpack<BITS>(r, o + b + 2), unpack<BITS>(r, o + b + 3)) + bi))
    a0 += pk * V4(0); a1 += pk * V4(4); a2 += pk * V4(8); a3 += pk * V4(12);
  }
  device float* d = out + (s * NC + c) * H + t * 16;
  for (uint i = 0; i < 4; ++i) { d[i] = a0[i]; d[4 + i] = a1[i]; d[8 + i] = a2[i]; d[12 + i] = a3[i]; }
"""

# top TN of each of NT interleaved vocabulary tiles (tile t holds ids (g * NT + t) * 4 + 0..3), so the
# dense low ids are spread over all tiles; ties go to the lower offset
_TOPT = """
  uint t = thread_position_in_grid.x / 32, l = thread_position_in_grid.x % 32, s = thread_position_in_grid.y;
  const device float* row = x + s * VN;
  float v[32];
  for (uint i = 0; i < 32; ++i) {
    uint o = i * 32 + l, g = ((o >> 2) * NT + t) * 4 + (o & 3);
    v[i] = g < uint(VN) ? row[g] : -1e30f;
  }
  float pv = INFINITY; uint po = 0;
  for (uint r = 0; r < TN; ++r) {
    float bv = -INFINITY; uint bo = 1023;
    for (uint i = 0; i < 32; ++i) {
      uint o = i * 32 + l;
      if ((v[i] < pv || (v[i] == pv && o > po)) && v[i] > bv) { bv = v[i]; bo = o; }
    }
    float m = simd_max(bv);
    uint mo = simd_min(bv == m ? bo : 1023u);
    pv = m; po = mo;
    if (l == 0) { vals[(s * NT + t) * TN + r] = m; idx[(s * NT + t) * TN + r] = int(((mo >> 2) * NT + t) * 4 + (mo & 3)); }
  }
"""

_K: dict = {}


def on_gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.Device(mx.gpu)


def _kernel(name, src, inputs):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(
            name=f"dspine2_{name}",
            input_names=inputs,
            output_names=["out"],
            header=_HEADER,
            source=src,
        )
    return _K[name]


def supported(q: Optional[dict], hidden: int) -> bool:
    return (
        bool(q)
        and q["mode"] == "affine"
        and q["bits"] in (4, 6, 8)
        and q["group_size"] == 64
        and hidden == 2048
        and q["biases"] is not None
        and on_gpu()
    )


def gather_dot(q: dict, ids: mx.array, x: mx.array) -> mx.array:
    """ids [S, K], x [S, H] -> [S, K] fp32: row(ids[s, k]) . x[s]."""
    S, K = ids.shape
    return _kernel("gdot", _DOT, ["w", "scales", "biases", "ids", "x"])(
        inputs=[
            q["weight"],
            q["scales"],
            q["biases"],
            ids.astype(mx.int32),
            x.astype(mx.float32),
        ],
        template=[("BITS", q["bits"]), ("H", x.shape[-1]), ("KN", K)],
        grid=(32 * K, S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, K)],
        output_dtypes=[mx.float32],
    )[0]


def gather_mix(q: dict, ids: mx.array, p: mx.array, hidden: int) -> mx.array:
    """ids, p [S, K] -> [S, H] fp32: sum_k p[s, k] row(ids[s, k])."""
    S, K = ids.shape
    ch, nc = 32, -(-K // 32)
    part = _kernel("gmix", _MIX, ["w", "scales", "biases", "ids", "p"])(
        inputs=[
            q["weight"],
            q["scales"],
            q["biases"],
            ids.astype(mx.int32),
            p.astype(mx.float32),
        ],
        template=[
            ("BITS", q["bits"]),
            ("H", hidden),
            ("KN", K),
            ("CH", ch),
            ("NC", nc),
        ],
        grid=(hidden // 16, nc, S),
        threadgroup=(hidden // 16, 1, 1),
        output_shapes=[(S, nc, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return mx.sum(part, axis=1)


def shortlist(logits: mx.array, k: int) -> mx.array:
    """[S, V] fp32 -> [S, k] ids, by the reference's rule: the k best among the top T of every interleaved
    1,024-id tile (T = 6 / 8 / 12 for k up to 512 / 1,024 / more)."""
    S, V = logits.shape
    nt = -(-V // 1024)
    top = 6 if k <= 512 else 8 if k <= 1024 else 12
    if k > nt * top:
        return mx.argpartition(-logits, kth=min(k, V) - 1, axis=-1)[:, :k].astype(
            mx.int32
        )
    if "topt" not in _K:
        _K["topt"] = mx.fast.metal_kernel(
            name="dspine2_topt",
            input_names=["x"],
            output_names=["vals", "idx"],
            source=_TOPT,
        )
    vals, idx = _K["topt"](
        inputs=[logits],
        template=[("VN", V), ("NT", nt), ("TN", top)],
        grid=(32 * nt, S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, nt * top)] * 2,
        output_dtypes=[mx.float32, mx.int32],
    )
    return mx.take_along_axis(
        idx, mx.argpartition(-vals, kth=k - 1, axis=-1)[:, :k], axis=-1
    )
