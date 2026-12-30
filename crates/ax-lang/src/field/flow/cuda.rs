//! Emit checked .ax functions or whole modules as self-contained CUDA C++ (__device__) headers with loops, branches, dials, noise and cells preserved.
use super::{
    check::{Function, Ty, Types},
    ease::{ease, Ease},
    ir::{Bin, Body, Item, Kind, Op, Un, Val, NONE},
    Module,
};
use crate::field::{
    edge::product,
    source::{Dial, Source},
};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
    sync::Arc,
};

type Res<T> = Result<T, String>;

const PREAMBLE: &str = r#"#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef __CUDACC__
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

#ifndef AX_CUDA_TYPES
#define AX_CUDA_TYPES
struct ax_vec2 { float x, y; };
struct ax_vec3 { float x, y, z; };
struct ax_vec4 { float x, y, z, w; };
struct ax_ivec2 { int32_t x, y; };
struct ax_ivec3 { int32_t x, y, z; };
struct ax_ivec4 { int32_t x, y, z, w; };
struct ax_mat2 { float c[2][2]; };
struct ax_mat3 { float c[3][3]; };
struct ax_mat4 { float c[4][4]; };

static __device__ __forceinline__ ax_vec2 ax_make_vec2(float x, float y) { ax_vec2 r = {x, y}; return r; }
static __device__ __forceinline__ ax_vec3 ax_make_vec3(float x, float y, float z) { ax_vec3 r = {x, y, z}; return r; }
static __device__ __forceinline__ ax_vec4 ax_make_vec4(float x, float y, float z, float w) { ax_vec4 r = {x, y, z, w}; return r; }
static __device__ __forceinline__ ax_ivec2 ax_make_ivec2(int32_t x, int32_t y) { ax_ivec2 r = {x, y}; return r; }
static __device__ __forceinline__ ax_ivec3 ax_make_ivec3(int32_t x, int32_t y, int32_t z) { ax_ivec3 r = {x, y, z}; return r; }
static __device__ __forceinline__ ax_ivec4 ax_make_ivec4(int32_t x, int32_t y, int32_t z, int32_t w) { ax_ivec4 r = {x, y, z, w}; return r; }
static __device__ __forceinline__ ax_mat2 ax_make_mat2(float c00, float c01, float c10, float c11) {
    ax_mat2 r = {{{c00, c01}, {c10, c11}}};
    return r;
}
static __device__ __forceinline__ ax_mat3 ax_make_mat3(
    float c00, float c01, float c02,
    float c10, float c11, float c12,
    float c20, float c21, float c22) {
    ax_mat3 r = {{{c00, c01, c02}, {c10, c11, c12}, {c20, c21, c22}}};
    return r;
}
static __device__ __forceinline__ ax_mat4 ax_make_mat4(
    float c00, float c01, float c02, float c03,
    float c10, float c11, float c12, float c13,
    float c20, float c21, float c22, float c23,
    float c30, float c31, float c32, float c33) {
    ax_mat4 r = {{{c00, c01, c02, c03}, {c10, c11, c12, c13}, {c20, c21, c22, c23}, {c30, c31, c32, c33}}};
    return r;
}
#ifdef __CUDACC__
static __device__ __forceinline__ ax_vec2 ax_from_float2(float2 v) { return ax_make_vec2(v.x, v.y); }
static __device__ __forceinline__ ax_vec3 ax_from_float3(float3 v) { return ax_make_vec3(v.x, v.y, v.z); }
static __device__ __forceinline__ ax_vec4 ax_from_float4(float4 v) { return ax_make_vec4(v.x, v.y, v.z, v.w); }
static __device__ __forceinline__ float2 ax_to_float2(ax_vec2 v) { return make_float2(v.x, v.y); }
static __device__ __forceinline__ float3 ax_to_float3(ax_vec3 v) { return make_float3(v.x, v.y, v.z); }
static __device__ __forceinline__ float4 ax_to_float4(ax_vec4 v) { return make_float4(v.x, v.y, v.z, v.w); }
#endif
#endif

#ifndef AX_CUDA_INTRINSICS
#define AX_CUDA_INTRINSICS
static __device__ __forceinline__ uint32_t ax_bitcast_u32(float f) {
#ifdef __CUDACC__
    return __float_as_uint(f);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
#endif
}
static __device__ __forceinline__ float ax_bitcast_f32(uint32_t u) {
#ifdef __CUDACC__
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
#endif
}
static __device__ __forceinline__ float ax_fadd_rn(float a, float b) {
#ifdef __CUDACC__
    return __fadd_rn(a, b);
#else
    volatile float r = a + b;
    return r;
#endif
}
static __device__ __forceinline__ float ax_fsub_rn(float a, float b) {
#ifdef __CUDACC__
    return __fsub_rn(a, b);
#else
    volatile float r = a - b;
    return r;
#endif
}
static __device__ __forceinline__ float ax_fmul_rn(float a, float b) {
#ifdef __CUDACC__
    return __fmul_rn(a, b);
#else
    volatile float r = a * b;
    return r;
#endif
}
static __device__ __forceinline__ float ax_fdiv_rn(float a, float b) {
#ifdef __CUDACC__
    return __fdiv_rn(a, b);
#else
    volatile float r = a / b;
    return r;
#endif
}

static __device__ __forceinline__ float ax_min(float a, float b) { return (b < a || isnan(a)) ? b : a; }
static __device__ __forceinline__ float ax_max(float a, float b) { return (b > a || isnan(a)) ? b : a; }
static __device__ __forceinline__ float ax_clamp(float x, float lo, float hi) { return ax_min(ax_max(x, lo), hi); }
// Trigonometric range correction must preserve NaN. ax_max(NaN, -1) would turn an undefined angle into a valid -1.
static __device__ __forceinline__ float ax_trig(float x) { return x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x); }
static __device__ __forceinline__ float ax_saturate(float x) { return ax_clamp(x, 0.0f, 1.0f); }
static __device__ __forceinline__ float ax_mix(float a, float b, float t) { return a + (b - a) * t; }
static __device__ __forceinline__ float ax_step(float edge, float x) { return (x >= edge) ? 1.0f : 0.0f; }
static __device__ __forceinline__ float ax_fract(float x) { return x - floorf(x); }
static __device__ __forceinline__ float ax_mod(float a, float b) { return a - floorf(a / b) * b; }
static __device__ __forceinline__ float ax_smoothstep(float lo, float hi, float x) {
    float t = ax_saturate((x - lo) / (hi - lo));
    return t * t * (3.0f - 2.0f * t);
}

static __device__ __forceinline__ int32_t ax_ineg(int32_t a) { return (int32_t)(0u - (uint32_t)a); }
static __device__ __forceinline__ int32_t ax_iabs(int32_t a) {
    return (a == (-2147483647 - 1)) ? a : (a < 0 ? -a : a);
}
static __device__ __forceinline__ int32_t ax_idiv(int32_t a, int32_t b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return a;
    int32_t q = a / b;
    int32_t r = a - q * b;
    return (r != 0 && (r < 0) != (b < 0)) ? (q - 1) : q;
}
static __device__ __forceinline__ int32_t ax_irem(int32_t a, int32_t b) {
    if (b == 0 || (a == (-2147483647 - 1) && b == -1)) return 0;
    int32_t r = a - (a / b) * b;
    return (r != 0 && (r < 0) != (b < 0)) ? (r + b) : r;
}
static __device__ __forceinline__ int32_t ax_cut(float a) {
    if (isnan(a)) return 0;
    if (a >= 2147483648.0f) return 2147483647;
    if (a <= -2147483648.0f) return (-2147483647 - 1);
    return (int32_t)a;
}

static __device__ __forceinline__ float ax_pow(float a, float b) {
    float p = powf(fabsf(a), b);
    if (b == 0.0f) return 1.0f;
    if (a < 0.0f) {
        if (b != floorf(b)) return ax_bitcast_f32(0x7fc00000u);
        return (b - 2.0f * floorf(b * 0.5f) == 1.0f) ? -p : p;
    }
    return p;
}
static __device__ __forceinline__ float ax_atan2(float a, float b) {
    return (a == 0.0f && b == 0.0f) ? 0.0f : atan2f(a, b);
}
static __device__ __forceinline__ float ax_over(float a, float b) {
    float q = ax_fdiv_rn(a, b);
    float k = floorf(q + 0.5f);
    return (a == floorf(a) && b == floorf(b) && k * b == a) ? k : q;
}

static __device__ __forceinline__ uint32_t ax_pcg_mix(uint32_t v) {
    uint32_t s = v * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
static __device__ __forceinline__ float ax_hash2(float a, float b) {
    uint32_t x = (a == 0.0f) ? 0u : ax_bitcast_u32(a);
    uint32_t y = (b == 0.0f) ? 0u : ax_bitcast_u32(b);
    return (float)(ax_pcg_mix(x + ax_pcg_mix(y)) >> 8u) * (1.0f / 16777216.0f);
}
static __device__ __forceinline__ float ax_hash1(float a) { return ax_hash2(a, 0.0f); }
static __device__ __forceinline__ float ax_hash(float a, float b) { return ax_hash2(a, b); }

static __device__ __forceinline__ ax_vec3 ax_dice(ax_vec3 at, float own) {
    uint32_t uown = (own > 0.0f && own < 4294967296.0f) ? (uint32_t)own : (own >= 4294967296.0f ? 4294967295u : 0u);
    uint32_t vx = ((uint32_t)ax_cut(at.x) + uown * 7919u) * 1664525u + 1013904223u;
    uint32_t vy = ((uint32_t)ax_cut(at.y) + uown * 104729u) * 1664525u + 1013904223u;
    uint32_t vz = ((uint32_t)ax_cut(at.z) + uown * 1299709u) * 1664525u + 1013904223u;
    vx += vy * vz; vy += vz * vx; vz += vx * vy;
    vx ^= vx >> 16u; vy ^= vy >> 16u; vz ^= vz >> 16u;
    vx += vy * vz; vy += vz * vx; vz += vx * vy;
    const float sc = 1.0f / 16777216.0f;
    return ax_make_vec3((float)(vx >> 8u) * sc, (float)(vy >> 8u) * sc, (float)(vz >> 8u) * sc);
}

static __device__ __forceinline__ float ax_lean(float x, float y, float z, float a, float b, float c) {
    float h = ax_hash2(ax_hash2(x, y), z);
    float u = ax_fmul_rn(h, 61.0f);
    float v = ax_fmul_rn(h, 1021.0f);
    return a * ((u - floorf(u)) * 2.0f - 1.0f) + b * ((v - floorf(v)) * 2.0f - 1.0f) + c * (h * 2.0f - 1.0f);
}
static __device__ __forceinline__ float ax_pair(float x, float y, float z, float a, float b, float c, float much) {
    float p = ax_lean(x, y, z, a, b, c);
    return p + (ax_lean(x + 1.0f, y, z, a - 1.0f, b, c) - p) * much;
}
static __device__ __forceinline__ float ax_noise(float x, float y, float z) {
    float i = floorf(x), j = floorf(y), k = floorf(z);
    float a = x - i, b = y - j, c = z - k;
    float u = a * a * a * (a * (a * 6.0f - 15.0f) + 10.0f);
    float v = b * b * b * (b * (b * 6.0f - 15.0f) + 10.0f);
    float w = c * c * c * (c * (c * 6.0f - 15.0f) + 10.0f);
    float p = ax_pair(i, j, k, a, b, c, u);
    float q = ax_pair(i, j + 1.0f, k, a, b - 1.0f, c, u);
    float r = ax_pair(i, j, k + 1.0f, a, b, c - 1.0f, u);
    float s = ax_pair(i, j + 1.0f, k + 1.0f, a, b - 1.0f, c - 1.0f, u);
    float e = p + (q - p) * v;
    return (e + (r + (s - r) * v - e) * w) * 1.4f;
}
static __device__ __forceinline__ ax_vec3 ax_cells(float x, float y, float z) {
    float i = floorf(x), j = floorf(y), k = floorf(z);
    float first = 9.0f, second = 9.0f, drew = 0.0f, own = 0.0f;
    for (float c = -1.0f; c < 2.0f; c = c + 1.0f) {
        for (float b = -1.0f; b < 2.0f; b = b + 1.0f) {
            for (float a = -1.0f; a < 2.0f; a = a + 1.0f) {
                float h = ax_hash2(ax_hash2(i + a, j + b), k + c);
                float u = ax_fmul_rn(h, 61.0f);
                float v = ax_fmul_rn(h, 1021.0f);
                float p = x - (i + a + 0.5f + 0.8f * (u - floorf(u) - 0.5f));
                float q = y - (j + b + 0.5f + 0.8f * (v - floorf(v) - 0.5f));
                float r = z - (k + c + 0.5f + 0.8f * (h - 0.5f));
                float d = sqrtf(p * p + q * q + r * r);
                if (d < first) {
                    second = first;
                    first = d;
                    drew = h;
                } else {
                    second = ax_min(second, d);
                }
            }
        }
    }
    if (first < 9.0f) {
        own = ax_hash2(drew, 5.0f);
    }
    return ax_make_vec3(first, second, own);
}
#endif
"#;

fn kind(k: Kind) -> &'static str {
    match k {
        Kind::F32 => "float",
        Kind::I32 => "int32_t",
        Kind::Bool => "bool",
    }
}

fn type_name(ty: &Ty) -> Option<String> {
    Some(match ty {
        Ty::Plain(s) if s.n == 1 => kind(s.kind).into(),
        Ty::Plain(s) if s.matrix => format!("ax_mat{}", s.n.isqrt()),
        Ty::Plain(s) if s.kind == Kind::I32 => format!("ax_ivec{}", s.n),
        Ty::Plain(s) => format!("ax_vec{}", s.n),
        Ty::Choice(_) => "int32_t".into(),
        Ty::Record(_) | Ty::List(..) => return None,
    })
}

fn can_emit_signature(f: &Function) -> bool {
    f.params.iter().all(|(_, t)| type_name(t).is_some()) && type_name(&f.result).is_some()
}

fn cuda_float_expr(x: f32) -> String {
    if !x.is_finite() {
        format!("ax_bitcast_f32(0x{:08x}u)", x.to_bits())
    } else if x.is_sign_negative() {
        format!("(-{:?}f)", -x)
    } else {
        format!("{x:?}f")
    }
}

fn is_cpp_reserved(s: &str) -> bool {
    if s.starts_with("ax_") || s.starts_with("AX_DIAL_") || matches!(s, "AxDial" | "AX_DEFAULT_DIALS") {
        return true;
    }
    if let Some(rest) = s.strip_prefix(['v', 't', 'c', 'n']) {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    // A parameter can hide a C/CUDA type or an unqualified math call emitted in its own function.
    if matches!(
        s,
        "int32_t" | "uint32_t" | "fabsf" | "floorf" | "ceilf" | "sqrtf" | "sinf" | "cosf" | "expf" | "logf" | "atanf" | "NAN" | "INFINITY"
    ) {
        return true;
    }
    matches!(
        s,
        "alignas"
            | "alignof"
            | "and"
            | "and_eq"
            | "asm"
            | "auto"
            | "bitand"
            | "bitor"
            | "bool"
            | "break"
            | "case"
            | "catch"
            | "char"
            | "char8_t"
            | "char16_t"
            | "char32_t"
            | "class"
            | "compl"
            | "concept"
            | "const"
            | "const_cast"
            | "consteval"
            | "constexpr"
            | "constinit"
            | "continue"
            | "co_await"
            | "co_return"
            | "co_yield"
            | "decltype"
            | "default"
            | "delete"
            | "do"
            | "double"
            | "dynamic_cast"
            | "else"
            | "enum"
            | "explicit"
            | "export"
            | "extern"
            | "false"
            | "float"
            | "for"
            | "friend"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "mutable"
            | "namespace"
            | "new"
            | "noexcept"
            | "not"
            | "not_eq"
            | "nullptr"
            | "operator"
            | "or"
            | "or_eq"
            | "private"
            | "protected"
            | "public"
            | "register"
            | "reinterpret_cast"
            | "requires"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "static_assert"
            | "static_cast"
            | "struct"
            | "switch"
            | "template"
            | "this"
            | "thread_local"
            | "throw"
            | "true"
            | "try"
            | "typedef"
            | "typeid"
            | "typename"
            | "union"
            | "unsigned"
            | "using"
            | "virtual"
            | "void"
            | "volatile"
            | "wchar_t"
            | "while"
            | "xor"
            | "xor_eq"
            | "isnan"
            | "isinf"
            | "isfinite"
            | "fpclassify"
            | "signbit"
            | "errno"
            | "main"
    )
}

/// Which floats are asked for their whole part (`edge.rs` `counted`).
fn counted(b: &Body) -> Vec<bool> {
    let sources = b.sources();
    let mut asked = vec![false; b.nodes.len()];
    let mut left: Vec<Val> = vec![];
    for n in &b.nodes {
        match n.op {
            Op::Un(Un::Floor | Un::Ceil | Un::Fract | Un::ToI, a) => left.push(a),
            Op::Bin(Bin::Lt | Bin::Le | Bin::Gt | Bin::Ge | Bin::Eq | Bin::Ne | Bin::Hash, a, c) => left.extend([a, c]),
            Op::Dice(_, of) => left.extend(of),
            _ => (),
        }
    }
    while let Some(v) = left.pop() {
        if b.kind(v) != Kind::F32 || std::mem::replace(&mut asked[v as usize], true) {
            continue;
        }
        match b.op(v) {
            Op::Un(Un::Neg | Un::Abs, a) => left.push(a),
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::Div | Bin::Min | Bin::Max, a, c) | Op::Pick(_, a, c) => left.extend([a, c]),
            Op::Var => left.extend(sources.get(&v).into_iter().flatten()),
            _ => (),
        }
    }
    asked
}

/// Values standing under `sqrt` / `log` / `pow` that could cancel below 0 if FMA-contracted (`edge.rs` `rooted`).
fn rooted(b: &Body) -> Vec<bool> {
    let mut above = vec![false; b.nodes.len()];
    let mut under = vec![false; b.nodes.len()];
    for (i, n) in b.nodes.iter().enumerate() {
        above[i] = match n.op {
            Op::F(x) => f32::from_bits(x) >= 0.,
            Op::Un(Un::Abs | Un::Sqrt | Un::Exp | Un::Fract, _) | Op::Dice(..) | Op::Cells(..) => true,
            Op::Bin(Bin::Hash, ..) => true,
            Op::Bin(Bin::Mul, a, c) if a == c => true,
            Op::Bin(Bin::Max, a, c) => above[a as usize] || above[c as usize],
            Op::Bin(Bin::Add | Bin::Mul | Bin::Div | Bin::Min | Bin::Pow, a, c) | Op::Pick(_, a, c) => above[a as usize] && above[c as usize],
            _ => false,
        };
        if let Op::Un(Un::Sqrt | Un::Log, a) | Op::Bin(Bin::Pow, a, _) = n.op {
            under[a as usize] |= !above[a as usize];
        }
    }
    under
}

struct Writer<'a> {
    of: &'a Body,
    counted: Vec<bool>,
    rooted: Vec<bool>,
    said: Vec<String>,
    out: String,
    deep: usize,
    dial: &'a dyn Fn(u16) -> Res<String>,
    args: Vec<String>,
    thrown: Vec<HashMap<(bool, [Val; 4]), Val>>,
}

impl Writer<'_> {
    fn line(&mut self, text: std::fmt::Arguments) {
        for _ in 0..self.deep {
            self.out.push_str("    ");
        }
        self.out.write_fmt(text).unwrap();
        self.out.push('\n');
    }
    fn decl(&mut self, v: Val, text: &str) {
        let k = kind(self.of.kind(v));
        self.line(format_args!("{k} v{v} = {text};"));
        self.said[v as usize] = format!("v{v}");
    }
    fn zero(&self, v: Val) -> &'static str {
        match self.of.kind(v) {
            Kind::F32 => "0.0f",
            Kind::I32 => "0",
            Kind::Bool => "false",
        }
    }
    fn op(&mut self, v: Val) -> Res<String> {
        let said = |s: &Self, id: Val| s.said[id as usize].clone();
        let strict = self.rooted[v as usize] && self.of.kind(v) == Kind::F32;
        Ok(match self.of.op(v) {
            Op::F(x) => cuda_float_expr(f32::from_bits(x)),
            Op::I(i32::MIN) => "(-2147483647 - 1)".into(),
            Op::I(k) if k < 0 => format!("({k})"),
            Op::I(k) => k.to_string(),
            Op::B(b) => b.to_string(),
            Op::Arg(k) => self.args[k as usize].clone(),
            Op::Dial(k) => (self.dial)(k)?,
            Op::Un(g, a) => {
                let a = said(self, a);
                match g {
                    Un::Neg => format!("(-{a})"),
                    Un::INeg => format!("ax_ineg({a})"),
                    Un::Abs => format!("fabsf({a})"),
                    Un::IAbs => format!("ax_iabs({a})"),
                    Un::Floor => format!("floorf({a})"),
                    Un::Ceil => format!("ceilf({a})"),
                    Un::Fract => format!("ax_fract({a})"),
                    Un::Sqrt => format!("sqrtf({a})"),
                    Un::Sin => format!("ax_trig(sinf({a}))"),
                    Un::Cos => format!("ax_trig(cosf({a}))"),
                    Un::Exp => format!("expf({a})"),
                    Un::Log => format!("logf({a})"),
                    Un::Atan => format!("atanf({a})"),
                    Un::Not => format!("(!{a})"),
                    Un::ToF => format!("((float)({a}))"),
                    Un::Count => format!("(({a}) ? 1 : 0)"),
                    Un::ToI => format!("ax_cut({a})"),
                }
            }
            Op::Bin(g, a_id, b_id) => {
                let power = if let (false, Bin::Pow, Op::F(by)) = (strict, g, self.of.op(b_id)) {
                    product(&said(self, a_id), f32::from_bits(by))
                } else {
                    None
                };
                let (a, b) = (said(self, a_id), said(self, b_id));
                let infix = |w: &str| format!("({a} {w} {b})");
                match g {
                    Bin::Add if strict => format!("ax_fadd_rn({a}, {b})"),
                    Bin::Add => infix("+"),
                    Bin::Sub if strict => format!("ax_fsub_rn({a}, {b})"),
                    Bin::Sub => infix("-"),
                    Bin::Mul if strict => format!("ax_fmul_rn({a}, {b})"),
                    Bin::Mul => infix("*"),
                    Bin::Div if self.counted[v as usize] => format!("ax_over({a}, {b})"),
                    Bin::Div if strict => format!("ax_fdiv_rn({a}, {b})"),
                    Bin::Div => infix("/"),
                    Bin::IAdd => format!("((int32_t)((uint32_t)({a}) + (uint32_t)({b})))"),
                    Bin::ISub => format!("((int32_t)((uint32_t)({a}) - (uint32_t)({b})))"),
                    Bin::IMul => format!("((int32_t)((uint32_t)({a}) * (uint32_t)({b})))"),
                    Bin::IDiv => format!("ax_idiv({a}, {b})"),
                    Bin::IRem => format!("ax_irem({a}, {b})"),
                    Bin::Lt | Bin::ILt => infix("<"),
                    Bin::Le | Bin::ILe => infix("<="),
                    Bin::Gt => infix(">"),
                    Bin::Ge => infix(">="),
                    Bin::Eq if a_id == b_id => format!("(!isnan({a}))"),
                    Bin::Ne if a_id == b_id => format!("(isnan({a}))"),
                    Bin::Eq | Bin::IEq => infix("=="),
                    Bin::Ne | Bin::INe | Bin::Differ => infix("!="),
                    Bin::Both => infix("&&"),
                    Bin::Either => infix("||"),
                    Bin::Min => format!("ax_min({a}, {b})"),
                    Bin::Max => format!("ax_max({a}, {b})"),
                    Bin::IMin => format!("(({a}) < ({b}) ? ({a}) : ({b}))"),
                    Bin::IMax => format!("(({a}) > ({b}) ? ({a}) : ({b}))"),
                    Bin::Pow => match power {
                        Some(p) => p,
                        None => format!("ax_pow({a}, {b})"),
                    },
                    Bin::Atan2 => format!("ax_atan2({a}, {b})"),
                    Bin::Hash => format!("ax_hash2({a}, {b})"),
                }
            }
            Op::Pick(c, a, b) => format!("(({}) ? ({}) : ({}))", said(self, c), said(self, a), said(self, b)),
            Op::Noise([x, y, z]) => format!("ax_noise({}, {}, {})", said(self, x), said(self, y), said(self, z)),
            Op::Dice(..) | Op::Cells(..) => unreachable!("handled in block() with scoped deduplication"),
            Op::Row | Op::Load { .. } => return Err("a function reads no buffer rows".into()),
            Op::Var => return Err("a value nobody gives".into()),
        })
    }
    fn block(&mut self, code: &[Item]) -> Res<()> {
        for item in code {
            if self.out.len() > 8 << 20 {
                return Err("a CUDA program of more than 8 MB".into());
            }
            match item {
                Item::Do(v) => {
                    match self.of.op(*v) {
                        Op::Dice(lane, [x, y, z, own]) => {
                            let key = (true, [x, y, z, own]);
                            let first = match self.thrown.iter().rev().find_map(|m| m.get(&key).copied()) {
                                Some(id) => id,
                                None => {
                                    let (sx, sy, sz, so) = (
                                        self.said[x as usize].clone(),
                                        self.said[y as usize].clone(),
                                        self.said[z as usize].clone(),
                                        self.said[own as usize].clone(),
                                    );
                                    self.line(format_args!("ax_vec3 c{v} = ax_dice(ax_make_vec3({sx}, {sy}, {sz}), {so});"));
                                    self.thrown.last_mut().unwrap().insert(key, *v);
                                    *v
                                }
                            };
                            self.said[*v as usize] = format!("c{first}.{}", ["x", "y", "z"][lane as usize]);
                            continue;
                        }
                        Op::Cells(lane, [x, y, z]) => {
                            let key = (false, [x, y, z, NONE]);
                            let first = match self.thrown.iter().rev().find_map(|m| m.get(&key).copied()) {
                                Some(id) => id,
                                None => {
                                    let (sx, sy, sz) = (self.said[x as usize].clone(), self.said[y as usize].clone(), self.said[z as usize].clone());
                                    self.line(format_args!("ax_vec3 c{v} = ax_cells({sx}, {sy}, {sz});"));
                                    self.thrown.last_mut().unwrap().insert(key, *v);
                                    *v
                                }
                            };
                            self.said[*v as usize] = format!("c{first}.{}", ["x", "y", "z"][lane as usize]);
                            continue;
                        }
                        _ => (),
                    }
                    let text = self.op(*v)?;
                    if self.of.op(*v).fixed() || matches!(self.of.op(*v), Op::Arg(_)) {
                        self.said[*v as usize] = text;
                        continue;
                    }
                    self.decl(*v, &text);
                }
                Item::If(x) => {
                    for o in &x.outs {
                        let zero = self.zero(o[0]);
                        self.decl(o[0], zero);
                    }
                    let test = self.said[x.test as usize].clone();
                    self.line(format_args!("if ({test}) {{"));
                    for (arm, k) in [(&x.yes, 1), (&x.no, 2)] {
                        self.deep += 1;
                        self.thrown.push(HashMap::new());
                        self.block(arm)?;
                        self.thrown.pop();
                        for o in &x.outs {
                            let from = self.said[o[k] as usize].clone();
                            self.line(format_args!("v{} = {from};", o[0]));
                        }
                        self.deep -= 1;
                        self.line(format_args!("{}", if k == 1 { "} else {" } else { "}" }));
                    }
                }
                Item::Loop(l) => {
                    for c in &l.carries {
                        let first = self.said[c.first as usize].clone();
                        self.decl(c.after, &first);
                        self.said[c.inside as usize] = format!("v{}", c.after);
                    }
                    let from = self.said[l.from as usize].clone();
                    self.decl(l.counter, &from);
                    let (k, n, to) = (format!("v{}", l.counter), format!("n{}", l.counter), self.said[l.to as usize].clone());
                    self.line(format_args!("for (uint32_t {n} = 0u; {n} < {}u && {k} < {to}; {n}++) {{", l.most));
                    self.deep += 1;
                    self.thrown.push(HashMap::new());
                    self.block(&l.head)?;
                    if let Some(go) = l.go {
                        let go = self.said[go as usize].clone();
                        self.line(format_args!("if (!{go}) {{ break; }}"));
                    }
                    self.thrown.push(HashMap::new());
                    self.block(&l.body)?;
                    self.thrown.pop();
                    self.thrown.pop();
                    for c in &l.carries {
                        let (next, kt) = (self.said[c.next as usize].clone(), kind(self.of.kind(c.after)));
                        self.line(format_args!("{kt} t{} = {next};", c.after));
                    }
                    for c in &l.carries {
                        self.line(format_args!("v{0} = t{0};", c.after));
                    }
                    self.line(format_args!("{k} = {k} + 1;"));
                    self.deep -= 1;
                    self.line(format_args!("}}"));
                }
            }
        }
        Ok(())
    }
}

/// Emit one checked `.ax` function as a `static __device__ __forceinline__` C++ function (without preamble).
pub fn function(f: &Function, types: &Types, called: &str, dial: &dyn Fn(u16) -> Res<String>) -> Res<String> {
    let bad = |e: String| format!("{}: {e}", f.name);
    let body = ease(&f.body, &Ease::default()).map_err(bad)?;
    let (mut params, mut args) = (vec![], vec![]);
    for (k, (own, ty)) in f.params.iter().enumerate() {
        let word = type_name(ty).ok_or_else(|| bad(format!("`{own}` is a {}, which only functions of its module know", types.told(ty))))?;
        // ax_ is reserved above, so the fallback never collides with a user parameter.
        let pname = if own.is_empty() || is_cpp_reserved(own) { format!("ax_arg{k}") } else { own.clone() };
        params.push(format!("{word} {pname}"));
        match ty {
            Ty::Plain(s) if s.matrix => {
                let m = s.n.isqrt();
                args.extend((0..s.n).map(|c| format!("{pname}.c[{}][{}]", c / m, c % m)));
            }
            Ty::Plain(s) if s.n > 1 => {
                args.extend((0..s.n).map(|c| format!("{pname}.{}", ["x", "y", "z", "w"][c])));
            }
            _ => args.push(pname),
        }
    }
    params.push("const float* ax_dials = nullptr".into());
    let result = type_name(&f.result).ok_or_else(|| bad(format!("it gives a {}, which only functions of its module know", types.told(&f.result))))?;
    let mut w = Writer {
        of: &body,
        counted: counted(&body),
        rooted: rooted(&body),
        said: vec![String::new(); body.nodes.len()],
        out: String::new(),
        deep: 1,
        dial,
        args,
        thrown: vec![HashMap::new()],
    };
    w.block(&body.code).map_err(bad)?;
    let outs: Vec<&str> = body.outs.iter().map(|&o| w.said[o as usize].as_str()).collect();
    let ret = match &f.result {
        Ty::Plain(s) if s.n == 1 => outs[0].to_string(),
        Ty::Plain(s) if s.matrix => format!("ax_make_mat{}({})", s.n.isqrt(), outs.join(", ")),
        Ty::Plain(s) if s.kind == Kind::I32 => format!("ax_make_ivec{}({})", s.n, outs.join(", ")),
        Ty::Plain(s) => format!("ax_make_vec{}({})", s.n, outs.join(", ")),
        Ty::Choice(_) => outs[0].to_string(),
        _ => unreachable!(),
    };
    let safe_fn = if is_cpp_reserved(called) { format!("ax_fn_{called}") } else { called.to_string() };
    Ok(format!("static __device__ __forceinline__ {result} {safe_fn}({}) {{\n{}    return {ret};\n}}\n", params.join(", "), w.out))
}

fn emit_dials(out: &mut String, dials: &[Dial], numbers: &[f32]) {
    let total: usize = dials.iter().map(|d| d.value.len()).sum::<usize>().max(numbers.len());
    out.push_str("\nenum AxDial {\n");
    if dials.is_empty() {
        out.push_str("    AX_DIAL_NONE = 0,\n");
    } else {
        // Two dials can differ only by case, and a dial can share a component's
        // spelling. Keep every slot addressable, including "count" and "total".
        let mut seen = HashSet::from(["AX_DIAL_COUNT".to_string(), "AX_DIAL_TOTAL".to_string()]);
        let mut slot = |mut name: String, n: usize| {
            while !seen.insert(name.clone()) {
                name.push('_');
            }
            writeln!(out, "    {name} = {n},").unwrap();
        };
        let mut offset = 0usize;
        for d in dials {
            let base = format!("AX_DIAL_{}", d.name.to_ascii_uppercase().replace('-', "_"));
            slot(base.clone(), offset);
            if d.value.len() > 1 {
                for (c, comp) in ["X", "Y", "Z", "W"].iter().take(d.value.len()).enumerate() {
                    slot(format!("{base}_{comp}"), offset + c);
                }
            }
            offset += d.value.len();
        }
        writeln!(out, "    AX_DIAL_TOTAL = {offset},").unwrap();
    }
    out.push_str("};\n");
    writeln!(out, "constexpr int AX_DIAL_COUNT = {total};").unwrap();
    if total == 0 {
        out.push_str("constexpr float AX_DEFAULT_DIALS[1] = { 0.0f };\n\n");
    } else {
        let mut vals: Vec<f32> = dials.iter().flat_map(|d| d.value.iter().copied()).collect();
        for (i, &v) in numbers.iter().enumerate() {
            if i < vals.len() {
                vals[i] = v;
            } else {
                vals.push(v);
            }
        }
        let formatted: Vec<String> = vals.into_iter().map(cuda_float_expr).collect();
        writeln!(out, "constexpr float AX_DEFAULT_DIALS[{total}] = {{ {} }};\n", formatted.join(", ")).unwrap();
    }
}

/// Emit a complete standalone `.cuh` CUDA C++ file for either one function (`Some("patch_micro")`) or all exported scalar/vector/matrix functions (`None`) of `module_name`.
pub fn emit_module(module_name: &str, source: &Source, part: Option<&str>) -> Res<(usize, String)> {
    let m = Module::of(source)?;
    let dial_names: HashSet<&str> = source.dials.iter().map(|d| d.name.as_str()).collect();
    let targets: Vec<(String, Arc<Function>)> = match part {
        Some(name) => vec![(name.to_string(), m.function(name)?.clone())],
        None => m
            .functions
            .iter()
            .filter(|(name, f)| !name.starts_with('_') && !(f.params.is_empty() && dial_names.contains(name.as_str())) && can_emit_signature(f))
            .map(|(name, f)| (name.clone(), f.clone()))
            .collect(),
    };
    if targets.is_empty() {
        return Err(format!("{module_name}: no scalar/vector/matrix functions could be lowered to CUDA"));
    }
    let mut defaults: Vec<f32> = source.dials.iter().flat_map(|d| d.value.iter().copied()).collect();
    for (i, &v) in m.numbers.iter().enumerate() {
        if i < defaults.len() {
            defaults[i] = v;
        } else {
            defaults.push(v);
        }
    }
    let dial_expr = |k: u16| -> Res<String> {
        let fallback = defaults.get(k as usize).copied().unwrap_or(0.0);
        Ok(format!("(ax_dials ? ax_dials[{k}] : {})", cuda_float_expr(fallback)))
    };
    let mut out = format!("// Generated from `{module_name}.ax` by `ax compile --target cuda`.\n{PREAMBLE}");
    emit_dials(&mut out, &source.dials, &defaults);
    for (name, f) in &targets {
        out.push_str(&function(f, &m.types, name, &dial_expr)?);
        out.push('\n');
    }
    Ok((targets.len(), out))
}

/// Emit a standalone `.cuh` CUDA C++ file for a single function `function` in `source`.
pub fn alone(source: &Source, function: &str) -> Res<String> {
    let mod_name = source.files.first().map_or("module", String::as_str);
    Ok(emit_module(mod_name, source, Some(function))?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trig_range_correction_passes_undefined_angles_through() {
        let src = Source::plain("func turn(a float) vec2 { return vec2(sin(a), cos(a)) }").unwrap();
        let code = alone(&src, "turn").unwrap();
        assert!(code.contains("ax_trig(sinf(a))") && code.contains("ax_trig(cosf(a))"));
        // Neither comparison matches NaN, so the final arm must return x.
        assert!(code.contains("return x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);"));
    }

    #[test]
    fn parameters_cannot_hide_math_calls_or_collide_with_renamed_arguments() {
        let src = Source::plain("func effect(sinf, ax_arg0, a3_class, class float) float { return sin(sinf) + ax_arg0 + a3_class + class }").unwrap();
        let code = alone(&src, "effect").unwrap();
        assert!(code.contains("effect(float ax_arg0, float ax_arg1, float a3_class, float ax_arg3,"));
        assert!(code.contains("sinf(ax_arg0)"));
    }

    #[test]
    fn dial_indices_survive_case_component_and_metadata_collisions() {
        let src = Source::plain("dial count = 1\ndial total = 2\ndial Tint = 3,4\ndial tint_y = 5\ndial tint = 6\nfunc readgain() float { return count }").unwrap();
        let code = alone(&src, "readgain").unwrap();
        for item in ["COUNT_ = 0,", "TOTAL_ = 1,", "TINT_Y = 3,", "TINT_Y_ = 4,", "TINT_ = 5,", "TOTAL = 6,", "COUNT = 6;"] {
            assert!(code.contains(&format!("AX_DIAL_{item}")), "{item}");
        }
    }

    #[test]
    fn copied_dials_preserve_the_sign_of_zero_like_the_inline_default() {
        let src = Source::plain("dial gain = -0 in -1..1\nfunc readgain() float { return gain }").unwrap();
        let code = alone(&src, "readgain").unwrap();
        assert!(code.contains("AX_DEFAULT_DIALS[1] = { (-0.0f) };"));
        assert!(code.contains("ax_dials ? ax_dials[0] : (-0.0f)"));
    }
}
