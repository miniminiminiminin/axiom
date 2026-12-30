//! Exercise typed kernel lowering using the real field compiler and scalar evaluator.
use super::super::{cpu::Machine, Compiler};
use super::*;

#[test]
fn vertex_fields() {
    let m = Module::parse(
        "struct Vertex { pos vec3; mask float }
        func twist(p vec3) vec3 { return p.yzx }
        kernel shift(i uint, src Buffer<Vertex>, dst Buffer<Vertex>) {
            v := src[i]
            dst[i] = Vertex(twist(v.pos), v.mask)
        }",
    )
    .unwrap();
    let k = &m.kernels[0];
    let mut c = Compiler::default();
    c.update(&m.source, &k.stores[0].function).unwrap();
    assert_eq!(k.buffers[0].width, 4);
    assert_eq!(k.stores[1].offset, 3);
    assert_eq!(k.loads.len(), 2);
    for (st, want) in k.stores.iter().zip([&[2., 3., 1.][..], &[0.4][..]]) {
        let mut machine = Machine::<1>::default();
        assert_eq!(machine.eval(c.function(&st.function).unwrap(), &[0., 1., 2., 3., 0.4]).unwrap(), want);
    }
}

#[test]
fn arrays_and_loop() {
    let m = Module::parse(
        "kernel blend(id uint, src [3]float, dst Buffer<float,2>, other Buffer<float>) {
        total := 0
        for j := 0; j < 3; j++ { total = total + src[j] }
        dst[id] = total
        other[id] = src[id/3] + src[id%3] + src[id-1]
    }",
    )
    .unwrap();
    let k = &m.kernels[0];
    assert_eq!(k.buffers[0].len, Some(3));
    assert_eq!(k.loads[3].index, Index::Div(3));
    assert_eq!(k.loads[4].index, Index::Mod(3));
    assert_eq!(k.loads[5].index, Index::Relative(-1));
    let mut c = Compiler::default();
    c.update(&m.source, &k.stores[0].function).unwrap();
    assert_eq!(Machine::<1>::default().eval(c.program().unwrap(), &[0., 1., 2., 3., 4., 5., 6.]).unwrap(), &[6.]);
}

#[test]
fn unsafe_writes() {
    for body in ["b[i+1] = a[i]", "b[0] = a[i]", "b[i] = b[i-1]", "b[i] = a[2]", "b[i] = a[i]; b[i] = 1", "b[i] = a[i/0]"] {
        assert!(Module::parse(&format!("kernel test(i uint, a [2]float, b Buffer<float>) {{ {body} }}")).is_err(), "{body}");
    }
}

#[test]
fn local_weights_and_repeated_store() {
    let m = Module::parse(
        "kernel blend(i uint, src Buffer<float>, dst Buffer<float>) {
        w := [3]float{
            0.25, 0.5, 0.25,
        }
        total := 0
        for j := 0; j < 3; j++ {
            total = total + src[i+j] * w[j]
            dst[i] = total
        }
    }",
    )
    .unwrap();
    let k = &m.kernels[0];
    assert_eq!(k.stores.len(), 1);
    let mut c = Compiler::default();
    c.update(&m.source, &k.stores[0].function).unwrap();
    assert_eq!(Machine::<1>::default().eval(c.program().unwrap(), &[0., 2., 6., 2.]).unwrap(), &[4.]);
}
