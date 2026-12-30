//! Check the Win64 register and stack contract at real generated AVX2 and AVX-512 entry points.
#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]

use super::{room::Room, sixteen, wide, Binary, Do, Lane, Native, Unary, HALF, LANES, STACK_SLOTS};
use std::{arch::naked_asm, sync::Arc};

#[repr(C)]
struct Probe {
    entry: *const u8,
    args: [usize; 5],
    before: usize,
    after: usize,
    guards: [usize; 2],
    gp: [usize; 8],
    xmm: [[usize; 2]; 10],
}
const _: () = {
    assert!(std::mem::offset_of!(Probe, gp) == 80);
    assert!(std::mem::offset_of!(Probe, xmm) == 144);
};

// SAFETY: state describes one live, executable entry and its exact arguments.
// Nothing here may unwind. Preserve the test runner's actual nonvolatile registers
// before replacing them with distinct bit patterns. Only the low 128 bits of
// XMM6..15 are nonvolatile. The upper halves are free to change.
#[unsafe(naked)]
unsafe extern "win64" fn invoke(_state: *mut Probe) {
    naked_asm!(
        "push rbx", "push rbp", "push rdi", "push rsi",
        "push r12", "push r13", "push r14", "push r15",
        // Incoming RSP = 8 mod 16. Allocate home slots [0,32), argument 5,
        // two guards, saved XMMs [64,224) and the state pointer.
        "sub rsp, 232",
        "mov [rsp + 224], rcx",
        "mov r10, rcx",
        "mov [r10 + 48], rsp",
        "mov rax, [r10 + 40]", "mov [rsp + 32], rax",
        "mov rax, [r10 + 64]", "mov [rsp + 40], rax",
        "mov rax, [r10 + 72]", "mov [rsp + 48], rax",
        "movdqu [rsp + 64], xmm6", "movdqu xmm6, [r10 + 144]",
        "movdqu [rsp + 80], xmm7", "movdqu xmm7, [r10 + 160]",
        "movdqu [rsp + 96], xmm8", "movdqu xmm8, [r10 + 176]",
        "movdqu [rsp + 112], xmm9", "movdqu xmm9, [r10 + 192]",
        "movdqu [rsp + 128], xmm10", "movdqu xmm10, [r10 + 208]",
        "movdqu [rsp + 144], xmm11", "movdqu xmm11, [r10 + 224]",
        "movdqu [rsp + 160], xmm12", "movdqu xmm12, [r10 + 240]",
        "movdqu [rsp + 176], xmm13", "movdqu xmm13, [r10 + 256]",
        "movdqu [rsp + 192], xmm14", "movdqu xmm14, [r10 + 272]",
        "movdqu [rsp + 208], xmm15", "movdqu xmm15, [r10 + 288]",
        "mov rbx, [r10 + 80]", "mov rbp, [r10 + 88]",
        "mov rdi, [r10 + 96]", "mov rsi, [r10 + 104]",
        "mov r12, [r10 + 112]", "mov r13, [r10 + 120]",
        "mov r14, rsp", "mov r15, rsp", "not r15",
        "mov rcx, [r10 + 8]", "mov rdx, [r10 + 16]",
        "mov r8, [r10 + 24]", "mov r9, [r10 + 32]",
        "call qword ptr [r10]",
        // Record the returned RSP before recovering from a possible ret N.
        // If either stack witness was clobbered, rely on RSP instead.
        "mov rax, rsp",
        "mov r10, r15", "not r10", "cmp r10, r14", "cmove rsp, r14",
        "mov r10, [rsp + 224]",
        "mov [r10 + 56], rax",
        "mov rax, [rsp + 40]", "mov [r10 + 64], rax",
        "mov rax, [rsp + 48]", "mov [r10 + 72], rax",
        "mov [r10 + 80], rbx", "mov [r10 + 88], rbp",
        "mov [r10 + 96], rdi", "mov [r10 + 104], rsi",
        "mov [r10 + 112], r12", "mov [r10 + 120], r13",
        "mov [r10 + 128], r14", "mov [r10 + 136], r15",
        "movdqu [r10 + 144], xmm6", "movdqu xmm6, [rsp + 64]",
        "movdqu [r10 + 160], xmm7", "movdqu xmm7, [rsp + 80]",
        "movdqu [r10 + 176], xmm8", "movdqu xmm8, [rsp + 96]",
        "movdqu [r10 + 192], xmm9", "movdqu xmm9, [rsp + 112]",
        "movdqu [r10 + 208], xmm10", "movdqu xmm10, [rsp + 128]",
        "movdqu [r10 + 224], xmm11", "movdqu xmm11, [rsp + 144]",
        "movdqu [r10 + 240], xmm12", "movdqu xmm12, [rsp + 160]",
        "movdqu [r10 + 256], xmm13", "movdqu xmm13, [rsp + 176]",
        "movdqu [r10 + 272], xmm14", "movdqu xmm14, [rsp + 192]",
        "movdqu [r10 + 288], xmm15", "movdqu xmm15, [rsp + 208]",
        "add rsp, 232",
        "pop r15", "pop r14", "pop r13", "pop r12",
        "pop rsi", "pop rdi", "pop rbp", "pop rbx", "ret",
    )
}

// SAFETY: the caller must keep the code, constants, buffers and helper data
// alive and pass correctly sized, disjoint arguments for this entry.
unsafe fn check(name: &str, entry: *const u8, args: [usize; 5]) {
    let seed = |i: usize| (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let guards = [seed(0), seed(1)];
    let mut gp = std::array::from_fn(|i| seed(2 + i));
    let xmm = std::array::from_fn(|i| [seed(10 + i * 2), seed(11 + i * 2)]);
    let mut state = Probe { entry, args, before: 0, after: 0, guards, gp, xmm };
    // SAFETY: the probe owns its state for this synchronous call.
    unsafe { invoke(&mut state) }
    assert_eq!(state.before % 16, 0, "{name} caller alignment");
    assert_eq!(state.before, state.after, "{name} RSP");
    assert_eq!(state.guards, guards, "{name} stack guards");
    gp[6] = state.before;
    gp[7] = !state.before;
    for (i, reg) in ["RBX", "RBP", "RDI", "RSI", "R12", "R13", "R14", "R15"].iter().enumerate() {
        assert_eq!(state.gp[i], gp[i], "{name} {reg}");
    }
    for (i, expected) in xmm.iter().enumerate() {
        assert_eq!(&state.xmm[i], expected, "{name} XMM{}", i + 6);
    }
}

// A leaf helper records the actual call-site alignment and exercises all four
// home slots. The rest of the input/output slot retains its initialized values.
#[unsafe(naked)]
unsafe extern "win64" fn record_alignment(_out: *mut f32, _input: *const f32) {
    naked_asm!(
        "mov [rsp + 8], rcx", "mov [rsp + 16], rdx",
        "mov [rsp + 24], rsp", "mov [rsp + 32], rsp",
        "mov rax, rcx", "or rax, rdx", "and eax, 63", "mov [rcx+4], eax",
        "mov rax, rsp", "and eax, 15", "mov [rcx], eax", "ret",
    )
}

const GUARD: Lane = [-71.; LANES];

#[test]
fn win64_leaf_and_batch_preserve_registers_stack_and_stride() {
    if !std::arch::is_x86_feature_detected!("avx2") { return }
    // Keep every result live through the last instruction. The large case
    // exercises XMM6..15 and the AVX2 spill area, the small one a bare leaf.
    for zmm in [false, true] {
        if zmm && !sixteen() { continue }
        for count in [1usize, if zmm { 31 } else { 19 }] {
            let made: Vec<_> = (1..=count as u16).collect();
            let code: Vec<_> = made.iter().map(|&r| (r, Do::One(Unary::Neg, 0))).collect();
            let native = Arc::new(Native::compile(&code, count + 1, &made, Some(&[(0, 0)]), zmm).unwrap());
            let entry = native.entry().unwrap();
            let batch = native.entries.batch.expect("short repeated column entry");
            let input = [[1.; LANES], GUARD, [2.; LANES], GUARD];
            let table = entry.table.as_ptr() as usize;
            for blocks in [1, 2] {
                let mut out = vec![GUARD; blocks * count + 2];
                let (target, name): (*const u8, _) = if blocks == 1 {
                    (entry.call as *const u8, "leaf")
                } else {
                    (native.room.0.cast::<u8>().wrapping_add(batch), "batch")
                };
                let args = [input.as_ptr() as usize, out[1..].as_mut_ptr() as usize, table,
                    blocks, std::mem::size_of::<[Lane; 2]>()];
                // SAFETY: each block has one used input and one padding column.
                // The leaf ignores arguments four and five. Output has all columns.
                unsafe { check(name, target, args) }
                assert_eq!(out[0], GUARD);
                assert_eq!(out[1 + blocks * count], GUARD);
                for i in 0..blocks {
                    for col in &out[1 + count * i..1 + count * (i + 1)] {
                        assert_eq!(*col, [-(i as f32 + 1.); LANES]);
                    }
                }
            }
        }
    }
}

// Copy a single-helper body and replace only the pointer in its movabs/call.
// The original code is immutable and remains live for the entire test.
fn alignment_copy(native: &Native, op: &Do, zmm: bool) -> Room {
    let helper = if zmm { super::trig::target(op) } else { super::long(op) };
    let original = helper.expect("direct helper").0.to_le_bytes();
    let mut copy = native.bytes().to_vec();
    let mut calls = copy.windows(12).enumerate().filter_map(|(i, bytes)| {
        (bytes[..2] == [0x48, 0xb8] && bytes[2..10] == original && bytes[10..] == [0xff, 0xd0]).then_some(i + 2)
    });
    let imm = calls.next().expect("an indirect helper call");
    assert_eq!(calls.next(), None);
    let target = (record_alignment as *const () as usize).to_le_bytes();
    copy[imm..imm + target.len()].copy_from_slice(&target);
    Room::of(&copy).unwrap()
}

#[repr(align(64))]
struct Aligned([Lane; STACK_SLOTS + 4]);

#[test]
fn win64_frame_local_and_scratch_preserve_registers_and_align_helper_calls() {
    if !std::arch::is_x86_feature_detected!("avx2") { return }
    for zmm in [false, true] {
        if zmm && !sixteen() { continue }
        for (name, registers) in [("frame", 3), ("local", STACK_SLOTS), ("scratch", STACK_SLOTS + 1)] {
            if !zmm && name != "frame" { continue }
            // Put the helper's input/output at the furthest address in the frame.
            let last = (registers - 1) as u16;
            let code = [(last, Do::Two(Binary::Add, 0, 1)), (last, Do::One(Unary::Atan, last))];
            let given = [(0, 0), (1, 1)];
            let args = (name != "frame").then_some(given.as_slice());
            let native = Arc::new(Native::compile(&code, registers, &[last], args, zmm).unwrap());
            assert_eq!(native.takes_scratch(), name == "scratch");
            assert_eq!(native.entry().is_some(), name == "local");
            let input: [Lane; 2] = [std::array::from_fn(|i| i as f32 / 16.), [0.25; LANES]];
            let sum: Lane = input[0].map(|x| x + 0.25);
            let expected = wide::atan(sum);
            let table = native.consts.as_ptr() as usize;
            for instrument in [false, true] {
                let mut buf = Aligned([GUARD; STACK_SLOTS + 4]);
                let data = &mut buf.0[1..1 + registers + 1];
                if name == "frame" { data[..2].copy_from_slice(&input) }
                let base = data.as_mut_ptr();
                let output = base.wrapping_add(registers);
                let words = match name {
                    "frame" => [base as usize, table, 0, 0, 0],
                    "local" => [input.as_ptr() as usize, output as usize, table, 0, 0],
                    _ => [input.as_ptr() as usize, output as usize, table, base as usize, 0],
                };
                let copy = instrument.then(|| alignment_copy(&native, &code[1].1, zmm));
                let body = copy.as_ref().unwrap_or(&native.room);
                // SAFETY: the frame has all slots, the scratch output is a
                // disjoint extra column, and both mappings live across invoke.
                unsafe { check(name, body.0.cast(), words) }
                let mut want = expected;
                if instrument {
                    want = sum;
                    // RET address occupies eight bytes on entry to the helper.
                    want[0] = f32::from_bits(8);
                    // Local frames are aligned by the emitter, the other
                    // two by this fixture. The second AVX2 half starts at +32.
                    want[1] = f32::from_bits(0);
                    if !zmm {
                        want[HALF] = f32::from_bits(8);
                        want[HALF + 1] = f32::from_bits(32);
                    }
                }
                let actual = data[if name == "frame" { registers - 1 } else { registers }];
                assert_eq!(actual.map(f32::to_bits), want.map(f32::to_bits), "{name} zmm={zmm} instrument={instrument}");
                if name == "frame" { assert_eq!(data[registers], GUARD) }
                assert_eq!(buf.0[0], GUARD);
                assert_eq!(buf.0[registers + 2], GUARD);
            }
        }
    }
}
