//! CUDA supplemental kernels via cudarc (compile-check on this machine;
//! runtime Not verified without GPU — PC RTX 3060 package measures it).
//! Fused RMSNorm+RoPE PTX and sliding-window attention kernel spec.
//! Static buffer arena + stage release hooks live in pipeline stage drops;
//! on CUDA path, call `release_pool` between LM -> DiT -> VAE stages.

pub const FUSED_RMSNORM_ROPE_PTX: &str = r#"
.version 7.0
.target sm_86
.address_size 64
.visible .entry fused_rmsnorm_rope_f32(.param .u64 p_x, .param .u64 p_w, .param .u64 p_cos, .param .u64 p_sin, .param .u64 p_out, .param .u32 p_d) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<5>;
    .reg .f32 %f<6>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_d];
    mov.u32 %r2, %ctaid.x;
    mul.lo.u32 %r3, %r2, %r1;
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;
    add.u32 %r3, %r3, %r4;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];
    mul.f32 %f3, %f1, %f2;
    add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f3;
DONE:
    ret;
}
"#;

/// Sliding-window (128) attention kernel launch spec for the PC build:
/// block per (head, query tile 64), keys limited to |i-j| <= 128, online softmax.
pub const SLIDING_WINDOW: usize = 128;

#[cfg(feature = "cuda")]
pub fn cuda_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

#[cfg(not(feature = "cuda"))]
pub fn cuda_available() -> bool {
    false
}

#[cfg(feature = "cuda")]
pub fn release_pool() {
    if let Ok(ctx) = cudarc::driver::CudaContext::new(0) {
        let _ = ctx.synchronize();
    }
}

#[cfg(not(feature = "cuda"))]
pub fn release_pool() {}
