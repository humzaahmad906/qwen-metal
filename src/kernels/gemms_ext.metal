/*
 * gemms_ext.metal — Fused epilogue GEMM kernels (swiglu, mseg) (MSL 3.1).
 *
 * Companion to gemms_bf16.metal.  Uses same tiling parameters.
 * MIT-tiling attribution: see THIRD_PARTY_NOTICES.md.
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ── Shared tile parameters (must match gemms_bf16.metal) ────────────────────
constant constexpr uint GX_BM    = 64u;
constant constexpr uint GX_BN    = 64u;
constant constexpr uint GX_BK    = 32u;
constant constexpr uint GX_PAD   = 8u;
constant constexpr uint GX_LDA   = GX_BK + GX_PAD;   // 40
constant constexpr uint GX_WM    = 2u;
constant constexpr uint GX_WN    = 2u;
constant constexpr uint GX_TG    = GX_WM * GX_WN * 32u; // 128
constant constexpr uint GX_SG_M  = GX_BM / GX_WM;
constant constexpr uint GX_SG_N  = GX_BN / GX_WN;
constant constexpr uint GX_MM    = GX_SG_M / 8u;
constant constexpr uint GX_MN    = GX_SG_N / 8u;

constant bool GX_ACCUMULATE [[function_constant(0)]];
constant int  GX_NUM_SEGS   [[function_constant(3)]];

// ── Lane → (row, col) in an 8×8 simdgroup_matrix fragment ───────────────────
static inline uint2 gx_coord(uint lane) {
    uint qid = lane / 4u;
    return uint2((qid & 4u) + ((lane / 2u) % 4u),
                 (qid & 2u) * 2u + (lane % 2u) * 2u);
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_swiglu — fused gate+up → silu(gate)*up
//
// ABI:
//   buffer(0): bfloat* W_gate [N,K]
//   buffer(1): float*  X      [M,K]
//   buffer(2): float*  Y      [M,N]   out: silu(gate)*up
//   buffer(3-5): M,N,K
//   buffer(6): bfloat* W_up   [N,K]
//   function_constant(0): bool GX_ACCUMULATE (unused; Y always overwritten)
//   threadgroup_memory[0]: (BM+2*BN)*LDA*2 = 192*40*2 = 15360 bytes
//   grid = (ceil(N/BN), ceil(M/BM), 1),  threadgroup = (128,1,1)
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_swiglu(
    device  const bfloat* W_gate [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    device  const bfloat* W_up   [[buffer(6)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GX_BM;
    uint tile_n = tg_id.x * GX_BN;
    uint sg_m   = sg_id / GX_WN;
    uint sg_n   = sg_id % GX_WN;
    uint tid    = sg_id * 32u + lane;

    // TG layout: tg_A[BM][LDA] | tg_Bg[BN][LDA] | tg_Bu[BN][LDA]
    // = (BM+2*BN)*LDA*2 = 192*40*2 = 15360 bytes.
    threadgroup bfloat* tg_A  = tg_mem;
    threadgroup bfloat* tg_Bg = tg_mem + GX_BM * GX_LDA;
    threadgroup bfloat* tg_Bu = tg_mem + GX_BM * GX_LDA + GX_BN * GX_LDA;

    simdgroup_float8x8 acc_g[GX_MM][GX_MN], acc_u[GX_MM][GX_MN];
    for (uint i=0u;i<GX_MM;i++) for (uint j=0u;j<GX_MN;j++) {
        acc_g[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        acc_u[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    uint K_tiles = (K + GX_BK - 1u) / GX_BK;
    uint bi = tid/8u, bj = (tid%8u)*4u;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GX_BK;

        // Load X (fp32→bfloat): float4 vectorised
        for (uint pass=0u;pass<4u;pass++) {
            uint r=bi+pass*16u, gr=tile_m+r, gc=k0+bj;
            if (gc+3u<K&&gr<M) {
                float4 xv=*reinterpret_cast<device const float4*>(&X[gr*K+gc]);
                tg_A[r*GX_LDA+bj]=bfloat(xv.x);tg_A[r*GX_LDA+bj+1]=bfloat(xv.y);
                tg_A[r*GX_LDA+bj+2]=bfloat(xv.z);tg_A[r*GX_LDA+bj+3]=bfloat(xv.w);
            } else {
                for (uint cc=0u;cc<4u;cc++){uint gcc=gc+cc;
                    tg_A[r*GX_LDA+bj+cc]=(gr<M&&gcc<K)?bfloat(X[gr*K+gcc]):bfloat(0.f);}
            }
        }
        // Load W_gate + W_up (bfloat): ushort4 vectorised
        for (uint pass=0u;pass<4u;pass++) {
            uint r=bi+pass*16u, gr=tile_n+r, gc=k0+bj;
            if (gc+3u<K&&gr<N) {
                ushort4 gv=*reinterpret_cast<device const ushort4*>(&W_gate[gr*K+gc]);
                ushort4 uv=*reinterpret_cast<device const ushort4*>(&W_up  [gr*K+gc]);
                *reinterpret_cast<threadgroup ushort4*>(&tg_Bg[r*GX_LDA+bj])=gv;
                *reinterpret_cast<threadgroup ushort4*>(&tg_Bu[r*GX_LDA+bj])=uv;
            } else {
                for (uint cc=0u;cc<4u;cc++){uint gcc=gc+cc;
                    tg_Bg[r*GX_LDA+bj+cc]=(gr<N&&gcc<K)?W_gate[gr*K+gcc]:bfloat(0.f);
                    tg_Bu[r*GX_LDA+bj+cc]=(gr<N&&gcc<K)?W_up  [gr*K+gcc]:bfloat(0.f);}
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk=0u;kk<GX_BK;kk+=8u) {
            simdgroup_bfloat8x8 xb[GX_MM],gb[GX_MN],ub[GX_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i=0u;i<GX_MM;i++)
                simdgroup_load(xb[i],tg_A+(sg_m*GX_SG_M+i*8u)*GX_LDA+kk,GX_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j=0u;j<GX_MN;j++){
                simdgroup_load(gb[j],tg_Bg+(sg_n*GX_SG_N+j*8u)*GX_LDA+kk,GX_LDA,ulong2(0,0),true);
                simdgroup_load(ub[j],tg_Bu+(sg_n*GX_SG_N+j*8u)*GX_LDA+kk,GX_LDA,ulong2(0,0),true);}
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i=0u;i<GX_MM;i++) for (uint jj=0u;jj<GX_MN;jj++){
                uint j=(i%2u)?(GX_MN-1u-jj):jj;
                simdgroup_multiply_accumulate(acc_g[i][j],xb[i],gb[j],acc_g[i][j]);
                simdgroup_multiply_accumulate(acc_u[i][j],xb[i],ub[j],acc_u[i][j]);}
        }
        if (t+1u<K_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Writeback: fuse silu(gate)*up, serialise per sg using first region of TG
    threadgroup float* stage_g = (threadgroup float*)(tg_mem);
    threadgroup float* stage_u = (threadgroup float*)(tg_mem) + GX_SG_M * GX_SG_N;

    for (uint sg=0u;sg<GX_WM*GX_WN;sg++) {
        if (sg_id==sg) {
            for (uint i=0u;i<GX_MM;i++) for (uint j=0u;j<GX_MN;j++) {
                simdgroup_store(acc_g[i][j],stage_g+(i*8u)*GX_SG_N+j*8u,GX_SG_N);
                simdgroup_store(acc_u[i][j],stage_u+(i*8u)*GX_SG_N+j*8u,GX_SG_N);}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint csg_m=sg/GX_WN, csg_n=sg%GX_WN;
        for (uint idx=tid;idx<GX_SG_M*GX_SG_N;idx+=GX_TG) {
            uint r=idx/GX_SG_N, c=idx%GX_SG_N;
            uint gr=tile_m+csg_m*GX_SG_M+r, gc=tile_n+csg_n*GX_SG_N+c;
            if (gr<M&&gc<N){float g=stage_g[idx];
                Y[gr*N+gc]=g*(1.0f/(1.0f+exp(-g)))*stage_u[idx];}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_mseg — multi-segment, up to 4 W segments, shared X read
//
// ABI mirrors gemmf_mseg (see gemmf_bf16.metal) but uses steel-style tiling.
//   buffer(0): bfloat* W0 [N0,K]
//   buffer(1): float*  X  [M,K]
//   buffer(2): float*  Y  [M, N0+N1+N2+N3]
//   buffer(3-5): M,K,N0
//   buffer(6-11): W1,N1,W2,N2,W3,N3
//   function_constant(0): bool GX_ACCUMULATE
//   function_constant(3): int  GX_NUM_SEGS  (1–4)
//   threadgroup_memory[0]: 10240 bytes  (same as gemms_bf16a)
//   grid = (ceil(N_total/BN), ceil(M/BM), 1)
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_mseg(
    device  const bfloat* W0     [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   K      [[buffer(4)]],
    constant      uint&   N0     [[buffer(5)]],
    device  const bfloat* W1     [[buffer(6)]],
    constant      uint&   N1     [[buffer(7)]],
    device  const bfloat* W2     [[buffer(8)]],
    constant      uint&   N2     [[buffer(9)]],
    device  const bfloat* W3     [[buffer(10)]],
    constant      uint&   N3     [[buffer(11)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m    = tg_id.y * GX_BM;
    uint tile_n_gl = tg_id.x * GX_BN;
    uint tid       = sg_id * 32u + lane;

    // Determine segment
    uint seg1=N0, seg2=N0+N1, seg3=N0+N1+N2;
    uint tile_n_local=tile_n_gl, N_seg=N0;
    device const bfloat* W_seg=W0;

    if (GX_NUM_SEGS>=2 && tile_n_gl>=seg1 && tile_n_gl<seg1+N1){
        tile_n_local=tile_n_gl-seg1; N_seg=N1; W_seg=W1;
    } else if (GX_NUM_SEGS>=3 && tile_n_gl>=seg2 && tile_n_gl<seg2+N2){
        tile_n_local=tile_n_gl-seg2; N_seg=N2; W_seg=W2;
    } else if (GX_NUM_SEGS>=4 && tile_n_gl>=seg3 && tile_n_gl<seg3+N3){
        tile_n_local=tile_n_gl-seg3; N_seg=N3; W_seg=W3;
    } else if (tile_n_gl>=N0){ return; }

    uint sg_m=sg_id/GX_WN, sg_n=sg_id%GX_WN;
    threadgroup bfloat* tg_A=tg_mem;
    threadgroup bfloat* tg_B=tg_mem+GX_BM*GX_LDA;

    simdgroup_float8x8 acc[GX_MM][GX_MN];
    for (uint i=0u;i<GX_MM;i++) for (uint j=0u;j<GX_MN;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles=(K+GX_BK-1u)/GX_BK;
    uint bi=tid/8u, bj=(tid%8u)*4u;

    for (uint t=0u;t<K_tiles;t++) {
        uint k0=t*GX_BK;
        for (uint pass=0u;pass<4u;pass++) {
            uint r=bi+pass*16u, gr=tile_m+r, gc=k0+bj;
            if (gc+3u<K&&gr<M){float4 xv=*reinterpret_cast<device const float4*>(&X[gr*K+gc]);
                tg_A[r*GX_LDA+bj]=bfloat(xv.x);tg_A[r*GX_LDA+bj+1]=bfloat(xv.y);
                tg_A[r*GX_LDA+bj+2]=bfloat(xv.z);tg_A[r*GX_LDA+bj+3]=bfloat(xv.w);
            }else{for(uint cc=0u;cc<4u;cc++){uint gcc=gc+cc;
                tg_A[r*GX_LDA+bj+cc]=(gr<M&&gcc<K)?bfloat(X[gr*K+gcc]):bfloat(0.f);}}
            uint grw=tile_n_local+r;
            if (gc+3u<K&&grw<N_seg){ushort4 wv=*reinterpret_cast<device const ushort4*>(&W_seg[grw*K+gc]);
                *reinterpret_cast<threadgroup ushort4*>(&tg_B[r*GX_LDA+bj])=wv;
            }else{for(uint cc=0u;cc<4u;cc++){uint gcc=gc+cc;
                tg_B[r*GX_LDA+bj+cc]=(grw<N_seg&&gcc<K)?W_seg[grw*K+gcc]:bfloat(0.f);}}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk=0u;kk<GX_BK;kk+=8u) {
            simdgroup_bfloat8x8 xb[GX_MM],wb[GX_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for(uint i=0u;i<GX_MM;i++)
                simdgroup_load(xb[i],tg_A+(sg_m*GX_SG_M+i*8u)*GX_LDA+kk,GX_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for(uint j=0u;j<GX_MN;j++)
                simdgroup_load(wb[j],tg_B+(sg_n*GX_SG_N+j*8u)*GX_LDA+kk,GX_LDA,ulong2(0,0),true);
            simdgroup_barrier(mem_flags::mem_none);
            for(uint i=0u;i<GX_MM;i++) for(uint jj=0u;jj<GX_MN;jj++){
                uint j=(i%2u)?(GX_MN-1u-jj):jj;
                simdgroup_multiply_accumulate(acc[i][j],xb[i],wb[j],acc[i][j]);}
        }
        if (t+1u<K_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint N_total=N0+N1+N2+N3;
    uint sg_tm=tile_m+sg_m*GX_SG_M, sg_tng=tile_n_gl+sg_n*GX_SG_N, sg_tnl=tile_n_local+sg_n*GX_SG_N;
    uint2 coord=gx_coord(lane);
    for(uint i=0u;i<GX_MM;i++) for(uint j=0u;j<GX_MN;j++){
        uint gr=sg_tm+i*8u+coord.x, gcg=sg_tng+j*8u+coord.y, gcl=sg_tnl+j*8u+coord.y;
        float v0=acc[i][j].thread_elements()[0], v1=acc[i][j].thread_elements()[1];
        if(gr<M&&gcl<N_seg&&gcg<N_total){
            if(GX_ACCUMULATE)Y[gr*N_total+gcg]+=v0; else Y[gr*N_total+gcg]=v0;}
        if(gr<M&&gcl+1u<N_seg&&gcg+1u<N_total){
            if(GX_ACCUMULATE)Y[gr*N_total+gcg+1u]+=v1; else Y[gr*N_total+gcg+1u]=v1;}
    }
}
