//! RAGE (`XboxBvhBuilder.dll`) quantized vertex and meshlet index decoders.
//!
//! `XboxBvhBuilder.dll` (`LoadTriangles` / `ReloadTriangles`) repurposes three
//! standard DXR triangle fields:
//! - `vertex_format == 16` (`R32G32_FLOAT`): 24-24-16 quantized 3D vertices
//!   with a 32-byte dequantization header at `vertex_buffer - 32`.
//! - `index_format == 53` (`R16_TYPELESS`): meshlet/cluster-packed triangles
//!   rather than a flat `u16` index array.
//! - `stride & 0x8000`: triangle winding flip bit (`stride & 0x7fff` is the
//!   actual vertex byte stride).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Quantized 24-24-16 3D vertex format tag passed as `DXGI_FORMAT_R32G32_FLOAT`.
pub(super) const RAGE_QUANTIZED_VB_FORMAT: u32 = 16;
/// Meshlet/cluster-packed index format tag passed as `DXGI_FORMAT_R16_TYPELESS`.
pub(super) const RAGE_MESHLET_IB_FORMAT: u32 = 53;
/// Winding flip bit carried in bit 15 of `StrideInBytes`.
pub(super) const STRIDE_FLIP_WINDING: u64 = 0x8000;

/// Actual vertex stride in bytes with the winding flag stripped.
pub(super) fn actual_stride(stride: u64) -> u64 {
    stride & 0x7fff
}

/// Whether triangle winding should be reversed (`i2, i1, i0`).
pub(super) fn flip_winding(stride: u64) -> bool {
    stride & STRIDE_FLIP_WINDING != 0
}

/// Whether `stride` only uses known lower 16-bit stride + flag bits.
pub(super) fn stride_bits_ok(stride: u64) -> bool {
    (stride & !0xffff) == 0
}

/// Dequantization parameters stored at `vertex_buffer - 32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct QuantHeader {
    pub bias: [f32; 3],
    pub swizzle: u32,
    pub scale: [f32; 3],
}

/// Parses the 32-byte quantized vertex header, rejecting non-finite floats.
pub(super) fn parse_quant_header(bytes: &[u8; 32]) -> Option<QuantHeader> {
    let f = |off: usize| -> Option<f32> {
        let v = f32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
        v.is_finite().then_some(v)
    };
    let bias = [f(0)?, f(4)?, f(8)?];
    let swizzle = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let scale = [f(16)?, f(20)?, f(24)?];
    Some(QuantHeader {
        bias,
        swizzle,
        scale,
    })
}

fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Decodes 24-24-16 quantized vertices into tightly packed 12-byte `R32G32B32_FLOAT` XYZ.
pub(super) fn decode_quantized_vertices(
    hdr: &QuantHeader,
    raw: &[u8],
    vertex_count: usize,
    stride: usize,
) -> Option<(Vec<u8>, [f32; 3], [f32; 3])> {
    if vertex_count == 0 || stride < 8 {
        return None;
    }
    let min_len = (vertex_count - 1).checked_mul(stride)?.checked_add(8)?;
    if raw.len() < min_len {
        return None;
    }

    let mut out = Vec::with_capacity(vertex_count.checked_mul(12)?);
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];

    for i in 0..vertex_count {
        let off = i * stride;
        let w0 = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
        let w1 = u32::from_le_bytes(raw[off + 4..off + 8].try_into().ok()?);

        let q0 = (w0 >> 8) & 0x00ff_ffff;
        let q1 = ((w1 & 0xffff) << 8) | (w0 & 0xff);
        let q2 = (w1 >> 16) & 0xffff;

        let p0 = hdr.bias[0] + hdr.scale[0] * (q0 as f32);
        let p1 = hdr.bias[1] + hdr.scale[1] * (q1 as f32);
        let p2 = hdr.bias[2] + hdr.scale[2] * (q2 as f32);

        let (x, y, z) = match hdr.swizzle {
            0 => (p2, p1, p0),
            1 => (p1, p2, p0),
            _ => (p0, p1, p2),
        };
        let xyz = [sanitize_f32(x), sanitize_f32(y), sanitize_f32(z)];
        for axis in 0..3 {
            min_xyz[axis] = min_xyz[axis].min(xyz[axis]);
            max_xyz[axis] = max_xyz[axis].max(xyz[axis]);
            out.extend_from_slice(&xyz[axis].to_le_bytes());
        }
    }

    Some((out, min_xyz, max_xyz))
}

/// Lightweight content fingerprint of a quantized VB header and first vertex.
pub(super) fn read_vb_fingerprint(vb_addr: u64) -> Option<u64> {
    if vb_addr < 32 {
        return None;
    }
    let mut buf = [0u8; 40];
    if !crate::host::read_into((vb_addr - 32) as *const u8, &mut buf[..32]) {
        return None;
    }
    if !crate::host::read_into(vb_addr as *const u8, &mut buf[32..40]) {
        return None;
    }
    let mut h = DefaultHasher::new();
    buf.hash(&mut h);
    Some(h.finish() | 1)
}

/// Decoded quantized vertex buffer plus summary metadata for logging.
pub(super) struct DecodedVb {
    pub bytes: Vec<u8>,
    pub header: QuantHeader,
    pub min_xyz: [f32; 3],
    pub max_xyz: [f32; 3],
}

/// Reads and decodes a quantized 3D vertex buffer from title memory.
pub(super) fn decode_vb_from_title(vb_addr: u64, vertex_count: u32, stride: u64) -> Option<DecodedVb> {
    if vb_addr < 32 || vertex_count == 0 || stride < 8 {
        return None;
    }
    let mut hdr_bytes = [0u8; 32];
    if !crate::host::read_into((vb_addr - 32) as *const u8, &mut hdr_bytes) {
        return None;
    }
    let header = parse_quant_header(&hdr_bytes)?;
    let vc = vertex_count as usize;
    let stride_usize = usize::try_from(stride).ok()?;
    let read_len = (vc - 1).checked_mul(stride_usize)?.checked_add(8)?;
    if read_len > (128 << 20) {
        return None;
    }
    let mut raw = vec![0u8; read_len];
    if !crate::host::read_into(vb_addr as *const u8, &mut raw) {
        return None;
    }
    let (bytes, min_xyz, max_xyz) = decode_quantized_vertices(&header, &raw, vc, stride_usize)?;
    Some(DecodedVb {
        bytes,
        header,
        min_xyz,
        max_xyz,
    })
}

fn read_cluster_vert_base(clusters: &[u8], cluster_idx: usize) -> Option<usize> {
    let c_off = cluster_idx.checked_mul(16)?;
    let c0_bytes: [u8; 4] = clusters.get(c_off..c_off + 4)?.try_into().ok()?;
    let c1_bytes: [u8; 4] = clusters.get(c_off + 4..c_off + 8)?.try_into().ok()?;
    let c0 = u32::from_le_bytes(c0_bytes);
    let c1 = u32::from_le_bytes(c1_bytes);
    Some(((c1 & 0xffff) | ((c0 << 2) & 0x10000)) as usize)
}

/// Unpacks RAGE meshlet-packed primitives into flat `R16_UINT` triangle indices.
pub(super) fn decode_meshlet_indices(
    prims: &[u32],
    clusters: &[u8],
    vert_indices: &[u8],
    vertex_count: u32,
    flip: bool,
) -> Option<(Vec<u8>, u16)> {
    let mut out = Vec::with_capacity(prims.len().checked_mul(6)?);
    let mut max_vi = 0u16;

    let read_vi = |idx: usize| -> Option<u16> {
        let byte_off = idx.checked_mul(2)?;
        let bytes: [u8; 2] = vert_indices.get(byte_off..byte_off + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(bytes))
    };

    for &prim in prims {
        let cluster_idx = (prim >> 21) as usize;
        let vert_idx_base = read_cluster_vert_base(clusters, cluster_idx)?;
        let l0 = (prim & 0x7f) as usize;
        let l1 = ((prim >> 7) & 0x7f) as usize;
        let l2 = ((prim >> 14) & 0x7f) as usize;

        let i0 = read_vi(vert_idx_base.checked_add(l0)?)?;
        let i1 = read_vi(vert_idx_base.checked_add(l1)?)?;
        let i2 = read_vi(vert_idx_base.checked_add(l2)?)?;

        if vertex_count > 0
            && (u32::from(i0) >= vertex_count
                || u32::from(i1) >= vertex_count
                || u32::from(i2) >= vertex_count)
        {
            return None;
        }
        max_vi = max_vi.max(i0).max(i1).max(i2);
        let tri = if flip { [i2, i1, i0] } else { [i0, i1, i2] };
        for idx in tri {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }

    Some((out, max_vi))
}

/// Lightweight content fingerprint of a meshlet index buffer header and first primitive.
pub(super) fn read_ib_fingerprint(ib_addr: u64) -> Option<u64> {
    let base = ib_addr & !3;
    if base == 0 {
        return None;
    }
    let mut hdr = [0u8; 12];
    if !crate::host::read_into(base as *const u8, &mut hdr) {
        return None;
    }
    let hdr0 = u32::from_le_bytes(hdr[0..4].try_into().ok()?);
    let hdr1 = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
    let hdr2 = u32::from_le_bytes(hdr[8..12].try_into().ok()?);
    let prim_off = 12u64 + u64::from(hdr0 & 0x1ffff) * 16;
    let prim_addr = base.checked_add(prim_off)?;
    let mut prim0_bytes = [0u8; 4];
    if !crate::host::read_into(prim_addr as *const u8, &mut prim0_bytes) {
        return None;
    }
    let prim0 = u32::from_le_bytes(prim0_bytes);
    let mut h = DefaultHasher::new();
    (hdr0, hdr1, hdr2, prim0).hash(&mut h);
    Some(h.finish() | 1)
}

/// Decoded meshlet index buffer plus summary metadata for logging.
pub(super) struct DecodedIb {
    pub bytes: Vec<u8>,
    pub clusters: u32,
    pub hdr1: u32,
    pub max_vi: u16,
}

/// Reads and unpacks a meshlet-packed index buffer (`format == 53`) from title memory.
pub(super) fn decode_ib_from_title(
    ib_addr: u64,
    index_count: u32,
    vertex_count: u32,
    flip: bool,
) -> Option<DecodedIb> {
    let base = ib_addr & !3;
    if base == 0 || index_count < 3 || index_count % 3 != 0 {
        return None;
    }
    let tri_count = (index_count / 3) as usize;

    let mut hdr = [0u8; 12];
    if !crate::host::read_into(base as *const u8, &mut hdr) {
        return None;
    }
    let hdr0 = u32::from_le_bytes(hdr[0..4].try_into().ok()?);
    let hdr1 = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
    let cluster_count = (hdr0 & 0x1ffff) as usize;
    if cluster_count == 0
        || cluster_count > 2048
        || (hdr1 as usize) < tri_count
        || (hdr1 as usize) > (1 << 24)
    {
        return None;
    }

    let prim_table_off = 12usize.checked_add(cluster_count.checked_mul(16)?)?;
    let vert_array_off = prim_table_off.checked_add((hdr1 as usize).checked_mul(4)?)?;

    let mut prim_bytes = vec![0u8; tri_count.checked_mul(4)?];
    if !crate::host::read_into((base.checked_add(prim_table_off as u64)?) as *const u8, &mut prim_bytes) {
        return None;
    }
    let mut prims = Vec::with_capacity(tri_count);
    let mut max_cluster = 0usize;
    for chunk in prim_bytes.chunks_exact(4) {
        let prim = u32::from_le_bytes(chunk.try_into().ok()?);
        let cidx = (prim >> 21) as usize;
        if cidx >= cluster_count {
            return None;
        }
        max_cluster = max_cluster.max(cidx);
        prims.push(prim);
    }

    let mut clusters = vec![0u8; (max_cluster + 1).checked_mul(16)?];
    if !crate::host::read_into((base.checked_add(12)?) as *const u8, &mut clusters) {
        return None;
    }

    let mut max_u16_idx = 0usize;
    for &prim in &prims {
        let vert_idx_base = read_cluster_vert_base(&clusters, (prim >> 21) as usize)?;
        let local_max = (prim & 0x7f)
            .max((prim >> 7) & 0x7f)
            .max((prim >> 14) & 0x7f) as usize;
        max_u16_idx = max_u16_idx.max(vert_idx_base.checked_add(local_max)?);
    }
    if max_u16_idx >= (1 << 21) {
        return None;
    }

    let mut vert_indices = vec![0u8; (max_u16_idx + 1).checked_mul(2)?];
    if !crate::host::read_into((base.checked_add(vert_array_off as u64)?) as *const u8, &mut vert_indices) {
        return None;
    }

    let (bytes, max_vi) = decode_meshlet_indices(&prims, &clusters, &vert_indices, vertex_count, flip)?;
    Some(DecodedIb {
        bytes,
        clusters: cluster_count as u32,
        hdr1,
        max_vi,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_flags_decode_cleanly() {
        assert_eq!(actual_stride(8), 8);
        assert!(!flip_winding(8));
        assert!(stride_bits_ok(8));

        assert_eq!(actual_stride(12), 12);
        assert!(!flip_winding(12));
        assert!(stride_bits_ok(12));

        assert_eq!(actual_stride(32776), 8);
        assert!(flip_winding(32776));
        assert!(stride_bits_ok(32776));

        assert_eq!(actual_stride(32780), 12);
        assert!(flip_winding(32780));
        assert!(stride_bits_ok(32780));

        assert!(!stride_bits_ok(0x1_0008));
    }

    #[test]
    fn parse_quant_header_validates_floats() {
        let mut raw = [0u8; 32];
        let bias = [1.5f32, -2.0, 3.25];
        let swizzle = 1u32;
        let scale = [0.25f32, 0.5, 0.125];
        for (i, v) in bias.iter().enumerate() {
            raw[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        raw[12..16].copy_from_slice(&swizzle.to_le_bytes());
        for (i, v) in scale.iter().enumerate() {
            raw[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let parsed = parse_quant_header(&raw).unwrap();
        assert_eq!(parsed.bias, bias);
        assert_eq!(parsed.swizzle, swizzle);
        assert_eq!(parsed.scale, scale);

        let mut nan_raw = raw;
        nan_raw[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse_quant_header(&nan_raw).is_none());

        let mut inf_raw = raw;
        inf_raw[4..8].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(parse_quant_header(&inf_raw).is_none());
    }

    #[test]
    fn decode_quantized_vertices_handles_all_bits_swizzles_and_stride() {
        // q0 = 0x123456 (24-bit), q1 = 0xabcdef (low 8 in w0[7:0]=0xef, high 16 in w1[15:0]=0xabcd), q2 = 0x789a
        let q0 = 0x0012_3456u32;
        let q1 = 0x00ab_cdefu32;
        let q2 = 0x0000_789au32;
        let w0 = (q0 << 8) | (q1 & 0xff);
        let w1 = (q2 << 16) | ((q1 >> 8) & 0xffff);

        let mut raw = vec![0xeeu8; 24];
        raw[0..4].copy_from_slice(&0u32.to_le_bytes());
        raw[4..8].copy_from_slice(&0u32.to_le_bytes());
        raw[12..16].copy_from_slice(&w0.to_le_bytes());
        raw[16..20].copy_from_slice(&w1.to_le_bytes());

        let hdr_base = QuantHeader {
            bias: [1.0, 2.0, 3.0],
            swizzle: 0,
            scale: [0.5, 0.25, 2.0],
        };
        let p0 = hdr_base.bias[0] + hdr_base.scale[0] * (q0 as f32);
        let p1 = hdr_base.bias[1] + hdr_base.scale[1] * (q1 as f32);
        let p2 = hdr_base.bias[2] + hdr_base.scale[2] * (q2 as f32);

        let read_v1 = |out: &[u8]| -> [f32; 3] {
            [
                f32::from_le_bytes(out[12..16].try_into().unwrap()),
                f32::from_le_bytes(out[16..20].try_into().unwrap()),
                f32::from_le_bytes(out[20..24].try_into().unwrap()),
            ]
        };

        let (out0, min0, max0) = decode_quantized_vertices(&hdr_base, &raw, 2, 12).unwrap();
        assert_eq!(out0.len(), 24);
        assert_eq!(read_v1(&out0), [p2, p1, p0]);
        assert_eq!(min0, [3.0, 2.0, 1.0]);
        assert_eq!(max0, [p2, p1, p0]);

        let hdr1 = QuantHeader {
            swizzle: 1,
            ..hdr_base
        };
        let (out1, _, _) = decode_quantized_vertices(&hdr1, &raw, 2, 12).unwrap();
        assert_eq!(read_v1(&out1), [p1, p2, p0]);

        let hdr2 = QuantHeader {
            swizzle: 2,
            ..hdr_base
        };
        let (out2, _, _) = decode_quantized_vertices(&hdr2, &raw, 2, 12).unwrap();
        assert_eq!(read_v1(&out2), [p0, p1, p2]);
    }

    #[test]
    fn decode_meshlet_indices_handles_clusters_bit14_flip_and_oob() {
        // Cluster 0: vert_idx_base = 2 (c0=0, c1=2)
        // Cluster 1: vert_idx_base = 0x10001 (c0 bit 14 = 1 -> 0x4000, c1 = 1)
        let mut clusters = vec![0u8; 32];
        clusters[0..4].copy_from_slice(&0u32.to_le_bytes());
        clusters[4..8].copy_from_slice(&2u32.to_le_bytes());
        clusters[16..20].copy_from_slice(&0x4000u32.to_le_bytes());
        clusters[20..24].copy_from_slice(&1u32.to_le_bytes());

        let prim0 = (0u32 << 21) | (5u32 << 14) | (3u32 << 7) | 1u32; // base 2 + (1,3,5) = [3, 5, 7]
        let prim1 = (1u32 << 21) | (2u32 << 14) | (1u32 << 7) | 0u32; // base 0x10001 + (0,1,2)
        let prims = [prim0, prim1];

        let mut vert_indices = vec![0u8; (0x10004) * 2];
        let set_vi = |buf: &mut [u8], slot: usize, val: u16| {
            buf[slot * 2..slot * 2 + 2].copy_from_slice(&val.to_le_bytes());
        };
        set_vi(&mut vert_indices, 3, 10);
        set_vi(&mut vert_indices, 5, 20);
        set_vi(&mut vert_indices, 7, 30);
        set_vi(&mut vert_indices, 0x10001, 100);
        set_vi(&mut vert_indices, 0x10002, 200);
        set_vi(&mut vert_indices, 0x10003, 300);

        let (out, max_vi) = decode_meshlet_indices(&prims, &clusters, &vert_indices, 301, false).unwrap();
        assert_eq!(max_vi, 300);
        let got: Vec<u16> = out
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, vec![10, 20, 30, 100, 200, 300]);

        let (out_flip, _) = decode_meshlet_indices(&prims, &clusters, &vert_indices, 301, true).unwrap();
        let got_flip: Vec<u16> = out_flip
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got_flip, vec![30, 20, 10, 300, 200, 100]);

        // OOB vertex index relative to vertex_count
        assert!(decode_meshlet_indices(&prims, &clusters, &vert_indices, 300, false).is_none());
        // OOB cluster index
        let bad_cluster = [(2u32 << 21)];
        assert!(decode_meshlet_indices(&bad_cluster, &clusters, &vert_indices, 500, false).is_none());
    }
}
