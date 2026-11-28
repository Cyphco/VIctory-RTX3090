// Ported from Linox-IDK/LNX-victory (https://github.com/Linox-IDK/LNX-victory,
// commit c04e615, `crates/victory-gpu/src/native_rt.rs`). GPL-3.0-or-later.
// Adapted for Dekubi X (`VICTORY_NATIVE_BVH`).
//! `VICTORY_NATIVE_BVH=1` (off by default, with `DEKUBI_BVH_HOOK=1`):
//! beside the console builder, the same ray-tracing structures are built
//! with the host's own DXR 1.1 (`ID3D12Device5` / `ID3D12GraphicsCommandList4`),
//! from the same inputs (the title's standard D3D12 descriptions). Nothing
//! reads them yet: this is Stage 2, verifying that host BLAS/TLAS build
//! cleanly on the RTX 5060 RT cores (sizes, counts, memory).
//!
//! Each structure is kept by its title address (the description's
//! destination): bottom levels from the title's triangles (its index,
//! vertex and transform buffers named through their host copies), top
//! levels from its instances, read from title memory with each instance's
//! bottom level replaced by the host one built for that title address.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::object::Object;

mod batch;
mod rage;
mod refit;

/// Whether host DXR acceleration structures are built (`VICTORY_NATIVE_BVH=1`,
/// `VICTORY_NATIVE_RAYS=1`, `VICTORY_NATIVE_GLASS=1`, or `VICTORY_NATIVE_SHADOW=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_NATIVE_BVH").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_NATIVE_RAYS").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_NATIVE_GLASS").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_NATIVE_SHADOW").is_some_and(|v| v == "1")
    })
}

/// One triangle geometry, as the title describes it (title addresses).
#[derive(Debug, Clone, Copy)]
pub struct Triangles {
    pub opaque: bool,
    pub transform: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
    pub stride: u64,
}

/// One build the title asked for (title addresses).
#[derive(Debug, Clone)]
pub enum Build {
    Bottom {
        dest: u64,
        /// An update's source (0: none named).
        source: u64,
        flags: u32,
        geometries: Vec<Triangles>,
    },
    Top {
        dest: u64,
        /// An update's source (0: none named).
        source: u64,
        flags: u32,
        count: u32,
        instances: u64,
    },
}

/// A host structure and its size.
struct Structure {
    buffer: ID3D12Resource,
    size: u64,
    /// What it was built from (bottom levels; 0 for others).
    sig: u64,
    /// The last frame it was built or named by a top level.
    used: u64,
    /// A top level whose build was recorded into this buffer: what
    /// [`top_level`] hands to rays (a buffer made but not built is not).
    top_built: bool,
    /// A build or refit was recorded into it, with `ALLOW_UPDATE`
    /// (`updatable`) and of this shape ([`refit`]).
    built: bool,
    updatable: bool,
    shape: u64,
    /// First frame the current buffer/topology was built in; a refit is only
    /// allowed once `frame >= init_frame + 2` so out-of-order thin workers
    /// never issue `PERFORM_UPDATE` against an uninitialized/reshaped buffer.
    init_frame: u64,
}

/// Structures neither built nor named by a top level for this many frames
/// are let go (the title has reused or freed their memory).
const IDLE_FRAMES: u64 = 300;
/// Frames a replaced or evicted host structure/scratch buffer stays alive
/// after leaving `Store` so in-flight tracing and TLAS-build command lists
/// across thin workers and relay queues never reference a freed GPU VA.
const RETIRE_FRAMES: u64 = 16;

fn retire_keep(retired_frame: u64, current_frame: u64) -> bool {
    current_frame.saturating_sub(retired_frame) < RETIRE_FRAMES
}

/// `D3D12_RAYTRACING_INSTANCE_DESC`: 64 bytes, the instance id (low 24
/// bits) and mask (high 8) in the dword at 48, the bottom level's address
/// at 56.
const INSTANCE_SIZE: usize = 64;
const INSTANCE_MASK_AT: usize = 48;
const INSTANCE_FLAGS_AT: usize = 55;
const INSTANCE_BLAS_AT: usize = 56;

/// Cached decoded host triangle/index upload buffer (`vf == 16` or `if == 53`).
struct DecodedBuf {
    buffer: ID3D12Resource,
    va: u64,
    size: u64,
    used: u64,
    fingerprint: u64,
}

/// The host structures by title address, and the shared scratch buffer.
struct Store {
    by_title: HashMap<u64, Structure>,
    scratch: Option<Structure>,
    latest_tlas: Option<(u64, ID3D12Resource)>,
    retired: Vec<(u64, ID3D12Resource)>,
    decoded_vb: HashMap<(u64, u32, u64), DecodedBuf>,
    decoded_ib: HashMap<(u64, u32, bool), DecodedBuf>,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

/// Counts since the last summary: built bottom/top levels, skipped ones
/// (an input without a host copy, an unknown bottom level), reused, freed.
static BUILT_BOTTOM: AtomicU64 = AtomicU64::new(0);
static BUILT_TOP: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static SKIP_GEOM: AtomicU64 = AtomicU64::new(0);
static SKIP_HOST_ADDR: AtomicU64 = AtomicU64::new(0);
static SKIP_TOP_READ: AtomicU64 = AtomicU64::new(0);
static SKIP_PREBUILD: AtomicU64 = AtomicU64::new(0);
static SKIP_COPY: AtomicU64 = AtomicU64::new(0);
static SKIP_DECODE: AtomicU64 = AtomicU64::new(0);
static DECODED_VB: AtomicU64 = AtomicU64::new(0);
static DECODED_IB: AtomicU64 = AtomicU64::new(0);
static DECODED_HIT: AtomicU64 = AtomicU64::new(0);
static DECODED_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSING_BLAS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static FREED: AtomicU64 = AtomicU64::new(0);
static ALIASED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UPDATES_ASKED: AtomicU64 = AtomicU64::new(0);
static REFIT: AtomicU64 = AtomicU64::new(0);
static REFIT_REFUSED: AtomicU64 = AtomicU64::new(0);
static BARRIERS: AtomicU64 = AtomicU64::new(0);
static FAST_TRACE_CAPPED: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_VA: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_DEST: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_INSTANCES: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_FRAME: AtomicU64 = AtomicU64::new(0);
static AUDIT_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Default)]
struct Audit {
    groups: HashMap<(u32, u32, bool, u32, bool), u64>,
    top_blas: Vec<(u64, u64, u32, u32, u64, u32, u32, bool, u32)>,
    tlas: HashMap<u64, (u32, u32, u64, u64, u64, u64)>,
}

static AUDIT: Mutex<Option<Audit>> = Mutex::new(None);

fn audit_blas(dest: u64, title_flags: u32, active: &[&Triangles]) {
    if AUDIT_DONE.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut guard = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
    let audit = guard.get_or_insert_with(Audit::default);
    for g in active {
        *audit
            .groups
            .entry((
                g.vertex_format,
                g.index_format,
                g.opaque,
                title_flags,
                g.transform != 0,
            ))
            .or_default() += 1;
        let total = u64::from(g.index_count) + u64::from(g.vertex_count);
        audit.top_blas.push((
            total,
            dest,
            g.vertex_format,
            g.index_format,
            g.stride,
            g.vertex_count,
            g.index_count,
            g.opaque,
            title_flags,
        ));
    }
    audit.top_blas.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    audit.top_blas.truncate(3);
}

fn audit_tlas(dest: u64, count: u32, title_flags: u32, raw: &[u8]) {
    if AUDIT_DONE.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let (mut m0, mut mff, mut moth, mut fnz) = (0u64, 0u64, 0u64, 0u64);
    for inst in raw.chunks_exact(INSTANCE_SIZE) {
        match inst[INSTANCE_MASK_AT + 3] {
            0 => m0 += 1,
            0xff => mff += 1,
            _ => moth += 1,
        }
        if inst[INSTANCE_FLAGS_AT] != 0 {
            fnz += 1;
        }
    }
    let mut guard = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
    let audit = guard.get_or_insert_with(Audit::default);
    audit.tlas.insert(dest, (count, title_flags, m0, mff, moth, fnz));
}

/// GPU virtual address of the primary (largest non-empty) host DXR 1.1 TLAS
/// for generic `traverse.rs` fallback binding to `SLOT_TLAS`.
pub(crate) fn latest_tlas_va() -> Option<u64> {
    let va = LATEST_TLAS_VA.load(Ordering::Acquire);
    (va != 0).then_some(va)
}

/// Primary host TLAS GPU VA together with its backing resource so tracing
/// command lists can `list.keep(&res)` for the duration of GPU execution.
pub(crate) fn latest_tlas_kept() -> Option<(u64, ID3D12Resource)> {
    let store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    store.as_ref()?.latest_tlas.clone()
}

/// The host GPU address of the top level built for title address
/// `address`, if one was built and is kept (`crate::rt_bind`), together with
/// its backing resource. Asking keeps it from being let go.
pub(crate) fn top_level(address: u64) -> Option<(u64, ID3D12Resource)> {
    if !on() {
        return None;
    }
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let st = store.as_mut()?.by_title.get_mut(&address)?;
    if !st.top_built {
        return None;
    }
    st.used = crate::frame::current();
    // SAFETY: a live buffer.
    Some((unsafe { st.buffer.GetGPUVirtualAddress() }, st.buffer.clone()))
}

/// How many top levels are kept, for `crate::rt_bind`'s summary.
pub(crate) fn tops_kept() -> usize {
    STORE
        .lock()
        .ok()
        .and_then(|s| {
            s.as_ref()
                .map(|s| s.by_title.values().filter(|st| st.top_built).count())
        })
        .unwrap_or(0)
}

/// What a bottom level is built from: its flags and each geometry's
/// description (addresses, counts, formats). Equal: the same structure, unless
/// the title rebuilds it because the vertices moved (it then allows updates).
fn signature(flags: u32, geometries: &[Triangles]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    flags.hash(&mut h);
    for g in geometries {
        (
            g.opaque,
            g.transform,
            g.index_format,
            g.vertex_format,
            g.index_count,
            g.vertex_count,
            g.index_buffer,
            g.vertex_buffer,
            g.stride,
        )
            .hash(&mut h);
    }
    h.finish() | 1
}

/// Remaps Xbox typeless index formats (`R16_TYPELESS` -> `R16_UINT`, `R32_TYPELESS` -> `R32_UINT`).
fn remap_index_format(format: u32) -> u32 {
    match format {
        53 => 57, // R16_TYPELESS -> R16_UINT
        39 => 42, // R32_TYPELESS -> R32_UINT
        _ => format,
    }
}

fn index_size(format: u32) -> u64 {
    match remap_index_format(format) {
        57 => 2, // R16_UINT
        42 => 4, // R32_UINT
        _ => 0,
    }
}

/// Remaps Xbox position formats that share XYZ prefix layout with a host DXR format:
/// `DXGI_FORMAT_R32G32B32A32_FLOAT` (2) with `stride >= 16` reads the XYZ channels at
/// `+0..+12` as `DXGI_FORMAT_R32G32B32_FLOAT` (6).
fn remap_vertex_format(format: u32, stride: u64) -> u32 {
    if format == 2 && stride >= 16 {
        6
    } else {
        format
    }
}

/// Minimum vertex stride and required component alignment (in bytes) for DXR
/// triangle vertex position formats (Tier 1.0 + Tier 1.1).
fn vertex_format_layout(format: u32, tier_1_1: bool) -> Option<(u64, u64)> {
    match format {
        6 => Some((12, 4)),
        16 => Some((8, 4)),
        10 | 13 => Some((8, 2)),
        34 | 37 => Some((4, 2)),
        11 => tier_1_1.then_some((8, 2)),
        35 => tier_1_1.then_some((4, 2)),
        24 => tier_1_1.then_some((4, 4)),
        28 | 31 => tier_1_1.then_some((4, 1)),
        49 | 51 => tier_1_1.then_some((2, 1)),
        _ => None,
    }
}

/// Whether a triangle geometry is valid for host DXR (prevents device hang/removal).
fn geometry_ok(g: &Triangles, tier_1_1: bool) -> bool {
    if !rage::stride_bits_ok(g.stride) {
        return false;
    }
    let stride = rage::actual_stride(g.stride);
    let indices_ok = if g.index_buffer == 0 {
        g.vertex_count % 3 == 0
    } else {
        let isz = index_size(g.index_format);
        isz != 0 && g.index_count % 3 == 0 && g.index_buffer.is_multiple_of(isz)
    };
    let Some((min_stride, align)) =
        vertex_format_layout(remap_vertex_format(g.vertex_format, stride), tier_1_1)
    else {
        return false;
    };
    let quant_hdr_ok =
        g.vertex_format != rage::RAGE_QUANTIZED_VB_FORMAT || g.vertex_buffer >= 32;
    indices_ok
        && quant_hdr_ok
        && (g.transform == 0 || g.transform.is_multiple_of(16))
        && g.vertex_buffer != 0
        && g.vertex_buffer.is_multiple_of(align)
        && stride >= min_stride
        && stride <= 4096
        && stride.is_multiple_of(align)
        && g.vertex_count <= (1 << 24)
        && g.index_count <= (1 << 25)
}

fn copy_keeps_rays(mode: u32) -> bool {
    mode <= 1
}

/// Aliases a cloned or compacted structure (`dest` -> host buffer of `source`).
pub fn copy(dest: u64, source: u64, mode: u32) {
    if !on() || !copy_keeps_rays(mode) || dest == source {
        return;
    }
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(store) = store.as_mut() else { return };
    let Some(src) = store.by_title.get(&source) else {
        SKIP_COPY.fetch_add(1, Ordering::Relaxed);
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let frame = crate::frame::current();
    let alias = Structure {
        buffer: src.buffer.clone(),
        size: 0,
        sig: src.sig,
        used: frame,
        top_built: src.top_built,
        built: src.built,
        updatable: src.updatable,
        shape: src.shape,
        init_frame: src.init_frame,
    };
    if let Some(old) = store.by_title.insert(dest, alias) {
        sub_bytes(old.size);
        store.retired.push((frame, old.buffer));
    }
    ALIASED.fetch_add(1, Ordering::Relaxed);
}

/// A host GPU address for the title address `address` with `len` bytes
/// behind it, its host copy brought up to date before the list runs.
fn host_address(list: &crate::host::HostList, address: u64, len: u64) -> Option<u64> {
    if address == 0 {
        return Some(0);
    }
    if len > (256 << 20) {
        return None;
    }
    let shadow = crate::shadow::find_any(address, len.max(1))?;
    shadow.refresh(list, address, len.max(1));
    Some(shadow.gpu(address))
}

fn buffer(
    device: &ID3D12Device,
    size: u64,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    let made = unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, size, "native bvh: no buffer");
        return None;
    }
    out
}

fn retarget_instances(raw: &mut [u8], mut host_va: impl FnMut(u64) -> u64) -> u64 {
    let mut missing = 0;
    for inst in raw.chunks_exact_mut(INSTANCE_SIZE) {
        let at = INSTANCE_BLAS_AT;
        let title = u64::from_le_bytes(inst[at..at + 8].try_into().unwrap_or_default());
        let va = host_va(title);
        if va == 0 {
            missing += 1;
            inst[INSTANCE_MASK_AT..INSTANCE_MASK_AT + 4].fill(0);
        }
        // Strip Scarlett TAPU bits (0x40/0x80/0xC0) so only PC DXR flags 0..3 remain.
        inst[INSTANCE_FLAGS_AT] &= 0x0f;
        inst[at..at + 8].copy_from_slice(&va.to_le_bytes());
    }
    missing
}

fn tier(device: &ID3D12Device) -> i32 {
    static TIER: OnceLock<i32> = OnceLock::new();
    *TIER.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: plain D3D12 feature query.
        let asked = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
            )
        };
        let t = if asked.is_ok() { o.RaytracingTier.0 } else { 0 };
        tracing::info!(tier = t, "native bvh: host ray-tracing tier");
        t
    })
}

/// The title's flags without an update (built from scratch), or with one
/// for a host refit ([`refit::host_flags`]).
fn flags(
    title: u32,
    refit: bool,
    fast_trace_ok: bool,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(
        refit::host_flags(title, refit, fast_trace_ok) as i32,
    )
}

fn total_triangles(geometries: &[&Triangles]) -> u64 {
    geometries
        .iter()
        .map(|g| {
            let count = if g.index_buffer == 0 {
                g.vertex_count
            } else {
                g.index_count
            };
            u64::from(count / 3)
        })
        .sum()
}

fn sub_bytes(size: u64) {
    BYTES.fetch_sub(size.min(BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
}

fn sub_decoded_bytes(size: u64) {
    DECODED_BYTES.fetch_sub(
        size.min(DECODED_BYTES.load(Ordering::Relaxed)),
        Ordering::Relaxed,
    );
}

fn upload_decoded(bytes: &[u8]) -> Option<(ID3D12Resource, u64, u64)> {
    let alloc = (bytes.len() as u64).max(256);
    let (buf, data) = crate::host::host()?.upload_buffer(alloc)?;
    // SAFETY: `upload_buffer` maps at least `alloc >= bytes.len()` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
        buf.Unmap(0, None);
    }
    // SAFETY: live upload buffer.
    let va = unsafe { buf.GetGPUVirtualAddress() };
    DECODED_BYTES.fetch_add(alloc, Ordering::Relaxed);
    Some((buf, va, alloc))
}

fn get_or_decode_ib(
    host: &crate::host::HostList,
    store: &mut Store,
    dest: u64,
    g: &Triangles,
    flip: bool,
    frame: u64,
) -> Option<u64> {
    let fp = rage::read_ib_fingerprint(g.index_buffer)?;
    let key = (g.index_buffer & !3, g.index_count, flip);
    if let Some(entry) = store.decoded_ib.get_mut(&key)
        && entry.fingerprint == fp
    {
        entry.used = frame;
        host.keep(&entry.buffer);
        DECODED_HIT.fetch_add(1, Ordering::Relaxed);
        return Some(entry.va);
    }
    let decoded = rage::decode_ib_from_title(g.index_buffer, g.index_count, g.vertex_count, flip)?;
    let (buf, va, alloc) = upload_decoded(&decoded.bytes)?;
    host.keep(&buf);
    DECODED_IB.fetch_add(1, Ordering::Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::info!(
            dest = format_args!("{dest:#x}"),
            tris = g.index_count / 3,
            clusters = decoded.clusters,
            hdr1 = decoded.hdr1,
            flip,
            max_vi = decoded.max_vi,
            vc = g.vertex_count,
            "native bvh: unpacked RAGE meshlet IB (first 4)"
        );
    }
    let entry = DecodedBuf {
        buffer: buf,
        va,
        size: alloc,
        used: frame,
        fingerprint: fp,
    };
    if let Some(old) = store.decoded_ib.insert(key, entry) {
        host.keep(&old.buffer);
        store.retired.push((frame, old.buffer));
        sub_decoded_bytes(old.size);
    }
    Some(va)
}

fn get_or_decode_vb(
    host: &crate::host::HostList,
    store: &mut Store,
    dest: u64,
    g: &Triangles,
    stride: u64,
    frame: u64,
) -> Option<u64> {
    let fp = rage::read_vb_fingerprint(g.vertex_buffer)?;
    let key = (g.vertex_buffer, g.vertex_count, stride);
    if let Some(entry) = store.decoded_vb.get_mut(&key)
        && entry.fingerprint == fp
    {
        entry.used = frame;
        host.keep(&entry.buffer);
        DECODED_HIT.fetch_add(1, Ordering::Relaxed);
        return Some(entry.va);
    }
    let decoded = rage::decode_vb_from_title(g.vertex_buffer, g.vertex_count, stride)?;
    let (buf, va, alloc) = upload_decoded(&decoded.bytes)?;
    host.keep(&buf);
    DECODED_VB.fetch_add(1, Ordering::Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::info!(
            dest = format_args!("{dest:#x}"),
            vc = g.vertex_count,
            bias = ?decoded.header.bias,
            scale = ?decoded.header.scale,
            swizzle = decoded.header.swizzle,
            min_xyz = ?decoded.min_xyz,
            max_xyz = ?decoded.max_xyz,
            "native bvh: decoded RAGE quantized VB (first 4)"
        );
    }
    let entry = DecodedBuf {
        buffer: buf,
        va,
        size: alloc,
        used: frame,
        fingerprint: fp,
    };
    if let Some(old) = store.decoded_vb.insert(key, entry) {
        host.keep(&old.buffer);
        store.retired.push((frame, old.buffer));
        sub_decoded_bytes(old.size);
    }
    Some(va)
}

/// Builds `builds` into the host list behind the title list `list` (works with
/// both direct recording and `VICTORY_THIN=1` parallel command lists).
pub fn build(list: *const Object, builds: &[Build]) {
    if !on() || builds.is_empty() {
        return;
    }
    let Some(host_gpu) = crate::host::host() else {
        return;
    };
    if host_gpu.device.cast::<ID3D12Device5>().is_err() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("native bvh: the host device has no DXR (ID3D12Device5)"));
        return;
    }
    let host_tier = tier(&host_gpu.device);
    if host_tier < 10 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("native bvh: the host device has no ray tracing"));
        return;
    }
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(count = builds.len(), "native bvh: first build batch queued on host list");
    });
    let builds = builds.to_vec();
    let tier_1_1 = host_tier >= 11;
    crate::list::external(
        list,
        Box::new(move |host| {
            let Some(host_gpu) = crate::host::host() else {
                return false;
            };
            let device = &host_gpu.device;
            let Ok(device5) = device.cast::<ID3D12Device5>() else {
                return false;
            };
            let Ok(l4) = host.list.cast::<ID3D12GraphicsCommandList4>() else {
                return false;
            };
            let mut store_guard = STORE.lock().unwrap_or_else(|e| e.into_inner());
            let store = store_guard.get_or_insert_with(|| Store {
                by_title: HashMap::new(),
                scratch: None,
                latest_tlas: None,
                retired: Vec::new(),
                decoded_vb: HashMap::new(),
                decoded_ib: HashMap::new(),
            });
            // Once a frame: let go of structures the title stopped using.
            let frame = crate::frame::current();
            static SWEPT: AtomicU64 = AtomicU64::new(u64::MAX);
            if SWEPT.swap(frame, Ordering::Relaxed) != frame {
                let retired = &mut store.retired;
                store.by_title.retain(|_, st| {
                    let keep = frame.saturating_sub(st.used) < IDLE_FRAMES;
                    if !keep {
                        host.keep(&st.buffer);
                        retired.push((frame, st.buffer.clone()));
                        sub_bytes(st.size);
                        FREED.fetch_add(1, Ordering::Relaxed);
                    }
                    keep
                });
                store.decoded_vb.retain(|_, d| {
                    let keep = frame.saturating_sub(d.used) < IDLE_FRAMES;
                    if !keep {
                        host.keep(&d.buffer);
                        retired.push((frame, d.buffer.clone()));
                        sub_decoded_bytes(d.size);
                    }
                    keep
                });
                store.decoded_ib.retain(|_, d| {
                    let keep = frame.saturating_sub(d.used) < IDLE_FRAMES;
                    if !keep {
                        host.keep(&d.buffer);
                        retired.push((frame, d.buffer.clone()));
                        sub_decoded_bytes(d.size);
                    }
                    keep
                });
                retired.retain(|(at, _)| retire_keep(*at, frame));
            }
            let mut batch = batch::on().then(batch::Batch::default);
            // Flush prior compute UAV writes (skinning, hair VB/IB, transforms) before BVH reads.
            barrier_all(&l4);
            for b in &builds {
                build_one(
                    device,
                    &device5,
                    &l4,
                    host,
                    store,
                    b,
                    tier_1_1,
                    batch.as_mut(),
                );
            }
            if batch.as_ref().is_some_and(batch::Batch::pending) {
                barrier_all(&l4);
            }
            let kept = store.by_title.len();
            drop(store_guard);
            summary(kept);
            false
        }),
    );
}

#[allow(clippy::too_many_arguments)]
fn build_one(
    device: &ID3D12Device,
    device5: &ID3D12Device5,
    l4: &ID3D12GraphicsCommandList4,
    host: &crate::host::HostList,
    store: &mut Store,
    b: &Build,
    tier_1_1: bool,
    mut batch: Option<&mut batch::Batch>,
) {
    let frame = crate::frame::current();
    let (title_flags, source_title, shape) = match b {
        Build::Bottom {
            dest,
            source,
            flags: f,
            geometries,
        } => (
            *f,
            if *source == 0 { *dest } else { *source },
            refit::bottom_shape(*f, geometries),
        ),
        Build::Top {
            dest,
            source,
            flags: f,
            count,
            ..
        } => (
            *f,
            if *source == 0 { *dest } else { *source },
            refit::top_shape(*f, *count),
        ),
    };
    let update = refit::asked(title_flags);
    if update {
        UPDATES_ASKED.fetch_add(1, Ordering::Relaxed);
    }
    let refit = update && refit::on() && refit_planned(store, b, source_title, shape, frame);
    // A bottom level built from the same inputs, not one that moves: kept.
    let mut sig = 0;
    if let Build::Bottom {
        dest,
        flags: f,
        geometries,
        ..
    } = b
    {
        sig = signature(*f, geometries);
        let moves = f & refit::ALLOW_UPDATE != 0;
        if let Some(st) = store.by_title.get_mut(dest)
            && st.sig == sig
            && !moves
            && !(update && refit::on())
        {
            st.used = frame;
            REUSED.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    // The inputs, with host addresses.
    let mut geometry = Vec::new();
    let mut instance_upload: Option<ID3D12Resource> = None;
    let (dest, inputs) = match b {
        Build::Bottom {
            dest,
            flags: f,
            geometries,
            ..
        } => {
            let active: Vec<&Triangles> = geometries
                .iter()
                .filter(|g| g.vertex_count > 0 && (g.index_buffer == 0 || g.index_count > 0))
                .collect();
            if active.is_empty() || !active.iter().all(|g| geometry_ok(g, tier_1_1)) {
                static REFUSED_LOG: AtomicU64 = AtomicU64::new(0);
                if let Some(bad) = active.iter().find(|g| !geometry_ok(g, tier_1_1))
                    && REFUSED_LOG.fetch_add(1, Ordering::Relaxed) < 8
                {
                    tracing::info!(
                        dest = format_args!("{dest:#x}"),
                        geom = ?bad,
                        "native bvh: refused geometry (first 8)"
                    );
                } else if active.is_empty() && REFUSED_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(
                        dest = format_args!("{dest:#x}"),
                        raw_count = geometries.len(),
                        "native bvh: refused geometry (all empty, first 8)"
                    );
                }
                REFUSED.fetch_add(1, Ordering::Relaxed);
                SKIP_GEOM.fetch_add(1, Ordering::Relaxed);
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            audit_blas(*dest, *f, &active);
            let tris = total_triangles(&active);
            let fast_trace_ok = tris <= refit::fast_trace_max_tris();
            if !fast_trace_ok && (*f & refit::ALLOW_UPDATE == 0) && !refit::asked(*f) {
                let n = FAST_TRACE_CAPPED.fetch_add(1, Ordering::Relaxed);
                static CAPPED_LOG: AtomicU64 = AtomicU64::new(0);
                if CAPPED_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(
                        dest = format_args!("{dest:#x}"),
                        tris,
                        descs = active.len(),
                        capped_total = n + 1,
                        "native bvh: static BLAS kept on PREFER_FAST_BUILD above triangle cap (first 8)"
                    );
                }
            }
            for g in active {
                let stride = rage::actual_stride(g.stride);
                let flip = rage::flip_winding(g.stride);
                let (ib, ib_fmt) = if g.index_buffer == 0 {
                    (0u64, 0i32)
                } else if g.index_format == rage::RAGE_MESHLET_IB_FORMAT {
                    let Some(va) = get_or_decode_ib(host, store, *dest, g, flip, frame) else {
                        static FAIL_IB_LOG: AtomicU64 = AtomicU64::new(0);
                        if FAIL_IB_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::info!(
                                dest = format_args!("{dest:#x}"),
                                ib = format_args!("{:#x}", g.index_buffer),
                                ic = g.index_count,
                                vc = g.vertex_count,
                                flip,
                                "native bvh: failed to unpack RAGE meshlet IB (first 8)"
                            );
                        }
                        SKIP_DECODE.fetch_add(1, Ordering::Relaxed);
                        SKIPPED.fetch_add(1, Ordering::Relaxed);
                        return;
                    };
                    (va, 57i32)
                } else {
                    let ib_len = u64::from(g.index_count) * index_size(g.index_format);
                    let Some(va) = host_address(host, g.index_buffer, ib_len) else {
                        SKIP_HOST_ADDR.fetch_add(1, Ordering::Relaxed);
                        SKIPPED.fetch_add(1, Ordering::Relaxed);
                        return;
                    };
                    (va, remap_index_format(g.index_format) as i32)
                };
                let (vb, vb_fmt, vb_stride) = if g.vertex_format == rage::RAGE_QUANTIZED_VB_FORMAT {
                    let Some(va) = get_or_decode_vb(host, store, *dest, g, stride, frame) else {
                        static FAIL_VB_LOG: AtomicU64 = AtomicU64::new(0);
                        if FAIL_VB_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::info!(
                                dest = format_args!("{dest:#x}"),
                                vb = format_args!("{:#x}", g.vertex_buffer),
                                vc = g.vertex_count,
                                stride,
                                "native bvh: failed to decode RAGE quantized VB (first 8)"
                            );
                        }
                        SKIP_DECODE.fetch_add(1, Ordering::Relaxed);
                        SKIPPED.fetch_add(1, Ordering::Relaxed);
                        return;
                    };
                    (va, 6i32, 12u64)
                } else {
                    let vb_len = u64::from(g.vertex_count) * stride;
                    let Some(va) = host_address(host, g.vertex_buffer, vb_len) else {
                        SKIP_HOST_ADDR.fetch_add(1, Ordering::Relaxed);
                        SKIPPED.fetch_add(1, Ordering::Relaxed);
                        return;
                    };
                    (va, remap_vertex_format(g.vertex_format, stride) as i32, stride)
                };
                let Some(tr) = host_address(host, g.transform, 48) else {
                    SKIP_HOST_ADDR.fetch_add(1, Ordering::Relaxed);
                    SKIPPED.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                geometry.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: if g.opaque {
                        D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                    } else {
                        D3D12_RAYTRACING_GEOMETRY_FLAG_NONE
                    },
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: tr,
                            IndexFormat: DXGI_FORMAT(ib_fmt),
                            VertexFormat: DXGI_FORMAT(vb_fmt),
                            IndexCount: if ib == 0 { 0 } else { g.index_count },
                            VertexCount: g.vertex_count,
                            IndexBuffer: ib,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: vb,
                                StrideInBytes: vb_stride,
                            },
                        },
                    },
                });
            }
            (
                *dest,
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    Flags: flags(*f, refit, fast_trace_ok),
                    NumDescs: geometry.len() as u32,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                        pGeometryDescs: geometry.as_ptr(),
                    },
                },
            )
        }
        Build::Top {
            dest,
            flags: f,
            count,
            instances,
            ..
        } => {
            // The instances from title memory, each bottom level replaced by ours.
            let n = *count as usize;
            if n > 262_144 {
                SKIP_TOP_READ.fetch_add(1, Ordering::Relaxed);
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            let mut raw = vec![0u8; n * INSTANCE_SIZE];
            if n > 0 && !crate::host::read_into(*instances as *const u8, &mut raw) {
                SKIP_TOP_READ.fetch_add(1, Ordering::Relaxed);
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            audit_tlas(*dest, *count, *f, &raw);
            let missing = retarget_instances(&mut raw, |title| {
                store.by_title.get_mut(&title).map_or(0, |s| {
                    s.used = frame;
                    // SAFETY: a live buffer.
                    unsafe { s.buffer.GetGPUVirtualAddress() }
                })
            });
            MISSING_BLAS.fetch_add(missing, Ordering::Relaxed);
            let upload = crate::host::host()
                .and_then(|h| h.upload_buffer((n * INSTANCE_SIZE).max(INSTANCE_SIZE) as u64));
            let Some((upload, data)) = upload else {
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            };
            // SAFETY: the mapped upload buffer holds at least `raw`.
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), data, raw.len()) };
            // SAFETY: a live buffer.
            let va = unsafe { upload.GetGPUVirtualAddress() };
            instance_upload = Some(upload);
            (
                *dest,
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                    Flags: flags(*f, refit, false),
                    NumDescs: *count,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                        InstanceDescs: va,
                    },
                },
            )
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // Per D3D12 DXR spec, PrebuildInfo takes flags without PERFORM_UPDATE.
    let mut prebuild_inputs = inputs;
    prebuild_inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(
        prebuild_inputs.Flags.0 & !(refit::PERFORM_UPDATE as i32),
    );
    // SAFETY: inputs naming live host memory (or none).
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        SKIP_PREBUILD.fetch_add(1, Ordering::Relaxed);
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let result_size = info.ResultDataMaxSizeInBytes.next_multiple_of(256);
    let scratch_size = if refit {
        info.UpdateScratchDataSizeInBytes
    } else {
        info.ScratchDataSizeInBytes
    }
    .next_multiple_of(256)
    .max(256);
    let source_va = if refit {
        let Some(src) = store.by_title.get(&source_title) else {
            return;
        };
        host.keep(&src.buffer);
        // SAFETY: a live buffer.
        unsafe { src.buffer.GetGPUVirtualAddress() }
    } else {
        0
    };
    // The result buffer: kept for this title address, made bigger when needed.
    let fits = store
        .by_title
        .get(&dest)
        .is_some_and(|s| s.size >= result_size);
    if !fits {
        let Some(buf) = buffer(
            device,
            result_size,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        ) else {
            return;
        };
        BYTES.fetch_add(result_size, Ordering::Relaxed);
        let fresh = Structure {
            buffer: buf,
            size: result_size,
            sig,
            used: frame,
            top_built: false,
            built: false,
            updatable: false,
            shape: 0,
            init_frame: frame,
        };
        if let Some(old) = store.by_title.insert(dest, fresh) {
            // Keep on the building list and defer release for other in-flight lists.
            host.keep(&old.buffer);
            store.retired.push((frame, old.buffer));
            sub_bytes(old.size);
        }
    } else if let Some(st) = store.by_title.get_mut(&dest) {
        st.sig = sig;
        st.used = frame;
    }
    let Some(dest_va) = store
        .by_title
        .get(&dest)
        // SAFETY: live buffer just inserted or kept in store.
        .map(|s| unsafe { s.buffer.GetGPUVirtualAddress() })
    else {
        return;
    };
    const LARGE_BUILD_SCRATCH: u64 = 256 << 10;
    let large_build = scratch_size >= LARGE_BUILD_SCRATCH;
    let top = matches!(b, Build::Top { .. });
    let mut scratch_at = 0;
    let mut scratch_want = scratch_size;
    if let Some(batch) = batch.as_deref_mut() {
        let arena = store.scratch.as_ref().map_or(0, |s| s.size);
        let reads = if refit { source_va } else { 0 };
        if (large_build && batch.pending())
            || batch.must_flush(top, dest_va, reads, scratch_size, arena)
        {
            barrier_all(l4);
            batch.flushed();
        }
        scratch_want = scratch_size.max(batch::ARENA_MIN);
    }
    let scratch_fits = store
        .scratch
        .as_ref()
        .is_some_and(|s| s.size >= batch.as_ref().map_or(0, |b| b.used()) + scratch_size);
    if !scratch_fits {
        if let Some(batch) = batch.as_deref_mut()
            && batch.pending()
        {
            barrier_all(l4);
            batch.flushed();
        }
        let Some(buf) = buffer(device, scratch_want, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
            return;
        };
        let fresh = Structure {
            buffer: buf,
            size: scratch_want,
            sig: 0,
            used: frame,
            top_built: false,
            built: false,
            updatable: false,
            shape: 0,
            init_frame: 0,
        };
        if let Some(old) = store.scratch.replace(fresh) {
            host.keep(&old.buffer);
            store.retired.push((frame, old.buffer));
        }
    }
    let (Some(result), Some(scratch)) = (store.by_title.get(&dest), store.scratch.as_ref()) else {
        return;
    };
    if let Some(batch) = batch.as_deref_mut() {
        scratch_at = batch.take(top, dest_va, if refit { source_va } else { 0 }, scratch_size);
    }
    // SAFETY: live buffers.
    let desc = unsafe {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: dest_va,
            Inputs: inputs,
            SourceAccelerationStructureData: source_va,
            ScratchAccelerationStructureData: scratch.buffer.GetGPUVirtualAddress() + scratch_at,
        }
    };
    #[cfg(feature = "diagnostics")]
    host.note_bvh(|| {
        let kind = match (top, refit) {
            (false, false) => "bvh_build_bottom",
            (false, true) => "bvh_refit_bottom",
            (true, false) => "bvh_build_top",
            (true, true) => "bvh_refit_top",
        };
        let extra = match b {
            Build::Bottom { geometries, .. } => {
                let total_tris: u64 = geometries
                    .iter()
                    .filter(|g| g.vertex_count > 0 && (g.index_buffer == 0 || g.index_count > 0))
                    .map(|g| {
                        let c = if g.index_buffer == 0 {
                            g.vertex_count
                        } else {
                            g.index_count
                        };
                        u64::from(c / 3)
                    })
                    .sum();
                let first = geometries
                    .iter()
                    .find(|g| g.vertex_count > 0 && (g.index_buffer == 0 || g.index_count > 0))
                    .map_or_else(String::new, |g| {
                        format!(
                            " vf={} if={} vc={} ic={} stride={} opq={} tr={:#x} ib={:#x} vb={:#x}",
                            g.vertex_format,
                            g.index_format,
                            g.vertex_count,
                            g.index_count,
                            g.stride,
                            g.opaque,
                            g.transform,
                            g.index_buffer,
                            g.vertex_buffer
                        )
                    });
                format!(" tris={total_tris}{first}")
            }
            Build::Top { count, .. } => format!(" inst={count}"),
        };
        format!(
            "{kind} [native_rt {kind}] dest={dest:#x} src={source_title:#x} hdest={dest_va:#x} hsrc={source_va:#x} tf={title_flags:#x} hf={:#x} rsz={result_size} ssz={scratch_size} sat={scratch_at} descs={}{extra}",
            inputs.Flags.0,
            inputs.NumDescs
        )
    });
    // SAFETY: an open list; the description names live buffers.
    unsafe { l4.BuildRaytracingAccelerationStructure(&desc, None) };
    if batch.is_none() {
        // The shared scratch and this result are ready before the next build reads them.
        let barriers = [uav_barrier(&scratch.buffer), uav_barrier(&result.buffer)];
        // SAFETY: an open list.
        unsafe { l4.ResourceBarrier(&barriers) };
        BARRIERS.fetch_add(1, Ordering::Relaxed);
    } else if large_build
        && let Some(batch) = batch.as_deref_mut()
    {
        barrier_all(l4);
        batch.flushed();
    }
    host.keep(&result.buffer);
    host.keep(&scratch.buffer);
    if let Some(upload) = instance_upload {
        host.keep(&upload);
    }
    if let Some(st) = store.by_title.get_mut(&dest) {
        if !refit && (!st.built || st.shape != shape) {
            st.init_frame = frame;
        }
        st.built = true;
        st.updatable = refit::host_flags(title_flags, refit, false) & refit::ALLOW_UPDATE != 0;
        st.shape = shape;
    }
    match b {
        _ if refit => {
            if let (Build::Top { .. }, Some(st)) = (b, store.by_title.get_mut(&dest)) {
                st.top_built = true;
            }
            REFIT.fetch_add(1, Ordering::Relaxed);
        }
        Build::Bottom { .. } => {
            BUILT_BOTTOM.fetch_add(1, Ordering::Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(dest = format_args!("{dest:#x}"), result_size, "native bvh: first BLAS built");
            });
        }
        Build::Top { count, .. } => {
            if let Some(st) = store.by_title.get_mut(&dest) {
                st.top_built = true;
            }
            let n = u64::from(*count);
            if n > 0 {
                let prev_dest = LATEST_TLAS_DEST.load(Ordering::Relaxed);
                let prev_n = LATEST_TLAS_INSTANCES.load(Ordering::Relaxed);
                let prev_frame = LATEST_TLAS_FRAME.load(Ordering::Relaxed);
                if dest == prev_dest || n > prev_n || frame.saturating_sub(prev_frame) >= 4 {
                    LATEST_TLAS_DEST.store(dest, Ordering::Relaxed);
                    LATEST_TLAS_INSTANCES.store(n, Ordering::Relaxed);
                    LATEST_TLAS_FRAME.store(frame, Ordering::Relaxed);
                    LATEST_TLAS_VA.store(desc.DestAccelerationStructureData, Ordering::Release);
                    store.latest_tlas = store
                        .by_title
                        .get(&dest)
                        .map(|st| (desc.DestAccelerationStructureData, st.buffer.clone()));
                }
            }
            BUILT_TOP.fetch_add(1, Ordering::Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(dest = format_args!("{dest:#x}"), instances = n, va = format_args!("{:#x}", desc.DestAccelerationStructureData), "native bvh: first TLAS built");
            });
        }
    }
}

fn refit_planned(store: &Store, b: &Build, source_title: u64, shape: u64, frame: u64) -> bool {
    let dest = match b {
        Build::Bottom { dest, .. } | Build::Top { dest, .. } => *dest,
    };
    let source = store.by_title.get(&source_title).map(|s| refit::Source {
        updatable: s.updatable,
        shape: s.shape,
        size: s.size,
        built: s.built && frame >= s.init_frame.saturating_add(2),
    });
    let Err(why) = refit::plan(source, shape, source_title == dest) else {
        return true;
    };
    REFIT_REFUSED.fetch_add(1, Ordering::Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(
            reason = ?why,
            dest = format!("{dest:#x}"),
            source = format!("{source_title:#x}"),
            top = matches!(b, Build::Top { .. }),
            "native bvh refit: an update built from scratch (the first 8)"
        );
    }
    false
}

fn barrier_all(l4: &ID3D12GraphicsCommandList4) {
    let all = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list; a barrier naming no resource.
    unsafe { l4.ResourceBarrier(&[all]) };
    BARRIERS.fetch_add(1, Ordering::Relaxed);
}

fn uav_barrier(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            // SAFETY: a borrowed copy of the interface pointer, not released by the barrier.
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(r) },
            }),
        },
    }
}

/// Every 5 s: what was built since.
fn summary(kept: usize) {
    if kept >= 250 && !AUDIT_DONE.swap(true, std::sync::atomic::Ordering::AcqRel) {
        if let Some(audit) = AUDIT.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::info!(
                kept,
                groups = ?audit.groups,
                top3_blas = ?audit.top_blas,
                tlas = ?audit.tlas,
                "native bvh: one-time BLAS/TLAS geometry and flag audit"
            );
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
        return;
    }
    *last = Some(now);
    drop(last);
    tracing::info!(
        bottom = BUILT_BOTTOM.swap(0, Ordering::Relaxed),
        top = BUILT_TOP.swap(0, Ordering::Relaxed),
        skipped = SKIPPED.swap(0, Ordering::Relaxed),
        skip_geom = SKIP_GEOM.swap(0, Ordering::Relaxed),
        skip_addr = SKIP_HOST_ADDR.swap(0, Ordering::Relaxed),
        skip_top = SKIP_TOP_READ.swap(0, Ordering::Relaxed),
        skip_pre = SKIP_PREBUILD.swap(0, Ordering::Relaxed),
        skip_copy = SKIP_COPY.swap(0, Ordering::Relaxed),
        instances_without_ours = MISSING_BLAS.swap(0, Ordering::Relaxed),
        reused = REUSED.swap(0, Ordering::Relaxed),
        freed = FREED.swap(0, Ordering::Relaxed),
        aliased = ALIASED.swap(0, Ordering::Relaxed),
        refused = REFUSED.swap(0, Ordering::Relaxed),
        updates_asked = UPDATES_ASKED.swap(0, Ordering::Relaxed),
        refit = REFIT.swap(0, Ordering::Relaxed),
        refit_refused = REFIT_REFUSED.swap(0, Ordering::Relaxed),
        barriers = BARRIERS.swap(0, Ordering::Relaxed),
        fast_trace_capped = FAST_TRACE_CAPPED.swap(0, Ordering::Relaxed),
        decoded_vb = DECODED_VB.swap(0, Ordering::Relaxed),
        decoded_ib = DECODED_IB.swap(0, Ordering::Relaxed),
        decoded_hit = DECODED_HIT.swap(0, Ordering::Relaxed),
        skip_decode = SKIP_DECODE.swap(0, Ordering::Relaxed),
        decoded_mb = DECODED_BYTES.load(Ordering::Relaxed) >> 20,
        structures_kept = kept,
        mb_live = BYTES.load(Ordering::Relaxed) >> 20,
        main_tlas_instances = LATEST_TLAS_INSTANCES.load(Ordering::Relaxed),
        "native bvh: host structures built in the last 5 s"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(vb: u64) -> Triangles {
        Triangles {
            opaque: true,
            transform: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 3,
            vertex_count: 3,
            index_buffer: 0x100,
            vertex_buffer: vb,
            stride: 12,
        }
    }

    #[test]
    fn off_by_default() {
        assert!(std::env::var_os("VICTORY_NATIVE_BVH").is_none());
        assert!(!on());
        build(
            std::ptr::null(),
            &[Build::Top {
                dest: 1,
                source: 0,
                flags: 0,
                count: 0,
                instances: 0,
            }],
        );
        assert_eq!(BUILT_TOP.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn signature_follows_the_inputs() {
        let a = signature(0, &[tri(0x200)]);
        assert_eq!(a, signature(0, &[tri(0x200)]));
        assert_ne!(a, signature(0, &[tri(0x300)]));
        assert_ne!(a, signature(4, &[tri(0x200)]));
        assert_eq!(a & 1, 1);
    }

    #[test]
    fn only_formats_dxr_takes_are_built() {
        assert!(geometry_ok(&tri(0x200), false));
        let rgba8 = Triangles {
            vertex_format: 28,
            ..tri(0x200)
        };
        assert!(!geometry_ok(&rgba8, false));
        assert!(geometry_ok(&rgba8, true));
        assert!(!geometry_ok(
            &Triangles {
                vertex_format: 2,
                ..tri(0x200)
            },
            true
        ));
        assert!(!geometry_ok(
            &Triangles {
                index_format: 0,
                ..tri(0x200)
            },
            true
        ));
        assert!(!geometry_ok(
            &Triangles {
                index_count: 4,
                ..tri(0x200)
            },
            true
        ));
        let plain = Triangles {
            index_buffer: 0,
            index_format: 0,
            vertex_count: 6,
            ..tri(0x200)
        };
        assert!(geometry_ok(&plain, false));
        assert!(!geometry_ok(
            &Triangles {
                vertex_count: 7,
                ..plain
            },
            false
        ));
        assert!(!geometry_ok(
            &Triangles {
                stride: 0,
                ..tri(0x200)
            },
            false
        ));
        assert!(geometry_ok(
            &Triangles {
                vertex_format: 2,
                stride: 16,
                ..tri(0x200)
            },
            false
        ));
        assert_eq!(remap_vertex_format(2, 16), 6);
        assert!(!geometry_ok(
            &Triangles {
                vertex_format: 2,
                stride: 12,
                ..tri(0x200)
            },
            false
        ));
        assert!(geometry_ok(
            &Triangles {
                index_format: 53,
                ..tri(0x200)
            },
            false
        ));
        assert_eq!(remap_index_format(53), 57);
        assert!(geometry_ok(
            &Triangles {
                index_format: 39,
                ..tri(0x200)
            },
            false
        ));
        assert_eq!(remap_index_format(39), 42);
    }

    #[test]
    fn dxr_alignment_and_stride_rules_are_enforced() {
        assert!(geometry_ok(&tri(0x200), true));
        // Unaligned 16-bit and 32-bit index buffers are rejected.
        assert!(!geometry_ok(
            &Triangles {
                index_buffer: 0x101,
                ..tri(0x200)
            },
            true
        ));
        assert!(geometry_ok(
            &Triangles {
                index_buffer: 0x102,
                index_format: 57,
                ..tri(0x200)
            },
            true
        ));
        assert!(!geometry_ok(
            &Triangles {
                index_buffer: 0x102,
                index_format: 42,
                ..tri(0x200)
            },
            true
        ));
        // Zero or unaligned vertex buffer is rejected.
        assert!(!geometry_ok(&tri(0), true));
        assert!(!geometry_ok(&tri(0x202), true));
        // Stride smaller than vertex format minimum or misaligned to component is rejected.
        assert!(!geometry_ok(
            &Triangles {
                stride: 8,
                ..tri(0x200)
            },
            true
        ));
        assert!(!geometry_ok(
            &Triangles {
                stride: 14,
                ..tri(0x200)
            },
            true
        ));
        // Non-zero transform must be 16-byte aligned.
        assert!(!geometry_ok(
            &Triangles {
                transform: 0x108,
                ..tri(0x200)
            },
            true
        ));
        assert!(geometry_ok(
            &Triangles {
                transform: 0x110,
                ..tri(0x200)
            },
            true
        ));
    }

    #[test]
    fn refit_readiness_waits_two_frames() {
        let shape = refit::top_shape(0x1, 4);
        let not_ready = refit::Source {
            updatable: true,
            shape,
            size: 4096,
            built: false,
        };
        assert_eq!(
            refit::plan(Some(not_ready), shape, true),
            Err(refit::Refused::NotUpdatable)
        );
        let ready = refit::Source {
            built: true,
            ..not_ready
        };
        assert_eq!(refit::plan(Some(ready), shape, true), Ok(()));
    }

    #[test]
    fn clones_and_compactions_alias_their_source() {
        assert!(copy_keeps_rays(0));
        assert!(copy_keeps_rays(1));
        assert!(!copy_keeps_rays(2));
        assert!(!copy_keeps_rays(3));
        assert!(!copy_keeps_rays(4));
        copy(0x2000, 0x1000, 1);
        assert_eq!(ALIASED.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn instances_get_host_bottom_levels_or_are_masked_out() {
        let mut raw = vec![0u8; 2 * INSTANCE_SIZE];
        for (i, inst) in raw.chunks_exact_mut(INSTANCE_SIZE).enumerate() {
            inst[INSTANCE_MASK_AT..INSTANCE_MASK_AT + 4]
                .copy_from_slice(&0xff00_0007u32.to_le_bytes());
            // Scarlett TAPU4 flag (0x40) alongside valid PC flags (0x07) at byte 55.
            inst[INSTANCE_FLAGS_AT] = 0x47;
            inst[INSTANCE_BLAS_AT..].copy_from_slice(&(0x1000 * (i as u64 + 1)).to_le_bytes());
        }
        let missing = retarget_instances(&mut raw, |t| if t == 0x1000 { 0xdead_0000 } else { 0 });
        assert_eq!(missing, 1);
        let blas = |i: usize| {
            let at = i * INSTANCE_SIZE + INSTANCE_BLAS_AT;
            u64::from_le_bytes(raw[at..at + 8].try_into().unwrap())
        };
        let mask = |i: usize| {
            let at = i * INSTANCE_SIZE + INSTANCE_MASK_AT;
            u32::from_le_bytes(raw[at..at + 4].try_into().unwrap())
        };
        assert_eq!((blas(0), mask(0)), (0xdead_0000, 0xff00_0007));
        assert_eq!(raw[INSTANCE_FLAGS_AT], 0x07);
        assert_eq!((blas(1), mask(1)), (0, 0));
    }

    #[test]
    fn rage_stride_flip_bit_and_quant_header_check() {
        // Flip bit 0x8000 is allowed alongside valid 8-byte (vf=16) and 12-byte (vf=6) strides.
        assert!(geometry_ok(
            &Triangles {
                vertex_format: 16,
                index_format: 53,
                stride: 32776, // 0x8008
                ..tri(0x200)
            },
            true
        ));
        assert!(geometry_ok(
            &Triangles {
                vertex_format: 6,
                index_format: 53,
                stride: 32780, // 0x800c
                ..tri(0x200)
            },
            true
        ));
        // Upper stride bits beyond 16 bits are rejected.
        assert!(!geometry_ok(
            &Triangles {
                vertex_format: 16,
                index_format: 53,
                stride: 0x1_0008,
                ..tri(0x200)
            },
            true
        ));
        // Quantized vf=16 requires vb >= 32 for its 32-byte header prefix.
        assert!(!geometry_ok(
            &Triangles {
                vertex_format: 16,
                index_format: 53,
                stride: 8,
                ..tri(0x10)
            },
            true
        ));
        assert!(geometry_ok(
            &Triangles {
                vertex_format: 16,
                index_format: 53,
                stride: 8,
                ..tri(0x20)
            },
            true
        ));
    }

    /// End-to-end hardware DXR 1.1 smoke test: builds a 1-triangle BLAS + TLAS
    /// on the host GPU, compiles & dispatches `victory_shader::emit::ray_query_smoke_dxil()`
    /// against `SLOT_TLAS` (`t252`, space 1), and verifies the RTX hardware
    /// reports a committed triangle hit at `t = 2.0`, `geom = 0`, `prim = 0`.
    #[test]
    fn hardware_dxr_ray_query_hits_triangle() {
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

        // SAFETY: plain D3D12 hardware device discovery and command execution.
        unsafe {
            let Ok(factory): windows::core::Result<IDXGIFactory1> = CreateDXGIFactory1() else {
                return;
            };
            let mut device5: Option<ID3D12Device5> = None;
            for i in 0..8 {
                let Ok(adapter) = factory.EnumAdapters1(i) else {
                    break;
                };
                let mut dev: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
                    continue;
                }
                let Some(dev) = dev else { continue };
                let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
                if dev
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS5,
                        (&raw mut opts5).cast(),
                        size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
                    )
                    .is_ok()
                    && opts5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0
                    && let Ok(d5) = dev.cast::<ID3D12Device5>()
                {
                    device5 = Some(d5);
                    break;
                }
            }
            let Some(device5) = device5 else {
                eprintln!("skipping hardware DXR test: no DXR 1.1 adapter found");
                return;
            };
            let device: ID3D12Device = device5.cast().unwrap();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList4 = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();

            let make_buf = |heap_type: D3D12_HEAP_TYPE,
                            size: u64,
                            flags: D3D12_RESOURCE_FLAGS,
                            state: D3D12_RESOURCE_STATES|
             -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: heap_type,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size.max(256),
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };

            // 1. Triangle at z = 2.0 covering (0, 0)
            let verts: [f32; 9] = [-1.0, -1.0, 2.0, 1.0, -1.0, 2.0, 0.0, 1.0, 2.0];
            let vb = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            vb.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), p.cast(), 36);
            vb.Unmap(0, None);

            // 2. Build BLAS
            let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT(0),
                        VertexFormat: DXGI_FORMAT(6), // R32G32B32_FLOAT
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb.GetGPUVirtualAddress(),
                            StrideInBytes: 12,
                        },
                    },
                },
            };
            let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: &geom,
                },
            };
            let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info);
            let blas = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_info.ResultDataMaxSizeInBytes.next_multiple_of(256),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            let scratch = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                blas_info
                    .ScratchDataSizeInBytes
                    .max(65536)
                    .next_multiple_of(256),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: blas.GetGPUVirtualAddress(),
                    Inputs: blas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.ResourceBarrier(&[uav_barrier(&blas), uav_barrier(&scratch)]);

            // 3. Build TLAS with 1 identity instance
            let inst_buf = make_buf(
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut raw = [0u8; 64];
            // 3x4 identity row-major transform
            raw[0..4].copy_from_slice(&1.0f32.to_le_bytes());
            raw[20..24].copy_from_slice(&1.0f32.to_le_bytes());
            raw[40..44].copy_from_slice(&1.0f32.to_le_bytes());
            // InstanceID (24 bits) = 0, InstanceMask (8 bits) = 0xff
            raw[48..52].copy_from_slice(&(0xffu32 << 24).to_le_bytes());
            // AccelerationStructure VA
            raw[56..64].copy_from_slice(&blas.GetGPUVirtualAddress().to_le_bytes());
            inst_buf.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(raw.as_ptr(), p.cast(), 64);
            inst_buf.Unmap(0, None);

            let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: inst_buf.GetGPUVirtualAddress(),
                },
            };
            let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info);
            let tlas = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                tlas_info.ResultDataMaxSizeInBytes.next_multiple_of(256),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            );
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas.GetGPUVirtualAddress(),
                    Inputs: tlas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.ResourceBarrier(&[uav_barrier(&tlas)]);

            // 4. Root signature (param 0: root SRV t252 space1; param 1: root UAV u0 space1)
            let params = [
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(victory_shader::emit::SLOT_TLAS),
                            RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: 0,
                            RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        ..Default::default()
                    },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let rs_bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, rs_bytes).unwrap();

            // 5. Compile & sign DXIL with dxil.dll, create compute PSO
            let mut dxil = victory_shader::emit::ray_query_smoke_dxil();
            if let Ok(mut v) = victory_shader::emit::validator::Validator::load(
                victory_shader::emit::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut dxil).unwrap();
            }
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                })
                .unwrap();

            // 6. Dispatch (1, 1, 1) and read back [status, t_bits, geom, prim]
            let out_uav = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                256,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let readback = make_buf(
                D3D12_HEAP_TYPE_READBACK,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootShaderResourceView(0, tlas.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[crate::host::transition(
                &out_uav,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyResource(&readback, &out_uav);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ev =
                windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            windows::Win32::System::Threading::WaitForSingleObject(ev, 5000);
            let _ = windows::Win32::Foundation::CloseHandle(ev);

            readback.Map(0, None, Some(&mut p)).unwrap();
            let result = std::slice::from_raw_parts(p.cast::<u32>(), 4).to_vec();
            readback.Unmap(0, None);

            let status = result[0];
            let hit_t = f32::from_bits(result[1]);
            let geom_idx = result[2];
            let prim_idx = result[3];
            eprintln!(
                "RTX hardware DXR 1.1 RayQuery result: status={status} t={hit_t} geom={geom_idx} prim={prim_idx}"
            );
            assert_eq!(status, 1, "expected committed triangle hit (status=1)");
            assert!(
                (hit_t - 2.0).abs() < 1e-4,
                "expected hit distance t=2.0, got {hit_t}"
            );
            assert_eq!(geom_idx, 0);
            assert_eq!(prim_idx, 0);
        }
    }

    #[test]
    fn retired_buffers_stay_alive_for_retire_window() {
        assert!(retire_keep(10, 10));
        assert!(retire_keep(10, 10 + RETIRE_FRAMES - 1));
        assert!(!retire_keep(10, 10 + RETIRE_FRAMES));
        assert!(retire_keep(10, 5));
    }

    #[test]
    fn total_triangles_sums_indexed_and_non_indexed_geometries() {
        let a = tri(0x100);
        let mut b = tri(0x200);
        b.index_buffer = 0;
        b.index_count = 0;
        b.vertex_count = 12;
        assert_eq!(total_triangles(&[&a, &b]), 5);
    }
}
