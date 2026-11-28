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

/// Whether host DXR acceleration structures are built (`VICTORY_NATIVE_BVH=1` or `VICTORY_NATIVE_RAYS=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_NATIVE_BVH").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_NATIVE_RAYS").is_some_and(|v| v == "1")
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
        flags: u32,
        geometries: Vec<Triangles>,
    },
    Top {
        dest: u64,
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
}

/// Structures neither built nor named by a top level for this many frames
/// are let go (the title has reused or freed their memory).
const IDLE_FRAMES: u64 = 300;

/// The host structures by title address, and the shared scratch buffer.
struct Store {
    by_title: HashMap<u64, Structure>,
    scratch: Option<Structure>,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

/// Counts since the last summary: built bottom/top levels, skipped ones
/// (an input without a host copy, an unknown bottom level), reused, freed.
static BUILT_BOTTOM: AtomicU64 = AtomicU64::new(0);
static BUILT_TOP: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static MISSING_BLAS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static FREED: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_VA: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_DEST: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_INSTANCES: AtomicU64 = AtomicU64::new(0);
static LATEST_TLAS_FRAME: AtomicU64 = AtomicU64::new(0);

/// GPU virtual address of the primary (largest non-empty) host DXR 1.1 TLAS
/// for binding to `victory_shader::emit::SLOT_TLAS` at `t252`, space 1.
///
/// The title builds multiple TLASes per frame (main world + smaller partial/LOD
/// structures); pinning to the largest non-empty TLAS prevents tiny secondary
/// TLASes from hijacking `SLOT_TLAS` and flickering shadows on/off.
pub(crate) fn latest_tlas_va() -> Option<u64> {
    let va = LATEST_TLAS_VA.load(Ordering::Acquire);
    (va != 0).then_some(va)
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

fn index_size(format: u32) -> u64 {
    match format {
        57 => 2, // R16_UINT
        42 => 4, // R32_UINT
        _ => 0,
    }
}

/// Whether DXR takes `format` as a vertex position format (Tier 1.0 + Tier 1.1).
fn vertex_format_ok(format: u32, tier_1_1: bool) -> bool {
    match format {
        6 | 10 | 13 | 16 | 34 | 37 => true,
        11 | 24 | 28 | 31 | 35 | 49 | 51 => tier_1_1,
        _ => false,
    }
}

/// Whether a triangle geometry is valid for host DXR (prevents device hang/removal).
fn geometry_ok(g: &Triangles, tier_1_1: bool) -> bool {
    let indices_ok = if g.index_buffer == 0 {
        g.vertex_count > 0 && g.vertex_count % 3 == 0
    } else {
        index_size(g.index_format) != 0 && g.index_count > 0 && g.index_count % 3 == 0
    };
    indices_ok
        && vertex_format_ok(g.vertex_format, tier_1_1)
        && g.stride > 0
        && g.stride <= 4096
        && g.vertex_count <= (1 << 24)
        && g.index_count <= (1 << 25)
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

/// Aliases a cloned or compacted structure (`dest` -> host buffer of `source`).
pub fn copy(dest: u64, source: u64, mode: u32) {
    if !on() || mode > 1 || dest == source {
        return;
    }
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(store) = store.as_mut() else { return };
    let Some(src) = store.by_title.get(&source) else {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let alias = Structure {
        buffer: src.buffer.clone(),
        size: 0,
        sig: src.sig,
        used: crate::frame::current(),
    };
    store.by_title.insert(dest, alias);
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

/// The title's flags without an update (we build each time from scratch).
fn flags(title: u32) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS((title & 0x1f) as i32)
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
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(count = builds.len(), "native bvh: first build batch queued on host list");
    });
    let builds = builds.to_vec();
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
            let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
            let store = store.get_or_insert_with(|| Store {
                by_title: HashMap::new(),
                scratch: None,
            });
            // Once a frame: let go of structures the title stopped using.
            let frame = crate::frame::current();
            static SWEPT: AtomicU64 = AtomicU64::new(u64::MAX);
            if SWEPT.swap(frame, Ordering::Relaxed) != frame {
                store.by_title.retain(|_, st| {
                    let keep = frame.saturating_sub(st.used) < IDLE_FRAMES;
                    if !keep {
                        BYTES.fetch_sub(
                            st.size.min(BYTES.load(Ordering::Relaxed)),
                            Ordering::Relaxed,
                        );
                        FREED.fetch_add(1, Ordering::Relaxed);
                    }
                    keep
                });
            }
            for b in &builds {
                build_one(device, &device5, &l4, host, store, b);
            }
            summary();
            false
        }),
    );
}

fn build_one(
    device: &ID3D12Device,
    device5: &ID3D12Device5,
    l4: &ID3D12GraphicsCommandList4,
    host: &crate::host::HostList,
    store: &mut Store,
    b: &Build,
) {
    let frame = crate::frame::current();
    // A bottom level built from the same inputs, not one that moves: kept.
    let mut sig = 0;
    if let Build::Bottom {
        dest,
        flags: f,
        geometries,
    } = b
    {
        sig = signature(*f, geometries);
        let moves = f & 1 != 0; // ALLOW_UPDATE: its vertices change
        if let Some(st) = store.by_title.get_mut(dest)
            && st.sig == sig
            && !moves
        {
            st.used = frame;
            REUSED.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    // The inputs, with host addresses.
    let mut geometry = Vec::new();
    let mut instance_upload: Option<ID3D12Resource> = None;
    let tier_1_1 = tier(device) >= 11;
    let (dest, inputs) = match b {
        Build::Bottom {
            dest,
            flags: f,
            geometries,
        } => {
            if geometries.is_empty() {
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            for g in geometries {
                if !geometry_ok(g, tier_1_1) {
                    SKIPPED.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let ib_len = u64::from(g.index_count) * index_size(g.index_format);
                let vb_len = u64::from(g.vertex_count) * g.stride;
                let (Some(ib), Some(vb), Some(tr)) = (
                    if g.index_buffer == 0 {
                        Some(0)
                    } else {
                        host_address(host, g.index_buffer, ib_len)
                    },
                    host_address(host, g.vertex_buffer, vb_len),
                    host_address(host, g.transform, 48),
                ) else {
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
                            IndexFormat: DXGI_FORMAT(if ib == 0 {
                                0
                            } else {
                                g.index_format as i32
                            }),
                            VertexFormat: DXGI_FORMAT(g.vertex_format as i32),
                            IndexCount: if ib == 0 { 0 } else { g.index_count },
                            VertexCount: g.vertex_count,
                            IndexBuffer: ib,
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: vb,
                                StrideInBytes: g.stride,
                            },
                        },
                    },
                });
            }
            (
                *dest,
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    Flags: flags(*f),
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
        } => {
            // The instances from title memory, each bottom level replaced by ours.
            let n = *count as usize;
            if n > 262_144 {
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            let mut raw = vec![0u8; n * 64];
            if n > 0 && !crate::host::read_into(*instances as *const u8, &mut raw) {
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            for i in 0..n {
                let at = i * 64 + 56;
                let title = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap_or_default());
                let host_va = store.by_title.get_mut(&title).map_or(0, |s| {
                    s.used = frame;
                    // SAFETY: a live buffer.
                    unsafe { s.buffer.GetGPUVirtualAddress() }
                });
                if host_va == 0 {
                    MISSING_BLAS.fetch_add(1, Ordering::Relaxed);
                    // An instance with no structure: masked out.
                    raw[i * 64 + 48..i * 64 + 52].fill(0);
                }
                raw[at..at + 8].copy_from_slice(&host_va.to_le_bytes());
            }
            let upload = crate::host::host().and_then(|h| h.upload_buffer((n * 64).max(64) as u64));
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
                    Flags: flags(*f),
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
    // SAFETY: inputs naming live host memory (or none).
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let result_size = info.ResultDataMaxSizeInBytes.next_multiple_of(256);
    let scratch_size = info.ScratchDataSizeInBytes.next_multiple_of(256);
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
        if let Some(old) = store.by_title.insert(
            dest,
            Structure {
                buffer: buf,
                size: result_size,
                sig,
                used: frame,
            },
        ) {
            // The list may still read the old one: it holds it until done.
            host.keep(&old.buffer);
            BYTES.fetch_sub(
                old.size.min(BYTES.load(Ordering::Relaxed)),
                Ordering::Relaxed,
            );
        }
    }
    let scratch_fits = store
        .scratch
        .as_ref()
        .is_some_and(|s| s.size >= scratch_size);
    if !scratch_fits {
        let Some(buf) = buffer(device, scratch_size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
            return;
        };
        if let Some(old) = store.scratch.replace(Structure {
            buffer: buf,
            size: scratch_size,
            sig: 0,
            used: frame,
        }) {
            host.keep(&old.buffer);
        }
    }
    let (Some(result), Some(scratch)) = (store.by_title.get(&dest), store.scratch.as_ref()) else {
        return;
    };
    // SAFETY: live buffers.
    let desc = unsafe {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: result.buffer.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.buffer.GetGPUVirtualAddress(),
        }
    };
    // SAFETY: an open list; the description names live buffers.
    unsafe { l4.BuildRaytracingAccelerationStructure(&desc, None) };
    // The shared scratch and this result are ready before the next build reads them.
    let barriers = [uav_barrier(&scratch.buffer), uav_barrier(&result.buffer)];
    // SAFETY: an open list.
    unsafe { l4.ResourceBarrier(&barriers) };
    host.keep(&result.buffer);
    host.keep(&scratch.buffer);
    if let Some(upload) = instance_upload {
        host.keep(&upload);
    }
    match b {
        Build::Bottom { .. } => {
            if BUILT_BOTTOM.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::info!(dest = format_args!("{dest:#x}"), result_size, "native bvh: first BLAS built");
            }
        }
        Build::Top { count, .. } => {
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
                }
            }
            if BUILT_TOP.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::info!(dest = format_args!("{dest:#x}"), instances = n, va = format_args!("{:#x}", desc.DestAccelerationStructureData), "native bvh: first TLAS built");
            }
        }
    }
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
fn summary() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
        return;
    }
    *last = Some(now);
    let kept = STORE
        .lock()
        .ok()
        .and_then(|s| s.as_ref().map(|s| s.by_title.len()))
        .unwrap_or(0);
    tracing::info!(
        bottom = BUILT_BOTTOM.swap(0, Ordering::Relaxed),
        top = BUILT_TOP.swap(0, Ordering::Relaxed),
        skipped = SKIPPED.swap(0, Ordering::Relaxed),
        instances_without_ours = MISSING_BLAS.swap(0, Ordering::Relaxed),
        reused = REUSED.swap(0, Ordering::Relaxed),
        freed = FREED.swap(0, Ordering::Relaxed),
        structures_kept = kept,
        mb_live = BYTES.load(Ordering::Relaxed) >> 20,
        main_tlas_instances = LATEST_TLAS_INSTANCES.load(Ordering::Relaxed),
        "native bvh: host structures built in the last 5 s"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
