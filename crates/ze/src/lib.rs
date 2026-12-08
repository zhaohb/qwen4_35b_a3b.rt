//! Safe wrappers over the Level Zero C API. Every `unsafe` block of the engine lives in this crate.
//!
//! Lifetimes are kept simple on purpose: one `Gpu` owns the driver, device, context and the compute queue
//! for the life of the process, and every other object borrows it.

use std::ffi::{CStr, CString, c_void};
use std::fmt;
use std::ptr;

pub use ze_sys as sys;
use ze_sys::*;

#[derive(Debug, Clone)]
pub struct Error {
    pub call: &'static str,
    pub code: ze_result_t,
    pub detail: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed: 0x{:x}", self.call, self.code)?;
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        if self.code == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY as _ || self.code == ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY as _ {
            // on Windows an over-budget allocation fails here, at the first launch or copy that uses it
            write!(f, ": out of GPU memory (the allocations exceed the device's budget)")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn check(call: &'static str, r: ze_result_t) -> Result<()> {
    if r == ZE_RESULT_SUCCESS { Ok(()) } else { Err(Error { call, code: r, detail: String::new() }) }
}

macro_rules! ze {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        check(stringify!($f), unsafe { $f($($a),*) })
    };
}

/// Where a USM allocation lives. On the iGPU all three are the same DRAM; they differ in caching and
/// coherence, which P0 probe (2) measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemKind {
    Device,
    Host,
    Shared,
}

/// Static facts about the device, read once.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub device_id: u32,
    pub eu_count: u32,
    pub core_clock_mhz: u32,
    pub max_mem_alloc: u64,
    pub timer_ns_per_tick: f64,
    pub kernel_ts_valid_bits: u32,
    pub global_mem: u64,
}

pub struct Gpu {
    pub driver: ze_driver_handle_t,
    pub device: ze_device_handle_t,
    pub context: ze_context_handle_t,
    pub queue: ze_command_queue_handle_t,
    pub compute_ordinal: u32,
    pub info: DeviceInfo,
    /// Bytes of the live USM allocations made through this handle (the engine's GPU-visible memory).
    allocated: std::sync::atomic::AtomicU64,
    peak: std::sync::atomic::AtomicU64,
}

unsafe impl Send for Gpu {}

impl Gpu {
    /// Opens the first GPU driver and its first device, a context and one asynchronous compute queue.
    pub fn open() -> Result<Gpu> {
        let mut desc = ze_init_driver_type_desc_t {
            stype: ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC,
            pNext: ptr::null(),
            flags: ZE_INIT_DRIVER_TYPE_FLAG_GPU as _,
        };
        let mut n: u32 = 0;
        ze!(zeInitDrivers(&mut n, ptr::null_mut(), &mut desc))?;
        if n == 0 {
            return Err(Error { call: "zeInitDrivers", code: 0, detail: "no GPU driver".into() });
        }
        let mut drivers = vec![ptr::null_mut(); n as usize];
        ze!(zeInitDrivers(&mut n, drivers.as_mut_ptr(), &mut desc))?;
        let driver = drivers[0];

        let mut nd: u32 = 0;
        ze!(zeDeviceGet(driver, &mut nd, ptr::null_mut()))?;
        if nd == 0 {
            return Err(Error { call: "zeDeviceGet", code: 0, detail: "no device".into() });
        }
        let mut devices = vec![ptr::null_mut(); nd as usize];
        ze!(zeDeviceGet(driver, &mut nd, devices.as_mut_ptr()))?;
        let device = devices[0];

        let mut props = ze_device_properties_t { stype: ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, ..Default::default() };
        ze!(zeDeviceGetProperties(device, &mut props))?;
        let name = unsafe { CStr::from_ptr(props.name.as_ptr()) }.to_string_lossy().into_owned();
        let eu_count = props.numSlices * props.numSubslicesPerSlice * props.numEUsPerSubslice;

        let mut nm: u32 = 0;
        ze!(zeDeviceGetMemoryProperties(device, &mut nm, ptr::null_mut()))?;
        let mut mprops = vec![
            ze_device_memory_properties_t {
                stype: ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES,
                ..Default::default()
            };
            nm as usize
        ];
        ze!(zeDeviceGetMemoryProperties(device, &mut nm, mprops.as_mut_ptr()))?;
        let global_mem = mprops.iter().map(|m| m.totalSize).sum();

        let ctx_desc = ze_context_desc_t { stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC, ..Default::default() };
        let mut context = ptr::null_mut();
        ze!(zeContextCreate(driver, &ctx_desc, &mut context))?;

        let mut ng: u32 = 0;
        ze!(zeDeviceGetCommandQueueGroupProperties(device, &mut ng, ptr::null_mut()))?;
        let mut groups = vec![
            ze_command_queue_group_properties_t {
                stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
                ..Default::default()
            };
            ng as usize
        ];
        ze!(zeDeviceGetCommandQueueGroupProperties(device, &mut ng, groups.as_mut_ptr()))?;
        let compute_ordinal = groups
            .iter()
            .position(|g| g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE as u32 != 0)
            .ok_or(Error { call: "queue groups", code: 0, detail: "no compute group".into() })?
            as u32;

        let qd = ze_command_queue_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            ordinal: compute_ordinal,
            index: 0,
            mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
            ..Default::default()
        };
        let mut queue = ptr::null_mut();
        ze!(zeCommandQueueCreate(context, device, &qd, &mut queue))?;

        Ok(Gpu {
            driver,
            device,
            context,
            queue,
            compute_ordinal,
            allocated: Default::default(),
            peak: Default::default(),
            info: DeviceInfo {
                name,
                device_id: props.deviceId,
                eu_count,
                core_clock_mhz: props.coreClockRate,
                max_mem_alloc: props.maxMemAllocSize,
                timer_ns_per_tick: props.timerResolution as f64,
                kernel_ts_valid_bits: props.kernelTimestampValidBits,
                global_mem,
            },
        })
    }

    /// Allocates USM. Allocations above the device's default limit ask for relaxed limits.
    pub fn alloc(&self, kind: MemKind, size: usize, align: usize) -> Result<Buf<'_>> {
        let relaxed = ze_relaxed_allocation_limits_exp_desc_t {
            stype: ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC,
            pNext: ptr::null(),
            flags: ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE as _,
        };
        let big = size as u64 > 4 * (1u64 << 30) - 1;
        let pnext: *const c_void = if big { &relaxed as *const _ as *const c_void } else { ptr::null() };
        let dd = ze_device_mem_alloc_desc_t {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            pNext: pnext,
            flags: 0,
            ordinal: 0,
        };
        let hd = ze_host_mem_alloc_desc_t {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            pNext: if kind == MemKind::Host { pnext } else { ptr::null() },
            flags: 0,
        };
        let mut p: *mut c_void = ptr::null_mut();
        let r = unsafe {
            match kind {
                MemKind::Device => zeMemAllocDevice(self.context, &dd, size, align, self.device, &mut p),
                MemKind::Host => zeMemAllocHost(self.context, &hd, size, align, &mut p),
                MemKind::Shared => zeMemAllocShared(self.context, &dd, &hd, size, align, self.device, &mut p),
            }
        };
        check("zeMemAlloc", r).map_err(|mut e| {
            e.detail = format!("{kind:?} {size} bytes");
            e
        })?;
        let now = self.allocated.fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed) + size as u64;
        self.peak.fetch_max(now, std::sync::atomic::Ordering::Relaxed);
        Ok(Buf { gpu: self, ptr: p, size, kind })
    }

    /// Bytes of the live USM allocations made through this handle.
    pub fn allocated(&self) -> u64 {
        self.allocated.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The largest [`Gpu::allocated`] so far.
    pub fn peak_allocated(&self) -> u64 {
        self.peak.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn module(&self, binary: &[u8], name: &str) -> Result<Module<'_>> {
        let flags = CString::new("").unwrap();
        let desc = ze_module_desc_t {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            format: ZE_MODULE_FORMAT_NATIVE,
            inputSize: binary.len(),
            pInputModule: binary.as_ptr(),
            pBuildFlags: flags.as_ptr(),
            ..Default::default()
        };
        let mut m = ptr::null_mut();
        let mut log = ptr::null_mut();
        let r = unsafe { zeModuleCreate(self.context, self.device, &desc, &mut m, &mut log) };
        let text = build_log(log);
        check("zeModuleCreate", r).map_err(|mut e| {
            e.detail = format!("{name}: {text}");
            e
        })?;
        Ok(Module { gpu: self, handle: m })
    }

    pub fn list(&self, in_order: bool) -> Result<CmdList<'_>> {
        let desc = ze_command_list_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
            commandQueueGroupOrdinal: self.compute_ordinal,
            flags: if in_order { ZE_COMMAND_LIST_FLAG_IN_ORDER as _ } else { 0 },
            ..Default::default()
        };
        let mut h = ptr::null_mut();
        ze!(zeCommandListCreate(self.context, self.device, &desc, &mut h))?;
        Ok(CmdList { gpu: self, handle: h, immediate: false })
    }

    pub fn immediate_list(&self) -> Result<CmdList<'_>> {
        let qd = ze_command_queue_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            ordinal: self.compute_ordinal,
            index: 0,
            flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER as _,
            mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
            ..Default::default()
        };
        let mut h = ptr::null_mut();
        ze!(zeCommandListCreateImmediate(self.context, self.device, &qd, &mut h))?;
        Ok(CmdList { gpu: self, handle: h, immediate: true })
    }

    pub fn fence(&self) -> Result<Fence<'_>> {
        let desc = ze_fence_desc_t { stype: ZE_STRUCTURE_TYPE_FENCE_DESC, ..Default::default() };
        let mut h = ptr::null_mut();
        ze!(zeFenceCreate(self.queue, &desc, &mut h))?;
        Ok(Fence { _gpu: self, handle: h })
    }

    /// Submits a closed regular list to the compute queue, signalling `fence`.
    pub fn submit(&self, list: &CmdList<'_>, fence: &Fence<'_>) -> Result<()> {
        let mut h = list.handle;
        ze!(zeCommandQueueExecuteCommandLists(self.queue, 1, &mut h, fence.handle))
    }

    /// Event pool whose events are host-visible and carry kernel timestamps.
    pub fn event_pool(&self, count: u32, timestamps: bool) -> Result<EventPool<'_>> {
        let flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | if timestamps { ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP } else { 0 };
        let desc = ze_event_pool_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, flags: flags as _, count, ..Default::default() };
        let mut dev = self.device;
        let mut h = ptr::null_mut();
        ze!(zeEventPoolCreate(self.context, &desc, 1, &mut dev, &mut h))?;
        Ok(EventPool { gpu: self, handle: h, count })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            zeCommandQueueDestroy(self.queue);
            zeContextDestroy(self.context);
        }
    }
}

fn build_log(log: ze_module_build_log_handle_t) -> String {
    if log.is_null() {
        return String::new();
    }
    let mut n: usize = 0;
    unsafe { zeModuleBuildLogGetString(log, &mut n, ptr::null_mut()) };
    let mut buf = vec![0u8; n.max(1)];
    unsafe {
        zeModuleBuildLogGetString(log, &mut n, buf.as_mut_ptr() as *mut _);
        zeModuleBuildLogDestroy(log);
    }
    String::from_utf8_lossy(&buf).trim_end_matches('\0').trim().to_string()
}

/// A USM allocation, freed on drop.
pub struct Buf<'g> {
    gpu: &'g Gpu,
    pub ptr: *mut c_void,
    pub size: usize,
    pub kind: MemKind,
}

impl Buf<'_> {
    /// Host view of host/shared memory. Device memory is not host-accessible.
    pub fn as_slice_mut<T: Copy>(&mut self) -> &mut [T] {
        assert!(self.kind != MemKind::Device, "device memory has no host view");
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.size / std::mem::size_of::<T>()) }
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        assert!(self.kind != MemKind::Device, "device memory has no host view");
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.size / std::mem::size_of::<T>()) }
    }
}

impl Drop for Buf<'_> {
    fn drop(&mut self) {
        self.gpu.allocated.fetch_sub(self.size as u64, std::sync::atomic::Ordering::Relaxed);
        unsafe { zeMemFree(self.gpu.context, self.ptr) };
    }
}

pub struct Module<'g> {
    gpu: &'g Gpu,
    handle: ze_module_handle_t,
}

impl<'g> Module<'g> {
    pub fn kernel(&self, name: &str) -> Result<Kernel<'g>> {
        let cname = CString::new(name).unwrap();
        let desc = ze_kernel_desc_t { stype: ZE_STRUCTURE_TYPE_KERNEL_DESC, pKernelName: cname.as_ptr(), ..Default::default() };
        let mut h = ptr::null_mut();
        check("zeKernelCreate", unsafe { zeKernelCreate(self.handle, &desc, &mut h) }).map_err(|mut e| {
            e.detail = name.to_string();
            e
        })?;
        Ok(Kernel { _gpu: self.gpu, handle: h, name: name.to_string() })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { zeModuleDestroy(self.handle) };
    }
}

/// A kernel argument: a device pointer or a plain value, copied into the kernel when set.
#[derive(Clone, Copy)]
pub enum Arg {
    Ptr(*const c_void),
    U32(u32),
    U64(u64),
    I32(i32),
    F32(f32),
}

impl From<&Buf<'_>> for Arg {
    fn from(b: &Buf<'_>) -> Arg {
        Arg::Ptr(b.ptr)
    }
}

pub struct Kernel<'g> {
    _gpu: &'g Gpu,
    pub handle: ze_kernel_handle_t,
    pub name: String,
}

impl Kernel<'_> {
    pub fn set_group_size(&self, x: u32, y: u32, z: u32) -> Result<()> {
        ze!(zeKernelSetGroupSize(self.handle, x, y, z))
    }

    /// Lets the kernel reach host / device / shared USM through pointers it loads (not passed as arguments), so the
    /// driver keeps those allocations resident for it (needed on Windows: an indirectly read host allocation over
    /// 4 GiB faulted without it).
    pub fn set_indirect_access(&self) -> Result<()> {
        let f = ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST as u32 | ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE as u32 | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED as u32;
        ze!(zeKernelSetIndirectAccess(self.handle, f as _))
    }

    pub fn set_args(&self, args: &[Arg]) -> Result<()> {
        for (i, a) in args.iter().enumerate() {
            let i = i as u32;
            let r = unsafe {
                match a {
                    Arg::Ptr(p) => zeKernelSetArgumentValue(self.handle, i, 8, p as *const _ as *const c_void),
                    Arg::U32(v) => zeKernelSetArgumentValue(self.handle, i, 4, v as *const _ as *const c_void),
                    Arg::U64(v) => zeKernelSetArgumentValue(self.handle, i, 8, v as *const _ as *const c_void),
                    Arg::I32(v) => zeKernelSetArgumentValue(self.handle, i, 4, v as *const _ as *const c_void),
                    Arg::F32(v) => zeKernelSetArgumentValue(self.handle, i, 4, v as *const _ as *const c_void),
                }
            };
            check("zeKernelSetArgumentValue", r).map_err(|mut e| {
                e.detail = format!("{} arg {i}", self.name);
                e
            })?;
        }
        Ok(())
    }
}

impl Drop for Kernel<'_> {
    fn drop(&mut self) {
        unsafe { zeKernelDestroy(self.handle) };
    }
}

pub struct EventPool<'g> {
    gpu: &'g Gpu,
    handle: ze_event_pool_handle_t,
    pub count: u32,
}

impl<'g> EventPool<'g> {
    /// Creates event `index`; host scope on signal and wait so the host can read it.
    pub fn event(&self, index: u32) -> Result<Event<'g>> {
        let desc = ze_event_desc_t {
            stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
            index,
            signal: ZE_EVENT_SCOPE_FLAG_HOST as _,
            wait: ZE_EVENT_SCOPE_FLAG_HOST as _,
            ..Default::default()
        };
        let mut h = ptr::null_mut();
        ze!(zeEventCreate(self.handle, &desc, &mut h))?;
        Ok(Event { gpu: self.gpu, handle: h })
    }
}

impl Drop for EventPool<'_> {
    fn drop(&mut self) {
        unsafe { zeEventPoolDestroy(self.handle) };
    }
}

pub struct Event<'g> {
    gpu: &'g Gpu,
    pub handle: ze_event_handle_t,
}

impl Event<'_> {
    pub fn host_signal(&self) -> Result<()> {
        ze!(zeEventHostSignal(self.handle))
    }
    pub fn host_reset(&self) -> Result<()> {
        ze!(zeEventHostReset(self.handle))
    }
    pub fn host_sync(&self, timeout_ns: u64) -> Result<()> {
        ze!(zeEventHostSynchronize(self.handle, timeout_ns))
    }
    pub fn is_signalled(&self) -> bool {
        unsafe { zeEventQueryStatus(self.handle) == ZE_RESULT_SUCCESS }
    }
    /// Kernel execution time of the launch that signalled this event, in nanoseconds.
    pub fn kernel_ns(&self) -> Result<f64> {
        let mut ts = ze_kernel_timestamp_result_t::default();
        ze!(zeEventQueryKernelTimestamp(self.handle, &mut ts))?;
        let bits = self.gpu.info.kernel_ts_valid_bits;
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let ticks = ts.global.kernelEnd.wrapping_sub(ts.global.kernelStart) & mask;
        Ok(ticks as f64 * self.gpu.info.timer_ns_per_tick)
    }
    /// (start, end) of the signalling launch in device ticks, masked to the valid bits.
    pub fn kernel_ticks(&self) -> Result<(u64, u64)> {
        let mut ts = ze_kernel_timestamp_result_t::default();
        ze!(zeEventQueryKernelTimestamp(self.handle, &mut ts))?;
        Ok((ts.global.kernelStart, ts.global.kernelEnd))
    }
}

impl Drop for Event<'_> {
    fn drop(&mut self) {
        unsafe { zeEventDestroy(self.handle) };
    }
}

pub struct Fence<'g> {
    _gpu: &'g Gpu,
    handle: ze_fence_handle_t,
}

impl Fence<'_> {
    /// Waits for the submitted list, at most Q4_FENCE_TIMEOUT_S seconds (default 60): a GPU step that never ends
    /// (a hung kernel) becomes an error instead of a hang.
    pub fn wait(&self) -> Result<()> {
        static T: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let s = *T.get_or_init(|| std::env::var("Q4_FENCE_TIMEOUT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(60));
        let r = unsafe { zeFenceHostSynchronize(self.handle, s.saturating_mul(1_000_000_000)) };
        if r == ZE_RESULT_NOT_READY {
            return check("zeFenceHostSynchronize (GPU step still running after the fence timeout)", r);
        }
        check("zeFenceHostSynchronize", r)
    }
    /// Busy-polls the fence instead of blocking in the driver.
    pub fn spin(&self) -> Result<()> {
        loop {
            let r = unsafe { zeFenceQueryStatus(self.handle) };
            if r == ZE_RESULT_SUCCESS {
                return Ok(());
            }
            if r != ZE_RESULT_NOT_READY {
                return check("zeFenceQueryStatus", r);
            }
            std::hint::spin_loop();
        }
    }
    pub fn reset(&self) -> Result<()> {
        ze!(zeFenceReset(self.handle))
    }
}

impl Drop for Fence<'_> {
    fn drop(&mut self) {
        unsafe { zeFenceDestroy(self.handle) };
    }
}

pub struct CmdList<'g> {
    gpu: &'g Gpu,
    pub handle: ze_command_list_handle_t,
    pub immediate: bool,
}

fn raw_events(waits: &[&Event<'_>]) -> Vec<ze_event_handle_t> {
    waits.iter().map(|e| e.handle).collect()
}

impl CmdList<'_> {
    pub fn launch(&self, k: &Kernel<'_>, groups: [u32; 3], signal: Option<&Event<'_>>, waits: &[&Event<'_>]) -> Result<()> {
        let gc = ze_group_count_t { groupCountX: groups[0], groupCountY: groups[1], groupCountZ: groups[2] };
        let mut w = raw_events(waits);
        let s = signal.map_or(ptr::null_mut(), |e| e.handle);
        check("zeCommandListAppendLaunchKernel", unsafe {
            zeCommandListAppendLaunchKernel(self.handle, k.handle, &gc, s, w.len() as u32, if w.is_empty() { ptr::null_mut() } else { w.as_mut_ptr() })
        })
        .map_err(|mut e| {
            e.detail = k.name.clone();
            e
        })
    }

    pub fn copy(&self, dst: *mut c_void, src: *const c_void, size: usize, signal: Option<&Event<'_>>, waits: &[&Event<'_>]) -> Result<()> {
        let mut w = raw_events(waits);
        let s = signal.map_or(ptr::null_mut(), |e| e.handle);
        ze!(zeCommandListAppendMemoryCopy(self.handle, dst, src, size, s, w.len() as u32, if w.is_empty() { ptr::null_mut() } else { w.as_mut_ptr() }))
    }

    /// Fills `size` bytes at `dst` with a repeated 4-byte pattern.
    pub fn fill(&self, dst: *mut c_void, pattern: u32, size: usize) -> Result<()> {
        let p = pattern;
        ze!(zeCommandListAppendMemoryFill(self.handle, dst, &p as *const u32 as *const c_void, 4, size, ptr::null_mut(), 0, ptr::null_mut()))
    }

    pub fn barrier(&self, signal: Option<&Event<'_>>, waits: &[&Event<'_>]) -> Result<()> {
        let mut w = raw_events(waits);
        let s = signal.map_or(ptr::null_mut(), |e| e.handle);
        ze!(zeCommandListAppendBarrier(self.handle, s, w.len() as u32, if w.is_empty() { ptr::null_mut() } else { w.as_mut_ptr() }))
    }

    pub fn wait_events(&self, waits: &[&Event<'_>]) -> Result<()> {
        let mut w = raw_events(waits);
        ze!(zeCommandListAppendWaitOnEvents(self.handle, w.len() as u32, w.as_mut_ptr()))
    }

    pub fn signal(&self, e: &Event<'_>) -> Result<()> {
        ze!(zeCommandListAppendSignalEvent(self.handle, e.handle))
    }

    pub fn reset_event(&self, e: &Event<'_>) -> Result<()> {
        ze!(zeCommandListAppendEventReset(self.handle, e.handle))
    }

    /// Writes the device's global timestamp (ticks) into `dst` (host-visible u64).
    pub fn timestamp(&self, dst: *mut u64) -> Result<()> {
        ze!(zeCommandListAppendWriteGlobalTimestamp(self.handle, dst, ptr::null_mut(), 0, ptr::null_mut()))
    }

    pub fn close(&self) -> Result<()> {
        ze!(zeCommandListClose(self.handle))
    }

    pub fn reset(&self) -> Result<()> {
        ze!(zeCommandListReset(self.handle))
    }

    /// Waits until an immediate list has finished everything appended so far.
    pub fn host_sync(&self) -> Result<()> {
        assert!(self.immediate);
        ze!(zeCommandListHostSynchronize(self.handle, u64::MAX))
    }

    /// As host_sync with a timeout: false if the list has not finished within `timeout_ns`.
    pub fn host_sync_timeout(&self, timeout_ns: u64) -> Result<bool> {
        assert!(self.immediate);
        let r = unsafe { zeCommandListHostSynchronize(self.handle, timeout_ns) };
        if r == ZE_RESULT_NOT_READY {
            return Ok(false);
        }
        check("zeCommandListHostSynchronize", r).map(|_| true)
    }

    pub fn gpu(&self) -> &Gpu {
        self.gpu
    }
}

impl Drop for CmdList<'_> {
    fn drop(&mut self) {
        unsafe { zeCommandListDestroy(self.handle) };
    }
}
