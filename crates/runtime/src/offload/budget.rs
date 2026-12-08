//! The GPU memory budget the OS grants this process: on Windows DXGI's QueryVideoMemoryInfo (Budget
//! and the process's CurrentUsage of the Intel adapter's local segment, which on an iGPU is the shared memory the GPU
//! may use; it moves with the other processes' use). Elsewhere none: the caller falls back to the device size.

/// (budget, current usage of this process) in bytes.
pub fn query() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        dxgi::query()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
mod dxgi {
    use std::ffi::c_void;

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);

    const IID_FACTORY1: Guid = Guid(0x770aae78, 0xf26f, 0x4dba, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87]);
    const IID_ADAPTER3: Guid = Guid(0x645967a4, 0x1392, 0x4310, [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd]);

    #[repr(C)]
    struct AdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        luid: (u32, i32),
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MemInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[link(name = "dxgi")]
    unsafe extern "system" {
        fn CreateDXGIFactory1(riid: *const Guid, factory: *mut *mut c_void) -> i32;
    }

    /// Slot `i` of a COM object's vtable.
    unsafe fn slot(obj: *mut c_void, i: usize) -> *const c_void {
        unsafe { *(*(obj as *const *const *const c_void)).add(i) }
    }

    unsafe fn release(obj: *mut c_void) {
        let f: extern "system" fn(*mut c_void) -> u32 = unsafe { std::mem::transmute(slot(obj, 2)) };
        f(obj);
    }

    pub fn query() -> Option<(u64, u64)> {
        unsafe {
            let mut factory = std::ptr::null_mut();
            if CreateDXGIFactory1(&IID_FACTORY1, &mut factory) < 0 {
                return None;
            }
            // IDXGIFactory1::EnumAdapters1 (IUnknown 3 + IDXGIObject 4 + IDXGIFactory 5)
            let enum1: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 = std::mem::transmute(slot(factory, 12));
            let mut found = None;
            for i in 0.. {
                let mut adapter = std::ptr::null_mut();
                if enum1(factory, i, &mut adapter) < 0 {
                    break;
                }
                // IDXGIAdapter1::GetDesc1 (3 + 4 + IDXGIAdapter 3)
                let desc1: extern "system" fn(*mut c_void, *mut AdapterDesc1) -> i32 = std::mem::transmute(slot(adapter, 10));
                let mut d: AdapterDesc1 = std::mem::zeroed();
                let intel = desc1(adapter, &mut d) >= 0 && d.vendor_id == 0x8086 && d.flags & 2 == 0; // not software
                if intel {
                    let qi: extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 = std::mem::transmute(slot(adapter, 0));
                    let mut a3 = std::ptr::null_mut();
                    if qi(adapter, &IID_ADAPTER3, &mut a3) >= 0 {
                        // IDXGIAdapter3::QueryVideoMemoryInfo (3 + 4 + 3 + Adapter1 1 + Adapter2 1 + 2)
                        let qvmi: extern "system" fn(*mut c_void, u32, u32, *mut MemInfo) -> i32 = std::mem::transmute(slot(a3, 14));
                        let mut m = MemInfo::default();
                        if qvmi(a3, 0, 0, &mut m) >= 0 {
                            found = Some((m.budget, m.current_usage));
                        }
                        release(a3);
                    }
                }
                release(adapter);
                if found.is_some() {
                    break;
                }
            }
            release(factory);
            found
        }
    }
}
