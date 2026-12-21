//! Which GPU a process gets by default, before and after this crate touches
//! NVAPI. Hybrid laptops route a process to one GPU; this checks whether
//! loading NVAPI, or writing the profile, changes that.
//!
//! `adapter_probe none|status|apply|remove|helper-apply|helper-status|helper-remove`,
//! each in a fresh process. The `helper-` forms go through a helper process.

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[allow(unsafe_code)]
fn default_adapter_vendor() -> u32 {
    use core::ffi::c_void;
    #[repr(C)]
    struct Iid(u32, u16, u16, [u8; 8]);
    const IID_IDXGIDEVICE: Iid = Iid(
        0x54EC_77FA,
        0x1377,
        0x44E6,
        [0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C],
    );
    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            a: *mut c_void,
            t: u32,
            s: *mut c_void,
            f: u32,
            l: *const u32,
            n: u32,
            v: u32,
            d: *mut *mut c_void,
            fl: *mut u32,
            c: *mut *mut c_void,
        ) -> i32;
    }
    // SAFETY: COM calls on objects created here, by their vtable positions
    // (IUnknown 0..2, IDXGIDevice::GetAdapter 7, IDXGIAdapter::GetDesc 8).
    unsafe {
        let call = |o: *mut c_void, slot: usize| -> *const c_void {
            *(*(o as *const *const *const c_void)).add(slot)
        };
        let mut dev = core::ptr::null_mut();
        // Hardware driver type, default adapter: what an app gets.
        assert!(
            D3D11CreateDevice(
                core::ptr::null_mut(),
                1,
                core::ptr::null_mut(),
                0,
                core::ptr::null(),
                0,
                7,
                &mut dev,
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ) >= 0
        );
        let qi: extern "system" fn(*mut c_void, *const Iid, *mut *mut c_void) -> i32 =
            core::mem::transmute(call(dev, 0));
        let mut dxgi = core::ptr::null_mut();
        assert!(qi(dev, &IID_IDXGIDEVICE, &mut dxgi) >= 0);
        let get_adapter: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            core::mem::transmute(call(dxgi, 7));
        let mut adapter = core::ptr::null_mut();
        assert!(get_adapter(dxgi, &mut adapter) >= 0);
        let mut desc = [0u32; 78];
        let get_desc: extern "system" fn(*mut c_void, *mut u32) -> i32 =
            core::mem::transmute(call(adapter, 8));
        assert!(get_desc(adapter, desc.as_mut_ptr()) >= 0);
        // DXGI_ADAPTER_DESC: 128 wide chars, then VendorId.
        desc[64]
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn default_adapter_vendor() -> u32 {
    0
}

fn main() {
    rusty_nvpower::run_helper_if_asked();
    let step = std::env::args().nth(1).unwrap_or_default();
    let exe = std::env::current_exe().expect("exe");
    let done = match step.as_str() {
        "status" => format!("{:?}", rusty_nvpower::status_for(&exe)),
        "apply" => format!("{:?}", rusty_nvpower::apply_for(&exe)),
        "remove" => format!("{:?}", rusty_nvpower::remove_for(&exe)),
        "helper-apply" => format!("{:?}", rusty_nvpower::prefer_max_performance()),
        "helper-status" => format!("{:?}", rusty_nvpower::status()),
        "helper-remove" => format!("{:?}", rusty_nvpower::remove()),
        _ => String::from("nothing"),
    };
    println!(
        "{step}: {done}; default adapter vendor {:#06x}",
        default_adapter_vendor()
    );
}
