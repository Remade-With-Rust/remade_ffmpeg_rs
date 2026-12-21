//! Direct3D 11: an encode session on a D3D11 device, and the textures it
//! encodes in place.
//!
//! A frame that is already in GPU memory (a game's back buffer, a captured
//! desktop) needs no trip through the CPU: the encoder reads the texture
//! itself. [`D3d11Device`] and [`D3d11Texture`] hold a counted reference to
//! the COM object each, so neither can go away while the encoder uses it.
//!
//! The interfaces are declared by hand, as vtable positions: this crate has
//! no dependencies. A caller with the `windows` crate passes
//! `interface.as_raw()` to the `from_raw` functions.
//!
//! # `unsafe`
//!
//! All of it is calls through COM vtables and the two system libraries that
//! create a device. Outside this module only the two `from_raw` functions
//! are `unsafe`: they take a pointer whose type nothing can check.

use core::ffi::{c_void, CStr};
use core::ptr::NonNull;

use crate::config::PixelFormat;
use crate::loader::{Library, OpenError};
use crate::Error;

type Hresult = i32;

/// `GUID` as COM passes it.
#[repr(C)]
struct Iid(u32, u16, u16, [u8; 8]);

/// `ID3D11Multithread` (and `ID3D10Multithread`: the same interface ID).
const IID_MULTITHREAD: Iid = Iid(
    0x9B7E_4E00,
    0x342C,
    0x4106,
    [0xA1, 0x9F, 0x4F, 0x27, 0x04, 0xF6, 0x89, 0xF0],
);
const IID_DXGI_DEVICE: Iid = Iid(
    0x54EC_77FA,
    0x1377,
    0x44E6,
    [0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C],
);
const IID_DXGI_FACTORY1: Iid = Iid(
    0x770A_AE78,
    0xF26F,
    0x4DBA,
    [0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87],
);

const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_NV12: u32 = 103;
const DXGI_FORMAT_P010: u32 = 104;

const CREATE_DEVICE_SINGLETHREADED: u32 = 0x1;
const CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
const SDK_VERSION: u32 = 7;
const BIND_SHADER_RESOURCE: u32 = 0x8;
const BIND_RENDER_TARGET: u32 = 0x20;
const VENDOR_NVIDIA: u32 = 0x10DE;

/// Positions in the vtables, counted from `QueryInterface` at 0
/// (`unknwn.h`, `dxgi.h`, `d3d11.h`).
mod slot {
    pub const QUERY_INTERFACE: usize = 0;
    pub const ADD_REF: usize = 1;
    pub const RELEASE: usize = 2;
    pub const MULTITHREAD_SET_PROTECTED: usize = 5;
    pub const FACTORY1_ENUM_ADAPTERS1: usize = 12;
    pub const ADAPTER1_GET_DESC1: usize = 10;
    pub const ADAPTER_GET_DESC: usize = 8;
    pub const DXGI_DEVICE_GET_ADAPTER: usize = 7;
    pub const DEVICE_CREATE_TEXTURE_2D: usize = 5;
    pub const DEVICE_GET_CREATION_FLAGS: usize = 38;
    pub const DEVICE_GET_REMOVED_REASON: usize = 39;
    pub const DEVICE_GET_IMMEDIATE_CONTEXT: usize = 40;
    pub const CONTEXT_COPY_RESOURCE: usize = 47;
    pub const CONTEXT_UPDATE_SUBRESOURCE: usize = 48;
    pub const CONTEXT_FLUSH: usize = 111;
    #[cfg(test)]
    pub const CONTEXT_GET_TYPE: usize = 112;
    pub const TEXTURE_GET_DEVICE: usize = 3;
    pub const TEXTURE_GET_DESC: usize = 10;
}

/// `D3D11_TEXTURE2D_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TextureDesc {
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
}

/// `DXGI_ADAPTER_DESC1`; `DXGI_ADAPTER_DESC` is the same without `flags`.
#[repr(C)]
struct AdapterDesc {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    sub_sys_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    luid: [u32; 2],
    flags: u32,
}

/// One counted reference to a COM object. Released on drop.
struct Com(NonNull<c_void>);

// SAFETY: it is only ever a D3D11 device, its textures, or its immediate
// context. Reference counting is atomic, and the methods called here are free
// threaded: the device and its resources by the API's rule (a device created
// single-threaded is refused by `D3d11Device::from_raw`), the immediate
// context because `from_raw` turns its multithread protection on. The DXGI
// objects `create` uses never leave that function.
unsafe impl Send for Com {}
// SAFETY: as above.
unsafe impl Sync for Com {}

/// Calls the method at `$slot` of a COM object's vtable.
macro_rules! com {
    ($object:expr, $slot:expr, fn($($ty:ty),*) -> $ret:ty, $($arg:expr),*) => {{
        let this: *mut c_void = $object.0.as_ptr();
        let vtable = *this.cast::<*const *const c_void>();
        let method: unsafe extern "system" fn(*mut c_void $(, $ty)*) -> $ret =
            core::mem::transmute(*vtable.add($slot));
        method(this $(, $arg)*)
    }};
}

impl Com {
    /// Takes over the reference a COM method just handed out.
    fn owned(call: &'static str, code: Hresult, ptr: *mut c_void) -> Result<Self, Error> {
        match (check(call, code), NonNull::new(ptr)) {
            (Ok(()), Some(ptr)) => Ok(Self(ptr)),
            (Err(e), _) => Err(e),
            // Success with no object: E_POINTER.
            (Ok(()), None) => Err(Error::D3d11 {
                call,
                code: 0x8000_4003_u32 as i32,
            }),
        }
    }
}

impl Clone for Com {
    fn clone(&self) -> Self {
        // SAFETY: `self` holds a reference, so the object is alive; every COM
        // object has `AddRef` at this position.
        unsafe { com!(self, slot::ADD_REF, fn() -> u32,) };
        Self(self.0)
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: gives up the one reference `self` holds, once.
        unsafe { com!(self, slot::RELEASE, fn() -> u32,) };
    }
}

fn check(call: &'static str, code: Hresult) -> Result<(), Error> {
    if code < 0 {
        Err(Error::D3d11 { call, code })
    } else {
        Ok(())
    }
}

/// A Direct3D 11 device an encoder can run on, for frames that are already
/// in GPU memory.
///
/// Cloning it clones the reference, not the device. It is `Send + Sync`:
/// Direct3D 11 devices may be used from any thread, and wrapping one turns on
/// the multithread protection of its immediate context, which the encoder
/// shares with the caller.
#[derive(Clone)]
pub struct D3d11Device {
    device: Com,
    context: Com,
}

impl D3d11Device {
    /// Creates a device on the first NVIDIA GPU of this machine. On a laptop
    /// with two GPUs that is the one with the encoder, not the default one.
    ///
    /// An application that renders or captures has a device already, and its
    /// textures belong to it: use [`D3d11Device::from_raw`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] with no NVIDIA GPU; [`Error::D3d11`] if a
    /// Direct3D or DXGI call fails.
    pub fn create() -> Result<Self, Error> {
        Self::create_on(|vendor| vendor == VENDOR_NVIDIA)
    }

    /// Creates a device on the first GPU whose PCI vendor `wanted` accepts.
    fn create_on(wanted: impl Fn(u32) -> bool) -> Result<Self, Error> {
        let dxgi = system_library(c"dxgi.dll")?;
        let d3d11 = system_library(c"d3d11.dll")?;
        let create_factory = export(
            &dxgi,
            c"CreateDXGIFactory1",
            "CreateDXGIFactory1",
            "dxgi.dll",
        )?;
        let create_device = export(
            &d3d11,
            c"D3D11CreateDevice",
            "D3D11CreateDevice",
            "d3d11.dll",
        )?;
        // SAFETY: the two system libraries export functions of these names
        // with these signatures (`dxgi.h`, `d3d11.h`), and stay loaded past
        // the last use: for the process, since the objects they create live
        // in them (`system_library`).
        let (create_factory, create_device) = unsafe {
            (
                core::mem::transmute::<
                    *mut c_void,
                    unsafe extern "system" fn(*const Iid, *mut *mut c_void) -> Hresult,
                >(create_factory.as_ptr()),
                core::mem::transmute::<
                    *mut c_void,
                    unsafe extern "system" fn(
                        *mut c_void,
                        u32,
                        *mut c_void,
                        u32,
                        *const u32,
                        u32,
                        u32,
                        *mut *mut c_void,
                        *mut u32,
                        *mut *mut c_void,
                    ) -> Hresult,
                >(create_device.as_ptr()),
            )
        };

        let mut raw = core::ptr::null_mut();
        // SAFETY: writes one interface pointer through a pointer to a live
        // local; the interface ID is the one of the type asked for.
        let code = unsafe { create_factory(&IID_DXGI_FACTORY1, &mut raw) };
        let factory = Com::owned("CreateDXGIFactory1", code, raw)?;
        for index in 0.. {
            let mut raw = core::ptr::null_mut();
            // SAFETY: a live `IDXGIFactory1`; writes one pointer to a local.
            let code = unsafe {
                com!(
                    factory,
                    slot::FACTORY1_ENUM_ADAPTERS1,
                    fn(u32, *mut *mut c_void) -> Hresult,
                    index,
                    &mut raw
                )
            };
            // DXGI_ERROR_NOT_FOUND after the last adapter.
            let Ok(adapter) = Com::owned("IDXGIFactory1::EnumAdapters1", code, raw) else {
                break;
            };
            // SAFETY: `AdapterDesc` is integers, so all zero is a value of it.
            let mut desc: AdapterDesc = unsafe { core::mem::zeroed() };
            // SAFETY: a live `IDXGIAdapter1`, which fills in the live struct.
            let code = unsafe {
                com!(
                    adapter,
                    slot::ADAPTER1_GET_DESC1,
                    fn(*mut AdapterDesc) -> Hresult,
                    &mut desc
                )
            };
            if code < 0 || !wanted(desc.vendor_id) {
                continue;
            }
            let mut raw = core::ptr::null_mut();
            // SAFETY: the adapter is live; with an adapter the driver type
            // must be 0 (unknown) and the software module null; no feature
            // levels given means the default list; the device pointer goes to
            // a live local and the two other outputs are optional.
            let code = unsafe {
                create_device(
                    adapter.0.as_ptr(),
                    0,
                    core::ptr::null_mut(),
                    CREATE_DEVICE_BGRA_SUPPORT,
                    core::ptr::null(),
                    0,
                    SDK_VERSION,
                    &mut raw,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            };
            return Self::new(Com::owned("D3D11CreateDevice", code, raw)?);
        }
        Err(Error::Unsupported {
            reason: "no NVIDIA GPU with Direct3D 11 was found",
        })
    }

    /// Wraps the caller's `ID3D11Device`. The encoder keeps its own
    /// reference; the caller's stays the caller's.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidCall`]: the pointer is null, or the device was
    ///   created with `D3D11_CREATE_DEVICE_SINGLETHREADED`.
    /// - [`Error::D3d11`]: it has no multithread protection to turn on.
    ///
    /// # Safety
    ///
    /// `device` must be null or point at a live `ID3D11Device`.
    pub unsafe fn from_raw(device: *mut c_void) -> Result<Self, Error> {
        let device = NonNull::new(device).ok_or(Error::InvalidCall {
            reason: "the Direct3D 11 device is null",
        })?;
        // Borrowed from the caller, so only a counted copy of it is kept.
        let borrowed = core::mem::ManuallyDrop::new(Com(device));
        Self::new(Com::clone(&borrowed))
    }

    fn new(device: Com) -> Result<Self, Error> {
        // SAFETY: a live `ID3D11Device`.
        let flags = unsafe { com!(device, slot::DEVICE_GET_CREATION_FLAGS, fn() -> u32,) };
        if flags & CREATE_DEVICE_SINGLETHREADED != 0 {
            return Err(Error::InvalidCall {
                reason: "the Direct3D 11 device was created single-threaded",
            });
        }
        let mut raw = core::ptr::null_mut();
        // SAFETY: a live `ID3D11Device`; writes one counted pointer to a
        // live local.
        unsafe {
            com!(
                device,
                slot::DEVICE_GET_IMMEDIATE_CONTEXT,
                fn(*mut *mut c_void) -> (),
                &mut raw
            )
        };
        let context = Com::owned("ID3D11Device::GetImmediateContext", 0, raw)?;
        let mut raw = core::ptr::null_mut();
        // SAFETY: a live object; writes one counted pointer to a live local.
        let code = unsafe {
            com!(
                context,
                slot::QUERY_INTERFACE,
                fn(*const Iid, *mut *mut c_void) -> Hresult,
                &IID_MULTITHREAD,
                &mut raw
            )
        };
        let protection = Com::owned("QueryInterface(ID3D11Multithread)", code, raw)?;
        // SAFETY: a live `ID3D11Multithread`; TRUE.
        unsafe {
            com!(
                protection,
                slot::MULTITHREAD_SET_PROTECTED,
                fn(i32) -> i32,
                1
            )
        };
        Ok(Self { device, context })
    }

    /// The PCI vendor of the GPU the device is on: 0x10DE is NVIDIA.
    ///
    /// # Errors
    ///
    /// [`Error::D3d11`] if DXGI does not say.
    pub fn vendor(&self) -> Result<u32, Error> {
        let mut raw = core::ptr::null_mut();
        // SAFETY: a live object; writes one counted pointer to a live local.
        let code = unsafe {
            com!(
                self.device,
                slot::QUERY_INTERFACE,
                fn(*const Iid, *mut *mut c_void) -> Hresult,
                &IID_DXGI_DEVICE,
                &mut raw
            )
        };
        let dxgi = Com::owned("QueryInterface(IDXGIDevice)", code, raw)?;
        let mut raw = core::ptr::null_mut();
        // SAFETY: a live `IDXGIDevice`; writes one counted pointer to a local.
        let code = unsafe {
            com!(
                dxgi,
                slot::DXGI_DEVICE_GET_ADAPTER,
                fn(*mut *mut c_void) -> Hresult,
                &mut raw
            )
        };
        let adapter = Com::owned("IDXGIDevice::GetAdapter", code, raw)?;
        // SAFETY: `AdapterDesc` is integers, so all zero is a value of it.
        let mut desc: AdapterDesc = unsafe { core::mem::zeroed() };
        // SAFETY: a live `IDXGIAdapter`, which fills in a `DXGI_ADAPTER_DESC`:
        // the live struct without its last field.
        let code = unsafe {
            com!(
                adapter,
                slot::ADAPTER_GET_DESC,
                fn(*mut AdapterDesc) -> Hresult,
                &mut desc
            )
        };
        check("IDXGIAdapter::GetDesc", code)?;
        Ok(desc.vendor_id)
    }

    /// The error to report if the device is lost (GPU reset, driver restart),
    /// after which every call on it fails.
    pub(crate) fn lost(&self) -> Option<Error> {
        // SAFETY: a live `ID3D11Device`.
        let code = unsafe {
            com!(
                self.device,
                slot::DEVICE_GET_REMOVED_REASON,
                fn() -> Hresult,
            )
        };
        check("ID3D11Device::GetDeviceRemovedReason", code).err()
    }

    /// [`Error::NotNvidia`] unless the device is on an NVIDIA GPU.
    pub(crate) fn require_nvidia(&self) -> Result<(), Error> {
        match self.vendor()? {
            VENDOR_NVIDIA => Ok(()),
            vendor => Err(Error::NotNvidia { vendor }),
        }
    }

    /// The `ID3D11Device`, not counted: valid while `self` lives.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.device.0.as_ptr()
    }

    /// Sends the GPU work queued on the immediate context on its way
    /// (`ID3D11DeviceContext::Flush`), without waiting for it.
    ///
    /// Direct3D holds work back to send it in batches. A
    /// [`D3d11Texture::write`] or [`D3d11Texture::copy_from`] may therefore not
    /// start until something needs its result, which is the encoder: the copy
    /// then counts towards that call, however early it was made. If there is
    /// time between filling a texture and encoding it, flush in between.
    pub fn flush(&self) {
        // SAFETY: the live immediate context of the live device.
        unsafe { com!(self.context, slot::CONTEXT_FLUSH, fn() -> (),) };
    }

    /// Creates a texture the encoder can read, zeroed (for NV12 and P010 that
    /// is dark green, not black).
    ///
    /// Copy into it on the GPU (`CopyResource` with
    /// [`D3d11Texture::as_raw`], or [`D3d11Texture::copy_from`]), draw into
    /// it (it is a render target), or write to it with
    /// [`D3d11Texture::write`].
    ///
    /// # Errors
    ///
    /// [`Error::D3d11`] if the device refuses it.
    pub fn create_texture(
        &self,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<D3d11Texture, Error> {
        let desc = TextureDesc {
            width,
            height,
            mip_levels: 1,
            array_size: 1,
            format: dxgi_format(format),
            sample_count: 1,
            bind_flags: BIND_RENDER_TARGET | BIND_SHADER_RESOURCE,
            ..TextureDesc::default()
        };
        let mut raw = core::ptr::null_mut();
        // SAFETY: a live `ID3D11Device`; `desc` is a live struct of the right
        // layout; no initial data; writes one pointer to a live local.
        let code = unsafe {
            com!(
                self.device,
                slot::DEVICE_CREATE_TEXTURE_2D,
                fn(*const TextureDesc, *const c_void, *mut *mut c_void) -> Hresult,
                &desc,
                core::ptr::null(),
                &mut raw
            )
        };
        D3d11Texture::new(Com::owned("ID3D11Device::CreateTexture2D", code, raw)?)
    }
}

impl core::fmt::Debug for D3d11Device {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("D3d11Device").field(&self.as_raw()).finish()
    }
}

/// A Direct3D 11 texture holding one frame: NV12, P010 or BGRA.
///
/// Cloning it clones the reference, not the texture.
#[derive(Clone)]
pub struct D3d11Texture {
    texture: Com,
    device: D3d11Device,
    width: u32,
    height: u32,
    format: PixelFormat,
}

impl D3d11Texture {
    /// Wraps the caller's `ID3D11Texture2D`. A counted reference is kept; the
    /// caller's stays the caller's.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidCall`]: the pointer is null.
    /// - [`Error::InvalidFrame`]: the format is not `DXGI_FORMAT_NV12`,
    ///   `_P010` or `_B8G8R8A8_UNORM`, or the texture is an array, has mip
    ///   levels or is multisampled.
    /// - [`Error::D3d11`]: its device cannot be used (see
    ///   [`D3d11Device::from_raw`]).
    ///
    /// # Safety
    ///
    /// `texture` must be null or point at a live `ID3D11Texture2D`.
    pub unsafe fn from_raw(texture: *mut c_void) -> Result<Self, Error> {
        let texture = NonNull::new(texture).ok_or(Error::InvalidCall {
            reason: "the Direct3D 11 texture is null",
        })?;
        let borrowed = core::mem::ManuallyDrop::new(Com(texture));
        Self::new(Com::clone(&borrowed))
    }

    fn new(texture: Com) -> Result<Self, Error> {
        let mut desc = TextureDesc::default();
        // SAFETY: a live `ID3D11Texture2D`, which fills in the live struct.
        unsafe {
            com!(
                texture,
                slot::TEXTURE_GET_DESC,
                fn(*mut TextureDesc) -> (),
                &mut desc
            )
        };
        let format = match desc.format {
            DXGI_FORMAT_NV12 => PixelFormat::Nv12,
            DXGI_FORMAT_P010 => PixelFormat::P010,
            DXGI_FORMAT_B8G8R8A8_UNORM => PixelFormat::Bgra8,
            _ => {
                return Err(Error::InvalidFrame {
                    reason: "the texture is not NV12, P010 or B8G8R8A8_UNORM",
                })
            }
        };
        if (desc.mip_levels, desc.array_size, desc.sample_count) != (1, 1, 1) {
            return Err(Error::InvalidFrame {
                reason: "the texture is an array, has mip levels or is multisampled",
            });
        }
        let mut raw = core::ptr::null_mut();
        // SAFETY: a live device child; writes one counted pointer to a local.
        unsafe {
            com!(
                texture,
                slot::TEXTURE_GET_DEVICE,
                fn(*mut *mut c_void) -> (),
                &mut raw
            )
        };
        let device = D3d11Device::new(Com::owned("ID3D11DeviceChild::GetDevice", 0, raw)?)?;
        Ok(Self {
            texture,
            device,
            width: desc.width,
            height: desc.height,
            format,
        })
    }

    /// The `ID3D11Texture2D`, not counted: valid while `self` lives.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.texture.0.as_ptr()
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The layout of its pixels.
    #[must_use]
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// The device it was created on.
    #[must_use]
    pub fn device(&self) -> &D3d11Device {
        &self.device
    }

    /// Queues a copy of `source` into this texture on the GPU.
    ///
    /// A capture API lends its texture for a short time only; copying it into
    /// a texture of your own costs far less than taking it through the CPU.
    /// The copy may wait in Direct3D's queue: see [`D3d11Device::flush`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if the two differ in size, format or device.
    pub fn copy_from(&self, source: &D3d11Texture) -> Result<(), Error> {
        let shape = |t: &Self| (t.width, t.height, t.format, t.device.as_raw());
        if shape(self) != shape(source) {
            return Err(Error::InvalidFrame {
                reason: "the textures differ in size, format or device",
            });
        }
        if self.as_raw() == source.as_raw() {
            return Ok(());
        }
        // SAFETY: the live immediate context of the device both live textures
        // belong to; same size and format, as `CopyResource` needs (checked).
        unsafe {
            com!(
                self.device.context,
                slot::CONTEXT_COPY_RESOURCE,
                fn(*mut c_void, *mut c_void) -> (),
                self.as_raw(),
                source.as_raw()
            )
        };
        Ok(())
    }

    /// Copies a frame from CPU memory into the texture. Its last step, on the
    /// GPU, may wait in Direct3D's queue: see [`D3d11Device::flush`].
    ///
    /// `pitch` is the distance between rows in bytes. NV12 and P010 are the
    /// luma rows and then, at the same pitch, half as many rows of chroma
    /// pairs. This is the upload a texture is meant to avoid: for frames that
    /// start in CPU memory, `Encoder::new` is the shorter way.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if `data` or `pitch` is too small.
    pub fn write(&self, data: &[u8], pitch: usize) -> Result<(), Error> {
        let (width, height) = (self.width as usize, self.height as usize);
        let (row, rows) = match self.format {
            PixelFormat::Bgra8 => (width * 4, height),
            f => (width * f.bytes_per_sample(), height + height / 2),
        };
        // Whole rows are asked for, the last one included: how far Direct3D
        // reads into the padding of the last row is not documented.
        let needed = pitch.checked_mul(rows);
        let pitch32 = u32::try_from(pitch).ok();
        let (Some(needed), Some(pitch32)) = (needed, pitch32) else {
            return Err(Error::InvalidFrame {
                reason: "the pitch is too large",
            });
        };
        if pitch < row || data.len() < needed {
            return Err(Error::InvalidFrame {
                reason: "the data is shorter than its pitch, width and height need",
            });
        }
        // SAFETY: the live immediate context of the device the live texture
        // belongs to. A null box means the whole subresource 0: `rows` rows
        // `pitch` bytes apart, which `data` holds (checked). Direct3D copies
        // them before it returns.
        unsafe {
            com!(
                self.device.context,
                slot::CONTEXT_UPDATE_SUBRESOURCE,
                fn(*mut c_void, u32, *const c_void, *const c_void, u32, u32) -> (),
                self.as_raw(),
                0,
                core::ptr::null(),
                data.as_ptr().cast(),
                pitch32,
                0
            )
        };
        Ok(())
    }
}

impl core::fmt::Debug for D3d11Texture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("D3d11Texture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .finish_non_exhaustive()
    }
}

/// One frame in a Direct3D 11 texture, for `Encoder::send_texture`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct TextureFrame<'a> {
    /// The picture.
    pub texture: &'a D3d11Texture,
    /// The caller's timestamp, handed back with the packet.
    pub pts: u64,
    /// The caller's duration, handed back with the packet.
    pub duration: u64,
    /// Encode this frame as a keyframe, with its parameter sets.
    pub force_keyframe: bool,
}

impl<'a> TextureFrame<'a> {
    /// A frame with a timestamp, no duration, and no forced keyframe.
    #[must_use]
    pub fn new(texture: &'a D3d11Texture, pts: u64) -> Self {
        Self {
            texture,
            pts,
            duration: 0,
            force_keyframe: false,
        }
    }
}

fn dxgi_format(format: PixelFormat) -> u32 {
    match format {
        PixelFormat::Nv12 => DXGI_FORMAT_NV12,
        PixelFormat::P010 => DXGI_FORMAT_P010,
        PixelFormat::Bgra8 => DXGI_FORMAT_B8G8R8A8_UNORM,
    }
}

/// Opens a Windows system library and keeps it for the process: the objects
/// made from it are released at times this module does not control.
fn system_library(name: &'static CStr) -> Result<core::mem::ManuallyDrop<Library>, Error> {
    Library::open(name)
        .map(core::mem::ManuallyDrop::new)
        .map_err(|e| match e {
            OpenError::Unsupported(reason) => Error::Unsupported { reason },
            OpenError::Failed(_) => Error::Unsupported {
                reason: "Direct3D 11 is not installed",
            },
        })
}

fn export(
    library: &Library,
    symbol: &'static CStr,
    name: &'static str,
    file: &str,
) -> Result<NonNull<c_void>, Error> {
    library.symbol(symbol).ok_or_else(|| Error::MissingSymbol {
        library: file.to_owned(),
        symbol: name,
    })
}

/// The layouts the calls above rely on.
const _: () = {
    assert!(core::mem::size_of::<TextureDesc>() == 44);
    assert!(core::mem::size_of::<AdapterDesc>() == 312);
    assert!(core::mem::size_of::<Iid>() == 16);
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Any GPU but NVIDIA's, or Windows' software renderer: no NVIDIA GPU is
    /// touched.
    #[test]
    fn another_vendors_device_is_named_as_such() {
        let Ok(device) = D3d11Device::create_on(|v| v != VENDOR_NVIDIA) else {
            println!("skipped: no Direct3D 11 here");
            return;
        };
        let vendor = device.vendor().expect("vendor");
        assert_ne!(vendor, VENDOR_NVIDIA);
        assert_eq!(device.require_nvidia(), Err(Error::NotNvidia { vendor }));
        println!("vendor {vendor:#06x}");

        // Wrapping, textures and reference counts, on the same device.
        // SAFETY: a live device.
        let again = unsafe { D3d11Device::from_raw(device.as_raw()) }.expect("wrap");
        let t = again
            .create_texture(PixelFormat::Bgra8, 64, 32)
            .expect("texture");
        // SAFETY: a live texture.
        let t = unsafe { D3d11Texture::from_raw(t.as_raw()) }.expect("wrap");
        assert_eq!(
            (t.width(), t.height(), t.format()),
            (64, 32, PixelFormat::Bgra8)
        );
        assert_eq!(t.device().as_raw(), device.as_raw());
        t.write(&[7; 64 * 32 * 4], 256).expect("write");
        assert!(t.write(&[7; 64 * 32 * 4 - 1], 256).is_err());
        t.copy_from(
            &again
                .create_texture(PixelFormat::Bgra8, 64, 32)
                .expect("texture"),
        )
        .expect("copy");
        again.flush();
        assert_eq!(again.lost(), None);
        // SAFETY: a live context. `GetType` follows `Flush` in the vtable and
        // is 0 for an immediate context: a check on the position of both.
        let kind = unsafe { com!(again.context, slot::CONTEXT_GET_TYPE, fn() -> u32,) };
        assert_eq!(kind, 0);
        // SAFETY: null is allowed and refused.
        assert!(unsafe { D3d11Device::from_raw(core::ptr::null_mut()) }.is_err());
    }
}
