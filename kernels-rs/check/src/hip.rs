//! The few functions of the HIP runtime that one launch at a time needs. The library is loaded at run time, so the
//! program builds on a machine without ROCm.

use std::error::Error;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::mem::{ManuallyDrop, size_of, size_of_val};
use std::ptr::{from_ref, null_mut};
use std::{array, fmt};

use inspiral_kernel_abi::{FIELDS_MAX, Kernel, KernelId};
use libloading::Library;

type Status = c_int;
type Handle = *mut c_void;

const TO_DEVICE: c_int = 1;
const TO_HOST: c_int = 2;

/// A HIP call that failed.
#[derive(Debug)]
pub struct HipError {
    call: &'static str,
    status: Status,
    text: String,
}

impl fmt::Display for HipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} ({})", self.call, self.text, self.status)
    }
}

impl Error for HipError {}

macro_rules! functions {
    ($($field:ident = $symbol:ident($($arg:ty),*) -> $result:ty;)*) => {
        struct Functions { $($field: unsafe extern "C" fn($($arg),*) -> $result,)* }

        impl Functions {
            /// # Safety
            ///
            /// `library` must be a HIP runtime, whose functions have these types.
            unsafe fn load(library: &Library) -> Result<Self, libloading::Error> {
                // SAFETY: the caller's.
                Ok(Self { $($field: *unsafe { library.get(stringify!($symbol)) }?,)* })
            }
        }
    };
}

functions! {
    init = hipInit(c_uint) -> Status;
    error_string = hipGetErrorString(Status) -> *const c_char;
    device_name = hipDeviceGetName(*mut c_char, c_int, c_int) -> Status;
    load_data = hipModuleLoadData(*mut Handle, *const c_void) -> Status;
    unload = hipModuleUnload(Handle) -> Status;
    get_function = hipModuleGetFunction(*mut Handle, Handle, *const c_char) -> Status;
    malloc = hipMalloc(*mut *mut c_void, usize) -> Status;
    free = hipFree(*mut c_void) -> Status;
    memcpy = hipMemcpy(*mut c_void, *const c_void, usize, c_int) -> Status;
    synchronize = hipDeviceSynchronize() -> Status;
    launch = hipModuleLaunchKernel(
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void
    ) -> Status;
}

/// The runtime on device 0, with the kernels' code object loaded.
pub struct Device {
    functions: Functions,
    module: Handle,
    /// The code object. The runtime can keep a pointer to it until the module is unloaded.
    _object: Box<[u8]>,
    /// The functions above point into it. Never unloaded: the runtime has threads and exit handlers of its own.
    _library: ManuallyDrop<Library>,
}

/// Checks that `object` is a 64-bit ELF file for an AMD GPU that is not cut off. The runtime gets no length, so it
/// would read after the end of a shorter file.
fn check_elf(object: &[u8]) -> Result<(), String> {
    const EM_AMDGPU: u64 = 224;
    let field = |first: usize, len: usize| -> Option<u64> {
        let bytes = object.get(first..first + len)?;
        Some(
            bytes
                .iter()
                .rev()
                .fold(0, |value, &byte| (value << 8) | u64::from(byte)),
        )
    };
    // The end of the table whose first byte, entry size and number of entries are at these places of the header.
    let end = |first, size, count| field(first, 8)?.checked_add(field(size, 2)? * field(count, 2)?);
    let whole = |end: Option<u64>| end.is_some_and(|end| end <= object.len() as u64);
    if !object.starts_with(b"\x7fELF\x02\x01") || field(18, 2) != Some(EM_AMDGPU) {
        return Err("the code object is not an ELF file for an AMD GPU".to_owned());
    }
    if !whole(end(32, 54, 56)) || !whole(end(40, 58, 60)) {
        return Err("the code object is cut off".to_owned());
    }
    Ok(())
}

/// The size of a launch.
#[derive(Debug, Clone, Copy)]
pub struct Launch {
    /// The number of blocks in each direction.
    pub blocks: [u32; 3],
    /// The threads of a block.
    pub threads: u32,
    /// The bytes of LDS of a block.
    pub lds: u32,
}

impl Device {
    /// Loads the HIP runtime `library` and the code object `object`.
    pub fn open(library: &str, object: Vec<u8>) -> Result<Self, Box<dyn Error>> {
        check_elf(&object)?;
        // SAFETY: the user names a HIP runtime. Its initializers have no requirement on this program.
        let library = unsafe { Library::new(library) }.map_err(|_| format!("`{library}` cannot be loaded"))?;
        // SAFETY: as above, and the types are those of hip_runtime_api.h.
        let functions = unsafe { Functions::load(&library) }?;
        let mut device = Self {
            functions,
            module: null_mut(),
            _object: object.into_boxed_slice(),
            _library: ManuallyDrop::new(library),
        };
        // SAFETY: the first call of the runtime.
        device.check("hipInit", unsafe { (device.functions.init)(0) })?;
        let mut module = null_mut();
        // SAFETY: the bytes are an ELF file whose tables lie in it, and they live as long as the module.
        let status = unsafe { (device.functions.load_data)(&mut module, device._object.as_ptr().cast()) };
        device.check("hipModuleLoadData", status)?;
        device.module = module;
        Ok(device)
    }

    /// The name of the device.
    pub fn name(&self) -> Result<String, HipError> {
        let mut name = [0; 256];
        // SAFETY: the length is that of the buffer, less one byte, so that the name always has an end.
        let status = unsafe { (self.functions.device_name)(name.as_mut_ptr(), 255, 0) };
        self.check("hipDeviceGetName", status)?;
        // SAFETY: a string with a NUL in the buffer.
        Ok(unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned())
    }

    /// A buffer on the device with the values of `values`.
    pub fn buffer<T: Copy>(&self, values: &[T]) -> Result<Buffer<'_, T>, HipError> {
        let mut data = null_mut();
        // SAFETY: an allocation, which `Buffer` frees. At least one byte: an allocation of none gives no pointer.
        let status = unsafe { (self.functions.malloc)(&mut data, size_of_val(values).max(1)) };
        self.check("hipMalloc", status)?;
        let buffer = Buffer {
            device: self,
            data: data.cast(),
            len: values.len(),
        };
        // SAFETY: both sides have the size of `values`.
        let status = unsafe { (self.functions.memcpy)(data, values.as_ptr().cast(), size_of_val(values), TO_DEVICE) };
        self.check("hipMemcpy", status)?;
        Ok(buffer)
    }

    /// Launches the kernel `id` and waits for its end.
    ///
    /// # Safety
    ///
    /// Each pointer in `args` must be to a buffer of this device, as large as the kernel's description asks for with
    /// these sizes.
    pub unsafe fn run<K: Kernel>(&self, id: KernelId, args: &K::Args, launch: Launch) -> Result<(), HipError> {
        assert!(K::IDS.contains(&id), "{id:?} is not a kernel of `{}`", K::NAME);
        let mut function = null_mut();
        // SAFETY: the module is loaded, and the name ends with a NUL.
        let status = unsafe { (self.functions.get_function)(&mut function, self.module, id.name().as_ptr()) };
        self.check("hipModuleGetFunction", status)?;
        let base = from_ref(args).cast::<u8>();
        let mut parameters: [*mut c_void; FIELDS_MAX] = array::from_fn(|index| match K::FIELDS.get(index) {
            Some(field) => base.wrapping_add(usize::from(field.offset)).cast_mut().cast(),
            None => null_mut(),
        });
        let [x, y, z] = launch.blocks;
        // SAFETY: a pointer to each argument, in the kernel's order. The runtime copies the arguments. The caller
        // answers for the buffers, and the kernel itself refuses a wrong block or LDS size.
        let status = unsafe {
            (self.functions.launch)(
                function,
                x,
                y,
                z,
                launch.threads,
                1,
                1,
                launch.lds,
                null_mut(),
                parameters.as_mut_ptr(),
                null_mut(),
            )
        };
        self.check("hipModuleLaunchKernel", status)?;
        // SAFETY: no requirement.
        self.check("hipDeviceSynchronize", unsafe { (self.functions.synchronize)() })
    }

    fn check(&self, call: &'static str, status: Status) -> Result<(), HipError> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: the runtime gives a string that it never frees, for each status.
        let text = unsafe { CStr::from_ptr((self.functions.error_string)(status)) };
        Err(HipError {
            call,
            status,
            text: text.to_string_lossy().into_owned(),
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // `open` failed before it loaded the module.
        if self.module.is_null() {
            return;
        }
        // SAFETY: loaded by `open`, and no launch is running: `run` waits for its end. The code object is dropped after
        // this. A failure is not reported: there is nothing left to do with the module.
        unsafe { (self.functions.unload)(self.module) };
    }
}

/// Values in the memory of the device.
pub struct Buffer<'a, T> {
    device: &'a Device,
    data: *mut T,
    len: usize,
}

impl<T: Copy + Default> Buffer<'_, T> {
    /// The address on the device.
    pub fn as_ptr(&self) -> *mut T {
        self.data
    }

    /// Copies the values back.
    pub fn read(&self) -> Result<Vec<T>, HipError> {
        let mut values = vec![T::default(); self.len];
        // SAFETY: both sides have the size of `values`, and `T` is a number.
        let status = unsafe {
            (self.device.functions.memcpy)(
                values.as_mut_ptr().cast(),
                self.data.cast(),
                self.len * size_of::<T>(),
                TO_HOST,
            )
        };
        self.device.check("hipMemcpy", status)?;
        Ok(values)
    }
}

impl<T> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        // SAFETY: allocated by `Device::buffer`, and no launch is running: `run` waits for its end.
        unsafe { (self.device.functions.free)(self.data.cast()) };
    }
}
