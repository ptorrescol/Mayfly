//! Reading a file as if it was in memory. The operating system only gets
//! the parts from the disk that are really used, and keeps them for later.
//! With endgame tables of 1 GB that makes a big difference.
//!
//! The standard library can't do this, so it takes a call to the operating
//! system itself, a different one on Windows than everywhere else.

use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::path::Path;

pub struct Mapping {
    start: *const u8,
    size: usize,
}

// Safe because the memory is only ever read.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn open(path: &Path) -> io::Result<Mapping> {
        let file = File::open(path)?;
        let size = file.metadata()?.len() as usize;
        if size == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let start = system::map(&file, size)?.cast();
        Ok(Mapping { start, size })
    }

    pub fn bytes(&self) -> &[u8] {
        // Safe as long as nobody makes the file shorter in the meantime.
        // Every program that reads files this way has to trust in that.
        unsafe { std::slice::from_raw_parts(self.start, self.size) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // Safe because nobody can have the bytes any more.
        unsafe { system::unmap(self.start.cast(), self.size) };
    }
}

#[cfg(unix)]
mod system {
    use super::*;
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;

    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            size: usize,
            protection: c_int,
            flags: c_int,
            file: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, size: usize) -> c_int;
    }

    pub fn map(file: &File, size: usize) -> io::Result<*const c_void> {
        // Safe because the system picks the address.
        let start = unsafe {
            mmap(
                std::ptr::null_mut(),
                size,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if start as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(start)
    }

    pub unsafe fn unmap(start: *const c_void, size: usize) {
        unsafe { munmap(start.cast_mut(), size) };
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

    const PAGE_READONLY: u32 = 2;
    const FILE_MAP_READ: u32 = 4;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: RawHandle,
            security: *const c_void,
            protection: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> RawHandle;
        fn MapViewOfFile(
            mapping: RawHandle,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            size: usize,
        ) -> *const c_void;
        fn UnmapViewOfFile(start: *const c_void) -> i32;
    }

    pub fn map(file: &File, size: usize) -> io::Result<*const c_void> {
        // Safe because the system picks the address. The view keeps the
        // file open, so the handle can be closed right away.
        unsafe {
            let handle = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let handle = OwnedHandle::from_raw_handle(handle);
            let start = MapViewOfFile(handle.as_raw_handle(), FILE_MAP_READ, 0, 0, size);
            if start.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(start)
        }
    }

    pub unsafe fn unmap(start: *const c_void, _size: usize) {
        unsafe { UnmapViewOfFile(start) };
    }
}
