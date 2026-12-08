//! Global allocator counting the heap memory allocated by the Rust code of this library, to measure the
//! memory usage of the core algorithms separately from Python and NumPy (which use their own allocators).
//! The counters add two relaxed atomic operations per allocation and do not change any result.
use crate::real::Real;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::mem::size_of;

use crate::centerline::{CenterlineConfigs, CenterlineParams, TableIndices};
use crate::grid::GridConfigs;
use crate::hover::{HoverConfigs, HoverParams};
use crate::scale::ScaleParams;
use crate::velocity::{VelocityConfigs, VelocityParams};

/// Bytes currently allocated by Rust.
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
/// Maximum of ALLOCATED since the last reset_peak().
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// System allocator that counts the currently allocated and the peak number of bytes.
struct CountingAllocator;

/// Add `size` bytes to the current allocation and update the peak.
fn add(size: usize) {
    let allocated = ALLOCATED.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(allocated, Ordering::Relaxed);
}

/// Remove `size` bytes from the current allocation.
fn sub(size: usize) {
    ALLOCATED.fetch_sub(size, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            add(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc_zeroed(layout);
        if !ptr.is_null() {
            add(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        sub(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = System.realloc(ptr, layout, new_size);
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                add(new_size - layout.size());
            } else {
                sub(layout.size() - new_size);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Bytes currently allocated by Rust.
pub fn allocated() -> usize {
    ALLOCATED.load(Ordering::Relaxed)
}

/// Maximum number of bytes allocated by Rust at the same time since the last reset_peak().
pub fn peak() -> usize {
    PEAK.load(Ordering::Relaxed)
}

/// Reset the peak to the bytes currently allocated.
pub fn reset_peak() {
    PEAK.store(ALLOCATED.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Bytes of a prediction input: the struct itself plus the heap memory it owns (capacity, not length).
/// Used to count the inputs of a prediction call, which exist before the call and are therefore not part of
/// the heap allocated during the call.
pub trait InputBytes {
    fn input_bytes(&self) -> usize;
}

impl InputBytes for VelocityParams {
    fn input_bytes(&self) -> usize {
        size_of::<VelocityParams>()
            + self.srts.capacity() * size_of::<[Real; 3]>()
            + self.opqs_params.capacity() * size_of::<Vec<Real>>()
            + self.opqs_params.iter().map(|cell| cell.capacity() * size_of::<Real>()).sum::<usize>()
    }
}

impl InputBytes for TableIndices {
    fn input_bytes(&self) -> usize {
        table_indices_bytes(&self.idxs)
    }
}

/// Bytes of a TableIndices holding the warm-start indices `idxs`.
pub fn table_indices_bytes(idxs: &Vec<usize>) -> usize {
    size_of::<TableIndices>() + idxs.capacity() * size_of::<usize>()
}

/// Plain parameter and configuration structs without heap memory.
macro_rules! impl_input_bytes_plain {
    ($($t:ty),*) => {
        $(impl InputBytes for $t {
            fn input_bytes(&self) -> usize {
                size_of::<$t>()
            }
        })*
    };
}
impl_input_bytes_plain!(ScaleParams, CenterlineParams, CenterlineConfigs, GridConfigs, VelocityConfigs,
                        HoverParams, HoverConfigs);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_allocations_and_peak() {
        // The counters are global and other tests may allocate concurrently, so only robust bounds are checked.
        let size = 64 * 1024 * 1024;
        reset_peak();
        let before = allocated();
        let buffer: Vec<u8> = vec![1; size];
        assert!(allocated() >= before + size);
        assert!(peak() >= before + size);
        drop(buffer);
        assert!(allocated() < before + size);
        assert!(peak() >= before + size);
        reset_peak();
        assert!(peak() < before + size);
    }

    #[test]
    fn input_bytes_of_velocity_params_and_table_indices() {
        let mut opqs_params = Vec::with_capacity(2);
        opqs_params.push(Vec::with_capacity(6));
        opqs_params.push(Vec::with_capacity(6));
        let params = VelocityParams {
            srts: Vec::with_capacity(2),
            opqs_params,
        };
        let expected = size_of::<VelocityParams>() + 2 * 3 * size_of::<Real>() + 2 * size_of::<Vec<Real>>() + 2 * 6 * size_of::<Real>();
        assert_eq!(params.input_bytes(), expected);

        let table_indices = TableIndices { idxs: Vec::with_capacity(10), use_idxs_as_init: false };
        assert_eq!(table_indices.input_bytes(), size_of::<TableIndices>() + 10 * 8);
    }
}
