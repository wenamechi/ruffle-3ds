//! Heap accounting, plus an on-screen message when an allocation fails.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::Relaxed};

/// Freed on the first failure so the error message itself has room to draw.
const RESERVE: Layout = match Layout::from_size_align(768 * 1024, 8) {
    Ok(layout) => layout,
    Err(_) => panic!("bad reserve layout"),
};
static RESERVED: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
static USED: AtomicUsize = AtomicUsize::new(0);

pub fn used() -> usize {
    USED.load(Relaxed)
}

pub fn reserve() {
    // SAFETY: the layout has a non-zero size.
    RESERVED.store(unsafe { System.alloc(RESERVE) }, Relaxed);
}

fn failed(size: usize) {
    let reserved = RESERVED.swap(std::ptr::null_mut(), Relaxed);
    if !reserved.is_null() {
        // SAFETY: allocated in `reserve` with the same layout.
        unsafe { System.dealloc(reserved, RESERVE) };
        crate::app::show_out_of_memory(size);
    }
}

struct Tracking;

// SAFETY: every call is forwarded to `System`; only counters are added.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if ptr.is_null() {
            failed(layout.size());
        } else {
            USED.fetch_add(layout.size(), Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if new.is_null() {
            failed(new_size);
        } else {
            USED.fetch_add(new_size, Relaxed);
            USED.fetch_sub(layout.size(), Relaxed);
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Tracking = Tracking;
