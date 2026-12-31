//! Issue #268: the library must stay in memory after a caller closes it.
//!
//! Deno closes it when the worker that opened it ends, and each thread that
//! used it runs Rust's clean-up code after that.
#![cfg(target_os = "linux")]

use std::ffi::{CString, c_char, c_int, c_void};
use std::fs;
use std::path::{Path, PathBuf};

unsafe extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const LIBRARY: &str = "libneat_ai_backpropagation.so";

/// The library Cargo built for this test run.
///
/// Older Cargo leaves it beside the test binary in `deps`. Newer Cargo gives
/// each build its own `build/<package>/<hash>/out` folder, so take the newest.
fn built_library(test_binary: &Path) -> PathBuf {
    let beside = test_binary.with_file_name(LIBRARY);
    if beside.exists() {
        return beside;
    }
    let package = test_binary
        .ancestors()
        .nth(3)
        .expect("test binary is inside a target folder");
    fs::read_dir(package)
        .expect("read the package's build folder")
        .flatten()
        .map(|build| build.path().join("out").join(LIBRARY))
        .filter_map(|library| {
            let built = library.metadata().ok()?.modified().ok()?;
            Some((built, library))
        })
        .max()
        .unwrap_or_else(|| panic!("no {LIBRARY} beside {test_binary:?} or under {package:?}"))
        .1
}

#[test]
fn a_closed_library_is_still_in_memory() {
    let test_binary = std::env::current_exe().expect("path of the test binary");
    let library = built_library(&test_binary);
    let library = fs::canonicalize(&library).unwrap_or_else(|e| panic!("{library:?}: {e}"));
    let library = library.to_str().unwrap();
    let is_mapped = || {
        fs::read_to_string("/proc/self/maps")
            .unwrap()
            .contains(library)
    };
    assert!(!is_mapped(), "nothing has opened it yet");

    let path = CString::new(library).unwrap();
    // SAFETY: `path` outlives the call, and loading the library runs no code
    // that this test depends on.
    let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
    assert!(!handle.is_null(), "{library} does not open");
    assert!(is_mapped());
    // SAFETY: `handle` came from `dlopen` and is closed once.
    assert_eq!(unsafe { dlclose(handle) }, 0);

    assert!(is_mapped(), "{library} left memory when it was closed");
}
