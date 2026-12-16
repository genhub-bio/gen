//! gen's graph viewer as a browser WebAssembly module.
//!
//! The module exports one command entry point, [`genhub_viewer_command`], which takes a JSON
//! request and returns a JSON response, and [`genhub_free_string`] to release that response.
//! `facade.mjs` wraps both as `createGenViewer` for a web page or worker.

use std::{
    ffi::{CStr, CString, c_char},
    ptr,
};

#[cfg(any(target_os = "emscripten", test))]
use url::Url;

mod viewer;

/// Run one graph viewer command and return its JSON response.
///
/// The response is owned by the caller and must be released with [`genhub_free_string`]. A null
/// pointer comes back only if the response could not be converted to a C string.
///
/// # Safety
///
/// `request` must be null or point to a NUL-terminated string that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn genhub_viewer_command(request: *const c_char) -> *mut c_char {
    let response = if request.is_null() {
        "{\"ok\":false,\"error\":\"Invalid graph viewer request\"}".to_string()
    } else {
        match unsafe { CStr::from_ptr(request) }.to_str() {
            Ok(request) => viewer::run_viewer_request(request),
            Err(_) => "{\"ok\":false,\"error\":\"Invalid graph viewer request\"}".to_string(),
        }
    };
    CString::new(response)
        .map(CString::into_raw)
        .unwrap_or(ptr::null_mut())
}

/// Release a response returned by [`genhub_viewer_command`].
///
/// # Safety
///
/// `value` must be null or a pointer returned by [`genhub_viewer_command`] that has not been
/// released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn genhub_free_string(value: *mut c_char) {
    if !value.is_null() {
        drop(unsafe { CString::from_raw(value) });
    }
}

/// The GenHub API URL of the repository `namespace/slug` on the server at `server_url`.
///
/// # Errors
///
/// Returns an error if `server_url` is not a plain http(s) URL with a host, or if `namespace` or
/// `slug` is not a single safe path segment.
#[cfg(any(target_os = "emscripten", test))]
pub(crate) fn repository_url(
    server_url: &str,
    namespace: &str,
    slug: &str,
) -> Result<String, String> {
    checked_path_segment(namespace)?;
    checked_path_segment(slug)?;
    let mut server_url =
        Url::parse(server_url).map_err(|_| "Invalid GenHub application URL".to_string())?;
    if !matches!(server_url.scheme(), "http" | "https")
        || server_url.host_str().is_none()
        || !server_url.username().is_empty()
        || server_url.password().is_some()
        || server_url.query().is_some()
        || server_url.fragment().is_some()
    {
        return Err("Invalid GenHub application URL".to_string());
    }
    server_url.set_path(&format!("/api/repos/{namespace}/{slug}"));
    Ok(server_url.to_string().trim_end_matches('/').to_string())
}

#[cfg(any(target_os = "emscripten", test))]
fn checked_path_segment(value: &str) -> Result<(), String> {
    if value.is_empty()
        || matches!(value, "." | "..")
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err("Invalid repository identity".to_string());
    }
    Ok(())
}

/// `value` as a branch name, if it is not blank and has no control characters.
///
/// # Errors
///
/// Returns an error for a blank name or one with control characters.
#[cfg(any(target_os = "emscripten", test))]
pub(crate) fn checked_branch(value: &str) -> Result<String, String> {
    if value.trim().is_empty() || value.chars().any(char::is_control) {
        return Err("Branch name is invalid".to_string());
    }
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::{checked_branch, checked_path_segment, repository_url};

    #[test]
    fn test_checked_branch_rejects_empty_and_control_names() {
        assert!(checked_branch("").is_err());
        assert!(checked_branch("feature\nmain").is_err());
        assert_eq!(
            checked_branch("feature/graph").as_deref(),
            Ok("feature/graph")
        );
    }

    #[test]
    fn test_checked_path_segment_rejects_path_injection() {
        assert!(checked_path_segment("alice/api").is_err());
        assert!(checked_path_segment("..").is_err());
        assert!(checked_path_segment("alice-genhub").is_ok());
    }

    #[test]
    fn test_repository_url_names_the_repository_api_path() {
        assert_eq!(
            repository_url("https://genhub.example/app", "alice", "yeast").as_deref(),
            Ok("https://genhub.example/api/repos/alice/yeast")
        );
        assert!(repository_url("https://genhub.example/app?tab=1", "alice", "yeast").is_err());
        assert!(repository_url("https://user@genhub.example", "alice", "yeast").is_err());
        assert!(repository_url("file:///tmp", "alice", "yeast").is_err());
        assert!(repository_url("https://genhub.example", "alice", "../yeast").is_err());
    }
}
