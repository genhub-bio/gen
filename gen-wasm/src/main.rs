use std::ptr;

use gen_browser_actions::{genhub_free_string, genhub_viewer_command};

// The Emscripten link exports `_main`. Calling the exports here keeps them in the linked module.
fn main() {
    let response = unsafe { genhub_viewer_command(ptr::null()) };
    unsafe { genhub_free_string(response) };
}
