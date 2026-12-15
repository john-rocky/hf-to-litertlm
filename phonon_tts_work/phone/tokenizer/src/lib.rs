// The C++ caller owns the input strings and the output array for this call.
use std::ffi::{c_char, CStr};
use tokenizers::Tokenizer;

#[no_mangle]
pub unsafe extern "C" fn phonon_encode(
    path: *const c_char, text: *const c_char, ids: *mut u32, capacity: usize,
    count: *mut usize, tail: *mut usize,
) -> bool {
    let encode = || -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let tokenizer = Tokenizer::from_file(CStr::from_ptr(path).to_str()?)?;
        let text = CStr::from_ptr(text).to_str()?.trim();
        if text.is_empty() || text.contains("<|audio_") {
            return Err("expected nonempty plain text".into());
        }
        let encoded = tokenizer.encode(text, true)?;
        let tokens = encoded.get_ids();
        if tokens.len() > capacity {
            return Err("text exceeds the exported context".into());
        }
        let normalized = tokenizer.decode(tokens, true)?;
        std::ptr::copy_nonoverlapping(tokens.as_ptr(), ids, tokens.len());
        *count = tokens.len();
        *tail = if normalized.split_whitespace().count() <= 4 { 3 } else { 1 };
        Ok(())
    };
    match encode() {
        Ok(()) => true,
        Err(e) => { eprintln!("tokenizer: {e}"); false }
    }
}
