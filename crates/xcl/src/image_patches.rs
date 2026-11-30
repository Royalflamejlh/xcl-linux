//! `XCL_IMAGE_PATCHES=<file>`: byte patches of the main image that the user supplies, applied
//! after it is mapped and before any of its code runs. One site a line:
//! `<offset> <bytes there> -> <bytes to write>`, or `<offset> <bytes there> =` for a site that is
//! only checked; offsets and bytes in hex, `#` starts a comment. Nothing is written unless every
//! line's bytes are there.

struct Site {
    at: usize,
    original: Vec<u8>,
    write: Vec<u8>,
}

fn hex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn parse(text: &str) -> Result<Vec<Site>, String> {
    let mut sites = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let bad = || format!("line {}: expected `<offset> <bytes> -> <bytes>` or `<offset> <bytes> =`", n + 1);
        let (at, rest) = line.split_once(char::is_whitespace).ok_or_else(bad)?;
        let at = usize::from_str_radix(at.trim_start_matches("0x"), 16).map_err(|_| bad())?;
        let (original, write) = match rest.split_once("->") {
            Some((o, w)) => (hex(o).ok_or_else(bad)?, hex(w).ok_or_else(bad)?),
            None => (hex(rest.trim().strip_suffix('=').ok_or_else(bad)?).ok_or_else(bad)?, Vec::new()),
        };
        if original.is_empty() {
            return Err(bad());
        }
        sites.push(Site { at, original, write });
    }
    Ok(sites)
}

/// Writes every site if every site of `image` has its bytes and its write fits, else nothing.
fn patch(image: &mut [u8], sites: &[Site]) -> bool {
    let fits = |s: &Site| {
        image.get(s.at..s.at.saturating_add(s.original.len())) == Some(&s.original[..]) && s.at.saturating_add(s.write.len()) <= image.len()
    };
    if !sites.iter().all(fits) {
        return false;
    }
    for s in sites {
        image[s.at..s.at + s.write.len()].copy_from_slice(&s.write);
    }
    true
}

/// The main image `[base, base + size)`, mapped and still writable, before any of its code runs.
pub unsafe fn apply(base: usize, size: usize, image: &str) {
    let Ok(file) = std::env::var("XCL_IMAGE_PATCHES") else { return };
    let sites = match std::fs::read_to_string(&file).map_err(|e| e.to_string()).and_then(|t| parse(&t)) {
        Ok(sites) => sites,
        Err(e) => {
            crate::xlog_warn!("XCL_IMAGE_PATCHES={file}: {e}; {image} is left as it is");
            return;
        }
    };
    if patch(std::slice::from_raw_parts_mut(base as *mut u8, size), &sites) {
        crate::xlog_info!("{image}: {} site(s) of {file} checked, {} written (XCL_IMAGE_PATCHES)", sites.len(), sites.iter().filter(|s| !s.write.is_empty()).count());
    } else {
        crate::xlog_warn!("{image}: XCL_IMAGE_PATCHES={file} is not applied: a site's bytes differ or lie outside the image");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_site_is_written_or_none() {
        let sites = parse("# two sites\n4 010203 -> aabb\n0x10 0708 =   # checked only\n").unwrap();
        let mut image = vec![0xcc; 32];
        image[4..7].copy_from_slice(&[1, 2, 3]);
        image[16..18].copy_from_slice(&[7, 8]);
        let mut patched = image.clone();
        assert!(patch(&mut patched, &sites));
        assert_eq!(&patched[4..7], &[0xaa, 0xbb, 3]);
        assert_eq!(&patched[16..18], &[7, 8]);
        image[17] = 9;
        let before = image.clone();
        assert!(!patch(&mut image, &sites));
        assert_eq!(image, before);
    }

    #[test]
    fn a_site_past_the_image_writes_nothing() {
        let mut image = vec![1, 2, 3, 4];
        assert!(!patch(&mut image, &parse("3 04 -> aabb").unwrap()));
        assert!(!patch(&mut image, &parse("8 04 =").unwrap()));
        assert_eq!(image, [1, 2, 3, 4]);
    }

    #[test]
    fn malformed_lines_are_errors() {
        for bad in ["zz 01 -> 02", "4 0 -> 02", "4 01 02", "4 -> 02", "4"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(parse("\n# only a comment\n").unwrap().is_empty());
    }
}
