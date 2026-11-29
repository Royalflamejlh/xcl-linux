//! BC1 and BC3 encoding for tightly packed RGBA8 data.

/// Endpoint search effort. All levels produce the same BC block layout and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quality {
    Fast,
    Balanced,
    High,
}

fn rgb565([r, g, b]: [u8; 3]) -> u16 {
    let quantize = |v: u8, max: u16| (u16::from(v) * max + 127) / 255;
    (quantize(r, 31) << 11) | (quantize(g, 63) << 5) | quantize(b, 31)
}

fn expand565(color: u16) -> [u8; 3] {
    let r = ((color >> 11) & 31) as u8;
    let g = ((color >> 5) & 63) as u8;
    let b = (color & 31) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}

fn encode_block(pixels: &[[u8; 3]; 16], quality: Quality) -> [u8; 8] {
    // Pick actual colors at the ends of the block's range, not a synthetic
    // color whose individual channels may come from different pixels.
    let luma = |[r, g, b]: [u8; 3]| 54 * u32::from(r) + 183 * u32::from(g) + 19 * u32::from(b);
    let mut low = pixels[0];
    let mut high = low;
    for &rgb in &pixels[1..] {
        if luma(rgb) < luma(low) {
            low = rgb;
        }
        if luma(rgb) > luma(high) {
            high = rgb;
        }
    }
    let mut best = fit_colors(pixels, rgb565(high), rgb565(low));
    if quality != Quality::Fast && best.error != 0 {
        for channel in 0..3 {
            let mut low = pixels[0];
            let mut high = low;
            for &pixel in &pixels[1..] {
                if pixel[channel] < low[channel] {
                    low = pixel;
                }
                if pixel[channel] > high[channel] {
                    high = pixel;
                }
            }
            keep_better(&mut best, fit_colors(pixels, rgb565(high), rgb565(low)));
        }
    }
    if quality == Quality::High && best.error != 0 {
        for _ in 0..2 {
            let original = (best.first, best.second, best.error);
            let (first, second, _) = original;
            for (shift, max) in [(11, 31), (5, 63), (0, 31)] {
                for (endpoint, other) in [(first, second), (second, first)] {
                    let channel = (endpoint >> shift) & max;
                    if channel > 0 {
                        keep_better(&mut best, fit_colors(pixels, endpoint - (1 << shift), other));
                    }
                    if channel < max {
                        keep_better(&mut best, fit_colors(pixels, endpoint + (1 << shift), other));
                    }
                }
            }
            if best.error == original.2 {
                break;
            }
        }
    }
    let mut block = [0; 8];
    block[..2].copy_from_slice(&best.first.to_le_bytes());
    block[2..4].copy_from_slice(&best.second.to_le_bytes());
    block[4..].copy_from_slice(&best.indices.to_le_bytes());
    block
}

struct ColorFit {
    first: u16,
    second: u16,
    indices: u32,
    error: u32,
}

fn keep_better(best: &mut ColorFit, candidate: ColorFit) {
    if candidate.error < best.error {
        *best = candidate;
    }
}

fn fit_colors(pixels: &[[u8; 3]; 16], mut first: u16, mut second: u16) -> ColorFit {
    if first < second {
        std::mem::swap(&mut first, &mut second);
    }
    if first == second {
        // Stay in four-color mode, including for black and white.
        if first == 0 {
            first = 1;
        } else {
            second -= 1;
        }
    }
    let palette = color_palette(first, second);
    let mut indices = 0u32;
    let mut error = 0;
    for (i, rgb) in pixels.iter().enumerate() {
        let (index, distance) = palette
            .iter()
            .enumerate()
            .map(|(index, color)| (index, color_error(*rgb, *color)))
            .min_by_key(|(_, error)| *error)
            .unwrap();
        indices |= (index as u32) << (2 * i);
        error += distance;
    }
    ColorFit { first, second, indices, error }
}

fn color_palette(first: u16, second: u16) -> [[u8; 3]; 4] {
    let a = expand565(first);
    let b = expand565(second);
    let mix = |weight: u16| {
        std::array::from_fn(|i| {
            ((weight * u16::from(a[i]) + (3 - weight) * u16::from(b[i])) / 3) as u8
        })
    };
    [a, b, mix(2), mix(1)]
}

fn color_error(rgb: [u8; 3], color: [u8; 3]) -> u32 {
    rgb.into_iter().zip(color).map(|(a, b)| u32::from(a.abs_diff(b)).pow(2)).sum()
}

/// Encode one mip. Edge blocks replicate their last valid row and column.
/// Reject alpha, malformed sizes and an output allocation that cannot be made.
#[cfg(test)]
pub(crate) fn encode_opaque_rgba8(width: usize, height: usize, bytes: &[u8]) -> Option<Vec<u8>> {
    encode_opaque_rgba8_with_quality(width, height, bytes, Quality::Fast)
}

// Also exercised by the standalone encoder benchmark while the runtime selects BC3.
#[allow(dead_code)]
pub(crate) fn encode_opaque_rgba8_with_quality(
    width: usize, height: usize, bytes: &[u8], quality: Quality,
) -> Option<Vec<u8>> {
    if bytes.chunks_exact(4).any(|pixel| pixel[3] != 255) {
        return None;
    }
    encode(width, height, bytes, |pixels| {
        encode_block(&pixels.map(rgb), quality)
    })
}

fn rgb([r, g, b, _]: [u8; 4]) -> [u8; 3] {
    [r, g, b]
}

#[cfg(test)]
pub(crate) fn encode_bc3_rgba8(width: usize, height: usize, bytes: &[u8]) -> Option<Vec<u8>> {
    encode_bc3_rgba8_with_quality(width, height, bytes, Quality::Fast)
}

pub(crate) fn encode_bc3_rgba8_with_quality(
    width: usize, height: usize, bytes: &[u8], quality: Quality,
) -> Option<Vec<u8>> {
    encode(width, height, bytes, |pixels| {
        let alpha = pixels.map(|pixel| pixel[3]);
        let max = *alpha.iter().max().unwrap();
        let min = *alpha.iter().min().unwrap();
        let mut block = [0; 16];
        block[0] = max;
        block[1] = min;
        if max != min {
            let mut palette = [max, min, 0, 0, 0, 0, 0, 0];
            for i in 1..=6u16 {
                palette[i as usize + 1] =
                    (((7 - i) * u16::from(max) + i * u16::from(min)) / 7) as u8;
            }
            let mut indices = 0u64;
            for (i, value) in alpha.into_iter().enumerate() {
                let (index, _) = palette
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| entry.abs_diff(value))
                    .unwrap();
                indices |= (index as u64) << (i * 3);
            }
            block[2..8].copy_from_slice(&indices.to_le_bytes()[..6]);
        }
        block[8..].copy_from_slice(&encode_block(&pixels.map(rgb), quality));
        block
    })
}

fn encode<const BLOCK_BYTES: usize>(
    width: usize,
    height: usize,
    bytes: &[u8],
    block: impl Fn([[u8; 4]; 16]) -> [u8; BLOCK_BYTES],
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || width.checked_mul(height)?.checked_mul(4)? != bytes.len() {
        return None;
    }
    let columns = width.div_ceil(4);
    let rows = height.div_ceil(4);
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(columns.checked_mul(rows)?.checked_mul(BLOCK_BYTES)?)
        .ok()?;
    for row in 0..rows {
        for column in 0..columns {
            let pixels = std::array::from_fn(|i| {
                let x = (column * 4 + i % 4).min(width - 1);
                let y = (row * 4 + i / 4).min(height - 1);
                let pixel = 4 * (y * width + x);
                bytes[pixel..pixel + 4].try_into().unwrap()
            });
            encoded.extend_from_slice(&block(pixels));
        }
    }
    Some(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_error(pixels: &[[u8; 3]; 16], block: &[u8]) -> u32 {
        let first = u16::from_le_bytes(block[..2].try_into().unwrap());
        let second = u16::from_le_bytes(block[2..4].try_into().unwrap());
        assert!(first > second);
        let palette = color_palette(first, second);
        let indices = u32::from_le_bytes(block[4..8].try_into().unwrap());
        pixels.iter().enumerate().map(|(i, rgb)| {
            color_error(*rgb, palette[((indices >> (i * 2)) & 3) as usize])
        }).sum()
    }

    #[test]
    fn block_compress_balanced_distinguishes_equal_luma_colors() {
        let pixels = std::array::from_fn(|i| if i < 8 { [183, 0, 0] } else { [0, 54, 0] });
        let fast = block_error(&pixels, &encode_block(&pixels, Quality::Fast));
        let balanced = block_error(&pixels, &encode_block(&pixels, Quality::Balanced));
        assert!(balanced < fast);
        assert!(block_error(&pixels, &encode_block(&pixels, Quality::High)) <= balanced);
    }

    #[test]
    fn block_compress_high_refines_quantized_endpoints() {
        let pixels = std::array::from_fn(|i| [77 + 9 * i as u8, 37 + 7 * i as u8, 200 - 12 * i as u8]);
        let balanced = block_error(&pixels, &encode_block(&pixels, Quality::Balanced));
        assert!(block_error(&pixels, &encode_block(&pixels, Quality::High)) < balanced);
    }

    #[test]
    fn block_compress_quality_preserves_bc3_alpha_and_block_size() {
        let pixels: [[u8; 4]; 16] =
            std::array::from_fn(|i| [i as u8 * 16, 73, 207, i as u8 * 15]);
        let fast = encode_bc3_rgba8(4, 4, pixels.as_flattened()).unwrap();
        for quality in [Quality::Balanced, Quality::High] {
            let encoded = encode_bc3_rgba8_with_quality(4, 4, pixels.as_flattened(), quality).unwrap();
            assert_eq!(encoded.len(), 16);
            assert_eq!(&encoded[..8], &fast[..8]);
            assert!(encode_opaque_rgba8_with_quality(4, 4, pixels.as_flattened(), quality).is_none());
        }
    }

    #[test]
    fn black_and_white_use_only_opaque_endpoints() {
        let mut rgba = [[0, 0, 0, 255]; 16];
        rgba[8..].fill([255, 255, 255, 255]);
        let encoded = encode_opaque_rgba8(4, 4, rgba.as_flattened()).unwrap();
        assert_eq!(encoded, [255, 255, 0, 0, 85, 85, 0, 0]);
    }

    #[test]
    fn edge_blocks_extend_the_last_valid_pixel() {
        let row = [
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 255],
        ];
        let encoded = encode_opaque_rgba8(5, 1, row.as_flattened()).unwrap();
        assert_eq!(encoded.len(), 16);
        assert_eq!(
            &encoded[..8],
            &encode_opaque_rgba8(4, 4, &[[0, 0, 0, 255]; 16].as_flattened()).unwrap()
        );
        assert_eq!(
            &encoded[8..],
            &encode_opaque_rgba8(4, 4, &[[255, 255, 255, 255]; 16].as_flattened()).unwrap()
        );
    }

    #[test]
    fn rejects_alpha_and_invalid_subresource_sizes() {
        assert!(encode_opaque_rgba8(1, 1, &[0, 0, 0, 254]).is_none());
        assert!(encode_opaque_rgba8(1, 1, &[0, 0, 0]).is_none());
        assert!(encode_opaque_rgba8(0, 0, &[]).is_none());
        assert!(encode_opaque_rgba8(usize::MAX, 4, &[]).is_none());
    }

    #[test]
    fn bc3_stores_alpha_endpoints_and_interpolated_indices() {
        let palette = [210, 0, 180, 150, 120, 90, 60, 30];
        let rgba: [[u8; 4]; 16] = std::array::from_fn(|i| [255, 255, 255, palette[i % 8]]);
        let encoded = encode_bc3_rgba8(4, 4, rgba.as_flattened()).unwrap();
        assert_eq!(&encoded[..2], &[210, 0]);
        let mut indices = [0; 8];
        indices[..6].copy_from_slice(&encoded[2..8]);
        let indices = u64::from_le_bytes(indices);
        for i in 0..16 {
            assert_eq!((indices >> (3 * i)) & 7, (i % 8) as u64);
        }
        assert_eq!(
            &encode_bc3_rgba8(1, 1, &[255, 255, 255, 127]).unwrap()[..8],
            &[127, 127, 0, 0, 0, 0, 0, 0]
        );
    }
}
