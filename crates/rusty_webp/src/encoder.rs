//! Encoding of WebP images.
use std::collections::BinaryHeap;
use std::io::{self, Write};
use std::slice::ChunksExact;

use quick_error::quick_error;

/// Color type of the image.
///
/// Note that the WebP format doesn't have a concept of color type. All images are encoded as RGBA
/// and some decoders may treat them as such. This enum is used to indicate the color type of the
/// input data provided to the encoder, which can help improve compression ratio.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColorType {
    /// Opaque image with a single luminance byte per pixel.
    L8,
    /// Image with a luminance and alpha byte per pixel.
    La8,
    /// Opaque image with a red, green, and blue byte per pixel.
    Rgb8,
    /// Image with a red, green, blue, and alpha byte per pixel.
    Rgba8,
}

quick_error! {
    /// Error that can occur during encoding.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum EncodingError {
        /// An IO error occurred.
        IoError(err: io::Error) {
            from()
            display("IO error: {}", err)
            source(err)
        }

        /// The image dimensions are not allowed by the WebP format.
        InvalidDimensions {
            display("Invalid dimensions")
        }
    }
}

struct BitWriter<W> {
    writer: W,
    buffer: u64,
    nbits: u8,
}

impl<W: Write> BitWriter<W> {
    fn write_bits(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        debug_assert!(nbits <= 64);

        // `self.nbits` is below 64 between calls (asserted on the way out),
        // so the shift is in range and `self.nbits + nbits <= 127` fits `u8`.
        // Both are spelled wrapping so a build with `overflow-checks = true`
        // does not test them on every symbol written; neither ever wraps.
        debug_assert!(self.nbits < 64);
        self.buffer |= bits.wrapping_shl(u32::from(self.nbits));
        self.nbits = self.nbits.wrapping_add(nbits);

        if self.nbits >= 64 {
            self.writer.write_all(&self.buffer.to_le_bytes())?;
            // `self.nbits >= 64` here, and what is left of it after the
            // flush is below `nbits` (the old count was below 64): neither
            // subtraction can go negative.
            self.nbits = self.nbits.wrapping_sub(64);
            self.buffer = bits
                .checked_shr(u32::from(nbits.wrapping_sub(self.nbits)))
                .unwrap_or(0);
        }
        debug_assert!(self.nbits < 64);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.nbits % 8 != 0 {
            self.write_bits(0, 8 - self.nbits % 8)?;
        }
        if self.nbits > 0 {
            self.writer
                .write_all(&self.buffer.to_le_bytes()[..self.nbits as usize / 8])
                .unwrap();
            self.buffer = 0;
            self.nbits = 0;
        }
        Ok(())
    }
}

fn write_single_entry_huffman_tree<W: Write>(w: &mut BitWriter<W>, symbol: u8) -> io::Result<()> {
    w.write_bits(1, 2)?;
    if symbol <= 1 {
        w.write_bits(0, 1)?;
        w.write_bits(u64::from(symbol), 1)?;
    } else {
        w.write_bits(1, 1)?;
        w.write_bits(u64::from(symbol), 8)?;
    }
    Ok(())
}

fn build_huffman_tree(
    frequencies: &[u32],
    lengths: &mut [u8],
    codes: &mut [u16],
    length_limit: u8,
) -> bool {
    assert_eq!(frequencies.len(), lengths.len());
    assert_eq!(frequencies.len(), codes.len());

    if frequencies.iter().filter(|&&f| f > 0).count() <= 1 {
        lengths.fill(0);
        codes.fill(0);
        return false;
    }

    #[derive(Eq, PartialEq, Copy, Clone, Debug)]
    struct Item(u32, u16);
    impl Ord for Item {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.0.cmp(&self.0)
        }
    }
    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    // Build a huffman tree. There are fewer used symbols (heap entries)
    // and fewer internal nodes than symbols, so each buffer is sized once.
    // The heap is built from a vector exactly as `from_iter` builds it, so
    // ties pop in the same order.
    let mut internal_nodes = Vec::with_capacity(frequencies.len());
    let mut leaves = Vec::with_capacity(frequencies.len());
    leaves.extend(
        frequencies
            .iter()
            .enumerate()
            .filter(|(_, &frequency)| frequency > 0)
            .map(|(i, &frequency)| Item(frequency, i as u16)),
    );
    let mut nodes = BinaryHeap::from(leaves);
    while nodes.len() > 1 {
        let Item(frequency1, index1) = nodes.pop().unwrap();
        let mut root = nodes.peek_mut().unwrap();
        internal_nodes.push((index1, root.1));
        *root = Item(
            frequency1 + root.0,
            internal_nodes.len() as u16 + frequencies.len() as u16 - 1,
        );
    }

    // Walk the tree to assign code lengths
    lengths.fill(0);
    // depth-first: never more than one entry per tree level plus one
    let mut stack = Vec::with_capacity(frequencies.len());
    stack.push((nodes.pop().unwrap().1, 0));
    while let Some((node, depth)) = stack.pop() {
        let node = node as usize;
        if node < frequencies.len() {
            lengths[node] = depth as u8;
        } else {
            let (left, right) = internal_nodes[node - frequencies.len()];
            stack.push((left, depth + 1));
            stack.push((right, depth + 1));
        }
    }

    // Limit the codes to length length_limit
    let mut max_length = 0;
    for &length in lengths.iter() {
        max_length = max_length.max(length);
    }
    if max_length > length_limit {
        let mut counts = [0u32; 16];
        for &length in lengths.iter() {
            counts[length.min(length_limit) as usize] += 1;
        }

        let mut total = 0;
        for (i, count) in counts
            .iter()
            .enumerate()
            .skip(1)
            .take(length_limit as usize)
        {
            total += count << (length_limit as usize - i);
        }

        while total > 1u32 << length_limit {
            let mut i = length_limit as usize - 1;
            while counts[i] == 0 {
                i -= 1;
            }
            counts[i] -= 1;
            counts[length_limit as usize] -= 1;
            counts[i + 1] += 2;
            total -= 1;
        }

        // assign new lengths
        let mut len = length_limit;
        let mut indexes = frequencies.iter().copied().enumerate().collect::<Vec<_>>();
        indexes.sort_unstable_by_key(|&(_, frequency)| frequency);
        for &(i, frequency) in &indexes {
            if frequency > 0 {
                while counts[len as usize] == 0 {
                    len -= 1;
                }
                lengths[i] = len;
                counts[len as usize] -= 1;
            }
        }
    }

    // Assign codes
    codes.fill(0);
    let mut code = 0u32;
    for len in 1..=length_limit {
        for (i, &length) in lengths.iter().enumerate() {
            if length == len {
                codes[i] = (code as u16).reverse_bits() >> (16 - len);
                code += 1;
            }
        }
        code <<= 1;
    }
    assert_eq!(code, 2 << length_limit);

    true
}

fn write_huffman_tree<W: Write>(
    w: &mut BitWriter<W>,
    frequencies: &[u32],
    lengths: &mut [u8],
    codes: &mut [u16],
) -> io::Result<()> {
    if !build_huffman_tree(frequencies, lengths, codes, 15) {
        let symbol = frequencies
            .iter()
            .position(|&frequency| frequency > 0)
            .unwrap_or(0);
        return write_single_entry_huffman_tree(w, symbol as u8);
    }

    let mut code_length_lengths = [0u8; 16];
    let mut code_length_codes = [0u16; 16];
    let mut code_length_frequencies = [0u32; 16];
    for &length in lengths.iter() {
        code_length_frequencies[length as usize] += 1;
    }
    let single_code_length_length = !build_huffman_tree(
        &code_length_frequencies,
        &mut code_length_lengths,
        &mut code_length_codes,
        7,
    );

    const CODE_LENGTH_ORDER: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];

    // Write the huffman tree
    w.write_bits(0, 1)?; // normal huffman tree
    w.write_bits(19 - 4, 4)?; // num_code_lengths - 4

    for i in CODE_LENGTH_ORDER {
        if i > 15 || code_length_frequencies[i] == 0 {
            w.write_bits(0, 3)?;
        } else if single_code_length_length {
            w.write_bits(1, 3)?;
        } else {
            w.write_bits(u64::from(code_length_lengths[i]), 3)?;
        }
    }

    match lengths.len() {
        256 => {
            w.write_bits(1, 1)?; // max_symbol is stored
            w.write_bits(3, 3)?; // max_symbol_nbits / 2 - 2
            w.write_bits(254, 8)?; // max_symbol - 2
        }
        // Any other alphabet (280 lengths, 280+cache greens, 40 distances):
        // no max_symbol cap, code lengths run over the whole alphabet.
        _ => w.write_bits(0, 1)?,
    }

    // Write the huffman codes
    if !single_code_length_length {
        for &len in lengths.iter() {
            w.write_bits(
                u64::from(code_length_codes[len as usize]),
                code_length_lengths[len as usize],
            )?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// VP8L backward references + color cache (the compression machinery)
// ---------------------------------------------------------------------------

/// Minimum backward-reference length worth a copy token.
const MIN_MATCH: usize = 4;
/// Maximum backward-reference length the length prefix alphabet encodes.
const MAX_MATCH: usize = 4096;
/// Largest distance whose code (`distance + 120`) is representable by the
/// 40-symbol distance prefix alphabet (maximum value `1 << 20`).
const MAX_DIST: usize = (1 << 20) - 120;
const HASH_BITS: u32 = 18;
/// Hash-chain candidates examined per position (speed/compression knob).
const MAX_CHAIN: usize = 32;
/// A match at least this long stops the chain walk early.
const GOOD_MATCH: usize = 128;

/// One entropy-coded emission unit of the transformed image stream.
///
/// Eight bytes: a copy's length is at most [`MAX_MATCH`], so it fits a
/// `u16` beside the 32-bit distance code (with a `u32` length the token was
/// twelve bytes).
#[derive(Clone, Copy)]
enum Tok {
    /// A single ARGB pixel, spelled out through the four literal trees.
    Lit(u32),
    /// Copy `len` pixels from `dist_code` (already neighbour-mapped) back.
    Copy { len: u16, dist_code: u32 },
}
// Cannot fail at run time: a const assertion is checked at compile time.
const _: () = assert!(std::mem::size_of::<Tok>() == 8 && MAX_MATCH <= u16::MAX as usize);

/// Pack an RGBA byte quad into the ARGB word the spec hashes and matches on.
///
/// Read big-endian, the RGBA bytes are `r g b a` from the top; rotating right
/// by one byte moves the alpha to the top. One load, a byte swap and a
/// rotate, instead of four loads, three shifts and three ORs.
fn pack_argb(p: &[u8]) -> u32 {
    let rgba: [u8; 4] = p[..4].try_into().unwrap();
    u32::from_be_bytes(rgba).rotate_right(8)
}

fn hash2(a: u32, b: u32) -> usize {
    let v = (u64::from(a) << 32) | u64::from(b);
    (v.wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - HASH_BITS)) as usize
}

/// Pixel distance → VP8L distance code: the first 120 codes name close 2-D
/// neighbours (dx, dy) for the current image width; everything else is
/// `distance + 120`.
struct DistMapper {
    /// `short[d]` is the short code (1..=120) of pixel distance `d`, or 0 if
    /// it has none. The short codes name neighbours at most seven rows up,
    /// so the table is `7 * width + 9` bytes and a lookup is one load. (A
    /// `HashMap` hashed every lookup with SipHash under a per-process random
    /// key, which also made the encoder's instruction count vary from run
    /// to run.)
    short: Vec<u8>,
}

impl DistMapper {
    fn new(width: usize) -> Self {
        let distance = |dx: i8, dy: i8| i64::from(dx) + i64::from(dy) * width as i64;
        let longest = crate::lossless::DISTANCE_MAP
            .iter()
            .map(|&(dx, dy)| distance(dx, dy))
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        let mut short = vec![0u8; longest + 1];
        for (i, &(dx, dy)) in crate::lossless::DISTANCE_MAP.iter().enumerate() {
            let d = distance(dx, dy);
            // Several (dx, dy) can name one distance on narrow images: the
            // first (lowest) code wins.
            if d >= 1 && short[d as usize] == 0 {
                short[d as usize] = i as u8 + 1;
            }
        }
        Self { short }
    }

    fn code(&self, dist: usize) -> u32 {
        match self.short.get(dist) {
            Some(&code) if code != 0 => u32::from(code),
            _ => dist as u32 + 120,
        }
    }
}

/// Length or distance-code value (≥ 1) → (prefix symbol, extra-bit count,
/// extra-bit value). Inverse of the decoder's `get_copy_distance`.
fn prefix_encode(v: u32) -> (u32, u8, u32) {
    debug_assert!(v >= 1);
    if v <= 4 {
        return (v - 1, 0, 0);
    }
    let n = v - 1;
    let high = 31 - n.leading_zeros();
    let second = (n >> (high - 1)) & 1;
    let extra = (high - 1) as u8;
    (2 * high + second, extra, n & ((1 << extra) - 1))
}

/// Encoder-side model of the decoder's color cache. `filled` keeps the model
/// conservative: a hit is only claimed for values the stream actually
/// inserted, never for the decoder's zero-initialised slots.
struct CacheModel {
    /// `32 - bits`: the hash is the top `bits` bits of the product.
    shift: u32,
    /// One word per slot: the inserted value with [`Self::FILLED`] set, or
    /// zero for a slot the stream has not written yet. (A value and a
    /// separate `filled` flag meant two bounds-checked stores per insert,
    /// and an insert happens for every pixel of every copy.)
    ///
    /// Always [`Self::CAPACITY`] long, whatever the cache size: with a
    /// fixed length and a masked index the store needs no bounds check.
    slots: Box<[u64; Self::CAPACITY]>,
}

impl CacheModel {
    const FILLED: u64 = 1 << 32;
    /// The largest cache the encoder considers (10 bits).
    const CAPACITY: usize = 1 << 10;

    fn new(bits: u8) -> Self {
        assert!((1usize << bits) <= Self::CAPACITY);
        Self {
            shift: 32 - u32::from(bits),
            slots: Box::new([0; Self::CAPACITY]),
        }
    }

    /// The slot of `v`: the top `bits` bits of the hash, so always below
    /// `1 << bits`.
    #[inline(always)]
    fn index(&self, v: u32) -> usize {
        (0x1e35_a7bdu32.wrapping_mul(v) >> self.shift) as usize
    }

    #[inline(always)]
    fn hit(&self, v: u32) -> Option<usize> {
        let i = self.index(v);
        (self.slots[i] == (u64::from(v) | Self::FILLED)).then_some(i)
    }

    #[inline(always)]
    fn insert(&mut self, v: u32) {
        // The mask is a no-op (see `index`) that tells the compiler the slot
        // is in range. Only here: inserts run for every pixel of every copy,
        // where the saved check pays; on the lookup in `hit` the extra AND
        // measured a loss on photographic content.
        let i = self.index(v) & (Self::CAPACITY - 1);
        self.slots[i] = u64::from(v) | Self::FILLED;
    }
}

/// Greedy hash-chain LZ77 over the transformed ARGB pixels.
fn tokenize(px: &[u32], width: usize) -> Vec<Tok> {
    let n = px.len();
    let mapper = DistMapper::new(width);
    let mut head = vec![-1i32; 1 << HASH_BITS];
    let mut prev = vec![-1i32; n];
    // Every token covers at least one pixel, so there are at most `n`: sized
    // once, the list never regrows. (From `n / 4` it doubled twice on
    // photographic content, copying the tokens each time.)
    let mut toks = Vec::with_capacity(n);

    let extend = |c: usize, i: usize| -> usize {
        let max_len = (n - i).min(MAX_MATCH);
        // Two windows of one length (c < i, so both are in range) walked
        // together: no bounds check per pixel, unlike `px[c + l] == px[i + l]`.
        px[c..c + max_len]
            .iter()
            .zip(&px[i..i + max_len])
            .take_while(|(a, b)| a == b)
            .count()
    };

    let mut i = 0usize;
    // Consecutive positions with no usable match. Photographic residuals are
    // matchless deserts where deep chain walks are pure waste — shrink the
    // walk as the desert grows, restore it on the first match.
    let mut miss_run = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        // Distance-1 runs are the single most common reference and may not sit
        // in the current hash bucket — probe them unconditionally.
        if i >= 1 && px[i - 1] == px[i] {
            best_len = extend(i - 1, i);
            best_dist = 1;
        }

        if best_len < GOOD_MATCH && i + 1 < n {
            let depth = if miss_run > 256 {
                2
            } else if miss_run > 64 {
                8
            } else {
                MAX_CHAIN
            };
            let h = hash2(px[i], px[i + 1]);
            let mut cand = head[h];
            let mut chain = 0;
            while cand >= 0 && chain < depth {
                let c = cand as usize;
                let dist = i - c;
                if dist > MAX_DIST {
                    break;
                }
                // A candidate is only interesting if it beats the current
                // best; one load at the position past the best match rejects
                // nearly every loser. (c + best_len < n because c < i.)
                if dist != 1
                    && i + best_len < n
                    && px[c + best_len] == px[i + best_len]
                    && px[c] == px[i]
                {
                    let l = extend(c, i);
                    if l > best_len || (l == best_len && dist < best_dist) {
                        best_len = l;
                        best_dist = dist;
                    }
                    if best_len >= GOOD_MATCH {
                        break;
                    }
                }
                cand = prev[c];
                chain += 1;
            }
        }

        if best_len >= MIN_MATCH {
            miss_run = 0;
            toks.push(Tok::Copy {
                len: best_len as u16,
                dist_code: mapper.code(best_dist),
            });
            let end = i + best_len;
            let insert_end = end.min(n - 1);
            while i < insert_end {
                let h = hash2(px[i], px[i + 1]);
                prev[i] = head[h];
                head[h] = i as i32;
                i += 1;
            }
            i = end;
        } else {
            miss_run += 1;
            toks.push(Tok::Lit(px[i]));
            if i + 1 < n {
                let h = hash2(px[i], px[i + 1]);
                prev[i] = head[h];
                head[h] = i as i32;
            }
            i += 1;
        }
    }
    toks
}

/// Symbol histograms over the token stream for a given cache size, plus the
/// count of raw extra bits — everything an entropy estimate or a Huffman
/// build needs.
struct Hists {
    green: Vec<u32>, // 256 literals + 24 lengths + cache indices
    red: [u32; 256],
    blue: [u32; 256],
    alpha: [u32; 256],
    dist: [u32; 40],
    extra_bits: u64,
}

/// Colour-cache sizes (in bits; 0 = no cache) the encoder chooses between.
const CACHE_CANDIDATES: [u8; 5] = [0, 4, 6, 8, 10];

impl Hists {
    fn new(cache_bits: u8) -> Self {
        let cache_size = if cache_bits > 0 {
            1usize << cache_bits
        } else {
            0
        };
        Self {
            green: vec![0; 256 + 24 + cache_size],
            red: [0; 256],
            blue: [0; 256],
            alpha: [0; 256],
            dist: [0; 40],
            extra_bits: 0,
        }
    }
}

/// One more occurrence of a symbol. A count is at most the number of pixels
/// (16384 x 16384 = 2^28 at the encoder's size limit), so it cannot overflow;
/// the increment is spelled wrapping so a build with `overflow-checks = true`
/// does not test it for every symbol counted.
#[inline(always)]
fn bump(count: &mut u32) {
    *count = count.wrapping_add(1);
}

/// Walk the tokens as the decoder will see them and count every symbol that
/// would be written, for each of [`CACHE_CANDIDATES`] at once: one cache
/// model per candidate, all fed from a single pass. (A pass per candidate
/// walked the tokens, re-derived every prefix code and re-read every copied
/// pixel five times.)
fn histograms(toks: &[Tok], px: &[u32]) -> [Hists; 5] {
    let mut hists = CACHE_CANDIDATES.map(Hists::new);
    // the models of candidates 1.. (candidate 0 has no cache)
    let mut caches = [
        CacheModel::new(CACHE_CANDIDATES[1]),
        CacheModel::new(CACHE_CANDIDATES[2]),
        CacheModel::new(CACHE_CANDIDATES[3]),
        CacheModel::new(CACHE_CANDIDATES[4]),
    ];
    let mut pos = 0usize;
    for tok in toks {
        match *tok {
            Tok::Lit(v) => {
                let g = (v >> 8) as u8 as usize;
                let r = (v >> 16) as u8 as usize;
                let b = v as u8 as usize;
                let a = (v >> 24) as u8 as usize;

                let (plain, cached) = hists.split_at_mut(1);
                let h = &mut plain[0];
                bump(&mut h.green[g]);
                bump(&mut h.red[r]);
                bump(&mut h.blue[b]);
                bump(&mut h.alpha[a]);
                for (h, c) in cached.iter_mut().zip(&mut caches) {
                    if let Some(idx) = c.hit(v) {
                        bump(&mut h.green[280 + idx]);
                    } else {
                        bump(&mut h.green[g]);
                        bump(&mut h.red[r]);
                        bump(&mut h.blue[b]);
                        bump(&mut h.alpha[a]);
                        c.insert(v);
                    }
                }
                pos += 1;
            }
            Tok::Copy { len, dist_code } => {
                let (ls, le, _) = prefix_encode(u32::from(len));
                let (ds, de, _) = prefix_encode(dist_code);
                for h in &mut hists {
                    bump(&mut h.green[256 + ls as usize]);
                    bump(&mut h.dist[ds as usize]);
                    h.extra_bits += u64::from(le) + u64::from(de);
                }
                for &v in &px[pos..pos + len as usize] {
                    for c in &mut caches {
                        c.insert(v);
                    }
                }
                pos += len as usize;
            }
        }
    }
    hists
}

/// Shannon estimate of the coded size (bits) for one histogram set — used
/// only to choose the cache size, so a small tree-transmission constant per
/// used symbol is close enough.
fn estimate_bits(h: &Hists) -> f64 {
    let mut bits = h.extra_bits as f64;
    for hist in [&h.green[..], &h.red, &h.blue, &h.alpha, &h.dist] {
        let total: u64 = hist.iter().map(|&c| u64::from(c)).sum();
        if total == 0 {
            continue;
        }
        let mut used = 0u32;
        for &c in hist.iter().filter(|&&c| c > 0) {
            bits += f64::from(c) * (f64::from(c) / total as f64).log2().min(0.0).abs();
            used += 1;
        }
        bits += f64::from(used) * 4.0; // tree transmission, roughly
    }
    bits
}

// ---------------------------------------------------------------------------
// Per-tile predictor selection (VP8L predictor transform)
// ---------------------------------------------------------------------------

/// Tile size exponent: 16×16 predictor tiles, libwebp's default.
const PRED_BITS: usize = 4;

fn avg2(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b)) / 2) as u8
}

fn casf(a: i16, b: i16, c: i16) -> u8 {
    (a + b - c).clamp(0, 255) as u8
}

fn cash(a: i16, b: i16) -> u8 {
    (a + (a - b) / 2).clamp(0, 255) as u8
}

/// The 14 VP8L predictors, mirroring the decoder's
/// `apply_predictor_transform_*` functions exactly (RGBA channel order).
///
/// Always inlined, with a generic (not `dyn`) per-channel helper: the
/// predictor search calls this for all 14 modes of every pixel, and as an
/// out-of-line function taking `&dyn Fn` each of those was a call, a
/// run-time match on the mode and four indirect calls. Inlined into a loop
/// over the modes, each mode's arm is selected at compile time.
#[inline(always)]
fn predict(mode: u8, l: [u8; 4], t: [u8; 4], tr: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    #[inline(always)]
    fn per(f: impl Fn(usize) -> u8) -> [u8; 4] {
        [f(0), f(1), f(2), f(3)]
    }
    match mode {
        0 => [0, 0, 0, 255],
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => per(|i| avg2(avg2(l[i], tr[i]), t[i])),
        6 => per(|i| avg2(l[i], tl[i])),
        7 => per(|i| avg2(l[i], t[i])),
        8 => per(|i| avg2(tl[i], t[i])),
        9 => per(|i| avg2(t[i], tr[i])),
        10 => per(|i| avg2(avg2(l[i], tl[i]), avg2(t[i], tr[i]))),
        11 => {
            // Select: whole-pixel choice between L and T by which is closer
            // to the gradient L+T-TL, summed over all four channels.
            let mut pl = 0i16;
            let mut pt = 0i16;
            for i in 0..4 {
                let p = i16::from(l[i]) + i16::from(t[i]) - i16::from(tl[i]);
                pl += (p - i16::from(l[i])).abs();
                pt += (p - i16::from(t[i])).abs();
            }
            if pl < pt {
                l
            } else {
                t
            }
        }
        12 => per(|i| casf(i16::from(l[i]), i16::from(t[i]), i16::from(tl[i]))),
        _ => per(|i| cash((i16::from(l[i]) + i16::from(t[i])) / 2, i16::from(tl[i]))),
    }
}

/// Cost of one residual byte: distance to zero on the wrapping byte circle —
/// a cheap, monotone proxy for its entropy-coded size.
fn residual_cost(r: u8) -> u32 {
    u32::from(r.min(0u8.wrapping_sub(r)))
}

/// What [`neighbour_rows`] returns: current, left, top and top-left bytes
/// (slices of the image) and a copy of the top-right bytes.
type NeighbourRows<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a [u8], [u8; 4 << PRED_BITS]);

/// Pixels `x0..x1` (`x0 >= 1`) of row `y >= 1` as bytes, with the bytes of
/// their left, top and top-left neighbours (slices of the image, all the
/// same length) and of their top-right neighbours (a copy, valid for that
/// length).
///
/// Top-right is the row above one pixel on, except at the image's last
/// column, where it wraps to this row's first pixel, as in the decoder's
/// `i - width*4 + 4` addressing.
#[inline(always)]
fn neighbour_rows(
    pixels: &[u8],
    width: usize,
    x0: usize,
    x1: usize,
    y: usize,
) -> NeighbourRows<'_> {
    // With `1 <= x0 < x1 <= width` and `1 <= y` inside a `width`-pixel-wide
    // image, every offset below is a byte index of `pixels` (`above - 4`
    // is pixel `x0 - 1` of row `y - 1`): no step can overflow or go
    // negative, and each slice is bounds-checked anyway. Spelled wrapping
    // because this runs twice per tile row, and a build with
    // `overflow-checks = true` would test every step.
    debug_assert!(y >= 1 && x0 >= 1 && x0 < x1 && x1 <= width);
    let n = x1.wrapping_sub(x0).wrapping_mul(4);
    let row = y.wrapping_mul(width).wrapping_add(x0).wrapping_mul(4);
    let above = row.wrapping_sub(width.wrapping_mul(4));

    let mut tr = [0u8; 4 << PRED_BITS];
    if x1 == width {
        let last = n.wrapping_sub(4);
        tr[..last].copy_from_slice(&pixels[above.wrapping_add(4)..][..last]);
        let row_start = y.wrapping_mul(width).wrapping_mul(4);
        tr[last..n].copy_from_slice(&pixels[row_start..][..4]);
    } else {
        tr[..n].copy_from_slice(&pixels[above.wrapping_add(4)..][..n]);
    }
    (
        &pixels[row..][..n],
        &pixels[row.wrapping_sub(4)..][..n],
        &pixels[above..][..n],
        &pixels[above.wrapping_sub(4)..][..n],
        tr,
    )
}

/// Write one tile row's residuals under predictor `mode`: `cur - predicted`
/// per byte. Slices as in [`row_costs`].
fn row_residuals(mode: u8, out: &mut [u8], cur: &[u8], l: &[u8], t: &[u8], tr: &[u8], tl: &[u8]) {
    let n = cur.len();
    let (out, l, t, tr, tl) = (&mut out[..n], &l[..n], &t[..n], &tr[..n], &tl[..n]);

    // The index comes from a bounded range rather than `enumerate`, whose
    // counter is overflow-checked in a build with `overflow-checks = true`
    // and that check keeps the loop from vectorizing.
    #[inline(always)]
    fn fill(out: &mut [u8], cur: &[u8], predictor: impl Fn(usize) -> u8) {
        for (i, (o, &px)) in (0..out.len()).zip(out.iter_mut().zip(cur)) {
            *o = px.wrapping_sub(predictor(i));
        }
    }

    const OPAQUE_BLACK: [u8; 4] = [0, 0, 0, 255];
    match mode {
        0 => fill(out, cur, |i| OPAQUE_BLACK[i & 3]),
        1 => fill(out, cur, |i| l[i]),
        2 => fill(out, cur, |i| t[i]),
        3 => fill(out, cur, |i| tr[i]),
        4 => fill(out, cur, |i| tl[i]),
        5 => fill(out, cur, |i| avg2(avg2(l[i], tr[i]), t[i])),
        6 => fill(out, cur, |i| avg2(l[i], tl[i])),
        7 => fill(out, cur, |i| avg2(l[i], t[i])),
        8 => fill(out, cur, |i| avg2(tl[i], t[i])),
        9 => fill(out, cur, |i| avg2(t[i], tr[i])),
        10 => fill(out, cur, |i| avg2(avg2(l[i], tl[i]), avg2(t[i], tr[i]))),
        11 => {
            // select chooses a whole pixel: one pixel at a time
            for k in (0..n).step_by(4) {
                let px = |s: &[u8]| -> [u8; 4] { s[k..k + 4].try_into().unwrap() };
                let p = predict(11, px(l), px(t), px(tr), px(tl));
                for i in 0..4 {
                    out[k + i] = cur[k + i].wrapping_sub(p[i]);
                }
            }
        }
        12 => fill(out, cur, |i| {
            casf(i16::from(l[i]), i16::from(t[i]), i16::from(tl[i]))
        }),
        _ => fill(out, cur, |i| {
            cash((i16::from(l[i]) + i16::from(t[i])) / 2, i16::from(tl[i]))
        }),
    }
}

/// Add one tile row's residual cost under each of the 14 predictors to
/// `costs`. The five slices are the row's bytes and its left, top, top-right
/// and top-left neighbours' bytes (RGBA, all the same length).
///
/// Every predictor except select (11) works channel by channel, so its cost
/// is a plain loop over the row's bytes that the compiler vectorizes; the
/// per-pixel form evaluated [`predict`] fourteen times for each pixel in
/// turn. The sums are the same integers, so the chosen modes are too.
fn row_costs(costs: &mut [u32; 14], cur: &[u8], l: &[u8], t: &[u8], tr: &[u8], tl: &[u8]) {
    let n = cur.len();
    let (l, t, tr, tl) = (&l[..n], &t[..n], &tr[..n], &tl[..n]);

    // A row is at most `4 << PRED_BITS` = 64 bytes and a residual costs at
    // most 128, so the sum is at most 8192: the add cannot overflow. It is
    // spelled wrapping, and the index comes from a bounded range rather than
    // `enumerate`, because with `overflow-checks = true` either check keeps
    // the loop from vectorizing.
    #[inline(always)]
    fn sum(cur: &[u8], predictor: impl Fn(usize) -> u8) -> u32 {
        debug_assert!(cur.len() <= 4 << PRED_BITS);
        let mut cost = 0u32;
        for (i, &px) in (0..cur.len()).zip(cur) {
            cost = cost.wrapping_add(residual_cost(px.wrapping_sub(predictor(i))));
        }
        cost
    }

    const OPAQUE_BLACK: [u8; 4] = [0, 0, 0, 255];
    // select chooses a whole pixel: one pixel at a time. The row's cost is
    // at most 64 * 128 (see `sum`), so the running total is spelled
    // wrapping for the same reason.
    let mut select = 0u32;
    for k in (0..n).step_by(4) {
        let px = |s: &[u8]| -> [u8; 4] { s[k..k + 4].try_into().unwrap() };
        let p = predict(11, px(l), px(t), px(tr), px(tl));
        for i in 0..4 {
            select = select.wrapping_add(residual_cost(cur[k + i].wrapping_sub(p[i])));
        }
    }
    let row = [
        sum(cur, |i| OPAQUE_BLACK[i & 3]),
        sum(cur, |i| l[i]),
        sum(cur, |i| t[i]),
        sum(cur, |i| tr[i]),
        sum(cur, |i| tl[i]),
        sum(cur, |i| avg2(avg2(l[i], tr[i]), t[i])),
        sum(cur, |i| avg2(l[i], tl[i])),
        sum(cur, |i| avg2(l[i], t[i])),
        sum(cur, |i| avg2(tl[i], t[i])),
        sum(cur, |i| avg2(t[i], tr[i])),
        sum(cur, |i| avg2(avg2(l[i], tl[i]), avg2(t[i], tr[i]))),
        select,
        sum(cur, |i| {
            casf(i16::from(l[i]), i16::from(t[i]), i16::from(tl[i]))
        }),
        sum(cur, |i| {
            cash((i16::from(l[i]) + i16::from(t[i])) / 2, i16::from(tl[i]))
        }),
    ];
    // A tile has at most 16 rows of at most 8192 each, so a tile's total
    // stays below 2^18: wrapping, as in `sum`, and it never wraps.
    for (cost, r) in costs.iter_mut().zip(row) {
        *cost = cost.wrapping_add(r);
    }
}

/// Choose one predictor per 16×16 tile (summed wrap-distance of residuals),
/// then produce the residual image plus the predictor sub-image (mode in the
/// green channel, as the decoder reads it).
fn predictor_select(
    pixels: &[u8],
    width: usize,
    height: usize,
) -> (Vec<u8>, Vec<u32>, usize, usize) {
    let bw = width.div_ceil(1 << PRED_BITS);
    let bh = height.div_ceil(1 << PRED_BITS);
    let mut modes = vec![2u8; bw * bh];

    for by in 0..bh {
        for bx in 0..bw {
            let y0 = (by << PRED_BITS).max(1);
            let y1 = ((by + 1) << PRED_BITS).min(height);
            let x0 = (bx << PRED_BITS).max(1);
            let x1 = ((bx + 1) << PRED_BITS).min(width);
            if y0 >= y1 || x0 >= x1 {
                continue; // border-only tile: mode never used
            }
            let mut costs = [0u32; 14];
            let n = (x1 - x0) * 4;
            for y in y0..y1 {
                let (cur, l, t, tl, tr) = neighbour_rows(pixels, width, x0, x1, y);
                let tr = &tr[..n];
                row_costs(&mut costs, cur, l, t, tr, tl);
            }
            let best = costs
                .iter()
                .enumerate()
                .min_by_key(|&(_, c)| *c)
                .map(|(m, _)| m as u8)
                .unwrap_or(2);
            modes[by * bw + bx] = best;
        }
    }

    // Residual pass: border rules first (fixed predictors), tile modes inside.
    let mut out = pixels.to_vec();
    out[3] = out[3].wrapping_sub(255);
    for x in 1..width {
        for i in 0..4 {
            out[x * 4 + i] = pixels[x * 4 + i].wrapping_sub(pixels[(x - 1) * 4 + i]);
        }
    }
    for y in 1..height {
        for i in 0..4 {
            out[y * width * 4 + i] =
                pixels[y * width * 4 + i].wrapping_sub(pixels[(y - 1) * width * 4 + i]);
        }
        // One tile row at a time: the mode is fixed across it, so it is
        // matched once and the residuals are a loop over the row's bytes.
        for bx in 0..bw {
            let x0 = (bx << PRED_BITS).max(1);
            let x1 = ((bx + 1) << PRED_BITS).min(width);
            if x0 >= x1 {
                continue;
            }
            let mode = modes[(y >> PRED_BITS) * bw + bx];
            let n = (x1 - x0) * 4;
            let (cur, l, t, tl, tr) = neighbour_rows(pixels, width, x0, x1, y);
            let residuals = &mut out[(y * width + x0) * 4..][..n];
            row_residuals(mode, residuals, cur, l, t, &tr[..n], tl);
        }
    }

    // Predictor sub-image: ARGB with the mode in green, opaque alpha.
    let pred_px: Vec<u32> = modes
        .iter()
        .map(|&m| 0xff00_0000 | (u32::from(m) << 8))
        .collect();
    (out, pred_px, bw, bh)
}

/// Tokenize, pick the color-cache size by entropy estimate, then write the
/// cache header, the meta-huffman bit (main image streams only — transform
/// sub-images have none), the five Huffman trees, and the tokens.
fn write_backref_stream<W: Write>(
    w: &mut BitWriter<W>,
    px: &[u32],
    width: usize,
    is_main: bool,
) -> Result<(), EncodingError> {
    let toks = tokenize(px, width);

    let mut best: Option<(u8, f64, Hists)> = None;
    for (bits, h) in CACHE_CANDIDATES.into_iter().zip(histograms(&toks, px)) {
        let cost = estimate_bits(&h);
        if best.as_ref().is_none_or(|(_, c, _)| cost < *c) {
            best = Some((bits, cost, h));
        }
    }
    let (cache_bits, _, mut h) = best.expect("candidate list is non-empty");
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };

    // The simple-tree format stores 8-bit symbols only. A green tree whose
    // single used symbol is a length/cache code (≥ 256) cannot take that
    // form; keeping an unused literal alive forces the general format.
    // (Unreachable in practice — the first token is always a literal — but
    // cheap insurance beats a corrupt file.)
    if h.green[256..].iter().any(|&c| c > 0) && h.green.iter().filter(|&&c| c > 0).count() == 1 {
        h.green[0] = 1;
    }

    // color cache
    if cache_bits > 0 {
        w.write_bits(1, 1)?;
        w.write_bits(u64::from(cache_bits), 4)?;
    } else {
        w.write_bits(0, 1)?;
    }

    // meta-huffman codes (main image only; sub-images carry no such bit)
    if is_main {
        w.write_bits(0x0, 1)?;
    }

    let glen = 256 + 24 + cache_size;
    let mut lengths_g = vec![0u8; glen];
    let mut codes_g = vec![0u16; glen];
    let mut lengths_r = [0u8; 256];
    let mut codes_r = [0u16; 256];
    let mut lengths_b = [0u8; 256];
    let mut codes_b = [0u16; 256];
    let mut lengths_a = [0u8; 256];
    let mut codes_a = [0u16; 256];
    let mut lengths_d = [0u8; 40];
    let mut codes_d = [0u16; 40];
    write_huffman_tree(w, &h.green, &mut lengths_g, &mut codes_g)?;
    write_huffman_tree(w, &h.red, &mut lengths_r, &mut codes_r)?;
    write_huffman_tree(w, &h.blue, &mut lengths_b, &mut codes_b)?;
    write_huffman_tree(w, &h.alpha, &mut lengths_a, &mut codes_a)?;
    write_huffman_tree(w, &h.dist, &mut lengths_d, &mut codes_d)?;

    let mut cache = (cache_bits > 0).then(|| CacheModel::new(cache_bits));
    let mut pos = 0usize;
    for tok in &toks {
        match *tok {
            Tok::Lit(v) => {
                if let Some(idx) = cache.as_ref().and_then(|c| c.hit(v)) {
                    let s = 280 + idx;
                    w.write_bits(u64::from(codes_g[s]), lengths_g[s])?;
                } else {
                    let g = (v >> 8) as u8 as usize;
                    let r = (v >> 16) as u8 as usize;
                    let b = v as u8 as usize;
                    let a = (v >> 24) as u8 as usize;
                    w.write_bits(u64::from(codes_g[g]), lengths_g[g])?;
                    w.write_bits(u64::from(codes_r[r]), lengths_r[r])?;
                    w.write_bits(u64::from(codes_b[b]), lengths_b[b])?;
                    w.write_bits(u64::from(codes_a[a]), lengths_a[a])?;
                    if let Some(c) = cache.as_mut() {
                        c.insert(v);
                    }
                }
                pos += 1;
            }
            Tok::Copy { len, dist_code } => {
                let (ls, le, lv) = prefix_encode(u32::from(len));
                let s = 256 + ls as usize;
                w.write_bits(u64::from(codes_g[s]), lengths_g[s])?;
                w.write_bits(u64::from(lv), le)?;
                let (ds, de, dv) = prefix_encode(dist_code);
                w.write_bits(u64::from(codes_d[ds as usize]), lengths_d[ds as usize])?;
                w.write_bits(u64::from(dv), de)?;
                if let Some(c) = cache.as_mut() {
                    for &v in &px[pos..pos + len as usize] {
                        c.insert(v);
                    }
                }
                pos += len as usize;
            }
        }
    }
    Ok(())
}

const fn length_to_symbol(len: u16) -> (u16, u8) {
    let len = len - 1;
    let highest_bit = len.ilog2() as u16;
    let second_highest_bit = (len >> (highest_bit - 1)) & 1;
    let extra_bits = highest_bit - 1;
    let symbol = 2 * highest_bit + second_highest_bit;
    (symbol, extra_bits as u8)
}

#[inline(always)]
fn count_run(
    pixel: &[u8],
    it: &mut std::iter::Peekable<ChunksExact<u8>>,
    frequencies1: &mut [u32; 280],
) {
    let mut run_length = 0;
    while run_length < 4096 && it.peek() == Some(&pixel) {
        run_length += 1;
        it.next();
    }
    if run_length > 0 {
        if run_length <= 4 {
            let symbol = 256 + run_length - 1;
            frequencies1[symbol] += 1;
        } else {
            let (symbol, _extra_bits) = length_to_symbol(run_length as u16);
            frequencies1[256 + symbol as usize] += 1;
        }
    }
}

#[inline(always)]
fn write_run<W: Write>(
    w: &mut BitWriter<W>,
    pixel: &[u8],
    it: &mut std::iter::Peekable<ChunksExact<u8>>,
    codes1: &[u16; 280],
    lengths1: &[u8; 280],
) -> io::Result<()> {
    let mut run_length = 0;
    while run_length < 4096 && it.peek() == Some(&pixel) {
        run_length += 1;
        it.next();
    }
    if run_length > 0 {
        if run_length <= 4 {
            let symbol = 256 + run_length - 1;
            w.write_bits(u64::from(codes1[symbol]), lengths1[symbol])?;
        } else {
            let (symbol, extra_bits) = length_to_symbol(run_length as u16);
            w.write_bits(
                u64::from(codes1[256 + symbol as usize]),
                lengths1[256 + symbol as usize],
            )?;
            w.write_bits(
                (run_length as u64 - 1) & ((1 << extra_bits) - 1),
                extra_bits,
            )?;
        }
    }
    Ok(())
}

/// Allows fine-tuning some encoder parameters.
///
/// Pass to [`WebPEncoder::set_params()`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EncoderParams {
    /// Use a predictor transform. Enabled by default.
    pub use_predictor_transform: bool,
    /// Search for LZ77 backward references and color-cache hits (the VP8L
    /// compression machinery) instead of emitting literals with same-pixel
    /// runs only. Enabled by default; disable for the fastest possible encode.
    pub use_backrefs: bool,
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            use_predictor_transform: true,
            use_backrefs: true,
        }
    }
}

/// Encode image data with the indicated color type.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
fn encode_frame<W: Write>(
    writer: W,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    params: EncoderParams,
) -> Result<(), EncodingError> {
    let w = &mut BitWriter {
        writer,
        buffer: 0,
        nbits: 0,
    };

    let (is_color, is_alpha, bytes_per_pixel) = match color {
        ColorType::L8 => (false, false, 1),
        ColorType::La8 => (false, true, 2),
        ColorType::Rgb8 => (true, false, 3),
        ColorType::Rgba8 => (true, true, 4),
    };

    assert_eq!(
        (u64::from(width) * u64::from(height)).saturating_mul(bytes_per_pixel),
        data.len() as u64
    );

    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(EncodingError::InvalidDimensions);
    }

    w.write_bits(0x2f, 8)?; // signature
    w.write_bits(u64::from(width) - 1, 14)?;
    w.write_bits(u64::from(height) - 1, 14)?;

    w.write_bits(u64::from(is_alpha), 1)?; // alpha used
    w.write_bits(0x0, 3)?; // version

    // subtract green transform
    w.write_bits(0b101, 3)?;

    // expand to RGBA
    let mut pixels = match color {
        ColorType::L8 => data.iter().flat_map(|&p| [p, p, p, 255]).collect(),
        ColorType::La8 => data
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        ColorType::Rgb8 => data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        ColorType::Rgba8 => data.to_vec(),
    };

    // compute subtract green transform
    for pixel in pixels.chunks_exact_mut(4) {
        pixel[0] = pixel[0].wrapping_sub(pixel[1]);
        pixel[2] = pixel[2].wrapping_sub(pixel[1]);
    }

    if params.use_backrefs {
        // Content dispatch for the predictor search: on run-heavy material
        // (screen captures, flat art) LZ77 already models the redundancy and
        // the 14-way per-tile search costs ~8× the whole encode for a few
        // percent of size — one fixed predictor wins there. Photographic
        // content is the opposite: per-tile selection is worth ~20-30%.
        let mut sampled = 0u32;
        let mut repeats = 0u32;
        let mut i = 4usize;
        while (i + 1) * 4 <= pixels.len() {
            sampled += 1;
            if pixels[i * 4..(i + 1) * 4] == pixels[(i - 1) * 4..i * 4] {
                repeats += 1;
            }
            i += 29;
        }
        // Small images take the search unconditionally: its cost is
        // negligible there and it still buys ~10% on small screen art.
        let run_heavy = sampled > 0 && repeats * 4 >= sampled && pixels.len() / 4 > (1 << 18);

        let residuals = if params.use_predictor_transform && !run_heavy {
            // Per-tile predictor transform: present=1, type=00 (predictor),
            // size_bits=2 (16-pixel tiles), then the predictor sub-image as
            // its own entropy-coded stream.
            let (residuals, pred_px, bw, _bh) =
                predictor_select(&pixels, width as usize, height as usize);
            w.write_bits(0b010001, 6)?;
            write_backref_stream(w, &pred_px, bw, false)?;
            residuals
        } else if params.use_predictor_transform {
            // One fixed predictor (mode 2, top) for the whole image: 512-px
            // tiles and a single-entry mode tree, then the same in-place
            // residual computation the runs-only path uses.
            w.write_bits(0b111001, 6)?;
            w.write_bits(0x0, 1)?; // no color cache
            write_single_entry_huffman_tree(w, 2)?;
            for _ in 0..4 {
                write_single_entry_huffman_tree(w, 0)?;
            }
            let mut px = pixels;
            let row_bytes = width as usize * 4;
            for y in (1..height as usize).rev() {
                let (prev, current) =
                    px[(y - 1) * row_bytes..][..row_bytes * 2].split_at_mut(row_bytes);
                for (c, p) in current.iter_mut().zip(prev) {
                    *c = c.wrapping_sub(*p);
                }
            }
            for i in (4..row_bytes).rev() {
                px[i] = px[i].wrapping_sub(px[i - 4]);
            }
            px[3] = px[3].wrapping_sub(255);
            px
        } else {
            pixels
        };

        // transforms done
        w.write_bits(0x0, 1)?;

        let px: Vec<u32> = residuals.chunks_exact(4).map(pack_argb).collect();
        write_backref_stream(w, &px, width as usize, true)?;
        w.flush()?;
        return Ok(());
    }

    // ---- legacy runs-only path (fastest possible encode) ----

    // predictor transform (single fixed predictor for the whole image)
    if params.use_predictor_transform {
        w.write_bits(0b111001, 6)?;
        w.write_bits(0x0, 1)?; // no color cache
        write_single_entry_huffman_tree(w, 2)?;
        for _ in 0..4 {
            write_single_entry_huffman_tree(w, 0)?;
        }
    }

    // transforms done
    w.write_bits(0x0, 1)?;

    // compute predictor transform
    if params.use_predictor_transform {
        let row_bytes = width as usize * 4;
        for y in (1..height as usize).rev() {
            let (prev, current) =
                pixels[(y - 1) * row_bytes..][..row_bytes * 2].split_at_mut(row_bytes);
            for (c, p) in current.iter_mut().zip(prev) {
                *c = c.wrapping_sub(*p);
            }
        }
        for i in (4..row_bytes).rev() {
            pixels[i] = pixels[i].wrapping_sub(pixels[i - 4]);
        }
        pixels[3] = pixels[3].wrapping_sub(255);
    }

    // color cache
    w.write_bits(0x0, 1)?;

    // meta-huffman codes
    w.write_bits(0x0, 1)?;

    // compute frequencies
    let mut frequencies0 = [0u32; 256];
    let mut frequencies1 = [0u32; 280];
    let mut frequencies2 = [0u32; 256];
    let mut frequencies3 = [0u32; 256];
    let mut it = pixels.chunks_exact(4).peekable();
    match color {
        ColorType::L8 => {
            frequencies0[0] = 1;
            frequencies2[0] = 1;
            frequencies3[0] = 1;
            while let Some(pixel) = it.next() {
                frequencies1[pixel[1] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::La8 => {
            frequencies0[0] = 1;
            frequencies2[0] = 1;
            while let Some(pixel) = it.next() {
                frequencies1[pixel[1] as usize] += 1;
                frequencies3[pixel[3] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::Rgb8 => {
            frequencies3[0] = 1;
            while let Some(pixel) = it.next() {
                frequencies0[pixel[0] as usize] += 1;
                frequencies1[pixel[1] as usize] += 1;
                frequencies2[pixel[2] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::Rgba8 => {
            while let Some(pixel) = it.next() {
                frequencies0[pixel[0] as usize] += 1;
                frequencies1[pixel[1] as usize] += 1;
                frequencies2[pixel[2] as usize] += 1;
                frequencies3[pixel[3] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
    }

    // compute and write huffman codes
    let mut lengths0 = [0u8; 256];
    let mut lengths1 = [0u8; 280];
    let mut lengths2 = [0u8; 256];
    let mut lengths3 = [0u8; 256];
    let mut codes0 = [0u16; 256];
    let mut codes1 = [0u16; 280];
    let mut codes2 = [0u16; 256];
    let mut codes3 = [0u16; 256];
    write_huffman_tree(w, &frequencies1, &mut lengths1, &mut codes1)?;
    if is_color {
        write_huffman_tree(w, &frequencies0, &mut lengths0, &mut codes0)?;
        write_huffman_tree(w, &frequencies2, &mut lengths2, &mut codes2)?;
    } else {
        write_single_entry_huffman_tree(w, 0)?;
        write_single_entry_huffman_tree(w, 0)?;
    }
    if is_alpha {
        write_huffman_tree(w, &frequencies3, &mut lengths3, &mut codes3)?;
    } else if params.use_predictor_transform {
        write_single_entry_huffman_tree(w, 0)?;
    } else {
        write_single_entry_huffman_tree(w, 255)?;
    }
    write_single_entry_huffman_tree(w, 1)?;

    // Write image data
    let mut it = pixels.chunks_exact(4).peekable();
    match color {
        ColorType::L8 => {
            while let Some(pixel) = it.next() {
                w.write_bits(
                    u64::from(codes1[pixel[1] as usize]),
                    lengths1[pixel[1] as usize],
                )?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
        ColorType::La8 => {
            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len3 = lengths3[pixel[3] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes3[pixel[3] as usize]) << len1);

                w.write_bits(code, len1 + len3)?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
        ColorType::Rgb8 => {
            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len0 = lengths0[pixel[0] as usize];
                let len2 = lengths2[pixel[2] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes0[pixel[0] as usize]) << len1)
                    | (u64::from(codes2[pixel[2] as usize]) << (len1 + len0));

                w.write_bits(code, len1 + len0 + len2)?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
        ColorType::Rgba8 => {
            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len0 = lengths0[pixel[0] as usize];
                let len2 = lengths2[pixel[2] as usize];
                let len3 = lengths3[pixel[3] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes0[pixel[0] as usize]) << len1)
                    | (u64::from(codes2[pixel[2] as usize]) << (len1 + len0))
                    | (u64::from(codes3[pixel[3] as usize]) << (len1 + len0 + len2));

                w.write_bits(code, len1 + len0 + len2 + len3)?;
                write_run(w, pixel, &mut it, &codes1, &lengths1)?;
            }
        }
    }

    w.flush()?;
    Ok(())
}

const fn chunk_size(inner_bytes: usize) -> u32 {
    if inner_bytes % 2 == 1 {
        (inner_bytes + 1) as u32 + 8
    } else {
        inner_bytes as u32 + 8
    }
}

fn write_chunk<W: Write>(mut w: W, name: &[u8], data: &[u8]) -> io::Result<()> {
    debug_assert!(name.len() == 4);

    w.write_all(name)?;
    w.write_all(&(data.len() as u32).to_le_bytes())?;
    w.write_all(data)?;
    if data.len() % 2 == 1 {
        w.write_all(&[0])?;
    }
    Ok(())
}

/// WebP Encoder.
pub struct WebPEncoder<W> {
    writer: W,
    icc_profile: Vec<u8>,
    exif_metadata: Vec<u8>,
    xmp_metadata: Vec<u8>,
    params: EncoderParams,
}

impl<W: Write> WebPEncoder<W> {
    /// Create a new encoder that writes its output to `w`.
    ///
    /// Only supports "VP8L" lossless encoding.
    pub fn new(w: W) -> Self {
        Self {
            writer: w,
            icc_profile: Vec::new(),
            exif_metadata: Vec::new(),
            xmp_metadata: Vec::new(),
            params: EncoderParams::default(),
        }
    }

    /// Set the ICC profile to use for the image.
    pub fn set_icc_profile(&mut self, icc_profile: Vec<u8>) {
        self.icc_profile = icc_profile;
    }

    /// Set the EXIF metadata to use for the image.
    pub fn set_exif_metadata(&mut self, exif_metadata: Vec<u8>) {
        self.exif_metadata = exif_metadata;
    }

    /// Set the XMP metadata to use for the image.
    pub fn set_xmp_metadata(&mut self, xmp_metadata: Vec<u8>) {
        self.xmp_metadata = xmp_metadata;
    }

    /// Set the `EncoderParams` to use.
    pub fn set_params(&mut self, params: EncoderParams) {
        self.params = params;
    }

    /// Encode image data with the indicated color type.
    ///
    /// # Panics
    ///
    /// Panics if the image data is not of the indicated dimensions.
    pub fn encode(
        mut self,
        data: &[u8],
        width: u32,
        height: u32,
        color: ColorType,
    ) -> Result<(), EncodingError> {
        let mut frame = Vec::new();
        encode_frame(&mut frame, data, width, height, color, self.params)?;

        // If the image has no metadata, it can be encoded with the "simple" WebP container format.
        if self.icc_profile.is_empty()
            && self.exif_metadata.is_empty()
            && self.xmp_metadata.is_empty()
        {
            self.writer.write_all(b"RIFF")?;
            self.writer
                .write_all(&(chunk_size(frame.len()) + 4).to_le_bytes())?;
            self.writer.write_all(b"WEBP")?;
            write_chunk(&mut self.writer, b"VP8L", &frame)?;
        } else {
            let mut total_bytes = 22 + chunk_size(frame.len());
            if !self.icc_profile.is_empty() {
                total_bytes += chunk_size(self.icc_profile.len());
            }
            if !self.exif_metadata.is_empty() {
                total_bytes += chunk_size(self.exif_metadata.len());
            }
            if !self.xmp_metadata.is_empty() {
                total_bytes += chunk_size(self.xmp_metadata.len());
            }

            let mut flags = 0;
            if !self.xmp_metadata.is_empty() {
                flags |= 1 << 2;
            }
            if !self.exif_metadata.is_empty() {
                flags |= 1 << 3;
            }
            if let ColorType::La8 | ColorType::Rgba8 = color {
                flags |= 1 << 4;
            }
            if !self.icc_profile.is_empty() {
                flags |= 1 << 5;
            }

            self.writer.write_all(b"RIFF")?;
            self.writer.write_all(&total_bytes.to_le_bytes())?;
            self.writer.write_all(b"WEBP")?;

            let mut vp8x = Vec::new();
            vp8x.write_all(&[flags])?; // flags
            vp8x.write_all(&[0; 3])?; // reserved
            vp8x.write_all(&(width - 1).to_le_bytes()[..3])?; // canvas width
            vp8x.write_all(&(height - 1).to_le_bytes()[..3])?; // canvas height
            write_chunk(&mut self.writer, b"VP8X", &vp8x)?;

            if !self.icc_profile.is_empty() {
                write_chunk(&mut self.writer, b"ICCP", &self.icc_profile)?;
            }

            write_chunk(&mut self.writer, b"VP8L", &frame)?;

            if !self.exif_metadata.is_empty() {
                write_chunk(&mut self.writer, b"EXIF", &self.exif_metadata)?;
            }

            if !self.xmp_metadata.is_empty() {
                write_chunk(&mut self.writer, b"XMP ", &self.xmp_metadata)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rand::RngCore;

    use super::*;

    #[test]
    fn write_webp() {
        let mut img = vec![0; 256 * 256 * 4];
        rand::thread_rng().fill_bytes(&mut img);

        let mut output = Vec::new();
        WebPEncoder::new(&mut output)
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();
        let mut img2 = vec![0; 256 * 256 * 4];
        decoder.read_image(&mut img2).unwrap();
        assert_eq!(img, img2);
    }

    #[test]
    fn write_webp_exif() {
        let mut img = vec![0; 256 * 256 * 3];
        rand::thread_rng().fill_bytes(&mut img);

        let mut exif = vec![0; 10];
        rand::thread_rng().fill_bytes(&mut exif);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_exif_metadata(exif.clone());
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgb8)
            .unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();

        let mut img2 = vec![0; 256 * 256 * 3];
        decoder.read_image(&mut img2).unwrap();
        assert_eq!(img, img2);

        let exif2 = decoder.exif_metadata().unwrap();
        assert_eq!(Some(exif), exif2);
    }

    // Upstream validated these against the C libwebp binding (`webp` crate).
    // The fork is pure-Rust-only, so the round trip goes through our own
    // decoder here; conformance against libwebp/FFmpeg is gated end-to-end by
    // the rff corpus suite (reference ffmpeg must decode our files bit-exact).
    #[test]
    fn roundtrip_own_decoder() {
        roundtrip_params(EncoderParams::default());
        roundtrip_params(EncoderParams {
            use_predictor_transform: false,
            ..Default::default()
        });
    }

    fn decode_rgba(bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(bytes)).unwrap();
        let mut out = vec![0; w * h * if decoder.has_alpha() { 4 } else { 3 }];
        decoder.read_image(&mut out).unwrap();
        if !decoder.has_alpha() {
            out = out
                .chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect();
        }
        out
    }

    fn roundtrip_params(params: EncoderParams) {
        println!("Testing {params:?}");

        let mut img = vec![0; 256 * 256 * 4];
        rand::thread_rng().fill_bytes(&mut img);
        let mut img_opaque = img.clone();
        for p in img_opaque.chunks_exact_mut(4) {
            p[3] = 255;
        }

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        let rgb: Vec<u8> = img_opaque
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        encoder
            .encode(&rgb, 256, 256, crate::ColorType::Rgb8)
            .unwrap();
        assert_eq!(img_opaque, decode_rgba(&output, 256, 256));

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        assert_eq!(img, decode_rgba(&output, 256, 256));

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder.set_icc_profile(vec![0; 10]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        assert_eq!(img, decode_rgba(&output, 256, 256));

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder.set_exif_metadata(vec![0; 10]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        assert_eq!(img, decode_rgba(&output, 256, 256));

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params);
        encoder.set_xmp_metadata(vec![0; 7]);
        encoder.set_icc_profile(vec![0; 8]);
        encoder.set_icc_profile(vec![0; 9]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        assert_eq!(img, decode_rgba(&output, 256, 256));
    }
}

#[cfg(test)]
mod dist_mapper_tests {
    use super::DistMapper;

    /// The sorted table must give what the insertion-ordered map gave: the
    /// first (lowest) code among the neighbours that name a distance.
    #[test]
    fn matches_first_insertion_map() {
        for width in [1usize, 2, 3, 7, 8, 9, 16, 17, 100, 1920, 16383] {
            let mut map = std::collections::HashMap::new();
            for (i, &(dx, dy)) in crate::lossless::DISTANCE_MAP.iter().enumerate() {
                let d = i64::from(dx) + i64::from(dy) * width as i64;
                if d >= 1 {
                    map.entry(d as usize).or_insert(i as u32 + 1);
                }
            }
            let mapper = DistMapper::new(width);
            for dist in 1..=(8 * width + 40) {
                let want = map.get(&dist).copied().unwrap_or(dist as u32 + 120);
                assert_eq!(mapper.code(dist), want, "width {width} dist {dist}");
            }
        }
    }
}
