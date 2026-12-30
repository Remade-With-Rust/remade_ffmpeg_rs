//! Brick **Q2 (core)** — a radix-2 Cooley–Tukey FFT, the psychoacoustic model's
//! analysis transform. Pure in-house, no dependencies. Scalar Rust; this is the
//! single biggest cycle sink in a perceptual encoder and is flagged as a SIMD
//! hotspot (`lab::bricks::accel` → SIMD), but the scalar path is the reference the
//! SIMD twin will be checked against.

use crate::dmath::Det;
use crate::lanes::Lanes;
use std::cell::RefCell;
use std::f32::consts::PI;
use std::sync::OnceLock;

/// Every stage's twiddle factors for one FFT size, laid out end to end: stage
/// `len` occupies `[len/2 - 1, len - 1)`, so the whole set is exactly `n - 1`
/// entries.
///
/// The values depend only on `n`, so recomputing them per call was pure waste:
/// the psymodel calls [`fft`] four times per frame at a fixed `N_FFT`, which had
/// it rebuilding the same table — including two `cos`/`sin` per stage, ~1.26 M
/// transcendental calls across a 7-minute track for **ten distinct values** —
/// and heap-allocating two zero-filled buffers each time, only to overwrite
/// every element before reading it.
///
/// Built by the *same recurrence* the inline version used, so the cached values
/// are bit-for-bit what the old code produced; `hoisted_matches_inline` pins
/// that against `fft_inline_ref`.
struct Twiddles {
    n: usize,
    re: Vec<f32>,
    im: Vec<f32>,
    /// The bit-reversal permutation's swaps `(i, j)` with `i < j`, in the order
    /// the in-place reversal performs them. A pure function of `n`, so it is
    /// computed once instead of re-deriving `j` bit by bit on every call.
    swaps: Vec<(u32, u32)>,
}

impl Twiddles {
    fn build(n: usize) -> Self {
        let mut swaps = Vec::new();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                // `n` is a transform length, far below 2^32.
                #[allow(clippy::cast_possible_truncation)]
                swaps.push((i as u32, j as u32));
            }
        }
        let mut re = vec![0f32; n.saturating_sub(1)];
        let mut im = vec![0f32; n.saturating_sub(1)];
        let mut len = 2usize;
        while len <= n {
            let ang = -2.0 * PI / len as f32;
            let (wr, wi) = (ang.dcos(), ang.dsin());
            let half = len / 2;
            let off = half - 1;
            re[off] = 1.0;
            im[off] = 0.0;
            for k in 1..half {
                // `re[off + k - 1]` is still the previous iteration's value when
                // the second line reads it — matching the original ordering.
                re[off + k] = re[off + k - 1] * wr - im[off + k - 1] * wi;
                im[off + k] = re[off + k - 1] * wi + im[off + k - 1] * wr;
            }
            len <<= 1;
        }
        Self { n, re, im, swaps }
    }
}

thread_local! {
    /// One table per thread, rebuilt only when the transform size changes — which
    /// in the encoder it never does after the first call. Thread-local rather than
    /// a `OnceLock` keyed by size so arbitrary `n` still works (the tests sweep
    /// several) with no lock on the hot path.
    static TWIDDLES: RefCell<Twiddles> = const {
        RefCell::new(Twiddles { n: 0, re: Vec::new(), im: Vec::new(), swaps: Vec::new() })
    };
}

/// One radix-2 butterfly on lanes `a` and `b` of an 8-lane block, with twiddle
/// `(cr, ci)`: exactly the operations of the general stage loop.
// `always`: see [`fft_inline`].
#[allow(clippy::inline_always)]
#[inline(always)]
fn butterfly8(re: &mut [f32; 8], im: &mut [f32; 8], a: usize, b: usize, cr: f32, ci: f32) {
    let tr = cr * re[b] - ci * im[b];
    let ti = cr * im[b] + ci * re[b];
    re[b] = re[a] - tr;
    im[b] = im[a] - ti;
    re[a] += tr;
    im[a] += ti;
}

/// In-place complex FFT. `re`/`im` are the real/imaginary parts; `re.len()` must
/// be a power of two and equal to `im.len()`. Forward transform (`exp(-i2πkn/N)`).
///
/// # Panics
/// If `re.len()` is not a power of two, or differs from `im.len()`.
pub fn fft(re: &mut [f32], im: &mut [f32]) {
    fft_inline(re, im);
}

/// [`fft`], for a caller compiled for wider lanes to take in.
// `always`: as a call of its own it would be compiled for the baseline.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn fft_inline(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    assert!(n.is_power_of_two(), "FFT length must be a power of two");
    assert_eq!(n, im.len());

    // Butterfly stages.
    //
    // **SIMD Floor 1 / 1A:** the per-stage twiddle factors are precomputed once (via
    // the same recurrence that used to run inline) into `tw_r`/`tw_i`, instead of
    // being advanced by a serial recurrence *inside* the butterfly loop. That data
    // dependency (`cr,ci` carried k→k+1) blocked vectorization; hoisting it makes the
    // inner `k` loop independent and contiguous. Byte-identical (same recurrence
    // values, just computed once and reused across base-blocks) — pinned by
    // `hoisted_matches_inline`.
    TWIDDLES.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.n != n {
            *cache = Twiddles::build(n);
        }

        // Bit-reversal permutation, from the cached swap list.
        for &(i, j) in &cache.swaps {
            re.swap(i as usize, j as usize);
            im.swap(i as usize, j as usize);
        }

        // The first three stages (lengths 2, 4 and 8) stay inside each block of 8,
        // so they run per block in registers: their inner loops are 1, 2 and 4
        // butterflies long, and as separate passes the per-block setup cost more
        // than the butterflies. A later stage reads only this block's earlier
        // outputs, and each butterfly is the same operations with the same
        // twiddles, so the result is bit-identical to three passes.
        let mut len = if n >= 8 {
            let (tr, ti) = (&cache.re[..7], &cache.im[..7]);
            for (rc, ic) in re.chunks_exact_mut(8).zip(im.chunks_exact_mut(8)) {
                let mut r: [f32; 8] = (&*rc).try_into().expect("block of 8");
                let mut i: [f32; 8] = (&*ic).try_into().expect("block of 8");
                for base in [0, 2, 4, 6] {
                    butterfly8(&mut r, &mut i, base, base + 1, tr[0], ti[0]);
                }
                for base in [0, 4] {
                    for k in 0..2 {
                        butterfly8(&mut r, &mut i, base + k, base + k + 2, tr[1 + k], ti[1 + k]);
                    }
                }
                for k in 0..4 {
                    butterfly8(&mut r, &mut i, k, k + 4, tr[3 + k], ti[3 + k]);
                }
                rc.copy_from_slice(&r);
                ic.copy_from_slice(&i);
            }
            16
        } else {
            2
        };
        while len <= n {
            let half = len / 2;
            // Slice this stage's span once, so the inner loop indexes from 0 and
            // stays as tight as when the table was per-stage.
            let off = half - 1;
            let tw_r = &cache.re[off..off + half];
            let tw_i = &cache.im[off..off + half];
            // Each base block as its two halves, every slice exactly `half` long,
            // so the butterfly indexes without a bounds check per access (the
            // indexed form paid four per butterfly, plus the range loop's own
            // bookkeeping). The arithmetic per butterfly is unchanged, operation
            // for operation, so the output is bit-identical.
            for (rblk, iblk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (ra, rb) = rblk.split_at_mut(half);
                let (ia, ib) = iblk.split_at_mut(half);
                let (rb, ib) = (&mut rb[..half], &mut ib[..half]);
                let (tw_r, tw_i) = (&tw_r[..half], &tw_i[..half]);
                for k in 0..half {
                    let (cr, ci) = (tw_r[k], tw_i[k]);
                    let tr = cr * rb[k] - ci * ib[k];
                    let ti = cr * ib[k] + ci * rb[k];
                    rb[k] = ra[k] - tr;
                    ib[k] = ia[k] - ti;
                    ra[k] += tr;
                    ia[k] += ti;
                }
            }
            len <<= 1;
        }
    });
}

/// Length of the transform the hearing model runs, twice a frame.
pub(super) const SIZE: usize = 1024;

/// A complex value in every lane.
type Pair<L> = (L, L);

/// The butterfly of the stage loop in [`fft_inline`], on eight pairs.
#[allow(clippy::inline_always)] // compiled for its caller's lanes
#[inline(always)]
fn turn<L: Lanes>(a: Pair<L>, b: Pair<L>, (cr, ci): Pair<L>) -> (Pair<L>, Pair<L>) {
    let tr = cr.mul(b.0).sub(ci.mul(b.1));
    let ti = cr.mul(b.1).add(ci.mul(b.0));
    plain(a, (tr, ti))
}

/// [`turn`] with a twiddle of 1.
#[allow(clippy::inline_always)] // compiled for its caller's lanes
#[inline(always)]
fn plain<L: Lanes>(a: Pair<L>, b: Pair<L>) -> (Pair<L>, Pair<L>) {
    ((a.0.add(b.0), a.1.add(b.1)), (a.0.sub(b.0), a.1.sub(b.1)))
}

/// The eight values from `at` on.
#[allow(clippy::inline_always)] // compiled for its caller's lanes
#[inline(always)]
pub(super) fn eight<L: Lanes>(x: &[f32; SIZE], at: usize) -> L {
    L::load(x[at..at + 8].first_chunk().expect("eight values"))
}

/// Values by eights.
pub(super) type Eights = [[f32; 8]; SIZE / 8];

/// The twiddles of [`Twiddles`] for [`SIZE`], by eights: those of the stage of
/// length `len` start at `len / 2`. The first three stages have less than eight and
/// share the first.
struct Fixed {
    re: Eights,
    im: Eights,
}

impl Fixed {
    fn get() -> &'static Self {
        static TABLE: OnceLock<Fixed> = OnceLock::new();
        TABLE.get_or_init(|| {
            let tw = Twiddles::build(SIZE);
            let mut out = Self {
                re: [[0.0; 8]; SIZE / 8],
                im: [[0.0; 8]; SIZE / 8],
            };
            let to = out.re.as_flattened_mut().iter_mut();
            for ((re, im), (&r, &i)) in to
                .zip(out.im.as_flattened_mut())
                .skip(1)
                .zip(tw.re.iter().zip(&tw.im))
            {
                (*re, *im) = (r, i);
            }
            out
        })
    }

    #[allow(clippy::inline_always)] // compiled for its caller's lanes
    #[inline(always)]
    fn at<L: Lanes>(&self, i: usize) -> Pair<L> {
        (L::load(&self.re[i]), L::load(&self.im[i]))
    }
}

/// Two stages in one pass over the data: blocks of `H` eights each become blocks of
/// four times that. What the first stage writes the second reads from registers.
#[allow(clippy::inline_always)] // compiled for its caller's lanes
#[inline(always)]
fn two_stages<L: Lanes, const H: usize>(re: &mut Eights, im: &mut Eights, tw: &Fixed) {
    for (re, im) in re.chunks_exact_mut(4 * H).zip(im.chunks_exact_mut(4 * H)) {
        for k in 0..H {
            let at = |i: usize| (L::load(&re[i * H + k]), L::load(&im[i * H + k]));
            let near = tw.at(H + k);
            let (a, b) = turn(at(0), at(1), near);
            let (c, d) = turn(at(2), at(3), near);
            let (a, c) = turn(a, c, tw.at(2 * H + k));
            let (b, d) = turn(b, d, tw.at(3 * H + k));
            let mut put = |i: usize, x: Pair<L>| {
                x.0.store(&mut re[i * H + k]);
                x.1.store(&mut im[i * H + k]);
            };
            put(0, a);
            put(1, b);
            put(2, c);
            put(3, d);
        }
    }
}

/// [`fft`] of `from * window`, for a caller compiled for the lanes `L` to take in. The
/// same operations on the same values, but for the products with a twiddle of
/// exactly 1, which are left out: a result of zero may have the other sign.
#[allow(clippy::inline_always)] // compiled for its caller's lanes
#[inline(always)]
pub(super) fn fft_fixed<L: Lanes>(
    from: [&[f32; SIZE]; 2],
    window: &[f32; SIZE],
    re: &mut Eights,
    im: &mut Eights,
) {
    /// Three bits, reversed.
    const FLIP: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
    let tw = Fixed::get();
    let one = |i: usize| (L::all(tw.re[0][i]), L::all(tw.im[0][i]));
    let (w4, w8) = (one(3), [one(5), one(6), one(7)]);
    // The first three stages stay within blocks of eight, and block `b` takes the
    // values 128 apart from `b` with its bits reversed on. Eight neighbouring starts
    // are eight blocks, one a lane: no reordering beforehand.
    for q in 0..SIZE / 64 {
        let at = |j: usize| {
            let i = SIZE / 8 * FLIP[j] + 8 * q;
            let w = eight::<L>(window, i);
            (eight::<L>(from[0], i).mul(w), eight::<L>(from[1], i).mul(w))
        };
        let (a, b) = plain(at(0), at(1));
        let (c, d) = plain(at(2), at(3));
        let (e, f) = plain(at(4), at(5));
        let (g, h) = plain(at(6), at(7));
        let (a, c) = plain(a, c);
        let (b, d) = turn(b, d, w4);
        let (e, g) = plain(e, g);
        let (f, h) = turn(f, h, w4);
        let (a, e) = plain(a, e);
        let (b, f) = turn(b, f, w8[0]);
        let (c, g) = turn(c, g, w8[1]);
        let (d, h) = turn(d, h, w8[2]);
        let r = L::transpose([a.0, b.0, c.0, d.0, e.0, f.0, g.0, h.0]);
        let i = L::transpose([a.1, b.1, c.1, d.1, e.1, f.1, g.1, h.1]);
        let low = FLIP[q % 8] * 2 + q / 8;
        for t in 0..8 {
            let block = FLIP[t] * (SIZE / 64) + low;
            r[t].store(&mut re[block]);
            i[t].store(&mut im[block]);
        }
    }
    two_stages::<L, 1>(re, im, tw);
    two_stages::<L, 4>(re, im, tw);
    two_stages::<L, 16>(re, im, tw);
    let half = SIZE / 16;
    let (ra, rb) = re.split_at_mut(half);
    let (ia, ib) = im.split_at_mut(half);
    for (k, ((ra, rb), (ia, ib))) in ra.iter_mut().zip(rb).zip(ia.iter_mut().zip(ib)).enumerate() {
        let (a, b) = ((L::load(ra), L::load(ia)), (L::load(rb), L::load(ib)));
        let (a, b) = turn(a, b, tw.at(half + k));
        a.0.store(ra);
        a.1.store(ia);
        b.0.store(rb);
        b.1.store(ib);
    }
}

/// Power spectrum `|X[k]|²` of a real signal windowed into `re` (with `im`
/// zeroed), for the first `n/2 + 1` bins. Convenience for the psymodel.
pub fn power_spectrum(re: &mut [f32], im: &mut [f32], out: &mut [f32]) {
    fft(re, im);
    for (k, o) in out.iter_mut().enumerate() {
        *o = re[k] * re[k] + im[k] * im[k];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive DFT reference.
    fn dft(re: &[f32], im: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let n = re.len();
        let mut or = vec![0f32; n];
        let mut oi = vec![0f32; n];
        for k in 0..n {
            for t in 0..n {
                let ang = -2.0 * PI * (k * t) as f32 / n as f32;
                or[k] += re[t] * ang.cos() - im[t] * ang.sin();
                oi[k] += re[t] * ang.sin() + im[t] * ang.cos();
            }
        }
        (or, oi)
    }

    /// The pre-1A FFT: twiddle advanced by a serial recurrence inside the loop.
    /// Kept as the bit-identity oracle for the hoisted version.
    fn fft_inline_ref(re: &mut [f32], im: &mut [f32]) {
        let n = re.len();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= n {
            let ang = -2.0 * PI / len as f32;
            let (wr, wi) = (ang.cos(), ang.sin());
            let half = len / 2;
            let mut base = 0;
            while base < n {
                let (mut cr, mut ci) = (1.0f32, 0.0f32);
                for k in 0..half {
                    let a = base + k;
                    let b = a + half;
                    let tr = cr * re[b] - ci * im[b];
                    let ti = cr * im[b] + ci * re[b];
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                    let ncr = cr * wr - ci * wi;
                    ci = cr * wi + ci * wr;
                    cr = ncr;
                }
                base += len;
            }
            len <<= 1;
        }
    }

    /// **1A gate.** Hoisting the twiddle recurrence must be BIT-identical to the old
    /// inline recurrence — the same float values, just computed once and reused.
    #[test]
    fn hoisted_matches_inline() {
        let mut s = 0xC0FF_EE11u32;
        let mut rng = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for &n in &[2usize, 4, 8, 16, 64, 256, 1024] {
            let re0: Vec<f32> = (0..n).map(|_| rng()).collect();
            let im0: Vec<f32> = (0..n).map(|_| rng()).collect();
            let (mut ra, mut ia) = (re0.clone(), im0.clone());
            let (mut rb, mut ib) = (re0.clone(), im0.clone());
            fft(&mut ra, &mut ia);
            fft_inline_ref(&mut rb, &mut ib);
            assert_eq!(ra, rb, "re mismatch at n={n}");
            assert_eq!(ia, ib, "im mismatch at n={n}");
        }
    }

    /// The transform for the model's size gives what the general one does.
    fn fixed_matches_the_general_one<L: Lanes>() {
        let mut s = 9u32;
        let mut next = |most: f32| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * most
        };
        for round in 0..if cfg!(miri) { 2 } else { 40 } {
            let level = [2.0, 1e-20, 64.0, 1e-3][round % 4];
            let mut from = [[[0f32; 8]; SIZE / 8]; 2];
            for x in from.as_flattened_mut().as_flattened_mut() {
                *x = next(level);
            }
            match round {
                0 => from[1] = [[0.0; 8]; SIZE / 8],
                1 => from[0] = [[0.0; 8]; SIZE / 8],
                2 => from[0][SIZE / 24..].fill([0.0; 8]),
                3 => from[0] = [[-0.0; 8]; SIZE / 8],
                _ => {}
            }
            let window: [f32; SIZE] = std::array::from_fn(|i| 1.0 - (i % 7) as f32 / 5.0);
            let [mut re, mut im] = from;
            for x in [&mut re, &mut im] {
                for (x, w) in x.as_flattened_mut().iter_mut().zip(&window) {
                    *x *= w;
                }
            }
            fft(re.as_flattened_mut(), im.as_flattened_mut());
            let (mut r, mut i) = (from[1], from[0]);
            let from = [0, 1].map(|c| from[c].as_flattened().first_chunk().unwrap());
            fft_fixed::<L>(from, &window, &mut r, &mut i);
            // `==`: zeros of either sign are alike.
            assert!(re == r && im == i, "{round}");
        }
    }

    #[test]
    fn fixed_matches_the_general_one_in_plain_lanes() {
        fixed_matches_the_general_one::<crate::lanes::Plain>();
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fixed_matches_the_general_one_in_avx() {
        /// # Safety
        ///
        /// The CPU must have AVX.
        #[target_feature(enable = "avx")]
        unsafe fn wide() {
            fixed_matches_the_general_one::<crate::lanes::Avx>();
        }
        if !std::arch::is_x86_feature_detected!("avx") {
            eprintln!("no AVX on this host, gate skipped");
            return;
        }
        // SAFETY: gated on AVX above.
        unsafe { wide() }
    }

    #[test]
    fn matches_naive_dft() {
        let n = 64;
        let mut s = 0x1234_5678u32;
        let mut re: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        let mut im = vec![0f32; n];
        let (rr, ri) = dft(&re, &im);
        fft(&mut re, &mut im);
        for k in 0..n {
            assert!(
                (re[k] - rr[k]).abs() < 1e-3,
                "bin {k} re: {} vs {}",
                re[k],
                rr[k]
            );
            assert!((im[k] - ri[k]).abs() < 1e-3, "bin {k} im");
        }
    }

    #[test]
    fn pure_tone_concentrates_in_one_bin() {
        let n = 256;
        let bin = 8;
        let mut re: Vec<f32> = (0..n)
            .map(|t| (2.0 * PI * bin as f32 * t as f32 / n as f32).cos())
            .collect();
        let mut im = vec![0f32; n];
        fft(&mut re, &mut im);
        let mag: Vec<f32> = (0..n)
            .map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt())
            .collect();
        // Energy at bin and its mirror; ~zero elsewhere.
        assert!(mag[bin] > 100.0, "tone bin weak: {}", mag[bin]);
        for k in 0..n {
            if k != bin && k != n - bin {
                assert!(mag[k] < 1.0, "leak at bin {k}: {}", mag[k]);
            }
        }
    }

    #[test]
    fn parseval_energy_conserved() {
        let n = 128;
        let mut s = 99u32;
        let orig: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        let mut re = orig.clone();
        let mut im = vec![0f32; n];
        fft(&mut re, &mut im);
        let time_energy: f32 = orig.iter().map(|x| x * x).sum();
        let freq_energy: f32 =
            (0..n).map(|k| re[k] * re[k] + im[k] * im[k]).sum::<f32>() / n as f32;
        assert!(
            (time_energy - freq_energy).abs() < 1e-2,
            "{time_energy} vs {freq_energy}"
        );
    }
}
