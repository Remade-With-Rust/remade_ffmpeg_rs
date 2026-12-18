//! Reservoir frames analysed on several threads, joined where the encoder
//! state of one piece meets the encoder before it, so the frames are exactly
//! those one encoder would bank. See
//! [`Mp3Encoder::encode_f32_parallel`](crate::Mp3Encoder::encode_f32_parallel).

use crate::encode::{BankedFrame, Mp3Encode, StereoMode};
use crate::header::FrameHeader;

/// Frames a piece encodes before its own first frame, so its state starts
/// close to the state of the encoder before it.
const WARM_FRAMES: usize = 8;

/// What every piece shares: the stream header, the padded planes and the
/// reservoir gain.
struct Work<'a> {
    mode: StereoMode,
    header: &'a FrameHeader,
    planes: &'a [Vec<f32>],
    spf: usize,
    gain: f32,
}

struct Piece {
    from: usize,
    to: usize,
    frames: Vec<BankedFrame>,
    /// State digest at each frame boundary from `from` to `to`, inclusive.
    digests: Vec<u64>,
    state: Option<Mp3Encode>,
}

struct Join {
    frames: Vec<BankedFrame>,
    met: Option<usize>,
    state: Mp3Encode,
}

impl Work<'_> {
    fn fresh(&self) -> Mp3Encode {
        let mut state = Mp3Encode::new();
        state.set_stereo_mode(self.mode);
        state
    }

    fn encode(&self, state: &mut Mp3Encode, k: usize) {
        let spf = self.spf;
        let block: Vec<&[f32]> = self
            .planes
            .iter()
            .map(|p| &p[k * spf..(k + 1) * spf])
            .collect();
        state.encode_frame_reservoir(self.header, &block, self.gain);
    }

    fn run(&self, from: usize, to: usize) -> Piece {
        let mut state = self.fresh();
        let mut digests = Vec::with_capacity(to - from + 1);
        let start = from.saturating_sub(WARM_FRAMES);
        for k in start..to {
            if k == from {
                digests.push(state.state_digest());
            }
            self.encode(&mut state, k);
            if k >= from {
                digests.push(state.state_digest());
            }
        }
        let mut frames = state.take_banked();
        frames.drain(..from - start);
        Piece {
            from,
            to,
            frames,
            digests,
            state: Some(state),
        }
    }

    /// Run `state`, the encoder that finished the piece before `next`, on
    /// into `next` until its digest equals the one `next` recorded at the
    /// same frame boundary.
    fn join(&self, mut state: Mp3Encode, from: usize, to: usize, digests: &[u64]) -> Join {
        let mut k = from;
        let mut met = None;
        loop {
            if state.state_digest() == digests[k - from] {
                met = Some(k);
                break;
            }
            if k == to {
                break;
            }
            self.encode(&mut state, k);
            k += 1;
        }
        Join {
            frames: state.take_banked(),
            met,
            state,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn in_parallel<T: Send, R: Send>(jobs: Vec<T>, work: impl Fn(T) -> R + Sync) -> Vec<R> {
    std::thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|job| scope.spawn(move || work(job)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    })
}

#[cfg(target_arch = "wasm32")]
fn in_parallel<T, R>(jobs: Vec<T>, work: impl Fn(T) -> R) -> Vec<R> {
    jobs.into_iter().map(work).collect()
}

/// The raw reservoir frames one encoder would bank for `planes`, analysed on
/// up to `threads` threads.
pub fn encode_banked(
    mode: StereoMode,
    header: &FrameHeader,
    planes: &[Vec<f32>],
    spf: usize,
    gain: f32,
    threads: usize,
) -> Vec<BankedFrame> {
    let work = Work {
        mode,
        header,
        planes,
        spf,
        gain,
    };
    let total = planes[0].len() / spf;
    let per = total.div_ceil(threads.max(1));
    if threads <= 1 || per < 4 * WARM_FRAMES {
        let mut state = work.fresh();
        for k in 0..total {
            work.encode(&mut state, k);
        }
        return state.take_banked();
    }
    let bounds: Vec<(usize, usize)> = (0..total)
        .step_by(per)
        .map(|from| (from, (from + per).min(total)))
        .collect();
    let mut pieces = in_parallel(bounds, |(from, to)| work.run(from, to));
    let seams: Vec<(Mp3Encode, usize, usize, Vec<u64>)> = (1..pieces.len())
        .map(|i| {
            let state = pieces[i - 1].state.take().unwrap_or_else(|| work.fresh());
            (
                state,
                pieces[i].from,
                pieces[i].to,
                pieces[i].digests.clone(),
            )
        })
        .collect();
    let joins = in_parallel(seams, |(state, from, to, digests)| {
        work.join(state, from, to, &digests)
    });
    let mut out = Vec::with_capacity(total);
    let mut carry: Option<Mp3Encode> = None;
    let mut pieces = pieces.into_iter();
    if let Some(first) = pieces.next() {
        out.extend(first.frames);
    }
    for (piece, joined) in pieces.zip(joins) {
        let joined = match carry.take() {
            Some(state) => work.join(state, piece.from, piece.to, &piece.digests),
            None => joined,
        };
        out.extend(joined.frames);
        if let Some(met) = joined.met {
            out.extend(piece.frames.into_iter().skip(met - piece.from));
        } else {
            carry = Some(joined.state);
        }
    }
    out
}
