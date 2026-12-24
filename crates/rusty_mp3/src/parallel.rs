//! Raw frames analysed on several threads, joined where the encoder
//! state of one piece meets the encoder before it, so the frames are exactly
//! those one encoder would bank. See
//! [`Mp3Encoder::encode_f32_parallel`](crate::Mp3Encoder::encode_f32_parallel).

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::encode::{BankedFrame, Boundary, Mp3Encode, StereoMode};
use crate::header::FrameHeader;

/// Frames a piece encodes before its own first frame, so its filterbank, MDCT
/// overlap and, for reservoir frames, bank are those of the encoder before it.
const WARM_FRAMES: usize = 8;

/// Frames before those whose perceptual entropy alone is taken, which costs a
/// fraction of encoding them. The running average forgets a tenth of itself a
/// frame, so after this many its value no longer depends on where it began.
const AVERAGE_FRAMES: usize = 160;

/// The shortest piece worth a thread of its own.
const MIN_PIECE: usize = 4 * WARM_FRAMES;

/// How the stream's frames are coded.
#[derive(Clone, Copy)]
pub enum Rate {
    /// CBR with the bit reservoir, at this gain.
    Reservoir(f32),
    /// Every frame on its own, for the caller to size or format: VBR at this
    /// quality, or CBR without the reservoir.
    Alone(Option<f32>),
}

/// The stream every piece encodes a part of: its settings and its PCM.
pub struct Work<'a> {
    pub mode: StereoMode,
    pub header: &'a FrameHeader,
    /// Interleaved input of `in_ch` channels and `samples` whole instants.
    pub pcm: &'a [f32],
    pub in_ch: usize,
    pub samples: usize,
    pub rate: Rate,
    /// Frames in the stream; those past the input's end are silence.
    pub total: usize,
}

/// An encoder with the frame buffers it reads from.
struct Runner {
    state: Mp3Encode,
    block: [Vec<f32>; 2],
}

struct Piece {
    from: usize,
    to: usize,
    frames: Vec<BankedFrame>,
    /// The state at each frame boundary from `from` to `to`, inclusive.
    states: Vec<Boundary>,
}

struct Join {
    frames: Vec<BankedFrame>,
    /// The frame from which the piece's own frames are the right ones.
    met: Option<usize>,
    runner: Runner,
}

impl Work<'_> {
    fn runner(&self) -> Runner {
        let mut state = Mp3Encode::new();
        state.set_stereo_mode(self.mode);
        Runner {
            state,
            block: [Vec::new(), Vec::new()],
        }
    }

    /// Read frame `k` into the runner's buffers, straight from the input, so no
    /// copy of the whole stream is made.
    fn read<'r>(&self, runner: &'r mut Runner, k: usize) -> (&'r mut Mp3Encode, &'r [Vec<f32>]) {
        let spf = self.header.version.samples_per_frame();
        let nch = self.header.channel_mode.channels();
        let from = (k * spf).min(self.samples);
        let to = (from + spf).min(self.samples);
        for (c, plane) in runner.block.iter_mut().enumerate().take(nch) {
            let input = &self.pcm[from * self.in_ch..to * self.in_ch];
            let channel = c.min(self.in_ch - 1);
            plane.clear();
            plane.extend(
                input
                    .iter()
                    .skip(channel)
                    .step_by(self.in_ch)
                    .map(|&x| crate::sanitize_sample(x)),
            );
            plane.resize(spf, 0.0);
        }
        (&mut runner.state, &runner.block[..nch])
    }

    fn encode(&self, runner: &mut Runner, k: usize) {
        let (state, block) = self.read(runner, k);
        match self.rate {
            Rate::Reservoir(gain) => state.encode_frame_reservoir(self.header, block, gain),
            Rate::Alone(quality) => state.bank_frame_alone(self.header, block, quality),
        }
    }

    fn run(&self, from: usize, to: usize) -> (Piece, Runner) {
        let mut runner = self.runner();
        if from > 0 {
            let warm = from.saturating_sub(WARM_FRAMES);
            // Frames coded alone leave the bank and its average as they began.
            if let Rate::Reservoir(_) = self.rate {
                for k in warm.saturating_sub(AVERAGE_FRAMES)..warm {
                    let (state, block) = self.read(&mut runner, k);
                    state.skip_frame(self.header, block);
                }
                runner.state.fill_bank();
            }
            for k in warm..from {
                self.encode(&mut runner, k);
            }
        }
        drop(runner.state.take_banked());
        let mut states = Vec::with_capacity(to - from + 1);
        states.push(runner.state.boundary());
        for k in from..to {
            self.encode(&mut runner, k);
            states.push(runner.state.boundary());
        }
        let piece = Piece {
            from,
            to,
            frames: runner.state.take_banked(),
            states,
        };
        (piece, runner)
    }

    /// Run `runner`, the encoder that finished the piece before `next`, on
    /// into `next` until its state is the one `next` had at the same frame
    /// boundary.
    fn join(&self, mut runner: Runner, next: &Piece) -> Join {
        let mut met = None;
        for (k, state) in (next.from..=next.to).zip(&next.states) {
            if runner.state.boundary() == *state {
                met = Some(k);
                break;
            }
            if k < next.to {
                self.encode(&mut runner, k);
            }
        }
        Join {
            frames: runner.state.take_banked(),
            met,
            runner,
        }
    }

    /// The raw frames one encoder would bank for the stream, or code alone,
    /// analysed on up to `threads` threads.
    pub fn banked(&self, threads: usize) -> Vec<BankedFrame> {
        let pieces = threads.min(self.total / MIN_PIECE).max(1);
        let bounds: Vec<(usize, usize)> = (0..pieces)
            .map(|i| (self.total * i / pieces, self.total * (i + 1) / pieces))
            .collect();
        let (pieces, runners): (Vec<Piece>, Vec<Runner>) =
            in_parallel(bounds, |(from, to)| self.run(from, to))
                .into_iter()
                .unzip();
        self.splice(pieces, runners)
    }

    /// The pieces as one stream, each kept from where the encoder before it
    /// (one of `runners`, the encoders that finished them) meets it.
    fn splice(&self, pieces: Vec<Piece>, runners: Vec<Runner>) -> Vec<BankedFrame> {
        let seams: Vec<(Runner, &Piece)> = runners.into_iter().zip(pieces.iter().skip(1)).collect();
        let mut joins = in_parallel(seams, |(runner, next)| self.join(runner, next)).into_iter();

        let mut out = Vec::with_capacity(self.total);
        let mut carry: Option<Runner> = None;
        for piece in pieces {
            if piece.from == 0 {
                out.extend(piece.frames);
                continue;
            }
            // The join was run from the end of the piece before. That is the
            // one encoder's state only if that piece was itself joined; if it
            // was not, carry the right encoder on instead.
            let guess = joins.next();
            let Some(join) = carry
                .take()
                .map(|runner| self.join(runner, &piece))
                .or(guess)
            else {
                break;
            };
            out.extend(join.frames);
            if let Some(met) = join.met {
                out.extend(piece.frames.into_iter().skip(met - piece.from));
            } else {
                carry = Some(join.runner);
            }
        }
        debug_assert_eq!(out.len(), self.total);
        out
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `work` on every job, results in the order of the jobs. The calling thread
/// takes jobs too, with helpers up to the number of cores: a helper the system
/// refuses to start leaves its jobs to the rest.
fn in_parallel<T: Send, R: Send>(jobs: Vec<T>, work: impl Fn(T) -> R + Sync) -> Vec<R> {
    let n = jobs.len();
    let cores = if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    };
    let queue = Mutex::new(jobs.into_iter().enumerate());
    let done = Mutex::new(Vec::with_capacity(n));
    let drain = || loop {
        // A statement of its own, so the lock is released before the work.
        let job = lock(&queue).next();
        let Some((i, job)) = job else { break };
        let result = work(job);
        lock(&done).push((i, result));
    };
    std::thread::scope(|scope| {
        for _ in 1..cores.min(n) {
            if std::thread::Builder::new()
                .spawn_scoped(scope, drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });
    let mut done = done.into_inner().unwrap_or_else(PoisonError::into_inner);
    done.sort_unstable_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two tones under noise that comes and goes.
    fn pcm(frames: usize) -> Vec<f32> {
        let mut seed = 1u32;
        (0..frames * 1152)
            .flat_map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let noise = (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
                let t = i as f32 / 44_100.0;
                let x = 0.3 * (t * 1800.0).sin() + noise * 0.3 * (t * 2.0).sin().abs();
                [x, 0.6 * x + 0.1 * (t * 5000.0).sin()]
            })
            .collect()
    }

    fn work<'a>(header: &'a FrameHeader, pcm: &'a [f32]) -> Work<'a> {
        Work {
            mode: StereoMode::Joint,
            header,
            pcm,
            in_ch: 2,
            samples: pcm.len() / 2,
            rate: Rate::Reservoir(0.2),
            total: pcm.len() / 2 / 1152,
        }
    }

    /// The first piece starts as a stream does: nothing heard, nothing banked.
    #[test]
    fn the_first_piece_starts_from_nothing() {
        let header = crate::encoder_header(44_100, 2, 128).unwrap();
        let pcm = pcm(2);
        let (piece, _) = work(&header, &pcm).run(0, 2);
        assert_eq!(piece.states[0], Mp3Encode::new().boundary());
    }

    /// [`Mp3Encode::skip_frame`] follows what encoding a frame does to the
    /// running average. If the two drift apart the output is still right, but
    /// pieces meet late and the speed is gone, which no other test would show.
    #[test]
    #[cfg_attr(miri, ignore = "dozens of frames; runs natively")]
    fn skipping_frames_keeps_the_average_of_encoding_them() {
        let header = crate::encoder_header(44_100, 2, 128).unwrap();
        let pcm = pcm(20);
        for mode in [StereoMode::Joint, StereoMode::Stereo] {
            let work = Work {
                mode,
                ..work(&header, &pcm)
            };
            let (mut encoded, mut skipped) = (work.runner(), work.runner());
            for k in 0..20 {
                work.encode(&mut encoded, k);
                let (state, block) = work.read(&mut skipped, k);
                state.skip_frame(&header, block);
                assert_eq!(encoded.state.average(), skipped.state.average(), "{k}");
            }
        }
    }

    /// Pieces that never meet, or meet late, are encoded in order instead:
    /// wrong frames in them must not reach the stream.
    #[test]
    #[cfg_attr(miri, ignore = "dozens of frames; runs natively")]
    fn pieces_that_never_meet_are_encoded_in_order() {
        let header = crate::encoder_header(44_100, 2, 128).unwrap();
        let pcm = pcm(40);
        let work = work(&header, &pcm);
        let stream = |frames: &[BankedFrame]| crate::encode::bitstream::assemble_stream(frames);
        let one = stream(&work.run(0, 40).0.frames);
        let wrong = Mp3Encode::new().boundary();
        // Which of pieces 1, 2 and 3 are spoilt, and for how many frames.
        for spoilt in 0..8usize {
            for frames in [1, 5, 11] {
                let (mut pieces, mut runners): (Vec<_>, Vec<_>) =
                    (0..4).map(|i| work.run(i * 10, (i + 1) * 10)).unzip();
                for i in (1..4).filter(|i| spoilt >> (i - 1) & 1 == 1) {
                    let end = frames.min(pieces[i].states.len());
                    pieces[i].states[..end].fill(wrong);
                    for frame in pieces[i].frames.iter_mut().take(end) {
                        frame.2.fill(0x55);
                    }
                    if frames == 11 {
                        // Its encoder was never right either.
                        runners[i] = work.runner();
                    }
                }
                let many = stream(&work.splice(pieces, runners));
                assert!(one == many, "spoilt {spoilt:03b} for {frames} frames");
            }
        }
    }

    #[test]
    fn jobs_come_back_in_order() {
        let got = in_parallel((0..500).collect(), |i: usize| i * 2);
        assert_eq!(got, (0..500).map(|i| i * 2).collect::<Vec<_>>());
        assert!(in_parallel(Vec::new(), |i: usize| i).is_empty());
    }
}
