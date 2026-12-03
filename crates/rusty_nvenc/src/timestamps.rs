//! Decode timestamps.
//!
//! With B-frames the encoder emits pictures out of presentation order, and
//! a container wants, for each packet, a decode timestamp that never runs
//! backwards and is never after the packet's presentation timestamp. The
//! usual construction (x264's and FFmpeg's) is used here: the packets, in
//! the order they come out, take the frames' presentation timestamps in the
//! order the frames went in, shifted back by the reorder depth. A picture
//! is emitted at most `reorder` places after its place in input order, so
//! the timestamp it is given is never later than its own.
//!
//! The first `reorder` packets have no earlier frame to take a timestamp
//! from. They count back from the first frame's timestamp in steps of the
//! distance between the first two frames, which is why a stream with
//! B-frames hands out nothing until two frames are in (or the stream ends).
//!
//! Plain data, no driver: the unit tests below run anywhere.

use std::collections::VecDeque;

/// Hands out one decode timestamp per packet, in emission order.
#[derive(Debug)]
pub(crate) struct DecodeTimestamps {
    /// The most places a picture is emitted after its place in input order:
    /// the number of consecutive B-frames.
    reorder: u64,
    /// Presentation timestamps of the frames sent, in input order, from the
    /// first one not handed out as a decode timestamp yet.
    queue: VecDeque<u64>,
    /// The first frame's timestamp and duration.
    first: Option<(u64, u64)>,
    /// The second frame's timestamp minus the first's, if it is positive.
    step: Option<u64>,
    sent: u64,
    emitted: u64,
}

fn signed(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

impl DecodeTimestamps {
    pub(crate) fn new(reorder: u32) -> Self {
        Self {
            reorder: u64::from(reorder),
            queue: VecDeque::new(),
            first: None,
            step: None,
            sent: 0,
            emitted: 0,
        }
    }

    /// Records a frame as it is sent.
    pub(crate) fn push(&mut self, pts: u64, duration: u64) {
        match (self.sent, self.first) {
            (0, _) => self.first = Some((pts, duration)),
            (1, Some((first, _))) => self.step = pts.checked_sub(first).filter(|&step| step > 0),
            _ => {}
        }
        self.sent += 1;
        self.queue.push_back(pts);
    }

    /// Whether the next packet's timestamp can be told yet. `finished`: no
    /// more frames are coming.
    pub(crate) fn ready(&self, finished: bool) -> bool {
        self.reorder == 0 || self.sent >= 2 || finished
    }

    /// The decode timestamp of the next packet to come out. Call once per
    /// packet, after [`DecodeTimestamps::ready`] said yes.
    pub(crate) fn next(&mut self) -> i64 {
        let position = self.emitted;
        self.emitted += 1;
        if position >= self.reorder {
            // Every packet is a frame that was sent, so this frame was too.
            return self.queue.pop_front().map_or(i64::MAX, signed);
        }
        let (first, duration) = self.first.unwrap_or((0, 0));
        // One frame only, or timestamps that do not advance: fall back to
        // the first frame's duration, then to one tick.
        let step = self.step.unwrap_or(duration.max(1));
        let back = i128::from(self.reorder - position) * i128::from(step);
        let dts = (i128::from(first) - back).clamp(i128::from(i64::MIN), i128::from(i64::MAX));
        i64::try_from(dts).unwrap_or(i64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::DecodeTimestamps;

    /// Emission order for `frames` frames with `b` B-frames between
    /// references: each reference comes out before the B-frames that
    /// precede it in input order.
    fn emission_order(frames: usize, b: usize) -> Vec<usize> {
        let mut order = vec![0];
        let mut next = 1;
        while next < frames {
            let reference = (next + b).min(frames - 1);
            order.push(reference);
            order.extend(next..reference);
            next = reference + 1;
        }
        order
    }

    fn run(pts: &[u64], b: u32) -> Vec<(i64, u64)> {
        let mut clock = DecodeTimestamps::new(b);
        for &p in pts {
            clock.push(p, 0);
        }
        assert!(clock.ready(true));
        emission_order(pts.len(), b as usize)
            .into_iter()
            .map(|frame| (clock.next(), pts[frame]))
            .collect()
    }

    #[test]
    fn without_reordering_the_decode_time_is_the_presentation_time() {
        let pts = [100, 140, 180, 220];
        let out = run(&pts, 0);
        assert_eq!(out, [(100, 100), (140, 140), (180, 180), (220, 220)]);
        let mut clock = DecodeTimestamps::new(0);
        clock.push(7, 0);
        assert!(clock.ready(false), "nothing to wait for without B-frames");
        assert_eq!(clock.next(), 7);
    }

    #[test]
    fn decode_times_rise_and_never_pass_presentation() {
        for b in 0..=5u32 {
            for frames in 1..=40usize {
                let pts: Vec<u64> = (0..frames as u64).map(|i| 1000 + i * 40).collect();
                let out = run(&pts, b);
                assert_eq!(out.len(), frames);
                for pair in out.windows(2) {
                    assert!(pair[0].0 < pair[1].0, "b {b}, {frames} frames: {out:?}");
                }
                for &(dts, pts) in &out {
                    assert!(dts <= signed_pts(pts), "b {b}, {frames} frames: {out:?}");
                }
                // The shift is exactly the reorder depth, in frames.
                // The shift is the reorder depth, in frames (in ticks when
                // there is no second frame to measure a frame by).
                let step = if frames > 1 { 40 } else { 1 };
                assert_eq!(out[0].0, 1000 - i64::from(b) * step);
            }
        }
    }

    fn signed_pts(pts: u64) -> i64 {
        i64::try_from(pts).expect("test timestamps fit")
    }

    #[test]
    fn the_first_packets_count_back_from_the_first_frame() {
        let pts = [0, 1, 2, 3, 4, 5, 6];
        let out = run(&pts, 2);
        let dts: Vec<i64> = out.iter().map(|&(d, _)| d).collect();
        assert_eq!(dts, [-2, -1, 0, 1, 2, 3, 4]);
        let shown: Vec<u64> = out.iter().map(|&(_, p)| p).collect();
        assert_eq!(shown, [0, 3, 1, 2, 6, 4, 5]);
    }

    #[test]
    fn it_waits_for_the_second_frame_only_with_b_frames() {
        let mut clock = DecodeTimestamps::new(2);
        clock.push(500, 20);
        assert!(!clock.ready(false), "the step is not known yet");
        assert!(clock.ready(true), "but the stream may end here");
        clock.push(540, 20);
        assert!(clock.ready(false));
        assert_eq!(clock.next(), 500 - 2 * 40);
    }

    #[test]
    fn one_frame_or_stuck_timestamps_fall_back_to_the_duration_then_one() {
        let mut clock = DecodeTimestamps::new(3);
        clock.push(90, 30);
        assert_eq!(clock.next(), 0, "three durations back");
        let mut clock = DecodeTimestamps::new(3);
        clock.push(90, 0);
        assert_eq!(clock.next(), 87, "three ticks back");
        let mut clock = DecodeTimestamps::new(1);
        clock.push(5, 0);
        clock.push(5, 0);
        assert_eq!((clock.next(), clock.next()), (4, 5));
    }

    #[test]
    fn extremes_saturate() {
        let mut clock = DecodeTimestamps::new(2);
        clock.push(u64::MAX - 1, 0);
        clock.push(u64::MAX, 0);
        clock.push(u64::MAX, 0);
        assert_eq!(clock.next(), i64::MAX);
        assert_eq!(clock.next(), i64::MAX);
        assert_eq!(clock.next(), i64::MAX);
        let mut clock = DecodeTimestamps::new(4);
        clock.push(0, u64::MAX);
        assert_eq!(clock.next(), i64::MIN);
    }
}
