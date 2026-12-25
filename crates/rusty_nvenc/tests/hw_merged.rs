//! Features in combination: every way to hand over a picture
//! with completion events, packets collected at once, invalidated references,
//! intra refresh, zero reorder delay, colour labels, resizing and the encoder
//! with a time limit.
//!
//! `#[ignore]`d like the other hardware tests. Run with
//!
//! ```sh
//! cargo test -p rusty_nvenc --test hw_merged -- --ignored --test-threads 1 --nocapture
//! ```

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;

use rusty_nvenc::{
    Bitrate, Codec, ColorDescription, Config, CudaContext, CudaFrame, CudaPicture, Encoder, Error,
    Frame, HostFrame, IntraRefresh, Lookahead, MultiPass, Packet, PixelFormat, Preset, RateControl,
    Tuning, WatchedEncoder,
};
#[cfg(target_os = "windows")]
use rusty_nvenc::{D3d11Device, D3d11Texture, TextureFrame};

#[macro_use]
#[path = "common/cuda.rs"]
mod producer;
use producer::{Layout, Lease, Producer, Surface};

const W: u32 = 640;
const H: u32 = 360;

/// Surfaces or textures to go round in.
const POOL: usize = 14;

/// How a picture gets to the encoder.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
enum Way {
    Upload,
    Planar,
    CudaCopy,
    CudaInPlace,
    D3dUpload,
    Texture,
    Slice,
    Bgra,
    D3dBgra,
    BgraTexture,
    BgraSlice,
}

/// The ways that take the same 4:2:0 picture, the plain upload first.
const YUV: &[Way] = &[
    Way::Upload,
    Way::Planar,
    Way::CudaCopy,
    Way::CudaInPlace,
    #[cfg(target_os = "windows")]
    Way::D3dUpload,
    #[cfg(target_os = "windows")]
    Way::Texture,
    #[cfg(target_os = "windows")]
    Way::Slice,
];

/// The ways that take the same BGRA picture.
const BGRA: &[Way] = &[
    Way::Bgra,
    #[cfg(target_os = "windows")]
    Way::D3dBgra,
    #[cfg(target_os = "windows")]
    Way::BgraTexture,
    #[cfg(target_os = "windows")]
    Way::BgraSlice,
];

impl Way {
    fn format(self) -> PixelFormat {
        match self {
            Self::Planar => PixelFormat::Yuv420p,
            Self::Bgra | Self::D3dBgra | Self::BgraTexture | Self::BgraSlice => PixelFormat::Bgra8,
            _ => PixelFormat::Nv12,
        }
    }

    #[cfg(target_os = "windows")]
    fn is_direct3d(self) -> bool {
        self.is_texture() || matches!(self, Self::D3dUpload | Self::D3dBgra)
    }

    #[cfg(target_os = "windows")]
    fn is_texture(self) -> bool {
        matches!(
            self,
            Self::Texture | Self::Slice | Self::BgraTexture | Self::BgraSlice
        )
    }
}

/// Frame `t` of a moving gradient with noise, packed in a format.
fn picture(format: PixelFormat, (w, h): (u32, u32), t: usize) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let mut seed = 0x1234_5678 ^ (t as u32 * 7919);
    let mut value = |x: usize, y: usize, base: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (((x + 5 * t) / 2 + y) % 150 + base) as u8 + (seed >> 29) as u8
    };
    if format == PixelFormat::Bgra8 {
        return (0..w * h)
            .flat_map(|i| {
                let v = value(i % w, i / w, 20);
                [v, v.wrapping_add((i % w / 4) as u8), 255 - v, 255]
            })
            .collect();
    }
    let luma: Vec<u8> = (0..w * h).map(|i| value(i % w, i / w, 30)).collect();
    let [u, v]: [Vec<u8>; 2] = [60, 90].map(|base| {
        (0..w * h / 4)
            .map(|i| value(i % (w / 2), i / (w / 2), base))
            .collect()
    });
    match format {
        PixelFormat::Yuv420p => [luma, u, v].concat(),
        _ => {
            let chroma = u.iter().zip(&v).flat_map(|(u, v)| [*u, *v]);
            luma.into_iter().chain(chroma).collect()
        }
    }
}

/// The devices of one test, and its pictures. The context goes last.
struct Rig {
    pictures: RefCell<HashMap<(PixelFormat, u32, usize), Vec<u8>>>,
    #[cfg(target_os = "windows")]
    device: D3d11Device,
    cuda: Arc<CudaContext>,
    producer: Producer,
}

impl Rig {
    fn new() -> Self {
        let producer = Producer::new();
        Self {
            pictures: RefCell::default(),
            #[cfg(target_os = "windows")]
            device: D3d11Device::create().expect("device"),
            cuda: producer.borrowed(),
            producer,
        }
    }

    fn encoder(&self, way: Way, c: &Config) -> Encoder {
        let mut c = c.clone();
        c.pixel_format = way.format();
        #[cfg(target_os = "windows")]
        if way.is_direct3d() {
            return Encoder::with_d3d11(&c, &self.device)
                .unwrap_or_else(|e| panic!("{way:?}: {e}"));
        }
        Encoder::with_cuda(&c, &self.cuda).unwrap_or_else(|e| panic!("{way:?}: {e}"))
    }

    fn watched(&self, way: Way, c: &Config, limit: Duration) -> WatchedEncoder {
        #[cfg(target_os = "windows")]
        if way.is_direct3d() {
            return WatchedEncoder::with_d3d11(c, &self.device, limit)
                .unwrap_or_else(|e| panic!("{way:?}: {e}"));
        }
        WatchedEncoder::with_cuda(c, &self.cuda, limit).unwrap_or_else(|e| panic!("{way:?}: {e}"))
    }

    /// [`picture`], made once.
    fn picture(&self, format: PixelFormat, size: (u32, u32), t: usize) -> Vec<u8> {
        self.pictures
            .borrow_mut()
            .entry((format, size.0, t))
            .or_insert_with(|| picture(format, size, t))
            .clone()
    }
}

/// Sends pictures one way, and spoils the memory each was in as soon as that
/// is allowed: at once when the call copies it, and otherwise when its packet
/// has been received.
struct Feed<'a> {
    rig: &'a Rig,
    way: Way,
    size: (u32, u32),
    surfaces: Vec<(Surface, CudaPicture)>,
    #[cfg(target_os = "windows")]
    textures: Vec<D3d11Texture>,
    free: VecDeque<usize>,
    /// Pictures in flight that are read in place: (frame, where).
    held: Vec<(u32, usize)>,
    /// Surfaces whose packet is out and whose lease is not back yet.
    owed: Vec<usize>,
    leases: (Sender<usize>, Receiver<usize>),
}

impl<'a> Feed<'a> {
    fn new(rig: &'a Rig, way: Way, size: (u32, u32)) -> Self {
        Self::with(rig, way, size, POOL)
    }

    /// With `pool` surfaces or textures to go round in.
    fn with(rig: &'a Rig, way: Way, size: (u32, u32), pool: usize) -> Self {
        let (w, h) = size;
        let count = match way {
            Way::CudaInPlace => pool,
            Way::CudaCopy => 1,
            _ => 0,
        };
        let surfaces = (0..count)
            .map(|_| {
                let s = Surface::new(&rig.producer, PixelFormat::Nv12, w, h, Layout::Padded(8));
                (s, s.picture())
            })
            .collect();
        #[cfg(target_os = "windows")]
        let textures = match way {
            Way::Texture | Way::BgraTexture => (0..pool)
                .map(|_| {
                    rig.device
                        .create_texture(way.format(), w, h)
                        .expect("texture")
                })
                .collect(),
            Way::Slice | Way::BgraSlice => rig
                .device
                .create_texture_array(way.format(), w, h, pool as u32)
                .expect("array"),
            _ => Vec::new(),
        };
        Self {
            rig,
            way,
            size,
            surfaces,
            #[cfg(target_os = "windows")]
            textures,
            free: (0..pool).collect(),
            held: Vec::new(),
            owed: Vec::new(),
            leases: channel(),
        }
    }

    fn send(&mut self, e: &mut Encoder, t: usize, key: bool) {
        let mut data = self.rig.picture(self.way.format(), self.size, t);
        let (w, h) = self.size;
        let (pts, frame) = (t as u64, e.frames_sent());
        let p = &self.rig.producer;
        match self.way {
            Way::Upload | Way::D3dUpload => {
                let mut f = Frame::from_nv12(&data, w, h, pts).expect("frame");
                f.force_keyframe = key;
                e.send_frame(&f).expect("send");
                data.fill(0xee);
            }
            Way::Planar | Way::Bgra | Way::D3dBgra => {
                let mut f =
                    HostFrame::from_packed(self.way.format(), &data, w, h, pts).expect("frame");
                f.force_keyframe = key;
                e.send_host_frame(&f).expect("send");
                data.fill(0xee);
            }
            Way::CudaCopy => {
                let (surface, picture) = &self.surfaces[0];
                surface.write(p, &data);
                let mut f = CudaFrame::new(picture, pts);
                f.force_keyframe = key;
                e.send_cuda(&f).expect("send");
                surface.garbage(p, 0xee);
            }
            Way::CudaInPlace => {
                let at = self.free.pop_front().expect("a surface came back");
                let (surface, picture) = &self.surfaces[at];
                surface.write(p, &data);
                let mut f = CudaFrame::new(picture, pts);
                f.force_keyframe = key;
                let lease = Lease(at, self.leases.0.clone());
                e.send_cuda_in_place(&f, lease).expect("send");
                self.held.push((frame, at));
            }
            #[cfg(target_os = "windows")]
            _ => {
                let at = self.free.pop_front().expect("a texture is free");
                let texture = &self.textures[at];
                texture.write(&data, self.row()).expect("write");
                let mut f = TextureFrame::new(texture, pts);
                f.force_keyframe = key;
                e.send_texture(&f).expect("send");
                self.held.push((frame, at));
            }
            #[cfg(not(target_os = "windows"))]
            _ => unreachable!("a way of Direct3D"),
        }
        self.check();
    }

    #[cfg(target_os = "windows")]
    fn row(&self) -> usize {
        self.size.0 as usize * self.way.format().bytes_per_sample()
    }

    /// The packets have come out: their pictures may change now, no others.
    fn received(&mut self, packets: &[Packet]) {
        let done: BTreeSet<u32> = packets.iter().map(|p| p.frame_index).collect();
        let (out, held) = self.held.iter().partition(|(f, _)| done.contains(f));
        self.held = held;
        let out: Vec<(u32, usize)> = out;
        for (_, at) in out {
            if self.way == Way::CudaInPlace {
                self.surfaces[at].0.garbage(&self.rig.producer, 0xee);
                self.owed.push(at);
                continue;
            }
            #[cfg(target_os = "windows")]
            if self.way.is_texture() {
                let garbage = self.rig.picture(self.way.format(), self.size, 999);
                self.textures[at]
                    .write(&garbage, self.row())
                    .expect("write");
            }
            self.free.push_back(at);
        }
        // The lease ends with the packet, or, for a frame coded before earlier
        // ones, soon after it: never before.
        for at in self.leases.1.try_iter() {
            let owed = self.owed.iter().position(|&o| o == at);
            self.owed
                .remove(owed.expect("a lease ended before its packet"));
            self.free.push_back(at);
        }
    }

    /// No lease has come back on its own.
    fn check(&self) {
        assert!(self.leases.1.try_recv().is_err(), "a lease came back early");
    }
}

/// How packets are collected.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Take {
    /// `receive_packet` until there is none.
    Due,
    /// One `receive_packet` per frame, as `encode` does.
    One,
    /// `receive_packet_now` until there is none.
    Now,
    /// One `receive_packet_now` per frame: the next frame goes in while the
    /// pictures started with this one are being encoded.
    OneNow,
    /// Looks with no wait at all, then a wait with a limit: needs events.
    Look,
}

fn collect(e: &mut Encoder, take: Take, feed: &mut Feed<'_>, out: &mut Vec<Packet>) {
    let mut got = |feed: &mut Feed<'_>, p: Option<Packet>| {
        let some = p.is_some();
        let p: Vec<Packet> = p.into_iter().collect();
        feed.received(&p);
        out.extend(p);
        some
    };
    match take {
        Take::Due => while got(feed, e.receive_packet().expect("packet")) {},
        Take::Now => while got(feed, e.receive_packet_now().expect("packet")) {},
        Take::One => drop(got(feed, e.receive_packet().expect("packet"))),
        Take::OneNow => drop(got(feed, e.receive_packet_now().expect("packet"))),
        Take::Look => {
            for _ in 0..3 {
                let look = e.receive_packet_within(Duration::ZERO).expect("look");
                got(feed, look);
            }
            let wait = e.receive_packet_within(Duration::from_millis(20));
            got(feed, wait.expect("wait"));
        }
    }
}

/// What happens before a frame is sent.
#[derive(Clone, Copy, PartialEq)]
enum Event {
    /// The frame this many before it was lost.
    Lost(u32),
    Key,
}

/// The packets of `count` frames sent one way.
fn run(
    rig: &Rig,
    way: Way,
    c: &Config,
    take: Take,
    count: usize,
    events: &[(usize, Event)],
) -> Vec<Packet> {
    let mut e = rig.encoder(way, c);
    // As few as the documentation of `send_texture` says are enough; more where
    // packets are only looked for, and may come later.
    let least = (e.lookahead() + 2 * e.b_frames()) as usize + e.output_delay() + 1;
    let pool = if take == Take::Look { least + 8 } else { least };
    let mut feed = Feed::with(rig, way, (c.width, c.height), pool);
    let mut out = Vec::new();
    for t in 0..count {
        let mut key = false;
        for (_, event) in events.iter().filter(|e| e.0 == t) {
            match event {
                Event::Lost(back) => e
                    .invalidate_from(e.frames_sent() - back)
                    .expect("invalidate"),
                Event::Key => key = true,
            }
        }
        feed.send(&mut e, t, key);
        collect(&mut e, take, &mut feed, &mut out);
    }
    e.finish().expect("finish");
    collect(&mut e, Take::Due, &mut feed, &mut out);
    assert_eq!(out.len(), count);
    assert!(feed.held.is_empty() && feed.owed.is_empty());
    // What has been spoiled stays registered, and goes with the encoder.
    drop(e);
    feed.check();
    out
}

#[track_caller]
fn same(name: &str, want: &[Packet], got: &[Packet]) {
    assert_eq!(want.len(), got.len(), "{name}");
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        let what = |p: &Packet| (p.pts, p.dts, p.frame_index, p.keyframe);
        assert_eq!(what(a), what(b), "{name}: packet {i}");
        assert!(
            a.data == b.data,
            "{name}: packet {i} has {} bytes for {}, other ones",
            b.data.len(),
            a.data.len()
        );
    }
    let bytes: usize = want.iter().map(|p| p.data.len()).sum();
    assert!(bytes > 5_000, "{name}: only {bytes} bytes");
    println!("{name}: {} packets, {bytes} bytes, identical", want.len());
}

fn base(codec: Codec) -> Config {
    let mut c = match codec {
        Codec::H264 => Config::h264(W, H),
        Codec::Hevc => Config::hevc(W, H),
        _ => Config::av1(W, H),
    };
    c.rate_control = RateControl::const_qp(if codec == Codec::Av1 { 100 } else { 27 });
    c.gop_length = Some(Config::INFINITE_GOP);
    c.b_frames = Some(0);
    c
}

fn low_latency(codec: Codec) -> Config {
    let mut c = base(codec);
    c.preset = Preset::P1;
    c.tuning = Tuning::UltraLowLatency;
    let mut b = Bitrate::new(4_000_000);
    b.vbv_buffer_size = b.one_frame_vbv(c.frame_rate);
    c.rate_control = RateControl::Cbr(b);
    c
}

/// With B-frames the outputs come in decode order. A picture read in place is
/// not given back with the packet that came out of its buffer before its own is
/// out, and the surfaces are not written over before that: the producer
/// spoils each at once, and packets are collected as early as can be.
fn reordered(codec: Codec) {
    let rig = Rig::new();
    let mut c = base(codec);
    c.gop_length = Some(20);
    // The AV1 tests go up to two.
    let most = if codec == Codec::Av1 { 2 } else { 3 };
    for b in 2..=most {
        c.b_frames = Some(b);
        let want = run(&rig, Way::Upload, &c, Take::Due, 40, &[]);
        for &way in YUV {
            for take in [Take::One, Take::Now, Take::OneNow] {
                let mut c = c.clone();
                c.output_delay = (take == Take::One).then_some(0);
                let got = run(&rig, way, &c, take, 40, &[]);
                same(
                    &format!("{codec} {b} B-frames {way:?} {take:?}"),
                    &want,
                    &got,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn inputs_are_held_until_their_own_packet_h264() {
    reordered(Codec::H264);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn inputs_are_held_until_their_own_packet_hevc() {
    reordered(Codec::Hevc);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn inputs_are_held_until_their_own_packet_av1() {
    reordered(Codec::Av1);
}

/// Lookahead, two passes, the temporal filter and the ultra-high-quality tuning
/// with every input. The encoder has seen more frames than it has coded, and
/// the producer spoils each picture as soon as its packet is out: a stage that
/// still reads one, ahead or behind, gives other bytes.
fn looking_ahead(codec: Codec) {
    let rig = Rig::new();
    let mut plain = base(codec);
    plain.gop_length = Some(30);
    plain.rate_control = RateControl::vbr(3_000_000, 6_000_000);
    plain.lookahead = Some(Lookahead::new(8));
    let mut both = plain.clone();
    both.b_frames = Some(2);
    both.lookahead = Some(Lookahead::new(13));
    both.multi_pass = Some(MultiPass::FullResolution);
    let mut filter = base(codec);
    (filter.gop_length, filter.b_frames) = (Some(30), Some(4));
    filter.temporal_filter = Some(true);
    let mut arms = vec![
        ("lookahead", plain),
        ("lookahead, 2 passes, 2 B-frames", both),
        ("filter", filter),
    ];
    if codec != Codec::Av1 {
        let mut wave = base(codec);
        wave.b_frames = None;
        wave.rate_control = RateControl::constant_quality(28);
        wave.lookahead = Some(Lookahead::new(8));
        wave.multi_pass = Some(MultiPass::QuarterResolution);
        wave.intra_refresh = Some(IntraRefresh::new(20, 5));
        arms.push(("lookahead, intra refresh", wave));
    }
    if codec != Codec::H264 {
        let mut uhq = base(codec);
        (uhq.gop_length, uhq.b_frames) = (Some(50), None);
        uhq.tuning = Tuning::UltraHighQuality;
        arms.push(("uhq", uhq));
    }
    for (name, c) in arms {
        let want = run(&rig, Way::Upload, &c, Take::Due, 50, &[]);
        for &way in YUV {
            let mut early = c.clone();
            early.output_delay = Some(0);
            let got = run(&rig, way, &early, Take::One, 50, &[]);
            same(&format!("{codec} {name} {way:?}"), &want, &got);
            if cfg!(target_os = "windows") {
                let mut c = c.clone();
                c.completion_events = true;
                let got = run(&rig, way, &c, Take::Look, 50, &[]);
                same(&format!("{codec} {name} {way:?} events"), &want, &got);
            }
        }
        // What the documentation says of these encoders.
        let mut e = rig.encoder(Way::Upload, &c);
        let mut feed = Feed::new(&rig, Way::Upload, (W, H));
        let room = e.free_slots();
        for t in 0..room {
            assert_eq!(e.free_slots(), room - t, "{codec} {name}");
            feed.send(&mut e, t, false);
        }
        assert_eq!(e.free_slots(), 0, "{codec} {name}");
        assert!(matches!(
            e.invalidate_from(1),
            Err(Error::InvalidCall { .. })
        ));
        let mut out = Vec::new();
        collect(&mut e, Take::Now, &mut feed, &mut out);
        assert!(!out.is_empty(), "{codec} {name}: a full queue moves on");
        out.extend(e.resize(320, 180).expect("resize"));
        assert_eq!(out.len(), room, "{codec} {name}");
        let mut feed = Feed::new(&rig, Way::Upload, (320, 180));
        let mut small = Vec::new();
        for t in 0..room {
            feed.send(&mut e, t, false);
            collect(&mut e, Take::Now, &mut feed, &mut small);
        }
        e.finish().expect("finish");
        collect(&mut e, Take::Due, &mut feed, &mut small);
        assert_eq!(small.len(), room, "{codec} {name}");
        assert!(small[0].keyframe);
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn looking_ahead_with_every_input_h264() {
    looking_ahead(Codec::H264);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn looking_ahead_with_every_input_hevc() {
    looking_ahead(Codec::Hevc);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn looking_ahead_with_every_input_av1() {
    looking_ahead(Codec::Av1);
}

/// Completion events with every input: held packets, looks that find nothing,
/// waits with a limit, forced keyframes.
#[cfg(target_os = "windows")]
fn with_events(codec: Codec) {
    let rig = Rig::new();
    let mut reorder = base(codec);
    (reorder.gop_length, reorder.b_frames) = (Some(20), Some(2));
    let keys = [(9, Event::Key), (10, Event::Key)];
    for (name, c) in [
        ("cqp", base(codec)),
        ("low latency", low_latency(codec)),
        ("2 B-frames", reorder),
    ] {
        for ways in [YUV, BGRA] {
            let want = run(&rig, ways[0], &c, Take::Due, 30, &keys);
            for &way in ways {
                let mut c = c.clone();
                c.completion_events = true;
                for take in [Take::Due, Take::Look] {
                    let got = run(&rig, way, &c, take, 30, &keys);
                    same(
                        &format!("{codec} {name} events {way:?} {take:?}"),
                        &want,
                        &got,
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn events_with_every_input_h264() {
    with_events(Codec::H264);
}

#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn events_with_every_input_hevc() {
    with_events(Codec::Hevc);
}

#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn events_with_every_input_av1() {
    with_events(Codec::Av1);
}

/// Losses and intra refresh with every input, with events and without.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn recovery_with_every_input_h264() {
    recovery(Codec::H264);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn recovery_with_every_input_hevc() {
    recovery(Codec::Hevc);
}

fn recovery(codec: Codec) {
    let rig = Rig::new();
    let mut lossy = low_latency(codec);
    lossy.reference_frames = Some(6);
    let mut wave = low_latency(codec);
    // Left to the option, which leaves them out.
    wave.b_frames = None;
    wave.intra_refresh = Some(IntraRefresh::new(20, 5));
    // The second report of a loss covers what the first did.
    let losses = [
        (8, Event::Lost(2)),
        (9, Event::Lost(3)),
        (15, Event::Key),
        (20, Event::Lost(1)),
        (26, Event::Lost(4)),
    ];
    for (name, c, events) in [("losses", lossy, &losses[..]), ("wave", wave, &[])] {
        for ways in [YUV, BGRA] {
            let want = run(&rig, ways[0], &c, Take::Due, 36, events);
            let keys = want.iter().filter(|p| p.keyframe).count();
            assert_eq!(keys, if events.is_empty() { 1 } else { 2 }, "{name}");
            for &way in ways {
                let got = run(&rig, way, &c, Take::Now, 36, events);
                same(&format!("{codec} {name} {way:?}"), &want, &got);
                if cfg!(target_os = "windows") {
                    let mut c = c.clone();
                    c.completion_events = true;
                    let got = run(&rig, way, &c, Take::Look, 36, events);
                    same(&format!("{codec} {name} {way:?} events"), &want, &got);
                }
            }
        }
    }
}

/// Zero reorder delay means no B-frames: the stream of asking for none, two
/// pictures kept back by default, and none with `receive_packet_now`.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn zero_reorder_delay_with_every_input() {
    let rig = Rig::new();
    for &codec in Codec::ALL {
        let mut c = base(codec);
        c.b_frames = None;
        c.zero_reorder_delay = Some(true);
        assert_eq!(c.effective_output_delay(), Config::DEFAULT_OUTPUT_DELAY);
        let mut e = rig.encoder(Way::Upload, &c);
        assert_eq!((e.b_frames(), e.output_delay()), (0, 2));
        let mut feed = Feed::new(&rig, Way::Upload, (W, H));
        for t in 0..10 {
            feed.send(&mut e, t, false);
            let p = e.receive_packet_now().expect("packet").expect("this one");
            assert_eq!(p.frame_index, t as u32);
        }
        drop(e);
        let mut asked = c.clone();
        asked.b_frames = Some(0);
        for ways in [YUV, BGRA] {
            let want = run(&rig, ways[0], &asked, Take::Due, 24, &[]);
            for &way in ways {
                for take in [Take::Due, Take::Now] {
                    let got = run(&rig, way, &c, take, 24, &[]);
                    same(
                        &format!("{codec} zero reorder {way:?} {take:?}"),
                        &want,
                        &got,
                    );
                }
            }
        }
        let mut refused = c.clone();
        refused.b_frames = Some(2);
        assert!(matches!(
            refused.validate(),
            Err(Error::InvalidConfig { .. })
        ));
    }
}

/// One rule for the colours of BGRA, whatever it comes in: each label gives
/// the same bytes every way, and another matrix or range gives others.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_bgra_label_means_the_same_for_every_input() {
    let rig = Rig::new();
    let labels = [
        None,
        Some(ColorDescription::BGRA_DESKTOP),
        Some(ColorDescription::BT709),
        Some(ColorDescription::BT2020_PQ),
        Some(ColorDescription::new(1, 13, 5, true)),
    ];
    for &codec in Codec::ALL {
        let mut streams = Vec::new();
        for color in labels {
            let mut c = base(codec);
            c.color = color;
            let want = run(&rig, BGRA[0], &c, Take::Due, 4, &[]);
            for &way in BGRA {
                let got = run(&rig, way, &c, Take::Due, 4, &[]);
                same(&format!("{codec} {color:?} {way:?}"), &want, &got);
            }
            // The last picture has no header, so only the pixels tell.
            streams.push(want[3].data.clone());
        }
        // The first two are both BT.601 at this size: the same pixels.
        for (i, a) in streams.iter().enumerate().skip(1) {
            for (j, b) in streams.iter().enumerate().skip(i + 1) {
                assert!(a != b, "{codec}: labels {i} and {j} convert the same");
            }
        }
        // Only measured, not a rule: printed.
        println!("{codec}: no label is BT.601: {}", streams[0] == streams[1]);
    }
}

/// Resizing down and up with pictures in flight, for every input, with events
/// and without. Everything old comes back with the packets.
fn resizes(codec: Codec) {
    let rig = Rig::new();
    let sizes = [(W, H), (320, 180), (W, H), (480, 270)];
    let go = |way: Way, c: &Config, take: Take| {
        let mut c = c.clone();
        c.max_size = Some((W, H));
        let mut e = rig.encoder(way, &c);
        let (mut out, mut t) = (Vec::new(), 0);
        // Kept to the end: the encoder must let go of the old ones by itself.
        let mut feeds: Vec<Feed<'_>> = Vec::new();
        for size in sizes {
            if let Some(last) = feeds.last_mut() {
                let packets = e.resize(size.0, size.1).expect("resize");
                last.received(&packets);
                let left = last.held.len() + last.owed.len();
                assert_eq!(left, 0, "pictures are still held");
                out.extend(packets);
            }
            let mut feed = Feed::new(&rig, way, size);
            for _ in 0..7 {
                feed.send(&mut e, t, false);
                collect(&mut e, take, &mut feed, &mut out);
                t += 1;
            }
            feeds.push(feed);
        }
        e.finish().expect("finish");
        collect(
            &mut e,
            Take::Due,
            feeds.last_mut().expect("feeds"),
            &mut out,
        );
        assert_eq!(out.len(), t);
        out
    };
    for b in [0, 2] {
        let mut c = base(codec);
        (c.gop_length, c.b_frames) = (Some(30), Some(b));
        for ways in [YUV, BGRA] {
            let want = go(ways[0], &c, Take::Due);
            for &way in ways {
                let name = format!("{codec} {b} B-frames resized {way:?}");
                same(&name, &want, &go(way, &c, Take::OneNow));
                if cfg!(target_os = "windows") {
                    let mut c = c.clone();
                    c.completion_events = true;
                    same(&format!("{name} events"), &want, &go(way, &c, Take::Look));
                }
            }
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn every_input_resizes_with_pictures_in_flight_h264() {
    resizes(Codec::H264);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn every_input_resizes_with_pictures_in_flight_hevc() {
    resizes(Codec::Hevc);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn every_input_resizes_with_pictures_in_flight_av1() {
    resizes(Codec::Av1);
}

/// An encoder dropped with pictures in flight, some of them read already and
/// their inputs waiting for a B-frame, gives every lease and owner back, and
/// the producer can write to the memory.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_drop_at_any_moment_gives_everything_back() {
    let rig = Rig::new();
    for events in [false, cfg!(target_os = "windows")] {
        for sent in 1..=9 {
            for taken in 0..=2 {
                let mut c = base(Codec::Hevc);
                (c.gop_length, c.b_frames) = (Some(20), Some(2));
                c.completion_events = events;
                let mut e = rig.encoder(Way::CudaInPlace, &c);
                let mut feed = Feed::new(&rig, Way::CudaInPlace, (W, H));
                for t in 0..sent {
                    feed.send(&mut e, t, false);
                }
                let mut packets = Vec::new();
                for _ in 0..taken {
                    collect(&mut e, Take::OneNow, &mut feed, &mut packets);
                }
                assert_eq!(feed.held.len(), sent - packets.len());
                let held = feed.held.iter().map(|h| h.1);
                let held: BTreeSet<usize> = held.chain(feed.owed.iter().copied()).collect();
                drop(e);
                let back: BTreeSet<usize> = feed.leases.1.try_iter().collect();
                assert_eq!(back, held, "{sent} sent, {taken} taken");
                for (surface, _) in &feed.surfaces {
                    surface.garbage(&rig.producer, 1);
                }
            }
        }
    }
}

/// A picture whose output could not be read is still the driver's: `resize`
/// flushes it before it changes the size, and what follows is the same as
/// without the error.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_picture_that_was_not_read_is_flushed_before_a_resize() {
    let rig = Rig::new();
    let small = (320, 180);
    for &codec in Codec::ALL {
        for b in [0, 2] {
            let mut c = base(codec);
            (c.gop_length, c.b_frames) = (Some(30), Some(b));
            (c.max_size, c.output_delay) = (Some((W, H)), Some(0));
            let go = |fault: bool| {
                let mut c = c.clone();
                c.fault = fault.then_some(rusty_nvenc::Fault::OutputNotRead(1));
                let mut e = rig.encoder(Way::Upload, &c);
                let mut feed = Feed::new(&rig, Way::Upload, (W, H));
                let mut errors = 0;
                // With no B-frames nothing else is in the encoder by then.
                let sent = b as usize + 1;
                for t in 0..sent {
                    feed.send(&mut e, t, false);
                    if fault && t + 1 == sent {
                        assert!(e.receive_packet().is_err(), "{codec} {b}");
                        errors = 1;
                    }
                }
                let old = e.resize(small.0, small.1).expect("resize");
                assert_eq!(old.len(), sent - errors, "{codec} {b}");
                let mut feed = Feed::new(&rig, Way::Upload, small);
                let mut out = Vec::new();
                for t in 0..6 {
                    feed.send(&mut e, t, false);
                    out.extend(e.receive_packet().expect("packet"));
                }
                e.finish().expect("finish");
                while let Some(p) = e.receive_packet().expect("packet") {
                    out.push(p);
                }
                out
            };
            let (want, got) = (go(false), go(true));
            assert_eq!((want.len(), got.len()), (6, 6), "{codec} {b}");
            for (a, b) in want.iter().zip(&got) {
                assert!(a.data == b.data, "{codec}: other bytes after the error");
            }
        }
    }
}

/// `finish` right after `resize`: the encoder is empty, so it returns at once,
/// with completion events too.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn finishing_right_after_a_resize_ends_the_stream() {
    let rig = Rig::new();
    for &codec in Codec::ALL {
        for events in [false, cfg!(target_os = "windows")] {
            let mut c = base(codec);
            (c.gop_length, c.b_frames) = (Some(30), Some(2));
            c.max_size = Some((W, H));
            c.completion_events = events;
            let mut e = rig.encoder(Way::Upload, &c);
            let mut feed = Feed::new(&rig, Way::Upload, (W, H));
            for t in 0..5 {
                feed.send(&mut e, t, false);
            }
            assert_eq!(e.resize(320, 180).expect("resize").len(), 5, "{codec}");
            e.finish().expect("finish");
            assert_eq!(e.receive_packet(), Ok(None), "{codec}");
        }
    }
}

/// A panic in the closure that is lent a packet goes through, and the picture
/// comes back all the same: its lease ends and it can be sent again.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_panic_in_the_callers_closure_gives_the_picture_back() {
    let rig = Rig::new();
    let mut c = base(Codec::Hevc);
    c.output_delay = Some(0);
    let mut e = rig.encoder(Way::CudaInPlace, &c);
    let feed = Feed::with(&rig, Way::CudaInPlace, (W, H), 1);
    let (surface, picture) = &feed.surfaces[0];
    let free = e.free_slots();
    for t in 0..4u64 {
        surface.write(
            &rig.producer,
            &rig.picture(PixelFormat::Nv12, (W, H), t as usize),
        );
        let lease = Lease(7, feed.leases.0.clone());
        e.send_cuda_in_place(&CudaFrame::new(picture, t), lease)
            .expect("send");
        let mut take = || e.receive_packet_with(|p| assert!(t % 2 == 0, "frame {}", p.pts));
        let taken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&mut take));
        assert_eq!(taken.is_err(), t % 2 == 1, "frame {t}");
        assert_eq!(feed.leases.1.try_recv(), Ok(7), "frame {t}");
        assert_eq!(e.free_slots(), free);
    }
    assert_eq!(e.packets_received(), 4);
}

/// The encoder with a time limit: the same bytes for host frames, CUDA
/// pictures and textures, through a resize and a loss, with events.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_watched_encoder_with_every_input() {
    let rig = Rig::new();
    let limit = Duration::from_secs(20);
    for &way in YUV.iter().chain(BGRA) {
        let mut c = low_latency(Codec::Hevc);
        c.pixel_format = way.format();
        c.reference_frames = Some(4);
        c.max_size = Some((W, H));
        c.completion_events = cfg!(target_os = "windows");
        let plain = {
            let mut e = rig.encoder(way, &c);
            let (mut out, mut t) = (Vec::new(), 0);
            for size in [(W, H), (320, 180)] {
                if size.0 != W {
                    out.extend(e.resize(size.0, size.1).expect("resize"));
                }
                let mut feed = Feed::new(&rig, way, size);
                for i in 0..8 {
                    if i == 5 {
                        e.invalidate_from(e.frames_sent() - 2).expect("loss");
                    }
                    feed.send(&mut e, t, false);
                    collect(&mut e, Take::Due, &mut feed, &mut out);
                    t += 1;
                }
            }
            out
        };
        let mut e = rig.watched(way, &c, limit);
        let (mut out, mut t) = (Vec::new(), 0u32);
        for size in [(W, H), (320, 180)] {
            if size.0 != W {
                out.extend(e.resize(size.0, size.1).expect("resize"));
            }
            let feed = Feed::new(&rig, way, size);
            for i in 0..8 {
                if i == 5 {
                    e.invalidate_from(t - 2).expect("loss");
                }
                let mut data = rig.picture(way.format(), size, t as usize);
                let (w, h, pts) = (size.0, size.1, u64::from(t));
                let packet = match way {
                    Way::Upload | Way::D3dUpload => {
                        e.encode(&Frame::from_nv12(&data, w, h, pts).expect("frame"))
                    }
                    Way::Planar | Way::Bgra | Way::D3dBgra => {
                        let f = HostFrame::from_packed(way.format(), &data, w, h, pts);
                        e.encode_host_frame(&f.expect("frame"))
                    }
                    Way::CudaCopy | Way::CudaInPlace => {
                        let (surface, picture) = &feed.surfaces[0];
                        surface.write(&rig.producer, &data);
                        let f = CudaFrame::new(picture, pts);
                        if way == Way::CudaCopy {
                            e.encode_cuda(&f)
                        } else {
                            let packet =
                                e.encode_cuda_in_place(&f, Lease(3, feed.leases.0.clone()));
                            assert_eq!(feed.leases.1.try_recv(), Ok(3), "free again");
                            packet
                        }
                    }
                    #[cfg(target_os = "windows")]
                    _ => {
                        let texture = &feed.textures[i % 2];
                        texture.write(&data, feed.row()).expect("write");
                        e.encode_texture(&TextureFrame::new(texture, pts))
                    }
                    #[cfg(not(target_os = "windows"))]
                    _ => unreachable!("a way of Direct3D"),
                };
                out.extend(packet.expect("encode"));
                data.fill(0xee);
                t += 1;
            }
        }
        e.finish().expect("finish");
        same(&format!("watched {way:?}"), &plain, &out);
    }
}
