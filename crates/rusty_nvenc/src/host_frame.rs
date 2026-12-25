//! Frames in CPU memory in a layout the driver takes as it is, besides NV12
//! and P010: planar 4:2:0 and BGRA.

use crate::config::PixelFormat;
use crate::Error;

const SHORT: Error = Error::InvalidFrame {
    reason: "a plane is shorter than its stride, width and height need",
};

/// One picture in CPU memory in planar 4:2:0 ([`PixelFormat::Yuv420p`]) or
/// BGRA ([`PixelFormat::Bgra8`]), for
/// [`Encoder::send_host_frame`](crate::Encoder::send_host_frame).
///
/// These are what software decoders and screen capture hand out. The planes
/// go to the GPU as they are: the caller neither interleaves the chroma nor
/// converts colours. NV12 and P010 pictures are [`Frame`](crate::Frame)s.
///
/// The planes are borrowed for the call that takes the frame, no longer.
///
/// ```no_run
/// use rusty_nvenc::{Config, Encoder, HostFrame, PixelFormat};
///
/// # fn main() -> Result<(), rusty_nvenc::Error> {
/// let mut config = Config::h264(1280, 720);
/// config.pixel_format = PixelFormat::Yuv420p;
/// let mut encoder = Encoder::new(&config)?;
/// // A decoder's picture: three planes, rows padded to 1344 and 672 bytes.
/// let (y, u, v) = (vec![90; 1344 * 720], vec![128; 672 * 360], vec![128; 672 * 360]);
/// let frame = HostFrame::yuv420p((&y, 1344), (&u, 672), (&v, 672), 0);
/// let _ = encoder.encode_host_frame(&frame)?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HostFrame<'a> {
    format: PixelFormat,
    /// Each plane with its stride in bytes; the ones a format does not have
    /// are empty.
    planes: [(&'a [u8], usize); 3],
    /// Presentation timestamp, in any unit the caller likes; it comes back
    /// on the packet unchanged.
    pub pts: u64,
    /// Duration, in the same unit; it comes back on the packet unchanged.
    pub duration: u64,
    /// Ask for a keyframe (IDR) here.
    pub force_keyframe: bool,
}

/// The planes of a picture: (bytes per row, rows) of each. An error if a row
/// has more bytes than a `usize` counts, which only 32-bit targets can meet.
fn shape(format: PixelFormat, width: usize, height: usize) -> Result<[(usize, usize); 3], Error> {
    match format {
        PixelFormat::Bgra8 => {
            let row = width.checked_mul(4).ok_or(Error::InvalidFrame {
                reason: "the frame is too wide for this platform",
            })?;
            Ok([(row, height), (0, 0), (0, 0)])
        }
        _ => {
            let chroma = (width / 2, height / 2);
            Ok([(width, height), chroma, chroma])
        }
    }
}

/// One plane to copy: from the caller, and where it goes in GPU memory.
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) struct PlaneCopy<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) stride: usize,
    pub(crate) row_bytes: usize,
    pub(crate) rows: usize,
    pub(crate) to_offset: usize,
    pub(crate) to_pitch: usize,
}

impl<'a> HostFrame<'a> {
    fn new(format: PixelFormat, planes: [(&'a [u8], usize); 3], pts: u64) -> Self {
        Self {
            format,
            planes,
            pts,
            duration: 0,
            force_keyframe: false,
        }
    }

    /// A planar 4:2:0 frame (FFmpeg's `yuv420p`) from its luma, Cb and Cr
    /// planes, each with the bytes from one row to the next. For YV12, whose
    /// Cr comes first in memory, still give Cb as `u`.
    ///
    /// The planes are checked against the encoder's size when it is sent.
    #[must_use]
    pub fn yuv420p(
        y: (&'a [u8], usize),
        u: (&'a [u8], usize),
        v: (&'a [u8], usize),
        pts: u64,
    ) -> Self {
        Self::new(PixelFormat::Yuv420p, [y, u, v], pts)
    }

    /// A BGRA frame: four bytes per pixel, blue first, rows `stride` bytes
    /// apart, top row first. The alpha (or padding) byte is ignored.
    ///
    /// The GPU converts it to 4:2:0 as it does a BGRA texture, by the rule in
    /// [`ColorDescription`](crate::ColorDescription#bgra).
    ///
    /// The data is checked against the encoder's size when it is sent.
    #[must_use]
    pub fn bgra(data: &'a [u8], stride: usize, pts: u64) -> Self {
        Self::new(
            PixelFormat::Bgra8,
            [(data, stride), (&[], 0), (&[], 0)],
            pts,
        )
    }

    /// A frame over one contiguous buffer with no row padding: for
    /// [`PixelFormat::Yuv420p`] the luma, Cb and Cr planes one after the
    /// other (`width * height * 3 / 2` bytes), for [`PixelFormat::Bgra8`]
    /// `width * height * 4` bytes.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if `data` is shorter than that, or for the
    /// other formats, which are [`Frame`](crate::Frame)s.
    pub fn from_packed(
        format: PixelFormat,
        data: &'a [u8],
        width: u32,
        height: u32,
        pts: u64,
    ) -> Result<Self, Error> {
        if !matches!(format, PixelFormat::Yuv420p | PixelFormat::Bgra8) {
            return Err(Error::InvalidFrame {
                reason: "a HostFrame is planar 4:2:0 or BGRA; NV12 and P010 are Frames",
            });
        }
        let mut planes = [(&[][..], 0); 3];
        let mut rest = data;
        let shape = shape(format, width as usize, height as usize)?;
        for (plane, (row, rows)) in planes.iter_mut().zip(shape) {
            let bytes = row.checked_mul(rows).filter(|&b| b <= rest.len());
            let (this, next) = rest.split_at(bytes.ok_or(Error::InvalidFrame {
                reason: "the buffer is shorter than one frame of this size",
            })?);
            *plane = (this, row);
            rest = next;
        }
        Ok(Self::new(format, planes, pts))
    }

    /// The layout of the picture.
    #[must_use]
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// The copies that put a picture of this size into GPU memory whose rows
    /// are `pitch` bytes apart, as the driver expects its planes there: Cb
    /// starts after the last luma row and Cr after the last Cb row, both at
    /// half the luma pitch.
    ///
    /// Every plane is checked to hold its rows.
    pub(crate) fn copies(
        &self,
        width: u32,
        height: u32,
        pitch: usize,
    ) -> Result<impl Iterator<Item = PlaneCopy<'a>>, Error> {
        let mut to_offset = 0;
        let mut copies = [const { None }; 3];
        let shape = shape(self.format, width as usize, height as usize)?;
        for (at, (row_bytes, rows)) in shape.into_iter().enumerate() {
            if rows == 0 {
                continue;
            }
            let (data, stride) = self.planes[at];
            if stride < row_bytes {
                return Err(Error::InvalidFrame {
                    reason: "a stride is smaller than a row of its plane",
                });
            }
            let needed = (rows - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(row_bytes));
            if needed.is_none_or(|n| data.len() < n) {
                return Err(SHORT);
            }
            let to_pitch = if at == 0 { pitch } else { pitch / 2 };
            copies[at] = Some(PlaneCopy {
                data,
                stride,
                row_bytes,
                rows,
                to_offset,
                to_pitch,
            });
            to_offset += to_pitch * rows;
        }
        Ok(copies.into_iter().flatten())
    }

    /// Appends the picture to `out` without row padding, as
    /// [`HostFrame::from_packed`] reads it.
    pub(crate) fn pack(&self, width: u32, height: u32, out: &mut Vec<u8>) -> Result<(), Error> {
        for plane in self.copies(width, height, 0)? {
            for row in plane.data.chunks(plane.stride).take(plane.rows) {
                out.extend_from_slice(&row[..plane.row_bytes]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_planes_land_where_the_driver_looks_for_them() {
        let (y, u, v) = (vec![1; 10 * 4], vec![2; 5 * 2], vec![3; 6 * 2]);
        let f = HostFrame::yuv420p((&y, 10), (&u, 5), (&v, 6), 0);
        let got: Vec<_> = f
            .copies(8, 4, 64)
            .expect("fits")
            .map(|c| {
                (
                    c.data[0],
                    c.stride,
                    c.row_bytes,
                    c.rows,
                    c.to_offset,
                    c.to_pitch,
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                (1, 10, 8, 4, 0, 64),
                (2, 5, 4, 2, 256, 32),
                (3, 6, 4, 2, 320, 32)
            ]
        );
        let b = [9; 32 * 2 + 4];
        let f = HostFrame::bgra(&b, 36, 0);
        let got: Vec<_> = f.copies(8, 2, 64).expect("fits").collect();
        assert_eq!(got.len(), 1);
        assert_eq!(
            (got[0].row_bytes, got[0].rows, got[0].to_pitch),
            (32, 2, 64)
        );
    }

    #[test]
    fn short_planes_and_strides_are_refused() {
        // The last row needs no padding behind it, and not a byte less.
        let (y, c) = (vec![0; 10 * 3 + 8], vec![0; 5 + 4]);
        let fits = |f: HostFrame<'_>| f.copies(8, 4, 64).map(|_| ());
        assert_eq!(
            fits(HostFrame::yuv420p((&y, 10), (&c, 5), (&c, 5), 0)),
            Ok(())
        );
        for f in [
            HostFrame::yuv420p((&y[1..], 10), (&c, 5), (&c, 5), 0),
            HostFrame::yuv420p((&y, 10), (&c[1..], 5), (&c, 5), 0),
            HostFrame::yuv420p((&y, 10), (&c, 5), (&c[1..], 5), 0),
            HostFrame::yuv420p((&y, 7), (&c, 5), (&c, 5), 0),
            HostFrame::yuv420p((&y, 10), (&c, 3), (&c, 5), 0),
            HostFrame::yuv420p((&y, usize::MAX), (&c, 5), (&c, 5), 0),
            HostFrame::bgra(&y, 32, 0),
        ] {
            assert!(matches!(fits(f), Err(Error::InvalidFrame { .. })), "{f:?}");
        }
    }

    #[test]
    fn a_row_that_overflows_is_refused() {
        let widest = usize::MAX / 4;
        let row = |w| shape(PixelFormat::Bgra8, w, 2).map(|s| s[0]);
        assert_eq!(row(widest), Ok((widest * 4, 2)));
        assert!(matches!(row(widest + 1), Err(Error::InvalidFrame { .. })));
        // Through the front door: too large for memory everywhere, and for a
        // `usize` on 32-bit targets.
        let huge = HostFrame::from_packed(PixelFormat::Bgra8, &[0; 64], u32::MAX, u32::MAX, 0);
        assert!(matches!(huge, Err(Error::InvalidFrame { .. })));
        let huge = HostFrame::bgra(&[0; 64], usize::MAX, 0);
        assert!(huge.copies(u32::MAX, u32::MAX, 0).is_err());
    }

    #[test]
    fn packing_removes_the_padding() {
        let y: Vec<u8> = (0..12).collect();
        let (u, v) = ([20, 21, 99], [30, 31, 99]);
        let f = HostFrame::yuv420p((&y, 6), (&u, 3), (&v, 3), 0);
        let mut out = Vec::new();
        f.pack(4, 2, &mut out).expect("fits");
        assert_eq!(out, [0, 1, 2, 3, 6, 7, 8, 9, 20, 21, 30, 31]);
        let again = HostFrame::from_packed(PixelFormat::Yuv420p, &out, 4, 2, 0).expect("whole");
        let mut twice = Vec::new();
        again.pack(4, 2, &mut twice).expect("fits");
        assert_eq!(twice, out);
        let short = HostFrame::from_packed(PixelFormat::Yuv420p, &out[1..], 4, 2, 0);
        assert!(short.is_err());
        assert!(HostFrame::from_packed(PixelFormat::Bgra8, &[0; 32], 4, 2, 0).is_ok());
        assert!(HostFrame::from_packed(PixelFormat::Bgra8, &[0; 31], 4, 2, 0).is_err());
        assert!(HostFrame::from_packed(PixelFormat::Nv12, &[0; 99], 4, 2, 0).is_err());
    }
}
