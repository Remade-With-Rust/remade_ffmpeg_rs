//! Vorbis comments: the tags of Ogg Vorbis, Opus and FLAC files.
//!
//! A vendor string and a list of `NAME=value`, every string with its length in front. Names are
//! given in FFmpeg's spelling (`title`, `track`, `album_artist`), as elsewhere in the engine.

use rff_core::Dictionary;

/// Names that FFmpeg calls something else: its own, and the comment's.
const NAMES: [(&str, &str); 4] = [
    ("album_artist", "ALBUMARTIST"),
    ("track", "TRACKNUMBER"),
    ("disc", "DISCNUMBER"),
    ("comment", "DESCRIPTION"),
];

/// The vendor and the tags in `data`, which starts at the length of the vendor. What is cut short or
/// is not text in UTF-8 is left out. Of a name that comes more than once, the values are joined by
/// `;`, as FFmpeg does.
pub fn parse(data: &[u8]) -> (&[u8], Dictionary) {
    fn string<'a>(rest: &mut &'a [u8]) -> Option<&'a [u8]> {
        let (length, after) = rest.split_first_chunk::<4>()?;
        let length = usize::try_from(u32::from_le_bytes(*length)).ok()?;
        let text = after.get(..length)?;
        *rest = &after[length..];
        Some(text)
    }
    let mut tags = Dictionary::new();
    let mut rest = data;
    let Some(vendor) = string(&mut rest) else {
        return (&[], tags);
    };
    let Some((count, after)) = rest.split_first_chunk::<4>() else {
        return (vendor, tags);
    };
    rest = after;
    for _ in 0..u32::from_le_bytes(*count) {
        let Some(comment) = string(&mut rest) else {
            break;
        };
        let Some((name, value)) = std::str::from_utf8(comment)
            .ok()
            .and_then(|c| c.split_once('='))
        else {
            continue;
        };
        let ours = NAMES.iter().find(|(_, n)| n.eq_ignore_ascii_case(name));
        let name = ours.map_or_else(|| name.to_ascii_lowercase(), |(n, _)| (*n).to_string());
        let value = match tags.get(&name) {
            Some(before) => format!("{before};{value}"),
            None => value.to_string(),
        };
        tags.set(name, value);
    }
    (vendor, tags)
}

/// The comment block for `tags`, from the length of the vendor on. Names a comment cannot have are
/// left out.
pub fn write(vendor: &[u8], tags: &Dictionary) -> Vec<u8> {
    let allowed = |name: &str| {
        let fine = |b: u8| (0x20..=0x7D).contains(&b) && b != b'=';
        !name.is_empty() && name.bytes().all(fine)
    };
    let comments: Vec<String> = tags
        .iter()
        .filter(|(name, _)| allowed(name))
        .map(|(name, value)| {
            let theirs = NAMES.iter().find(|(n, _)| n.eq_ignore_ascii_case(name));
            let name = theirs.map_or_else(|| name.to_ascii_uppercase(), |(_, n)| (*n).to_string());
            format!("{name}={value}")
        })
        .collect();
    let mut out = Vec::new();
    let string = |out: &mut Vec<u8>, s: &[u8]| {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s);
    };
    string(&mut out, vendor);
    out.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for comment in &comments {
        string(&mut out, comment.as_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(pairs: &[(&str, &str)]) -> Dictionary {
        let mut d = Dictionary::new();
        pairs.iter().for_each(|(k, v)| d.set(*k, *v));
        d
    }

    #[test]
    fn tags_come_back_under_ffmpegs_names() {
        let mine = tags(&[
            ("album_artist", "Ä und B"),
            ("comment", "a=b"),
            ("mood", ""),
            ("title", "Hi"),
            ("track", "3/9"),
        ]);
        let block = write(b"me", &mine);
        assert!(block.windows(13).any(|w| w == b"TRACKNUMBER=3"));
        assert_eq!(parse(&block), (&b"me"[..], mine));
        // Names that would break the format are dropped.
        let odd = write(
            b"",
            &tags(&[("a=b", "x"), ("ü", "x"), ("", "x"), ("ok", "x")]),
        );
        assert_eq!(parse(&odd).1, tags(&[("ok", "x")]));
    }

    #[test]
    fn repeats_are_joined() {
        let mut block = write(b"v", &tags(&[("artist", "A")]));
        block[5] = 2; // two comments
        block.extend_from_slice(&[8, 0, 0, 0]);
        block.extend_from_slice(b"Artist=B");
        assert_eq!(parse(&block).1, tags(&[("artist", "A;B")]));
    }

    #[test]
    fn damage_is_left_out() {
        let block = write(b"vendor", &tags(&[("a", "1"), ("b", "2")]));
        for cut in 0..block.len() {
            parse(&block[..cut]);
        }
        assert_eq!(parse(&block[..block.len() - 1]).1, tags(&[("a", "1")]));
        // Lengths and counts beyond the data.
        assert_eq!(parse(&[0xFF; 12]), (&[][..], Dictionary::new()));
        let many = [
            0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 3, 0, 0, 0, b'a', b'=', b'b',
        ];
        assert_eq!(parse(&many).1, tags(&[("a", "b")]));
    }
}
