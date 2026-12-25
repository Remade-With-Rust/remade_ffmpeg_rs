//! The stand-in for the encoder on platforms without NVENC has the methods of
//! the real one, with the same signatures. Read from the sources, so it runs
//! anywhere.

/// `name` and signature of every public method in a source file, without the
/// names of the parameters (the stand-in's start with an underscore).
fn methods(source: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut lines = source.lines();
    while let Some(line) = lines.next() {
        let Some(rest) = line.strip_prefix("    pub fn ") else {
            continue;
        };
        let mut text = String::from(rest);
        while !text.trim_end().ends_with('{') {
            text.push(' ');
            text.push_str(lines.next().expect("the signature ends").trim());
        }
        let name: String = text
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        // One spelling of what may be written or wrapped in two ways.
        let text: String = text
            .replace("(mut ", "(")
            .replace("core::time::", "")
            .replace("crate::", "")
            .replace(" _", " ")
            .replace("(_", "(")
            .split_whitespace()
            .collect::<String>()
            .replace(",)", ")");
        found.push((name, text));
    }
    found
}

/// Their parameters or results are types that only exist where the driver
/// does.
const LEFT_OUT: [&str; 11] = [
    "with_d3d11",
    "with_session",
    "alloc_pinned_frame",
    "send_texture",
    "release_textures",
    "encode_texture",
    "with_cuda",
    "send_cuda",
    "send_cuda_in_place",
    "encode_cuda",
    "encode_cuda_in_place",
];

#[test]
fn the_stand_in_has_every_method_of_the_encoder() {
    let mut real = methods(include_str!("../src/encoder.rs"));
    real.extend(methods(include_str!("../src/encoder/cuda_input.rs")));
    for name in LEFT_OUT {
        assert!(real.iter().any(|m| m.0 == name), "{name} is gone");
    }
    real.retain(|m| !LEFT_OUT.contains(&m.0.as_str()));
    let mut stub = methods(include_str!("../src/encoder_stub.rs"));
    assert!(real.len() > 25, "found only {}", real.len());
    real.sort();
    stub.sort();
    assert_eq!(real, stub);
}
