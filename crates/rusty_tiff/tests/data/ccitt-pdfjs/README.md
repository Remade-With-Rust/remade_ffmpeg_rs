The six CCITTFaxDecode image streams of pdf.js's test file
`test/pdfs/ccitt_EndOfBlock_false.pdf` (Apache-2.0, mozilla/pdf.js), cut out
byte for byte. Each is an 81x26 image with `/Columns 81 /Rows 26` and the
`/K` and `/EndOfBlock` values in its name (no other DecodeParms, so
`EndOfLine`, `EncodedByteAlign` and `BlackIs1` are false). See
`tests/ccitt_lenient.rs`.
