# rusty_webp — hardening audit

**Standard**: Remade-With-Rust recursive hardening process — see the skill's `STANDARD.md`
**Registry**: 41 H-gates / phases 0–11 + 14 C-gates / phase 12 (`use-protection-please` v1)
**Unit**: `crates/rusty_webp` — library crate (WebP decoder: VP8, VP8L, alpha, animation; VP8L lossless encoder), published on crates.io; fork of image-rs/image-webp 0.2.4
**Tier**: critical-path — the decoder eats untrusted bytes (any image a host is handed: uploads, thumbnails, crawls) and the encoder eats untrusted pixels
**Mirrors**: https://crates.io/crates/rusty_webp (re-renders on publish; links must be absolute). No standalone landing repo: `Remade-With-Rust/rusty_webp` does not exist (checked 2026-12-04 with `gh repo view` and an org listing) — every one of these carries the generated block and **must be
re-rendered in the same pass as this file**; a stale mirror reports a posture the unit no
longer has (SKILL.md §3.1)
**Compliance**: none — a pure in-memory codec: no persistence, no network, no personal-data handling of its own; EXIF/XMP are returned verbatim to the caller (scope triage: the skill's `COMPLIANCE.md` §1)
**Architect**: Tim Almond
**Audit depth**: deep
**Audited**: 2026-12-04 by Claude (for Tim Almond) · **Next review**: 2027-03-04

> Source of truth for this unit's hardening status. The README's status table is
> **generated from this file** — edit here, then run:
> `python <skills>/use-protection-please/scripts/render_readme_table.py --plan docs/plans/use-protection-please.md --readme README.md --link https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_webp/docs/plans/use-protection-please.md`

**Status tokens**: `Completed` (evidenced pass) · `Scheduled` (owner + date in Target) ·
`Incomplete` (not done, or not evidenced) · `N/A` (out of tier — reason required in
Evidence; excluded from the totals).

---

## Threat sketch

*Assets* — availability of the host process (panics, hangs, allocation); integrity of the decoded pixels; memory safety (carried by `#![forbid(unsafe_code)]`)
*Adversaries* — a malicious image supplier (controls every byte); a malicious pixel supplier (encoder); a compromised dependency (`byteorder-lite`, `quick-error` at runtime)
*Highest-value attack path* — a crafted file that panics the decoder (DoS); next, a file declaring a huge canvas that makes the host allocate before decoding
*Full model* — [`docs/threat-model.md`](../threat-model.md)

---

## Checklist

`★` = v1.0.0-blocking. Full probe and pass criteria per gate: the skill's `CHECKLIST.md`.

### Phase 0 — Threat modeling

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-01 | ★ Threat model documented and linked from README | Completed | `docs/threat-model.md` — assets, 3 adversaries, entry-point table (every public decode/probe/encode API), STRIDE pass; linked from the README "Security" section (absolute link, so it resolves on crates.io) | |
| H-02 | Threat model revisited after last major change | Completed | model dated 2026-12-04, after the last `src/` change on main (`git log -1 -- crates/rusty_webp/src`: the 0.2.x performance and allocation work); re-review triggers (new entry point, `unsafe`, dependency, lossy encoder) + 2027-03-04 deadline written in the model | |

### Phase 1 — Toolchain

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-03 | Toolchain pinned (`rust-toolchain.toml`) | Completed | repo-root `rust-toolchain.toml`: `channel = "1.95.0"`, components rustfmt + clippy; `.github/workflows/webp-hardening.yml` pins the same toolchain | |
| H-04 | Committed `.cargo/config.toml` hardening defaults | Completed | repo `.cargo/config.toml` (shared with the MP3/AAC audits): Linux targets force frame pointers + `-z relro -z now` + `-z noexecstack`; macOS and Windows MSVC on verified platform defaults. Applies to any binary that links this library | |
| H-05 | ★ Release profile hardened (overflow-checks, LTO, panic policy) | Completed | **Library basis, 2026-12-05.** A library cannot set its consumers' profile, so the gate rests on three facts: (1) **overflow checks cost this crate nothing measurable** — same harness both arms (counting allocator over rusty_alloc, scratch crate linking only rusty_webp, corpus written by libwebp 1.6.0: three 1080p and one 720p lossy q40–q92, a lossy+alpha 720p, four lossless 720p, a lossy and a lossless 12-frame animation), arms = the workspace `[profile.release]` with and without `overflow-checks = true`, pinned ABBA N=20, arm-reported min-of-iterations, null arm (one binary twice) within ±2% median, |z| ≤ 2.24. Before (origin/main 24bb42ae, checked ÷ unchecked): lossy 2.28x, YUV 2.27x, lossless 1.12x, lossy+alpha 1.97x, animation 1.31x, encode 1.28x. After (checked build ÷ today's unchecked release): lossy 0.974 (16/20, z +2.68), YUV 0.953 (16/20), lossless 1.003 (10/20), lossy+alpha 0.985 (16/20), animation 1.007 (9/20), encode 0.995 (18/30, z +1.10; 12 iterations x N=30); the unchecked build is no slower (lossy 0.966, YUV 0.956, lossless 1.002, alpha 0.977, animation 0.998, encode 1.007 (10/30, z -1.83: whole-binary noise, since every other encoder function emits identical machine code and predictor_select itself measured 0.964, 19/24, at the stage level)); null arm encode 0.996 (16/30). Output byte-identical (phase fingerprints; libwebp differential 34/34 in release, release + overflow checks, and dev). (2) **CI builds it that way**: `webp-hardening.yml` runs the whole suite, libwebp differential included, as `--release` with `CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true` on every PR, and every fuzz target builds with checks + debug assertions. (3) **What is NOT claimed**: the monorepo's workspace `[profile.release]` (`lto = "thin"`, `codegen-units = 1`, `panic = "unwind"`, deliberate: hosts contain decoder panics at their API boundary) still has no `overflow-checks`; it governs all 60 crates, so turning it on is proposed to the project lead, not done here. How the cost went: wrapping arithmetic only where the range is proven (loop-filter lanes, 4x4 prediction offsets, residual add, fancy upsampling, lossless average/bit-reader shifts, encoder cost loops and counters), each with the bound in a comment and a `debug_assert`; and six hot helpers the checked build left out of line (Huffman `read_symbol`, `get_copy_distance`, the two VP8 bit reads, `idct4x4`, `idct4x4_ac3`) are `#[inline(always)]`. The VP8 bool decoder's guards were left in place: measured free (entropy stage 14.1 → 13.6 ms) | |
| H-06 | Security toolchain available to CI and developers | Completed | `.github/workflows/webp-hardening.yml` installs the security toolchain pinned by version (cargo-audit 0.22.2, cargo-deny 0.19.9, cargo-vet 0.10.2, cargo-cyclonedx 0.5.9, cargo-fuzz 0.13.2) via `taiki-e/install-action`; every action pinned to a commit SHA; read-only token | |

### Phase 2 — Supply chain

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-07 | ★ `Cargo.lock` committed | Completed | `git ls-files Cargo.lock` → tracked (workspace lock); `fuzz/Cargo.lock` tracked for the detached harness. The consumer-view lock is regenerated by `tools/hardening/standalone_supply_chain.sh`. Manifest requirements are caret floors (`byteorder-lite = "0.1.0"`, `quick-error = "2.0.1"`), no `=` pins | |
| H-08 | ★ `deny.toml` policy present and enforced | Completed | repo `deny.toml` covers advisories + licenses + bans + sources (unknown registry/git = deny). Crate closure, 2026-12-04: `cargo deny check` → advisories ok, bans ok, licenses ok, sources ok (`tools/hardening/standalone_supply_chain.sh crates/rusty_webp`); CI job `supply-chain` re-runs it on every change | |
| H-09 | ★ Vulnerability scan clean (`cargo audit`) | Completed | `cargo audit --deny warnings` on the crate's consumer closure → exit 0, "audit: clean" (standalone script, 2026-12-04); daily in CI | |
| H-10 | ★ `cargo vet` coverage complete | Completed | `crates/rusty_webp/supply-chain/`: **30 fully audited, 0 exempted** (`cargo vet --locked`, 2026-12-04). Runtime deps carry local audits (`byteorder-lite` 0.1.0: `forbid(unsafe_code)`, no build script, no deps, no I/O; `quick-error` 2.0.1: macro_rules only, no unsafe, no deps) — **recorded by Claude for Tim Almond; owner to countersign**. Dev-only closure (rand → getrandom/zerocopy, proc-macro2/syn) via imports (google, mozilla, bytecode-alliance, zcash) and publisher trust (dtolnay, alexcrichton, rust-lang-owner, rand and zerocopy trusted-publishing workflows), expiring 2027-12-04 | |
| H-11 | Unsafe inventory measured and trending down (geiger) | Completed | `cargo geiger --all-features` (2026-12-04): rusty_webp 0/0 functions, 0/0 expressions, 0/0 impls; byteorder-lite 0/0 (`forbid(unsafe_code)`); quick-error 0/0 (no forbid attribute, none used). Baseline is zero and `#![forbid(unsafe_code)]` keeps it there | |
| H-12 | ★ SBOM generated and published with releases | Incomplete | CycloneDX 1.5 SBOM of the crate closure generated (`standalone_supply_chain.sh`, 2026-12-04: `rusty_webp.cdx.json`, runtime components byteorder-lite + quick-error) and uploaded by the CI `supply-chain` job on every run; **not yet attached to a GitHub release** — that happens on the next published version (the MP3 precedent attached it to its 1.0.0 release) | next release |
| H-13 | Git deps pinned; no unknown registries or sources | Completed | no git or path dependencies in the published manifest; `[sources]` in `deny.toml` denies unknown registry and git; `cargo deny check sources` → ok | |
| H-14 | Dependency freshness reviewed, human-in-the-loop updates | Completed | `.github/dependabot.yml` now `allow`s this crate's runtime deps (`byteorder-lite`, `quick-error`) alongside the MP3/AAC closures, weekly, merged by a human; the pinned actions are already covered. Triage 2026-12-04 (`cargo search`): both runtime deps at their latest releases (0.1.0, 2.0.1); dev-only `rand` 0.8.x trails 0.10.4 — deliberately not auto-bumped (test-data generation only, breaking API) | |

### Phase 3 — Code level

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-15 | ★ Workspace lint policy set and clean | Incomplete | default clippy set under `-D warnings` is clean except 3 lints in `src/` (`manual_repeat_n` x2, `bool_assert_comparison` x6 in tests, `manual_div_ceil` x1), allowed by name in CI until the src cleanup; fixed in this pass without touching src: undeclared `_benchmarks` cfg (now `[lints.rust] check-cfg`) and a **wrong MSRV** (`rust-version` said 1.80.1 but `Option::is_none_or` needs 1.82 — raised to 1.82). Pedantic + nursery not configured: measured 410 warnings on the library target (casts 203, `pub(crate)`-in-private-module and `#[inline(always)]` style ~85, long literals 22, rest assorted). **PROPOSED waiver** (see Waivers): src is frozen for a parallel allocation-optimization round | PROPOSED waiver, expiry 2027-03-04 |
| H-16 | ★ `unsafe` isolated, SAFETY-commented, inventoried | Completed | `#![forbid(unsafe_code)]` in `src/lib.rs` (the crate cannot contain `unsafe`); pattern rule R1/R2 (`tools/hardening/webp_pattern_rules.py`) fails CI if the attribute is removed or `unsafe` appears in src, tests or fuzz targets | |
| H-17 | Arithmetic safety explicit | Incomplete | overflow-capable paths are caught only under fuzzing (overflow checks on in `fuzz/`; found the VP8 sign-read overflow, see H-27). Review found one silent `u32` product on an untrusted size: the animation canvas `self.width * self.height * 4` in `WebPDecoder::read_frame` (wrapped above 4 GiB; R-003) — **fixed 2026-12-05**: `canvas_len` computes it in `usize` with checked steps and returns `ImageTooLarge`, unit-tested at and above 4 GiB. Every `wrapping_*` added for H-05 carries its proven bound and a `debug_assert`. Narrowing casts not lint-enforced (203 `cast_*` pedantic hits in the library) | |
| H-18 | ★ No `unwrap`/`expect`/panic on untrusted paths; typed errors | Incomplete | typed `DecodingError` / `EncodingError` throughout. 88 panicking sites in library code (`unwrap`/`expect`/`assert!`/`unreachable!`, 10 files) not yet individually justified; ratcheted by pattern rule R3 (count per file may only fall). Documented panics: `read_frame` / `reset_animation` on a still image, `WebPEncoder::encode` on a mismatched buffer. Fuzzing (6 targets, overflow checks + debug assertions) found 2 reachable panics, both fixed with regression tests; then 6 targets x 35 min clean on the final code (~23.8M execs) plus 10.2M mutated lossy files under overflow checks, 0 panics. **PROPOSED waiver** (see Waivers) | PROPOSED waiver, expiry 2027-03-04 |
| H-19 | Input validation — external bytes treated as hostile | Completed | RIFF walk validates signatures, chunk sizes and ordering; VP8 frame dimensions capped at 14 bits, VP8L at 14 bits, ANMF frames at 16384 and checked inside the canvas; ALPH+VP8 frame size now checked against ANMF (fix of crash 1); metadata reads bounded by `set_memory_limit`; all indexing bounds-checked safe Rust; no deserialization into executable forms. Canvas allocation is the host's responsibility (`output_buffer_size()`, documented in the threat model and README) | |
| H-20 | ★ Secrets zeroized; never logged | N/A | the crate handles no key material or credentials; it never logs (the only `eprintln!` is behind the opt-in `profile` feature and prints timings) | |
| H-21 | Concurrency discipline | Completed | no `static mut`, no manual `Send`/`Sync`, no threads, no atomics, no locks in the library (pattern rule R4 enforces the first) | |

### Phase 4 — Static analysis

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-22 | Static analysis beyond the default linter runs on every PR | Completed | `tools/hardening/webp_pattern_rules.py` runs in `.github/workflows/webp-hardening.yml` on every change: R1 `forbid(unsafe_code)` kept, R2 no `unsafe` in src/tests/fuzz, R3 ratchet on panicking sites (88 at baseline), R4 no `static mut`/`Box::leak`/`mem::forget`/`transmute`, R5 every fuzz target has a `[[bin]]` and seeds. Clean; poison-checked 2026-12-04 (R1, R3, R5 all fire) | |

### Phase 5 — Dynamic analysis

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-23 | ★ Tests pass under Miri | Completed | `MIRIFLAGS=-Zmiri-disable-isolation cargo +nightly miri test -p rusty_webp` (Windows, nightly, 2026-12-04): **31 passed, 0 failed, 0 UB** — lib 29 (15 in a first pass + the remaining 14 by name filter), `regressions` 2 (both crash inputs). 5 tests skipped under the interpreter only, each > 1 h there (the 256x256 random-image encode tests `roundtrip_own_decoder`, `write_webp`, `write_webp_exif`; the exhaustive 2^24-case `test_avg3`; the exhaustive `signed_read_matches_flag_read` state sweep) — all pass natively, as rusty_mp3 treats its long tests; 1 test is `#[ignore]` everywhere. Weekly CI Miri job runs the same set | |
| H-24 | Critical paths pass the sanitizers (ASan/MSan/TSan) | Completed | ASan (Windows MSVC, nightly, `-Zsanitizer=address`, dev profile so overflow checks are live too, 2026-12-04): lib 34 passed / 1 ignored, `libwebp_oracle` 1 passed (34/34 bit-exact), `regressions` 2 passed — **0 AddressSanitizer reports**; the whole fuzz campaign also ran under ASan, 0 reports. MSan substituted: not available on MSVC and WSL was down; with `#![forbid(unsafe_code)]` and safe dependencies an uninitialised read is not expressible in this crate. TSan moot: no threads, no shared state | |
| H-25 | `cargo careful test` green | Completed | `cargo +nightly careful test -p rusty_webp --lib --tests` (Windows MSVC, 2026-12-04) → exit 0: lib 34 passed / 1 ignored, `libwebp_oracle` 1 passed, `regressions` 2 passed | |

### Phase 6 — Fuzzing and properties

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-26 | ★ Fuzz target per public parser, decoder, or message handler | Completed | `fuzz/`: `decode_still` (container + `read_image`), `decode_lossy` (VP8 payload: `read_yuv420`, `read_image`, `vp8::Vp8Decoder::decode_frame`), `decode_lossless` (VP8L payload), `decode_animated` (`read_frame`, `reset_animation`, compositing), `probe` (header + ICCP/EXIF/XMP), `encode_roundtrip` (`WebPEncoder::encode` → decode must be exact). 109 seeds written by libwebp 1.6.0 (`fuzz/seed.py`) + the two crash inputs. Overflow checks + debug assertions on | |
| H-27 | ★ Continuous fuzzing with no open crashes | Incomplete | campaign 2026-12-04 (Windows MSVC nightly, ASan, overflow checks + debug assertions): every target ran 35 min on the code it reaches after both fixes — `probe` 20.89M execs, `decode_lossless` 1.92M, `decode_still` 331k, `encode_roundtrip` 152k, `decode_animated` 132k (+208k before the sign-read fix), `decode_lossy` 124k: **0 crashes, 0 ASan reports** (~23.8M execs). Earlier short passes found the two panics (both fixed, both regression tests). Plus a mutation hunt (release + overflow checks, `catch_unwind`) over the libwebp lossy fixtures: 10.2M mutated files after the fix, 0 panics. Throughput was depressed by the shared build machine (Windows ASan; WSL unavailable). Daily scheduled fuzzing in `.github/workflows/webp-hardening.yml` (6 targets x 240 s, corpus carried) starts when this merges. **PROPOSED waiver** until 30 days accrue (see Waivers) | PROPOSED waiver, expiry 2027-01-04 |
| H-28 | Property tests cover the documented invariants | Incomplete | invariants are checked by fuzz-target assertions (lossless round trip exact; wrong-size buffer is an error; YUV planes cover the stride; frame count bounded) but there is no seeded property suite in `tests/` yet | |
| H-29 | Mutation and/or differential testing on critical modules | Completed | differential in CI: `tests/libwebp_oracle.rs` requires byte equality with libwebp 1.6.0's own decode on 34 fixtures (lossy q5–q98, simple filter, 1x1 to 97x61, lossless, lossy+alpha, lossless+alpha, metadata, three animations): **34/34 bit-exact** (2026-12-04, Windows; release build). The `conformance` job also regenerates the fixtures from a pinned libwebp (Pillow 12.2.0 wheel, Linux: libwebp 1.6.0) and re-runs the test: 34/34 on both sets in [run 47474683344](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/actions/runs/47474683344) | |

### Phase 7 — Formal verification

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-30 | Proof of panic-freedom / UB-freedom per `unsafe` module | N/A | no `unsafe` module exists (`#![forbid(unsafe_code)]`); panic-freedom is carried by H-18/H-27 | |

### Phase 8 — Build and binary

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-31 | ★ Binary hardening applied and verified | N/A | library crate — ships no binary (the example is a dev tool, not shipped) | |
| H-32 | Build is reproducible or fully auditable | N/A | `bin` tier — library ships source only | |

### Phase 9 — Runtime privilege

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-33 | Least privilege documented and tested | N/A | `bin` tier — a library has no process to sandbox; the host owns privilege | |

### Phase 10 — Cryptography

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-34 | Vetted crypto only; no bespoke primitives | N/A | no cryptography in the crate | |
| H-35 | Side-channel discipline (constant-time, no secret branches) | N/A | no secrets processed | |
| H-36 | Post-quantum migration plan for long-lived keys | N/A | no keys | |

### Phase 11 — CI/CD, release, and operations

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| H-37 | CI runs the hardening gate on every PR | Completed | `.github/workflows/webp-hardening.yml` on every change to the crate: fmt, clippy `-D warnings` (3 named allowances, H-15), tests, pattern rules, crate-closure audit + deny + vet + SBOM, libwebp differential, fuzz corpus replay; daily fuzzing + advisory scan, weekly Miri; actions SHA-pinned, read-only token. First green run: [47474683344](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/actions/runs/47474683344) (all jobs that run per PR) | |
| H-38 | Releases signed, attested, and changelogged for security | Incomplete | `CHANGELOG.md` maintained by release-plz; commits and tags not signed or attested (same open item as rusty_mp3 / rusty_aac) | |
| H-39 | ★ `SECURITY.md` with a coordinated disclosure process | Completed | repo-root `SECURITY.md`: private GitHub advisory channel, 5-business-day acknowledgement, agreed disclosure timeline, scope (decoders in scope); linked from the README "Security" section | |
| H-40 | Advisory monitoring and scheduled re-audit | Completed | owner: Tim Almond; quarterly re-audit (next 2027-03-04, also in the header); advisory monitoring = daily scheduled `cargo audit` on the crate closure in `.github/workflows/webp-hardening.yml` | |
| H-41 | ★ Residual risks listed and accepted; waivers time-bounded | Incomplete | register below lists every open risk with an owner and a review date, and every waiver has an expiry — but **acceptance is pending**: the risks and the three waivers are PROPOSED to Tim Almond, not accepted | |

### Phase 12 — Compliance controls

Only in play when a framework is declared in scope above. With none in scope, every row is
`N/A` — reason: "no compliance framework in scope". Mapping: the skill's `COMPLIANCE.md`.

| ID | Gate | Status | Evidence | Target |
|---|---|---|---|---|
| C-01 | Data inventory — personal/health/card data touched | N/A | no compliance framework in scope | |
| C-02 | Data-flow map including third-party egress | N/A | no compliance framework in scope | |
| C-03 | Encryption in transit for all egress | N/A | no compliance framework in scope | |
| C-04 | Encryption at rest for stored sensitive data | N/A | no compliance framework in scope | |
| C-05 | Key management — generation, storage, rotation, destruction | N/A | no compliance framework in scope | |
| C-06 | Retention limits and honoured deletion | N/A | no compliance framework in scope | |
| C-07 | Audit logging of security-relevant events | N/A | no compliance framework in scope | |
| C-08 | Log hygiene — no PII, secrets, or card data in logs | N/A | no compliance framework in scope | |
| C-09 | Least-privilege access to sensitive data | N/A | no compliance framework in scope | |
| C-10 | Subprocessor and third-party inventory | N/A | no compliance framework in scope | |
| C-11 | Incident response and breach notification path | N/A | no compliance framework in scope | |
| C-12 | Change management — reviewed, approved, traceable | N/A | no compliance framework in scope | |
| C-13 | Availability commitments and their evidence | N/A | no compliance framework in scope | |
| C-14 | Machine-readable SBOM + provenance for regulators | N/A | no compliance framework in scope | |

---

## Scheduled work

Remaining work, in proposed order. Owner and Target are left blank: committing to a date
is the project lead's step, not the auditor's.

| # | Gates | Work | Owner | Target | Notes |
|---|---|---|---|---|---|
| 1 | H-41 | Accept or reject the three PROPOSED waivers and the risk register | | | unblocks the 1.0 decision |
| 2 | H-27 | Daily CI fuzzing accrues 30 days clean; retire the waiver | | | automatic once the job has run 30 days clean |
| 3 | H-15, H-18, H-17 | src cleanup after the allocation round: the 3 default lints, justify or remove the 88 panicking sites (lower the R3 baseline as they go), pedantic + nursery with a reasoned allow list | | | src is frozen for the parallel allocation-optimization round |
| 4 | H-12 | Attach the CycloneDX SBOM to the next GitHub release | | | CI already produces it |
| 5 | H-28 | Seeded property suite (never panics on any bytes; lossless round trip; chunking) | | | not v1.0-blocking |
| 6 | H-38 | Sign release tags/commits; attach provenance | | | portfolio-wide |

---

## Residual risk register

Every open risk carries an owner, an acceptance, and a review date (H-41). Acceptances
below are **PROPOSED** — awaiting Tim Almond.

| ID | Risk | Likelihood | Impact | Mitigation status | Accepted by | Review date |
|---|---|---|---|---|---|---|
| R-001 | A panic on a hostile file not yet reached by fuzzing (DoS of the host) | Low | Medium | 6-target campaign found and fixed 2 panics; 88 unjustified panicking sites ratcheted (H-18); daily CI fuzzing starts on merge (H-27) | PROPOSED — awaiting Tim Almond | 2027-03-04 |
| R-002 | A file declaring a huge canvas (VP8X allows ~1 PiB) makes the host allocate before any pixel is validated | Medium | Medium | documented in the threat model and README: hosts must check `output_buffer_size()`; internal frame buffers are sized from declared dimensions (14-bit per VP8/VP8L frame) | PROPOSED — awaiting Tim Almond | 2027-03-04 |
| R-003 | Animation canvas sized with a `u32` product wraps above 4 GiB (`read_frame`), turning an oversized but host-approved canvas into a panic | Low | Low | **closed 2026-12-05**: checked `usize` size (`canvas_len`), `ImageTooLarge` instead of a wrapped allocation; regression tests at and above 4 GiB | n/a (fixed) | — |
| R-004 | Arithmetic wrap in release builds (overflow checks off) yields wrong pixels rather than a panic | Low | Low | overflow-checked fuzzing; the one overflow it found (VP8 sign read) is fixed; since 2026-12-05 enabling overflow checks costs nothing measurable (H-05), so a host can buy the panic-instead-of-wrap behaviour for free; the workspace-wide switch is proposed | PROPOSED — awaiting Tim Almond | 2027-03-04 |

---

## Waivers

Time-bounded only. An expired waiver is an `Incomplete` gate, not a `Completed` one.
Every waiver below is **PROPOSED, awaiting acceptance** by the project lead — none is granted.

| Gate | Reason | Granted by | Expires |
|---|---|---|---|
| H-15 | Pedantic + nursery measure 410 warnings on the library target and 3 default-set lints remain, all in `src/`, which is frozen while a parallel allocation-optimization round edits it. Compensating controls: default clippy set enforced in CI with those 3 lints allowed by name; pattern rules R1–R5; fuzzing. Owner: Tim Almond | PROPOSED — awaiting Tim Almond | 2027-03-04 (proposed) |
| H-18 | 88 panicking sites in library code are not yet individually justified. Compensating controls: R3 ratchet (count may only fall), 6-target fuzzing with overflow checks (both reachable panics found were fixed with regression tests), documented panics on the API. Owner: Tim Almond | PROPOSED — awaiting Tim Almond | 2027-03-04 (proposed) |
| H-27 | 30 days of continuous fuzzing cannot exist on day one. Daily scheduled fuzzing in CI accrues it from merge; campaign at proposal: 6 targets x 35 min clean (~23.8M execs) + 10.2M-file mutation hunt, 0 open crashers. Owner: Tim Almond | PROPOSED — awaiting Tim Almond | 2027-01-04 (proposed: merge + 30 days) |

---

## Audit log

Append one line per pass; never rewrite history. The trend is the point.

| Date | Depth | Auditor | Completed / Scheduled / Incomplete | ★ met | Note |
|---|---|---|---|---|---|
| 2026-12-04 | deep | Claude | see README block | 9 of 15 applicable (4 waivers PROPOSED) | first pass: threat model, fuzz harness (6 targets, 2 panics found + fixed), libwebp differential test (34/34), vet store (30/0), pattern rules, CI gate, MSRV correction; four waivers PROPOSED, none accepted |
| 2026-12-05 | targeted (H-05, R-003) | Claude | see README block | 10 of 15 applicable (3 waivers PROPOSED) | H-05 Completed on a library basis: overflow checks measured free on every phase (was 2.28x lossy, 1.97x alpha, 1.31x animation, 1.12x lossless, 1.28x encode), unchecked build no slower, output byte-identical; CI now runs the suite as release + overflow checks; H-05 waiver withdrawn; R-003 fixed with tests; workspace-wide `overflow-checks` proposed, not changed |
