# Third-party components

The Rust workspace depends on third-party crates pinned in `Cargo.lock`,
including `serde`, `serde_json`, `ron`, `blake3`, `smallvec`, `thiserror`,
`anyhow`, `rayon` and `clap`, under MIT and Apache-2.0 licences.

No third-party source code or assets are vendored. The game definitions in
`games/*.ron` and experiment records in `experiments/*.json` are original
project data.
