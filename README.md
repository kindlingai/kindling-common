# kindling-common

Shared Rust library workspace consumed by [`kindlingai/cli`](https://github.com/kindlingai/cli) and [`kindlingai/kindling-operator`](https://github.com/kindlingai/kindling-operator).

## Crates

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td colspan="3"><a href="crates"><b>crates/</b></a></td></tr>
<tr><td>&emsp;<a href="crates/kindling-core">kindling-core/</a></td><td>kindling-core</td><td>Shared protocol types, recipes, metrics, engine surface and host probing for Kindling</td></tr>
<tr><td>&emsp;<a href="crates/kindling-donate">kindling-donate/</a></td><td>kindling-donate</td><td>Process-agnostic idle-GPU donation gate for Kindling</td></tr>
<tr><td>&emsp;<a href="crates/kindling-proxy">kindling-proxy/</a></td><td>kindling-proxy</td><td>HTTP, SSE and WebSocket inference routing proxy for Kindling</td></tr>
<tr><td>&emsp;<a href="crates/kindling-release">kindling-release/</a></td><td>kindling-release</td><td>Signed release keyring and component channel resolution for Kindling</td></tr>
<tr><td>&emsp;<a href="crates/kindling-tunnel">kindling-tunnel/</a></td><td>kindling-tunnel</td><td>Outbound WebSocket TCP tunnel for Kindling GPU lending sessions</td></tr>
</table>

## Usage

Consumed via git tag dependencies:

```toml
kindling-core = { git = "https://github.com/kindlingai/kindling-common", tag = "v0.1.0" }
kindling-release = { git = "https://github.com/kindlingai/kindling-common", tag = "v0.1.0" }
kindling-proxy = { git = "https://github.com/kindlingai/kindling-common", tag = "v0.1.0" }
kindling-donate = { git = "https://github.com/kindlingai/kindling-common", tag = "v0.1.0" }
kindling-tunnel = { git = "https://github.com/kindlingai/kindling-common", tag = "v0.1.0" }
```

## Testing

```bash
./scripts/tessera-cli-json.sh
cargo test --workspace --locked
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
