# Repository Guidelines

## Project Structure & Module Organization

Plimzi is a Rust computer vision library organized as a Cargo workspace.

For a single crate, place application code in `src/main.rs` or library code in `src/lib.rs`, with supporting modules under `src/`. Put integration tests in `tests/` and runnable examples in `examples/`. If multiple crates are needed, declare a Cargo workspace and group crates under `crates/`. Add assets only when required, documenting their purpose and location.

## Build, Test, and Development Commands

Run these commands from the Cargo workspace root:

- `cargo build`: compile the project.
- `cargo run`: run a binary target, if present.
- `cargo test`: execute unit, integration, and documentation tests.
- `cargo fmt --check`: verify standard Rust formatting.
- `cargo clippy --all-targets -- -D warnings`: lint targets and reject warnings.

Use `cargo fmt` to apply formatting before submitting changes.

## Coding Style & Naming Conventions

Follow standard Rust formatting with four-space indentation. Use `snake_case` for modules, functions, and variables; `PascalCase` for types and traits; and `SCREAMING_SNAKE_CASE` for constants. Keep modules focused and prefer explicit error handling with `Result` over panics for recoverable failures.

## Testing Guidelines

Use Rust’s built-in test framework. Place unit tests in adjacent `#[cfg(test)]` modules and integration tests in `tests/*.rs`. Name tests after observable behavior, such as `rejects_empty_input`. Cover normal behavior, boundary conditions, and error paths. No coverage threshold is currently configured.

## Commit & Pull Request Guidelines

No readable Git history is available to establish existing conventions. Use concise, imperative commit subjects, such as `Add input validation`. Keep commits focused on one logical change.

Pull requests should explain the change, link relevant issues, and report validation commands and results. Include screenshots only when a change has a visual result. Document new dependencies and configuration requirements.
