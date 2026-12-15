# `polar` (`polar-codes`) Unsafe Residue Ledger

The `polar` library target (`src/lib.rs`) carries `#![forbid(unsafe_code)]`
and contains **zero** `unsafe` code.

The only `unsafe` blocks in this repository live in the isolated
counting-allocator test harness (`tests/zero_alloc.rs`), where each item
carries per-item `#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety
proof (`RULES.md` `K1`, `A4`):

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `Counting` (`#[global_allocator] static GLOBAL: Counting`, `GlobalAlloc` impl: `alloc`, `alloc_zeroed`, `dealloc`, `realloc`) | Integration-test allocation counter updating a `const`-initialized thread-local `Cell` via `try_with` and delegating unchanged layouts and pointers to `std::alloc::System` (`ALLOCATION CONTRACT`, `THREAD SAFETY & UNWINDING`, `MEMORY VALIDITY`). |
