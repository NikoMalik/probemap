# probemap

A SwissTable hash map with direct SIMD — works on **stable Rust**.

## Features

- **Drop-in `HashMap` / `HashSet`** with the `std` API, including the entry API
- **SIMD on every major target**: SSE2 on x86_64, NEON on aarch64, SWAR (8 bytes as one `u64`) everywhere else
- **`KeyExtract` trait** — store only values when the key is embedded in the value
- **Pluggable `BuildHasher`** — default `AutoHasher` (FxHash for integers, an FxHash variant for byte slices that reads keys of 8 to 16 bytes with two loads), swap for any hasher
- **Custom allocator support** via `allocator-api2` (stable polyfill for the Allocator API)
- **`Send` / `Sync`** like `std` collections
- **Zero-cost empty table** — `new()` does not allocate, the first insert allocates 8 slots
- **Tombstone cleanup without growing** — delete-heavy workloads rehash in place instead of doubling
- **`reserve` / `try_reserve` / `shrink_to_fit`**, `with_capacity(n)` really holds `n` items
- **Bulk `memcpy` clone** for `Copy` types
- **87% load factor** with triangular group probing (`--cfg probemap_linear` switches to linear)

## Drop-in replacement for `std`

Change the import, the rest of the code stays the same:

```rust
// use std::collections::{HashMap, HashSet};
use probemap::{HashMap, HashSet};

let mut scores: HashMap<String, u32> = HashMap::new();
scores.insert("alice".to_owned(), 10);
*scores.entry("bob".to_owned()).or_insert(0) += 5;
scores.entry("alice".to_owned()).and_modify(|s| *s += 1);

assert_eq!(scores["alice"], 11);
assert_eq!(scores.get("bob"), Some(&5));
assert_eq!(scores.remove("bob"), Some(5));

for (name, score) in &scores {
    println!("{name}: {score}");
}

let seen: HashSet<u32> = [1, 2, 3].into_iter().collect();
let other = HashSet::from([2, 3, 4]);
assert_eq!(seen.intersection(&other).count(), 2);
```

Differences from `std` to know about:

- `HashMap<K, V>` needs `K: Hash + Eq` on the type itself, so `struct Foo<K> { m: HashMap<K, u32> }` needs that bound too
- lookups take `Q: Hash + Equivalent<K>` (as in hashbrown) instead of `K: Borrow<Q>`, `&str` for `String` keys works as usual
- `keys()`, `values()`, `extract_if()` and the set operations return `impl Iterator`, not named types like `hash_map::Keys`
- `insert` on an existing key replaces the key too, `std` keeps the old key
- `capacity()` is the number of items before the next grow, same as `std`

## Low-level `SwissTable`

```rust
use probemap::{KeyExtract, SwissTable, PairExtract};

// Simple (K, V) usage
type MyMap = SwissTable<PairExtract<u64, String>>;
let mut map = MyMap::new();
map.insert((42, "hello".to_string()));
assert_eq!(map.get(&42).unwrap().1, "hello");

// key_from_value pattern — key embedded in value
struct User { id: u64, name: String }

struct UserById;
impl KeyExtract for UserById {
    type Key = u64;
    type Value = User;
    fn extract(value: &User) -> &u64 { &value.id }
}

let mut users = SwissTable::<UserById>::with_capacity(64);
users.insert(User { id: 1, name: "Alice".into() });
assert_eq!(users.get(&1).unwrap().name, "Alice");
```

### Custom hasher

```rust
use probemap::{SwissTable, PairExtract, FxBuildHasher};
use std::collections::hash_map::RandomState;

// Use FxHasher directly
let map = SwissTable::<PairExtract<u64, u64>, FxBuildHasher>::with_hasher(FxBuildHasher);

// Use SipHash (DoS-resistant)
let map = SwissTable::<PairExtract<String, u64>, RandomState>::with_hasher(RandomState::new());
```

## `SwissTable` API

| Method | Description |
|---|---|
| `new()` / `new_in(alloc)` | Empty table (no allocation) |
| `with_capacity(n)` / `with_capacity_in(n, alloc)` | Pre-allocate for `n` elements |
| `with_hasher(S)` | Empty table with custom hash builder |
| `with_capacity_and_hasher(n, S)` | Pre-allocate with custom hash builder |
| `with_hasher_and_alloc(S, A)` | Custom hash builder + custom allocator |
| `insert(value)` | Insert or update by key |
| `replace(value)` | Insert or update, returns the old value |
| `get(key)` / `get_mut(key)` | Lookup by key |
| `remove(key)` | Remove by key (returns `bool`) |
| `take(key)` | Remove by key, returns the value |
| `contains(key)` | Key existence check |
| `get_or_insert(value)` | Get existing or insert new |
| `get_or_insert_with(key, f)` | Get existing or build and insert the value lazily |
| `retain(f)` / `extract_if(f)` / `drain()` | Remove many values |
| `reserve(n)` / `try_reserve(n)` / `shrink_to_fit()` | Memory control |
| `clear()` | Drop all values, keep allocation |
| `clone_table()` / `clone()` | Deep copy |
| `iter()` / `iter_mut()` / `into_iter()` | Iterators, all `ExactSizeIterator` |
| `scan(cursor, budget, f)` | Cursor walk like Redis `SCAN`: no state between calls, every value present for the whole walk is seen at least once even if the table resizes (also on `HashMap` / `HashSet`) |
| `buckets()` / `headroom()` / `take_bucket(i)` | Bucket count, inserts left before the table grows, take the value out of one bucket: for moving values into a bigger table a few at a time instead of one long resize (also on `HashMap` / `HashSet`) |
| `prefetch(key)` | Hint CPU to preload the control group and the first slot of the key, a no-op on targets other than x86_64 and aarch64 (also on `HashMap` / `HashSet`) |
| `hasher()` | Reference to the hash builder |
| `allocator()` | Reference to the allocator |
| `len()` / `is_empty()` / `capacity()` | Size queries |

Also implements `Extend`, `FromIterator`, `IntoIterator` (owned, `&`, `&mut`), `Debug`, `Clone`, `Default`, `PartialEq`.

## Benchmarks (vs hashbrown 0.15, n=10000)

Median time for 10 000 operations, lower is better. The last column compares probemap with the faster of the two hashbrown setups.

### `target-cpu=native`

![benchmarks, native build](docs/bench.svg)

| Benchmark | probemap | hb+fxhash | hb+foldhash | vs best hashbrown |
|---|---|---|---|---|
| insert (random) | **57.4 µs** | 65.2 µs | 65.6 µs | **-12%** |
| insert (serial) | **50.8 µs** | 60.2 µs | 63.6 µs | **-16%** |
| grow_insert | **197.6 µs** | 207.5 µs | 226.1 µs | **-5%** |
| lookup (random) | **28.4 µs** | 47.5 µs | 50.2 µs | **-40%** |
| lookup (serial) | **26.8 µs** | 46.9 µs | 48.8 µs | **-43%** |
| lookup_fail | **29.0 µs** | 35.8 µs | 39.7 µs | **-19%** |
| insert_erase | **132.3 µs** | 180.9 µs | 189.0 µs | **-27%** |
| iter | **8.3 µs** | 12.6 µs | 12.5 µs | **-33%** |
| clone | **10.8 µs** | 11.6 µs | 11.7 µs | **-7%** |
| insert_bytes | **128.9 µs** | 160.0 µs | 161.6 µs | **-19%** |
| lookup_bytes | **109.8 µs** | 122.3 µs | 127.1 µs | **-10%** |
| lookup_bytes_fail | **67.1 µs** | 73.1 µs | 80.5 µs | **-8%** |
| grow_insert_bytes | **292.3 µs** | 316.0 µs | 333.3 µs | **-8%** |

### Plain x86-64

The default build when no `target-cpu` is set, SSE2 only.

![benchmarks, plain x86-64 build](docs/bench-baseline.svg)

| Benchmark | probemap | hb+fxhash | hb+foldhash | vs best hashbrown |
|---|---|---|---|---|
| insert (random) | **61.7 µs** | 69.0 µs | 70.2 µs | **-11%** |
| insert (serial) | **57.5 µs** | 63.3 µs | 70.5 µs | **-9%** |
| grow_insert | **192.5 µs** | 213.0 µs | 232.3 µs | **-10%** |
| lookup (random) | **31.6 µs** | 46.8 µs | 50.0 µs | **-32%** |
| lookup (serial) | **31.4 µs** | 47.3 µs | 49.9 µs | **-34%** |
| lookup_fail | **34.9 µs** | 42.0 µs | 43.6 µs | **-17%** |
| insert_erase | **137.0 µs** | 184.8 µs | 188.2 µs | **-26%** |
| iter | **10.1 µs** | 12.5 µs | 12.5 µs | **-19%** |
| clone | **11.3 µs** | 13.0 µs | 13.0 µs | **-13%** |
| insert_bytes | **128.8 µs** | 156.7 µs | 168.6 µs | **-18%** |
| lookup_bytes | **111.6 µs** | 121.7 µs | 129.9 µs | **-8%** |
| lookup_bytes_fail | **68.7 µs** | 75.5 µs | 83.3 µs | **-9%** |
| grow_insert_bytes | 311.9 µs | 310.2 µs | 334.7 µs | +1% |

### Setup

Linux, criterion 0.5, both builds on the same machine, pinned to one core:

```sh
cargo bench --bench bench -- --warm-up-time 1 --measurement-time 3
RUSTFLAGS="-C target-cpu=x86-64" cargo bench --bench bench -- --warm-up-time 1 --measurement-time 3
```

The first one takes `target-cpu=native` from `.cargo/config.toml`.
`*_bytes` benchmarks use 16-byte `Vec<u8>` keys, the rest use random or serial `usize` keys. `insert_bytes` reuses one warm table, clears it and clones the keys outside the timing, so it measures the table and not `malloc`. probemap uses its default hasher, with the same `FxBuildHasher` as `hb+fxhash` the byte results are: insert_bytes -19%, lookup_bytes -14%, lookup_bytes_fail -5%, grow_insert_bytes -6% on native and insert_bytes -17%, lookup_bytes -5%, lookup_bytes_fail -7%, grow_insert_bytes -8% on plain x86-64 (the `probemap_fx` rows in the bench).
All tables fit in CPU cache at this size, results for tables much larger than cache may differ.
Single runs move by a few percent depending on where the linker puts the hot loops, compare with that in mind.

### Linear vs triangular probing

probemap probes groups triangularly, the step grows by one group every time (`+16`, `+32`, `+48` …), like hashbrown.
Linear probing (`+16` every time) reads the neighbouring group, which is kinder to the cache, but when many keys
start at the same place the runs of full groups merge and every lookup walks the whole run.
`benches/probing.rs` forces that: 14 000 keys in a table 85% full, N keys share each start position.

![probing](docs/probing.svg)

| keys per start | operation | triangular | linear | linear vs triangular | hashbrown |
|---|---|---|---|---|---|
| 1 | insert | 121.2 µs | 120.9 µs | 0% | 141.6 µs |
| 1 | lookup hit | 90.2 µs | 93.1 µs | +3% | 123.0 µs |
| 1 | lookup miss | 302.4 µs | 340.2 µs | +13% | 349.2 µs |
| 8 | insert | 256.0 µs | 281.3 µs | +10% | 244.4 µs |
| 8 | lookup hit | 175.6 µs | 267.4 µs | +52% | 214.6 µs |
| 8 | lookup miss | 531.7 µs | 752.9 µs | +42% | 533.2 µs |
| 32 | insert | 421.7 µs | 683.3 µs | +62% | 382.6 µs |
| 32 | lookup hit | 373.2 µs | 662.7 µs | +78% | 409.0 µs |
| 32 | lookup miss | 780.8 µs | 3337.9 µs | +327% | 762.4 µs |
| 128 | insert | 725.5 µs | 1173.1 µs | +62% | 612.3 µs |
| 128 | lookup hit | 670.1 µs | 1121.8 µs | +67% | 716.3 µs |
| 128 | lookup miss | 1218.5 µs | 3970.0 µs | +226% | 1267.0 µs |

With a good hash and no clusters both are within a few percent. With clusters linear probing is up to 4x slower.
The same effect made copying one table into another by iteration slow with linear probing: 100 000 keys took
28 ms instead of 5.4 ms (hashbrown 5.1 ms). Rerun it with:

```sh
cargo bench --bench probing
RUSTFLAGS="-C target-cpu=native --cfg probemap_linear" CARGO_TARGET_DIR=target-linear cargo bench --bench probing
```

## Why faster than hashbrown?

Both probemap and hashbrown implement the same SwissTable algorithm and use the
same SIMD intrinsics. The performance difference comes from how the surrounding
code is structured.

**Monomorphized key comparison vs `dyn FnMut`.**
hashbrown's inner lookup (`find_inner`) takes the key comparator as
`&mut dyn FnMut(usize) -> bool` — a trait object. This means every key
comparison in the probe loop is an indirect call through a vtable pointer.
The CPU cannot predict it, and LLVM cannot inline through it. This is a
deliberate trade-off in hashbrown to reduce binary size from monomorphization.
probemap calls `E::extract(slot) == key` directly — the compiler monomorphizes
the comparison for each concrete type and inlines it into the probe loop,
eliminating the indirect call overhead entirely. This is likely the single
biggest contributor to the ~30% lookup speedup.

**Forward slot layout.**
hashbrown stores slots in reverse order relative to control bytes
(`base.sub(index)`). probemap uses forward order (`slots.add(index)`). Modern
CPUs prefetch forward; reverse indexing works against the hardware prefetcher.

**Flatter data path.**
hashbrown has four layers: `HashMap` -> `HashTable` -> `RawTable` ->
`RawTableInner`. `RawTableInner` type-erases the value to `*u8` and reconstructs
`Bucket<T>` through pointer arithmetic. probemap is a single struct with inline
methods — no type erasure, no `Bucket` wrapper, no intermediate layers.

**Mirrored control bytes.**
The first 16 control bytes are duplicated at the end of the array, so an
unaligned SIMD load near the end wraps around without sentinel bytes or
branches. Probing is triangular (`stride += 16; pos += stride`), the extra add
per step costs nothing measurable and keeps colliding keys from merging into
long runs, see [Linear vs triangular probing](#linear-vs-triangular-probing).

**Cheap growth.**
A freshly allocated table has no tombstones, so the move loop finds a free slot
with a single `movemask` (EMPTY or DELETED) instead of comparing every byte with
EMPTY. Counters are written once at the end, and the table switches to the new
buffer only after every value is moved, so a panicking hasher leaves the old
table intact. The rare grow path lives in a `#[cold]` function, so `insert`
stays small enough to be inlined into the caller's loop.

**Tombstone cleanup in place.**
When deletes fill the table with tombstones and the live set is at most half of
the load budget, the table is rehashed inside the same buffer instead of
doubling, so insert/remove churn does not grow memory.

**Pointer-based iterator.**
The iterator keeps pointers to the current control group and slot group, moves
both by one group at a time and stops as soon as the remaining item counter
hits zero, without checking the end of the table.

**Bulk `memcpy` clone.**
`clone_table()` checks `needs_drop::<V>()` at compile time. For `Copy` types
the entire slots array is a single `memcpy` — no per-element loop, no rehash.

## Caveats

- **Hash quality.** The default hasher is fast, not DoS-resistant. Use `RandomState` for untrusted keys
- **Long insert/remove churn.** Removed slots stay as tombstones until the table is cleaned or grows, this keeps `scan` fast. When new keys keep replacing removed ones in a big table (300 000 - 700 000 values), hashbrown is about 5-10% faster over a long run, and the gap is bigger around the moment the table grows. Overwriting existing keys leaves no tombstones

## Requirements

- **Rust edition 2024** (1.85+)
- Stable toolchain (no nightly features required)
- SSE2 on x86_64, NEON on little-endian aarch64, portable SWAR fallback on other targets

## License
Apache License
