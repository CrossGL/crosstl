<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# CrossGL IR

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The CrossGL IR row counts the semantic features of every measured output language that CrossGL can express: a feature is expressible when its CrossGL probe translates correctly to at least one language that has it.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| expressiveness | 100.0 % | 2050 | 0 | 0 | 5 |  |  |

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | expressiveness |
|---|---:|
| compute | 41/41 |
| control-flow | 62/62 |
| function | 1552/1552 |
| graphics | 73/73 |
| method | 113/113 |
| operator | 52/52 |
| resource | 69/69 |
| stage | 14/14 |
| type | 74/74 |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Expressiveness

Untested, by reason:

- `rust: the probe itself is rejected: error: checked mul is not supported yet` (2): `rust/IVec3::checked_mul`, `rust/IVec3::saturating_mul`
- `rust: the probe itself is rejected: error: cannot cast between pointer types`: `rust/IVec3::chebyshev_distance`
- `rust: the probe itself is rejected: error: unsupported constant of type 'u128'`: `rust/Mat4::try_inverse`
- `spirv: reserved by the GLSL.std.450 specification, not a valid instruction`: `GLSL.std.450:IMix`
