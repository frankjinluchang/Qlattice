# Frozen compressed-eigen archive fixtures

These archives are read-only, hand-built examples of the format specified in
`docs/qlat/formats/compressed-eigen.md`. They are used by
`qlat-ref/tests/test_compressed_eigen_format.py`; the tests never import
`qlat`, never regenerate a fixture, and never write back into this directory.

## Provenance

The fixture bytes were generated once by an independent transcription of the
documented canonical format (not by qlat and not by `qlat_ref`): the generator
script lives in the task scratch area at `tmp/ce-io/build_fixtures.py`.
Metadata lines, eigenvalue formatting, node directory naming, node file sizes
and CRCs come straight from the format page.

The generated archives were then checked with the prebuilt `qlat` oracle in
`./result-py-local` (a `qlat-jhub-env` build; the exact env path was
`/nix/store/wdpspnadpwc3k9nq14n0k7hdbhwdzykf-qlat-jhub-env`):

- `minimal`: `q.CompressedEigenSystemData().load(...); save(...)` at one rank
  (`rank_grid [1, 1, 1, 1]`) reproduced the fixture tree byte-for-byte.
- `multi`: the same load/save at two ranks (`mpiexec -n 2 ...`,
  `rank_grid [1, 1, 1, 2]`) reproduced the fixture tree byte-for-byte.
- `legacy-no-gs`: one-rank load succeeded and save produced a tree
  byte-for-byte equal to `minimal` (canonical metadata gains the `gs` lines).

Oracle check script: `tmp/ce-io/verify_with_qlat.py`. The `qlat` oracle was
used only as a black box; no qlat implementation code was copied.

The two repartition expectations were produced from `multi` with the same
prebuilt `qlat` oracle (now `/nix/store/vk0m4iyyrvkz38k3xpss6bv26vwzc3zf-qlat-jhub-env`,
the build behind the current `./result-py-local`):

- `multi-to-one`: one-rank `q.eigen_system_repartition([1, 1, 1, 1], ...)`
  output, 4784-byte node file; independently reproduced by the task-58 block
  remapper in `tmp/recon-repartition/remap_blocks.py`.
- `multi-to-four`: one-rank `q.eigen_system_repartition([2, 1, 1, 2], ...)`
  output, four 1196-byte node files; also matched a two-rank qlat run
  (`mpiexec -n 2`, target `[2,1,1,2]`) and the same independent remapper.

The target `[1,1,1,1]` was not cross-checked at two ranks because qlat has a
known collective failure when the target node count is smaller than the MPI
rank count. The committed tests never import `qlat`; the oracle outputs were
only used to freeze expected bytes.

## Archives

The three input archives store opaque deterministic payload bytes
`payload(node, j) = ((node + 1) * 37 + j * 11 + 5) & 0xFF`; the payload is
never interpreted by the archive container. The two `multi-to-*` expectation
archives contain the same opaque chunk bytes rearranged for their target node
grids; their exact output bytes are frozen below.

| Archive | `node_site` | `block_site` | `ls` | `neig` | `nkeep` | `nkeep_single` | FP16 share | `total_site` | `total_node` | blocks/node | node file size | eigen values |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `minimal` | `(2, 2, 2, 2)` | `(2, 2, 2, 2)` | 1 | 1 | 1 | 1 | 24 | `(2, 2, 2, 2)` | 1 | 1 | 776 | `[1.0]` |
| `multi` | `(4, 2, 2, 2)` | `(2, 2, 2, 2)` | 1 | 2 | 2 | 1 | 2 | `(4, 2, 2, 4)` | 2 | 2 | 2392 | `[1.0, 2.5]` |
| `legacy-no-gs` | `(2, 2, 2, 2)` | `(2, 2, 2, 2)` | 1 | 1 | 1 | 1 | 24 | `(2, 2, 2, 2)` | 1 | 1 | 776 | `[1.0]` |
| `multi-to-one` | `(4, 2, 2, 4)` | `(2, 2, 2, 2)` | 1 | 2 | 2 | 1 | 2 | `(4, 2, 2, 4)` | 1 | 4 | 4784 | `[1.0, 2.5]` |
| `multi-to-four` | `(2, 2, 2, 2)` | `(2, 2, 2, 2)` | 1 | 2 | 2 | 1 | 2 | `(4, 2, 2, 4)` | 4 | 1 | 1196 | `[1.0, 2.5]` |

`minimal` is the documented minimal example (`end_offset = 776`). `multi`
covers two nodes in two node directories (`00/0000000000.compressed`,
`01/0000000001.compressed`), two blocks per node, two eigenvalues, and a
non-empty FP16 coefficient region (`nkeep_fp16 = 1`,
`FP16_COEF_EXP_SHARE_FLOATS = 2`, so `2 * nkeep_fp16` is divisible by the
share count). `legacy-no-gs` is `minimal` with the optional `gs[0..4]` lines
removed; it exercises the legacy total-site reconstruction and canonical
rewriting.

Canonical metadata key order and spacing are exactly as documented:
`s[0..4]`, `b[0..4]`, `nb[0..4]`, `neig`, `nkeep`, `nkeep_single`, `blocks`,
`FP16_COEF_EXP_SHARE_FLOATS`, `crc32[0..total_node-1]` (uppercase eight-digit
hex), `gs[0..4]`. Eigenvalues are written as `%ld` count and `%.20E` values
with a final newline.

## SHA256

```text
minimal/00/0000000000.compressed   75bd52a1a40a762cbb89f6a83ad91756624e27dc45b04ca40c63dffbc065c693
minimal/eigen-values.txt           37556028722af2e765b2b94f353739e1e1b28db1e0892bbf2cce48cbdec3938a
minimal/metadata.txt               91e47a734dd96bd6869eebde30e4f3c0632571691e837e1ccff0eccc3053efd4
legacy-no-gs/00/0000000000.compressed 75bd52a1a40a762cbb89f6a83ad91756624e27dc45b04ca40c63dffbc065c693
legacy-no-gs/eigen-values.txt      37556028722af2e765b2b94f353739e1e1b28db1e0892bbf2cce48cbdec3938a
legacy-no-gs/metadata.txt          2daac3286f88b05e1baa635b97f1a40e80da11b883c526f70273fcb084fc1c1c
multi/00/0000000000.compressed     a0d73104689e2dbec63d92e3f37de28051dfb0737b4422083c8f777983d57cae
multi/01/0000000001.compressed     2c7581e2522f811f88e8ad72df7643375aa988306a8cd806b5d7224476bdd7c5
multi/eigen-values.txt             ebd6d253fae413b9d166628d23b8ac82161d66a4613e294ea21ee1e5de6aa59a
multi/metadata.txt                 d49a45b82ebd3407814907aed1301688ed72b9aee76efea6f2b4558d9170e581
multi-to-one/00/0000000000.compressed 114c78a4d95b61c3223cc9bf61986be0b3abf41a79394e26516f23c30508de92
multi-to-one/eigen-values.txt     ebd6d253fae413b9d166628d23b8ac82161d66a4613e294ea21ee1e5de6aa59a
multi-to-one/metadata.txt         fe06f08106a15d8817d2cd11178b916ecbc64b163a09536ef0e88bad13467689
multi-to-four/00/0000000000.compressed 7b5b753c296453b5f2c24efe68281dbea99788192b339efbec960f383de3311c
multi-to-four/01/0000000001.compressed 3f203c32a7ee8082225c0f4d5dfe2914074f61bcd2e6095966fca73e7eb0b274
multi-to-four/02/0000000002.compressed 8ec6f63f81102b29c574c14be2913755057086e9426cc284908dd875d4a22898
multi-to-four/03/0000000003.compressed 8f8cb77697443c4afd0121357258b9dcff3500e2121d8dad8de4d32f1c88bb74
multi-to-four/eigen-values.txt   ebd6d253fae413b9d166628d23b8ac82161d66a4613e294ea21ee1e5de6aa59a
multi-to-four/metadata.txt       dd37faeaf54cad793d49df0056edd56cd2bdc612be741db54025106cf70ffc37
```
