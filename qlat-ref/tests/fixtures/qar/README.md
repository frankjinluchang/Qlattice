# Frozen QAR format fixtures

These files are the committed byte oracles for `qlat-ref/tests/test_qar_format.py`.
They are read-only: tests never regenerate them, and the multi-volume fixture is
derived from the frozen basic fixture rather than from the new implementation.

## `qar_basic.qar` and `qar_basic.qar.idx`

Byte-for-byte copies of the frozen old-code fixture:

- `qlat-utils/tests/data/io_format_fixtures/qar_basic.qar`
  (SHA256 `5481fad6190fd8712bf56780f2b899ae4da2688c07e6036dc84ea4462f56ff28`,
  161 bytes)
- `qlat-utils/tests/data/io_format_fixtures/qar_basic.qar.idx`
  (SHA256 `dfaf0e308a6063c85bbb2da938d393fd329fb6ef3cc50662f0815dd44f332b90`,
  182 bytes)

Provenance recorded by that directory's `manifest.json`: produced by the old
qlat code at commit `6c185ae3c8d79294c8f77205e23e750abb388821` in the clean
environment `/nix/store/y7div4410rlbwlhxcx8fj1jlqyx4jj31-qlat-jhub-env`, and
frozen by `qlat-utils/tests/test_io_format_freeze.py`. The archive holds three
records on volume 0: `fn-a` / `info-a` / `first-record-payload`, `fn-b` /
`info-b` / `second`, and `fn-skip` / `info-skip` / `skip-payload`. The index
comes from the same old-code archive and records per-volume offsets
(volume 0, entries 0..2).

## `qar_multi.qar`, `qar_multi.qar.v1` and `qar_multi.qar.idx`

A hand-derived multi-volume fixture built from `qar_basic.qar` only, without
calling `qlat_ref.qar` and without re-encoding any segment bytes:

- `qar_multi.qar` = the QAR format line followed by the first segment of
  `qar_basic.qar` (bytes 28..78, `fn-a`). SHA256
  `ead135bccf690b8dce05b3af9c94249ae972334e5f581516ae1a72f3c6f3275e`,
  78 bytes.
- `qar_multi.qar.v1` = the QAR format line followed by the second and third
  segments of `qar_basic.qar` (bytes 78..161, `fn-b` and `fn-skip`). SHA256
  `ae7f301b79c9779921d4b56ea5aeef6b1867ac947b4d05968e72a2ad62d6debe`,
  111 bytes.
- `qar_multi.qar.idx` = index entries recomputed independently for the two
  volumes: volume 0 entry 0 (`fn-a`, offsets `28 44 49 56 78 4 6 20`) and
  volume 1 entries 0..1 (`fn-b`, offsets `28 43 48 55 63 4 6 6`; `fn-skip`,
  offsets `63 79 87 97 111 7 9 12`). SHA256
  `62e713869193acb81dc76a27a31bd234973b25de39803193c91c3279d4ef0e28`,
  176 bytes.

The single-file split matches the format rule that a record is never split
across volumes; the per-volume offsets are absolute within each volume file,
not into the concatenation of volumes.
