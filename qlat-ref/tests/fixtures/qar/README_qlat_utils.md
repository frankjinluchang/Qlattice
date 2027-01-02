# Frozen `qlat-utils`-generated QAR volume fixtures

These files are read-only byte oracles for `qlat-ref/tests/test_qar_streaming.py`.
They were produced by the C++/Cython `qlat_utils` QAR writer in the local
`result-py-local` environment (checkout HEAD `bde0d0f7b57f170ce14ceba2fc211a8db9b30e3a`)
and copied out byte-for-byte; tests never regenerate or modify them.

## `qar_utils_6vol.qar`, `.v1` .. `.v5`, `.idx`

Created with `qlat_utils.set_qar_multi_vol_max_size(180)`, then six calls to
`QarFile.write(f"f{i}", f"info{i}", bytes([65 + i]) * 80)` for `i = 0..5`.
Each volume is 135 bytes (28-byte format line + one 107-byte segment), and the
companion index is 308 bytes (one entry per volume, volume 0..5). This freezes
the six-volume, 3+ volume `qlat-utils` layout that the old two-volume fixture
did not cover.

SHA256:

- `qar_utils_6vol.qar` `648be6e21b3a9cad4b6d5924c6fe097296066d71e1bafdf5200e1e7ec83a386b` (135 bytes)
- `qar_utils_6vol.qar.v1` `b2ca9385f342bb8d1f1f8e1e6b93a99bf62987831e4ba86fdbc07305bb3a1291` (135 bytes)
- `qar_utils_6vol.qar.v2` `c9abac4e208acf1d9598503ea35222c7c4c764210306c8ca1bf16610a847f182` (135 bytes)
- `qar_utils_6vol.qar.v3` `88e80033e412fcc5f4fa3b28f7f8a15b496fba4a6b91930a0b76682d39614096` (135 bytes)
- `qar_utils_6vol.qar.v4` `6116e5f30d858c1dab7b4e72482fa7ecfa45001fbaff056af0628c31d7c13364` (135 bytes)
- `qar_utils_6vol.qar.v5` `134e91c38239837df0e6d65129ff457ee49dbc113573bccae5d6f14c06ff4102` (135 bytes)
- `qar_utils_6vol.qar.idx` `233c6f8f3fb3f1955446efa2b905edcd8452b4c0ddc31391ee53f58ec3c3d066` (308 bytes)

## `qar_utils_oversized_first.qar`, `.v1`, `.idx`

Created with `qlat_utils.set_qar_multi_vol_max_size(170)` and one segment
`("big", "", b"x" * 500)`. The current `qlat_utils` writer rotates before the
first segment because its header-only base volume's offset plus 500 exceeds 170:
the base is 28 bytes (format line only), `.v1` is 552 bytes (the only segment),
and the index has a single entry for volume 1, entry 0.

This fixture freezes that known legacy `qlat-utils` shape: a header-only base,
the only segment in `.v1`, and an index whose first entry is volume 1.  The
current `qlat_utils` writer keeps an oversized first segment on the non-empty
base (with an index beginning at volume 0), so it no longer reproduces this
shape; both the current `qlat_utils` parser and the `qlat_ref` reader still
accept the legacy shape.  The fixture bytes are unchanged.

SHA256:

- `qar_utils_oversized_first.qar` `279694ccf290a83912afea4a7f2d05d07ba1c22b2757309687726a86ccf0cca2` (28 bytes)
- `qar_utils_oversized_first.qar.v1` `9aa3c7cc4a7f3784d207a351fc1e88f517f1924cc0ae4c35f21c07c77fa82dcd` (552 bytes)
- `qar_utils_oversized_first.qar.idx` `5e0acb57372b98bae93412a75fc97829c0ba286de67472fdb4b563234476490b` (80 bytes)
