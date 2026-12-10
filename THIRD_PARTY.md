# Third-party sources and licenses

Project adaptations and the included YOLO-derived workload are distributed under AGPL-3.0 (LICENSE). Upstream components retain their own terms; this does not relicense Apache/MIT components.

| Component | Fixed source | License |
|---|---|---|
| fss-rs 0.6.0 | crates.io release; upstream myl7/fss commit 86bc0bba2907de8a9c6ab759d495557bfafcf53c | Apache-2.0; licenses/fss-rs.txt |
| SCI/EzPC | mpc-msri/EzPC f24bf3e022dde3493cf0ffe3ebd92dd73936b734 | MIT; licenses/EzPC.txt |
| libOTe | osu-crypto/libOTe 2ed7b397e806f742042d16976c835567e09ae0dc | MIT; licenses/libOTe.txt |
| cryptoTools, coproto, macoro, function2, span-lite, libdivide | exact revisions and archive SHA256 in configs/dependencies.lock.json | upstream LICENSE files retained in external sources |
| OpenSSL 3.0.16 | pinned official Anaconda package; SHA256 locked | Apache-2.0, external package license |
| Clang/OpenMP 20.1.8 | pinned conda-forge packages | Apache-2.0 with LLVM exception, external package licenses |
| Eigen 3.3.7 / GMP 6.3.0 | fixed release packages | MPL-2.0 / LGPL-or-GPL alternatives, external licenses |
| Python packages | split requirements files; install resolves into external venv | package license metadata retained there |
| MSVC 14.44 / Windows SDK 10.0.26100 | Microsoft-hosted VSIX and official Microsoft NuGet packages, SHA256 locked | Microsoft tool licenses, external packages only; not bundled into this repository |
| YOLO workload extraction | Ultralytics 8.3.199 and user-local pretrained YOLOv8s checkpoint | AGPL-3.0, licenses/Ultralytics.txt |

The sole sample is derived from a pre-existing local checkpoint and package bus.jpg. Hashes of the checkpoint/image are retained; remote checkpoint authenticity has not independently been established. Only historical absolute path metadata was normalized during migration; numerical arrays were compared exactly. Model weights, images, training data and Python/toolchain binaries are not shipped.

Only the custom SCI NetIO callback header and native adapters are maintained in this repository. Other SCI overlays are regenerated from pinned upstream sources by scripts/prepare_sci_overlay.py, with diffs in the external build logs. No new cryptographic primitive or mock fallback is introduced.
