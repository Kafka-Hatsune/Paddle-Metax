# Paddle build patches

## Current MetaX development build

The local build overlay in [paddle.local.patch](paddle.local.patch) was
captured against Paddle commit
[`68a13f1cb728c5bbac9d2564f021ebaf89e18a49`](https://github.com/Kafka-Hatsune/Paddle/commit/68a13f1cb728c5bbac9d2564f021ebaf89e18a49),
available on the fork branch `fix/cinn-custom-device-plugin-race`.
The parent repository's Paddle gitlink is retained; this development build
selects the fork revision explicitly.

`paddle.local.patch` contains the 29 MetaX build/compatibility source changes
used in that workspace. It replaces the older `paddle.patch` for this revision;
do not apply both patches. The old snapshot's unrelated change to
`test_imperative_hook_for_layer.py` is excluded because it is not present in
the current build source.

On a clean Paddle checkout, select the recorded revision and check/apply both
the build overlay and the separately maintained CINN overlay:

```bash
git -C Paddle fetch git@github.com:Kafka-Hatsune/Paddle.git fix/cinn-custom-device-plugin-race
git -C Paddle switch --detach 68a13f1cb728c5bbac9d2564f021ebaf89e18a49
git -C Paddle apply --check ../patches/paddle.local.patch ../patches/cinn-cooperative-launch.patch
git -C Paddle apply ../patches/paddle.local.patch ../patches/cinn-cooperative-launch.patch
```

These commands apply the source overlays only. MACA/cu-bridge, the MetaX
Eigen snapshot (`Eigen_3.4.0_paddle.zip`), `warpctc.patch`, and the other
third-party dependencies must already be prepared for a build. The existing
`change_patch.sh` performs Eigen/warpctc preparation but also applies the
older `paddle.patch`; do not run it on top of this overlay.

## Incremental build helper

[tools/metax_dev.sh](../tools/metax_dev.sh) uses the existing
`Paddle/build` directory and sources the workspace's `/data/env.sh`.
For an already prepared MetaX workspace:

```bash
bash tools/metax_dev.sh rebuild --reconfigure --jobs 6
# Build one target without packaging or installing:
bash tools/metax_dev.sh rebuild --jobs 6 --target paddle
```

A full rebuild packages and installs the wheel with
`python -m pip install --no-deps --force-reinstall`. The installation step
preserves the existing dependency versions. `build_inc.sh` uses the same
installation policy and leaves the installed Paddle available until the new
build succeeds.

The helper's branch-management commands assume a separately prepared
`metax/develop` branch containing one local build commit. `export-patch`
exports that commit against its first parent, rather than comparing against
a moving `origin/develop`; it does not capture arbitrary working-tree edits.
If the base or build overlay changes, refresh this revision record together
with the exported patch.
