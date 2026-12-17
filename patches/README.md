# Paddle build patches

## Current MetaX development build

The `Paddle` submodule pins a tested revision of
[Kafka-Hatsune/Paddle](https://github.com/Kafka-Hatsune/Paddle/tree/develop).
Use `git ls-tree HEAD Paddle` to identify it. The base includes the upstream
[schedule block DCE fix](https://github.com/PaddlePaddle/Paddle/pull/80106)
and [plugin lookup fix](https://github.com/PaddlePaddle/Paddle/pull/80059).

`paddle.local.patch` contains the 29 MetaX build/compatibility source changes
used in that workspace. It replaces the older `paddle.patch` for this revision;
do not apply both patches. The old snapshot's unrelated change to
`test_imperative_hook_for_layer.py` is excluded because it is not present in
the current build source.

In a clean checkout, initialize the pinned revision and its dependencies,
then prepare Eigen and warpctc and apply both overlays once.

```bash
git submodule sync --recursive
git submodule update --init --recursive
bash change_patch.sh
```

Build with MACA/cu-bridge and `bash build_inc.sh`. Keep these two overlays
local to the MetaX build when preparing upstream Paddle PRs.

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
