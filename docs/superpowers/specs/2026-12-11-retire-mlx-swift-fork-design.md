# Retire the mlx-swift fork — design

Status: draft for approval, 2026-12-11. Scope: the mlx-swift dependency of the three roots (MacMLXCore, macmlx-cli, the app project), their lockfiles, the tests and scripts that guard the fork, and the fork sections of `.claude/distribution.md`.

## Why

The roots pin `magicnight/mlx-swift` at 93d2883, which is mlx-swift 0.33.0 plus three commits: the submodule pointed at our mlx mirror, `mlx#4775` (affine quantize range for an all-negative group) and the fix for `mlx#4832` (upstream `#4903`, NAX attention JIT build at head dimension 256/512). The fork's stated exit condition is an mlx-swift release whose core contains both.

mlx-swift 0.33.1 (2026-12-07) vendors core v0.32.5. Checked against its submodule commit cfc675e with the compare API: `#4775` (32a183e) and `#4903` (190cb65) are both ancestors. The 18 Metal fix candidates the 2026-11-21 scan left for triage are all ancestors too. So the fork now carries nothing upstream lacks, and it is 11 upstream commits behind.

Keeping it costs a rebuild per upstream release, a mirror of mlx, per-root declarations with tests to hold them in step, and a scan script, all to carry zero patches.

## Approaches considered

**A. Upstream by version, floor 0.33.1, declared in MacMLXCore only.** (Picked.) MacMLXCore declares `ml-explore/mlx-swift` with `.upToNextMinor(from: "0.33.1")`. The floor matters: mlx-swift-lm 3.33.0 and the audio fork both accept 0.33.0, which lacks the two fixes. macmlx-cli and the app drop their own declarations. They existed only because a fork and upstream share the identity `mlx-swift` and the root decides the winner; with one upstream URL there is no collision, and Core's floor reaches both roots through their dependency on Core. Revision (2026-12-11, independent review): it reaches them only if the `MacMLXCore` target links a product of mlx-swift. With another package as root, SwiftPM drops a dependency no target in use references; a probe with an unsatisfiable floor (0.33.2) resolved the CLI anyway until the target listed `MLX`. The target now lists `MLX` and `MLXNN`, which the sources import directly, and a test holds that. The committed lockfiles, `check-lockfile-parity.py` and `-onlyUsePackageVersionsFromResolvedFile` keep the exact version identical across the three roots, as they do for every other dependency.

**B. Upstream pinned by revision or `exact:` in all three roots.** Keeps today's shape with a different URL. It protects against nothing the lockfiles do not already cover, and it keeps the three-declaration upkeep that produced the app-ships-upstream bug in the first place.

**C. Keep the fork, rebuilt on 0.33.1 with no patches.** Ready for the next cherry-pick, but it is the cost above with no benefit until there is one. Re-forking when a fix is needed is a documented procedure and takes an hour.

## Changes

1. `MacMLXCore/Package.swift`: the dependency becomes `ml-explore/mlx-swift`, `.upToNextMinor(from: "0.33.1")`. The comment shrinks to why the floor is 0.33.1 and which tests hold the two fixes.
2. `macmlx-cli/Package.swift` and `project.pbxproj`: the mlx-swift declaration is removed (in the project, the `XCRemoteSwiftPackageReference` and its reference in the package list; nothing links a product from it directly, to be confirmed before deleting).
3. The three `Package.resolved` files are re-resolved by the "Moving a dependency" procedure. Only the mlx-swift entry should change (location, version 0.33.1, revision). Any other movement is investigated, not accepted.
4. Guards. `CLIForkPinTests` and `AppForkPinTests` assert a fork URL and a shared revision; they are replaced by one rule, written first and failing on today's tree: every lockfile resolves `mlx-swift` from `ml-explore` at a version of at least 0.33.1, and the CLI and app manifests do not declare it. `check-lockfile-parity.py` and `AppLockfileParityTests` lose their fork constant and keep the parity check. The CI and `ci-local.sh` comments that explain the fork are corrected.
5. The regression tests for the carried fixes stay: `AffineQuantizeSignedGroupTests`, `SDPASplitDKernelJITTests`, and the earlier ones (`ConvChannelPaddingRaceTests`, `SDPAVectorGQABatchParityTests`, the quantized matmul parity tests). They are what fails if a later bump drops a fix, and they are the evidence here that upstream's generated kernel copies carry `#4775`: its fix is JIT source, so it is checked in upstream's `mlx-generated/quantized.cpp` by reading as well as by the test.
6. `scripts/scan-upstream-mlx-fixes.sh` is deleted, with the "Before every release" section of `.claude/distribution.md`, as that section says to do. The fork history sections are cut down to what stays true without a fork: that mlx-swift compiles the generated copies and not the submodule's kernel headers, how to re-fork and carry a fix, and the per-root declaration rule that applies the day a fork returns.
7. CHANGELOG: mlx-swift 0.33.1 (core v0.32.5), fork retired. README if it mentions the fork.

## What 0.33.1 brings besides core v0.32.5

Eleven commits since 0.33.0. Three need a look during the move: `#517` adds a `JACCL` package trait (looked at: on by default, so the build is what 0.33.0's was; opting out of the Thunderbolt RDMA backend is a separate decision), `#534` creates bfloat16 scalars without an `astype` node, and `#535` counts in-place updates of an `MLXArray`. The parity suites and the gated real-checkpoint suites are the check; anything that moves an output is reported before it is accepted.

## Verification

`scripts/ci-local.sh` (all four jobs), the gated real-checkpoint suites including the two EOS smokes `.claude/distribution.md` requires on an engine bump, and the resolved graph of each root read back to confirm upstream 0.33.1.

## Out of scope

- Deleting or archiving `magicnight/mlx-swift` and the mlx mirror. Released versions resolve them; they stay as they are.
- mlx-swift-lm (no release after 3.33.0), swift-jinja 3.3.0, the audio fork.
- Fixes on mlx main after v0.32.5. No mlx-swift release has them and the fork does not carry them, so this change loses none. The ones that read like wrong results on paths we use, for a separate triage: `#4993` (NAX gather_qmm K tail, quantized MoE), `#5060` (batch stride in gemm and gather_mm), `#5112` (kernel key collision between constants), `#5079` (asymmetric padding in winograd convolutions), `#4968` (FFT over many axes), `#4966` (exclusive scan in place). If one of them bites, the answer is a fork again, on 0.33.1.

## After merge

`project.pbxproj` has uncommitted changes in the main checkout, so the fast-forward of local main needs the stash, fast-forward, pop sequence used for #184, with approval at that point.
