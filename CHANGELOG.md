# Xbox/NVIDIA fork changelog

## 2.4.1

- **Fixed: picking another face kept the previous one.** A face chosen while the previous one was still loading (for example right after **Add face from photo…**) was skipped, so the old face stayed on screen until a restart. The new face is now loaded as soon as the previous load finishes.

## 2.4.0

Face swap tracking rebuilt around identity: the swap goes on the chosen character only, comes back within a tenth of a second after she leaves and re-enters the picture, holds through hats, sunglasses, bandanas and new hairstyles, and any face can be put on from a single photo. Measured through the real pipeline on game clips: on the four clips 2.3.1 was measured on, the swap is drawn on 93 % of the frames in which the target can be swapped (2.3.1: 62 %) and on no other character in any frame (2.3.1: 1,257 frames); on four further clips with new hairstyles, eyewear and clothes, 99 % and again no other character.

- **Only the target, never someone else.** A face is swapped only on positive identity evidence for that track. The rules that locked a face because it was alone in the picture or stood where the target had been are gone. The recognizer compares each face with a profile of the target (many looks and angles) and with a look-alike list, so a relative with a similar face stays untouched.
- **Fast re-lock.** Identity is scored on the GPU from the same frame the face was detected in, every 100 ms, and a new track is scored the frame it appears. Re-lock after the target leaves and re-enters: median 100-130 ms (2.3.1: 400-800 ms, up to 2.9 s).
- **Headwear, eyewear, hair.** Caps, beanies, bandanas, every pair of sunglasses and salon hairstyles (buzz cut, bobs, braids, ponytails, colours) lock like the plain look: measured coverage on the look-variety clips 99.3 %.
- **No swap carried across a cut.** The tracker compares each face with its own previous frame at face and head scale; when the picture under a track changes abruptly (a cut onto another person in the same place), the track restarts in that frame and waits for its own identity result.
- **Side views.** A full profile cannot be placed by a frontal swap network. On a side view the swap now fades out when the face mesh loses confidence or disagrees with the detector about where the eyes are, instead of drawing features on the cheek or temple; clean three-quarter and near-profile views keep the swap. Raising Pose tolerance above 60 % loosens this.
- **Any face from a photo.** **Add face from photo…** builds the face to put on from one or more photos inside the player (no Python, no folders to set up). Each photo is checked (a face found, large enough, sharp, not turned too far, clearly recognised, the same person as the others) and the status line says which photos were used and why the others were skipped. A new face never replaces an existing one.
- **Targets are separate from faces.** Who to replace is now its own choice. A built-in target profile ships with the player; **New target from photos…** builds another one from screenshots of any character. Faces built for 2.3.x keep working, including the target data they carry.
- **Looks learned during play.** While the target is locked, new looks (hair, eyewear, scene light) are added to a short session memory so she is found again faster after a cut. The memory is never saved and starts fresh when the target changes; `learned-looks.bin` is no longer written or read.
- **Face swap panel.** The Beauty layer's face swap section now reads **Replace** (the target) and **With** (the face), with one status line that says what the swap is doing and, when it is not swapping, why: models missing, no face chosen, no face in the picture, searching (with the best match), swapping (with the match), or turned away.
- **One-click model download.** The models are not part of the package. The status line offers a download (about 742 MB) from the models' publisher with a mirror as fallback; every file is checked by size and SHA-256, and a cut-short or damaged file is fetched again. Models already in `runtime_local/models` are used as before. [The model list](licenses/face-swap-models.md) names each model and its licence.
- Fixed: `Install.cmd` stopped with "Unexpected payload path" because the package ships the fork's own Beauty shaders. Setup now accepts them, the built-in target profile and the model list, and records files the official package does not have in its package manifest.
- Removed: the Python enrollment script and pack folders, the alone-in-the-picture and same-place re-lock rules, and the old identity scorer and look store.
- Tests: a footage bench runs the real pipeline over labelled game clips and scores every frame (coverage, re-lock time, wrong-face frames, where a miss happened); unit tests replay recorded recognizer observations through the target logic; GPU cases cover the tracker guard, the swap state read-back and the native face builder (same embeddings as the old enrollment script, cosine 1.000); Qt Quick tests cover the face swap panel and every status sentence; a manual test downloads the models from the publisher and checks their hashes.

## 2.3.1

Face swap stays on and holds on side views: no more "no face detected" while the character is in plain view, no dropouts on turns or blur, no false "someone else" unlock when the character is alone, and the swap now covers turned heads up to about 75 degrees.

- **Fixed: faces were not tracked at normal frame rates.** The face tracker dropped every face still fading in, so at 30-60 fps a new face restarted on every frame and was never reported (a face only got through after a long frame by luck). Faces fading in or briefly missed now stay tracked, so the target is picked up within a few frames and keeps its track through a missed detection.
- **Fixed: one dipped frame cost the lock.** A single frame where the locked face fell below the tracker's presence or score dropped the lock for good; it now holds through short dips.
- **Lost target is picked up again at once.** When the tracker loses the face for a moment and restarts it at the same spot, the new track inherits the lock immediately instead of waiting for a new identity score (which a profile may never give). When the face is the only one in the picture, it takes the lock back anywhere in the frame for up to about 15 s after the target was lost (turned away, out of frame, detector miss), whatever its recognition score.
- **No false "someone else" unlocks.** With nobody else in the picture the locked face is never judged to be someone else: recognition on a game face swings from 0.8 to under 0.1 with light and angle (measured in play), and that alone unlocked a lone character. With other faces around, the swap unlocks quickly after a cut or when another face comes close, and otherwise only after a sustained run of mismatches (about 1.5-3 s). A new lock (the tracker restarting the same face) no longer counts as a cut. Recognizer results at poses far from every enrolled one count as half covered: no unlock evidence, not learned.
- **Side profiles keep the swap.** The pose fade read the head turn from the nose offset over the eye distance, which grows like tan(turn), so a 55-60 degree game turn already counted as profile and the swap faded to 2-16 %. The turn is now converted to degrees: the default Pose tolerance (60 %) keeps the full swap up to 75 degrees and fades it out by 90 (the slider maps 0-150 % to 45-120 degrees). HyperSwap's output at those angles was checked on in-game frames. The small-face fade now uses the whole five-point fit instead of the eye distance, which shrinks on a turned head.
- **Donor proportions (feature layout, off by default).** The swap network keeps the target's eye spacing, nose width and mouth placement. The face parser now measures where the brows, eyes, nose and mouth sit on the donor crop and on the target (averaged over the first frontal, uncovered frames, then frozen with the head-shape calibration), and the swapped face is warped so those features land where the donor's would: across the face at full measure, down the face at a third (the donor photo's head tilt mixes into vertical positions). It fades out between 25 and 60 degrees of turn and follows the head-shape slider (100 % of the default = the measured layout; 0 turns both off). `VEYRA_SWAP_LAYOUT` (0-2) scales it for testing. Off by default: in play it read as the face warping; `VEYRA_SWAP_LAYOUT=1` turns it on.
- **Less smearing on fast changes.** The swapped face's temporal smoothing now drops its history wherever the new frame differs by more than a few percent (a turn, the mouth opening), so the old face no longer shows through for a frame; still faces keep the smoothing. Measured in the new `swap-ghost` case: the change still missing one frame later fell from 16 % to 10 %.
- Tests: a new GPU case (`tracking-enter`) fades a face into a running 60 fps video and checks it is reported within a few frames and stays reported (the previous tracker never reported it); gate and identity unit tests cover the short-dip hold, the position re-lock and the steady-unlock rules; layout unit tests cover the parser measure, the warp (exact at the anchors, zero away from the features, capped) and the reference; `swap-ghost` measures smearing; `swap-ab` (manual, `VEYRA_SWAP_AB_DIR`) renders before/after face sheets and checks turned faces keep the full swap.

## 2.3.0

Targeted face swap rebuilt for real-time play.

- **GPU-resident swap engine.** Alignment from the live face mesh, the target crop, lighting statistics, the swap network (ONNX Runtime DirectML through IoBinding on GPU buffers) and the paste all stay on the GPU. No pixel readback and no CPU wait per frame. Supported swappers: HyperSwap 1a/1b/1c (256), InSwapper (128), SimSwap (256) and UniFace (256). Each model is checked against the CPU when it loads and falls back to safer DirectML settings or the next model on a mismatch. HyperSwap runs with DirectML graph fusion off, because the fused graph garbled game-render faces.
- **Tracks the face and the scene.** The swap follows head turns, scale and roll every frame, fades out at extreme poses, and is relit to the target's light (colour, brightness and low-frequency shading, HDR-safe), so it holds up across angles, time of day and lighting changes. Temporal smoothing removes shimmer.
- **Off the render thread in the live preview.** The network runs on its own compute queue from a dedicated launch thread with double-buffered outputs. The frame uses the newest finished result and never waits; a slow network costs swap freshness, not frame time. The first frame of a new lock, a seek or a cut, exports, stills and the paused refresh are rendered with the swap in that very frame.
- **Occlusion and face regions.** An occluder network (XSeg) and a face parser (BiSeNet) run with the swap on the network queue. Hair and bangs, glasses, masks with eye holes, hats and hands in front of the face keep the game's pixels, and the parser's face outline follows the actual jaw and cheeks, so a fuller or thinner face is covered exactly. Both models are optional and are checked against the CPU when they load.
- **Identity on the GPU.** The gate's ArcFace recognizer runs on the network queue (a 2 KB readback per face, a frame or more later) instead of on the CPU in the frame, which removes a ~30 ms hitch every half second. It matches the CPU recognizer (cosine 1.000) and rescores the locked face every 250 ms.
- **Looks the pack never saw.** While the target stays locked through a look change (glasses, a new haircut, weight, makeup, scene light), the gate learns that look and stores it with the pack (`learned-looks.bin`), so the same character in that look locks again after a cut or a restart. Each track's embeddings are also aggregated over time, which steadies the score at hard angles. Set `VEYRA_FACE_SWAP_LEARN=0` to turn learning off (stored looks are then ignored too); delete the file to forget the learned looks.
- **NPC handoff guard.** If the tracker hands the locked face's id to someone else, the gate detects it (the identity jumps and stops matching, or an uncovered face matches nothing) and unlocks, so the swap is not carried onto another character. A target covered by a mask or hands keeps the lock (with the occlusion models installed, which measure how much of the face is visible).
- **Head shape follows the donor.** The swap network keeps the target's jaw, chin and cheek outline, so a square game jaw stayed square under any donor face. The face parser now measures both outlines in the swap template: the donor's once when the pack loads, the target's from uncovered, frontal frames (calibrated over the first 60). Their shapes are compared relative to each face's cheekbones, jaw rows at the same fraction of the mouth-to-chin span, and the whole composite is warped radially around the mid-face so the target's outline lands on the donor's: a tapered donor jaw slims the target's, a pointed chin points it. Eyes, nose and mouth stay put, the hair, neck and background absorb the displacement, and it scales with the live face mesh, so a heavier or thinner target keeps the donor's proportions. The new **Head shape** slider in the Beauty layer sets the strength per layer (0 off, 100% the measured donor outline, default 115%, up to 200%), so it can be tuned per donor face; it is saved with presets and sessions (preset library v36 / session v31, kept in their own files so older builds keep theirs). `VEYRA_FACE_SWAP_SHAPE` overrides it for every layer.
- Fixed: the recognizer's input and output names were hard-coded to one ArcFace export; they are now read from the model.
- Tests: GPU cases for the swap, hot enable, motion (scale, rotation, exposure and white balance sweep), occlusion (glasses, eye-hole mask, bangs, fuller face, on a strong and a near-threshold base, carried and fresh locks), in-game looks, the network output against the CPU, the head-shape warp, and performance. The occlusion and recognizer models are not part of the package: place them in `runtime_local/models`.

## 2.2.18

- Picking a pack at the factory-default identity threshold (0.45) now adopts the pack's enrollment-calibrated default (e.g. 0.23) instead of silently never locking: live cutscene scores land ~0.37, below the generic default. Manually set thresholds are preserved.
- Identity scores expire after 4 s of media time and are rescored, so turning to a better pose/lighting can raise a marginal score instead of being stuck with the first measurement.

## 2.2.17

- Critical live fix: face-recognition and GAN swapper models were not found in installed (managed-layout) builds — locators searched applicationRoot()/runtime_local/models, which is app/runtime_local/models in that layout (nonexistent), so identity scoring and both GANs silently fell back (largest-face warp, 0% similarity). Locators now also search userDataDirectory()/models and the package-root runtime_local. Build-tree tests masked it by walking up to the repo root.

## 2.2.16

- Critical live fix: hot settings changes (picking a pack or toggling swap after the graph was created) never built the swap pack, so the gate never ran and the swap silently did nothing until a graph recreation. The pack is now ensured lazily per frame while swap is active (memoized; pack changes hot-swap too).

## 2.2.15

- Picking a face-swap pack now turns the swap function on for enabled beauty layers (previously the layer toggle alone left every function off and the swap silently never ran). Applies also when the already-selected pack is re-picked.
- Beauty status line now updates live: face count and swap identity score changes are included in the snapshot change detection, so the status no longer freezes on a stale "no face detected" while the header reports faces.

## 2.2.14

- Detection no longer depends on beauty functions being on: with no function enabled the tracker threshold floors at 0.6 instead of 0.95, so the UI reports faces correctly (a large frontal face previously read as "no face detected").
- Reported face count only includes tracks at least half present; fading ghosts no longer linger as a stale "1 face" after turning away.
- Pack-builder folder/name state now lives in the bridge, so choosing presets or other chain changes no longer wipes the selected folders or typed pack name.

## 2.2.13

- Face-swap gate diagnostics and wider scoring poses: identity ROIs are now scored for poses up to 0.85 rad (was 0.45, presence 0.8→0.5), so angled cutscene faces get scored instead of silently never locking. The beauty status line shows the best identity score while unlocked, and the log records gate score/threshold/pose per evaluation, so live tuning is visible instead of guesswork.

## 2.2.12

- Build face-swap packs from the app: the face-detection group gains target/source folder pickers, a pack-name field and a Build button that runs the shipped enroll.py and selects the new pack. Python/model resolution: VEYRA_ENROLL_PYTHON, the dev venv next to the install, then py/python; models from the install or runtime_local.
- Packaging fix (critical): the patch ZIP now stages the fork-built Beauty*.dxil shader set, including BeautySwap.dxil which does not exist in the donor. Installs built before this fix lacked it, so beauty creation failed at runtime ("Waiting for samples", backend-switch rollbacks) while GPU tests passed from the build tree.

## 2.2.11

- UniFace detail transfer: the target crop's high-frequency skin texture (pores, freckles, grain) is added back over the generated face in the swapper worker, so the swapped face keeps the scene's skin texture instead of the model's airbrushed finish (local vision A/B: clearly better close-up, slightly better at distance, no ghosting).
- Recommended pack source is now a frontal eye-level photo: re-enrolling the same identity from a frontal frame transfers identity (jaw, nose, brows) markedly stronger than a tilted/top-down source photo.

## 2.2.10

- UniFace (`uniface_256.onnx`) as an alternative GAN backend: conditioned on the enrolled FFHQ-aligned source frame (pack v6) instead of an embedding, with a 256px pipeline. Model preference: UniFace, then inswapper fp32, then inswapper fp16.
- Fixed the sRGB decode in the swap shader (`s + 0.055`; was `s - 0.055`), which had crushed every swapped pixel's tone (worst at glancing angles). Warp gain matching had been masking it.
- Wider swap ellipse and gentler contour erosion (-0.03 in GAN mode) so generated brows/eye corners fully replace the target's instead of showing through at the ends.
- UniFace colour matching in the swapper worker: per-channel global mean/std match to the live target crop plus a local shading transfer (blurred target/generated ratio), so generated tone follows the scene light.

## 2.2.9

- Targeted face swap (opt-in, off by default): a beauty node can replace one enrolled target face with an enrolled source face, and nothing else. The chain selects the pack (`BeautyDetection.swapPack`, a folder under the app-data `face-swap/` directory); packs are built with `scripts/face-swap/enroll.py` from target and source photos (several angles help). An ArcFace identity gate locks only the enrolled target face — other people are never swapped — and the swap fades out past the pose limit.
- Two swap paths share the gate and the blend mask: a landmark warp of the enrolled source crop (always available), and the InsightFace inswapper GAN when `inswapper_128.onnx` (fp32 preferred) is present in `runtime/models` or `runtime_local/models`. The swapper's embeddings are enrolled per pack entry alongside the gate embeddings. Without the model the warp path runs unchanged.
- Settings: per-node `swap`, `swapStrength`, `swapMatch`, `swapMaxPose` and `onlyTarget` (preset library v35 / chain session v30), with editor rows under the beauty node and a pack picker in the shared face-detection group.

## 2.2.8

- Merged upstream Veyra 2.2.5 (155 commits past the 2.2.7 merge base: Xbox V1/V2 transport engines behind one source interface, `fgSmooth` pacing with fixed-refresh and G-SYNC cadence fixes, D3D12 in-swapchain subtitles and GameSub HUD overlays, VFG border/drag fixes, portrait and audio fixes). The fork keeps its `[xbox-stats]` health line, computed gamepad physicality with the `VEYRA_XBOX_LEGACY_PHYSICALITY` fallback, fail-soft keepalive, asynchronous Xbox start, curated presets and portable installer. Upstream's native Xbox resolution selection, streaming-token renewal and 401/403 token refresh replace the fork's own versions of those.
- The patch now sits on official Veyra 2.2.5, whose package uses the stable `app/` layout. The installer copies the fork player and the QML files that differ into that `app/` folder and rewrites `app/package-manifest.json` (version, patched entries' sizes and hashes) so the launcher's own checks still pass. The fork number stays above upstream (2.2.5) so the launcher and the in-app update check keep the fork player. Official 2.2.5 still ships DLSS Super Resolution 310.9.16.

## 2.2.7

- Merged upstream Veyra 2.2.3 (the `v2.2.3` release source, 106 commits: NR Tuning Studio, native-size 1:1 AI Deblur, adjustable VFG render resolution, frame-generation budget and pacing work, border guard, source-specific presets) and upstream `main`. The fork keeps its Xbox resolution request, asynchronous start and reconnect budget, streaming-token renewal, `[xbox-stats]` health line, gamepad physicality switch and installer. Upstream's Xbox frame-ready event is adopted.
- Fixed the installer shipped with 2.2.5 and 2.2.6: it still expected a 2.2.4 payload on an official 2.2.1 base, so `Install.cmd` stopped with "This installer expects payload 2.2.4" before installing. Setup now reads the patch version from `payload.json` and the official base package from `base.json`, so it needs no edit per release.
- The patch now sits on official Veyra 2.2.3. The package script compares the player's QML module with that official package and ships every file that differs, so the player never loads QML from another version. The separate DLSS Super Resolution download is gone: official 2.2.3 already ships 310.9.16.
- CI checks `base.json`, rejects a hardcoded installer version, and requires the fork number to stay above the official base.
- Known issue (upstream 2.2.3 engine): the new frame-generation admission steps 8× down to 2× when a group's predicted cost nears the 33 ms budget. On the 1440p30 fixture (RTX 4080 SUPER) `GTA 6 - Smooth 240` held 240 fps in 5/5 runs on fork 2.2.6, 1/5 on official 2.2.3 and about 1 in 6 on 2.2.7. Balanced 120, Clean 60 and High Quality 90 hold their rates. Keep 2.2.6 installed beside 2.2.7 if 240 fps matters more than the 2.2.3 features.
- The fork number stays above upstream (2.2.3) so the launcher and the in-app update check keep the fork player.

## 2.2.6

- Ship the curated example presets in the patch package. The package now carries the six-preset set from the repository `presets/` folder (Clean 60, High Quality 90, Balanced 120, Smooth 240, Smooth 240 HDR, Smooth 240 Ultra) instead of a stale duplicate under `scripts/xbox-portable/presets/`, which is removed so `presets/` is the single source of truth.
- The installer copies the presets into the installation's `presets/` folder; the README preset description matches the six-preset set.

## 2.2.5

- Merged upstream Veyra 2.2.2 (171 commits) into the Xbox/NVIDIA fork. The fork keeps its Xbox resolution request, asynchronous session start, reconnect and VRAM handling, streaming-token renewal, the once-a-minute `[xbox-stats]` health line (`maxGapMs`/`lateUnits`), the gamepad physicality switch and the portable installer. Upstream's native-size Xbox software decode, controller-only sessions, the D3D11 decode option, queue-depth statistics and video RTP window tracking are adopted.
- The fork number stays above upstream (2.2.2) so the installed launcher and the in-app update check keep the fork player.

## 2.2.4

- Presets: six measured GTA VI presets replace V9 and Smooth 120. `GTA 6 - Smooth 240` (VFG Medium 8×, the new default), `GTA 6 - Balanced 120` (Medium 4×), `GTA 6 - Clean 60` (High 2×), `GTA 6 - High Quality 90` (High 3× with NR off), `GTA 6 - Smooth 240 HDR Input` (RTX HDR off for HDR capture cards) and `GTA 6 - Native Response`. DLAA is off in all of them (no visible gain on a compressed 1440p stream, and it costs frame-generation time). Super resolution stays off because the stream is already native 1440p. Capture-to-present latency measured the same at 2×, 4× and 8×.
- The guide explains why VFG High stops above 2× at 1440p: generation would take longer than the 33 ms frame budget, so Veyra shows the real 30 fps instead.

- Builds without the CUDA driver headers compile again (upstream regression in `VfgBackend::capture`; also proposed upstream). The released 2.2.3 player is built with those headers and is unaffected.
- The setup guide explains that an official release numbered above the fork, applied from Check for updates, replaces the fork's player.
- `SHA256SUMS.txt` uses LF line endings, so `sha256sum -c` verifies the ZIP on any system. The 2.2.3 release asset was replaced with the LF copy; the checksum itself is unchanged.
- Repository: Dependabot checks the GitHub Actions versions weekly (`.github/dependabot.yml`). No workflow changes.
- Security: the 22 CodeQL findings are fixed in the source (wide index and energy arithmetic in the player, tests and the vendored SoundTouch, wide-string formats in the virtual camera setup, a bounded content type in the test server, a random prototype id). Casts only; the player's behaviour is unchanged. `main` is branch-protected (no force push or deletion).
- The G-SYNC profile check links again: its test fakes the VSync diagnostic that the controller now calls (an upstream test gap).
- GitHub Actions: the six action versions are bumped to their current releases by Dependabot (commit pins checked against the tags). The upstream star-history workflow, which writes to the repository with a third-party action, is limited to the upstream repository.
- README: merged upstream's warning about the `veyra-nrv[.]com` impersonation site and added the fork's download guidance.
- Xbox stream health: the once-a-minute `[xbox-stats]` line also reports `maxGapMs` (longest gap between video units) and `lateUnits` (gaps over 25 ms), so a hitch can be told from a network or decode problem.
- Xbox keepalive: a failed streaming-token renewal no longer skips that round's keepalive; the renewal retries 120 s later.
- Xbox input, matching XStreaming: the client advertises no touch points and declines touch-control layouts the console offers (every session); when a PC controller is forwarded, input physicality is computed from the inputs in use and virtual physicality is 0. Set `VEYRA_XBOX_LEGACY_PHYSICALITY=1` to restore the previous behaviour for all three. Pad physicality is not yet verified in a game.

## 2.2.3

- Based on official Veyra 2.2.1: the two 60→30 cadence modes, reticle and HUD protection for frame generation, video denoise, NVIDIA Image Scaling, original-picture capture start and the GPU cost reductions. Setup now uses the 2.2.1 NVIDIA package as its base.
- Xbox sessions longer than four hours keep their keepalive. The streaming token is renewed five minutes before it expires and after a rejected request. In a five-hour field session the keepalive was rejected from 4 h 05 min and the console closed the stream 55 minutes later.
- The log records the received and decoded frame rate, bitrate, drops and decode time of the Xbox stream once a minute.
- Software decoding uses upstream's native-size decoder path.
- The patch contains only the player and two QML files. The launcher, update worker, shaders, virtual camera and runtime DLLs are the official 2.2.1 files. The build now includes AMD FRC, the libass subtitle renderer and RIFE.
- Three presets for a 30 fps game in a 60 fps stream are included. `GTA 6 - Native Response` no longer stores an out-of-range frame generation multiplier, which stopped Veyra from saving its session while that preset was active.
- Setup can copy presets, settings and LUTs from an earlier installation with `-CopySettingsFrom`.

## 2.2.2

- Xbox Remote Play retries on the session thread after recoverable disconnects. The playback loop stays responsive through the retry delays and resumes with fresh frame history.
- Fullscreen VRAM protection uses the current Windows GPU budget as well as sustained memory growth. It preserves the stream and processing settings when returning to a window. The watchdog defers rebuilds when there is insufficient headroom.
- Capture audio diagnostics summarize frequent clock-mode transitions without changing audio sync.
- Running `Install.cmd` launches the installed app automatically.

## 2.2.1

- Added Auto, 1080p, and 1440p Xbox Remote Play requests and native-size software decoding.
- Fixed Xbox controller forwarding and session teardown. Updated the bundled DLSS Super Resolution dependency.
