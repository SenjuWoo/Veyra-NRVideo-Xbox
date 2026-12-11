<div align="center">

<img src="docs/images/2.4.0/face-swap-before-after.jpg" alt="The same game frame before and after the targeted face swap, with a close-up of the face" width="100%">

# Veyra Xbox NVIDIA

**Xbox Remote Play on a Windows PC with an NVIDIA RTX GPU: 1440p streaming, NVIDIA frame generation, AI video enhancement, and a real-time GPU face swap that puts any face from a photo on one chosen character only.**

[![Release](https://img.shields.io/github/v/release/SenjuWoo/Veyra-Xbox-NVIDIA?color=ff8c3c)](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/releases/latest)
[![Checks](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/actions/workflows/xbox-nvidia-checks.yml/badge.svg)](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/actions/workflows/xbox-nvidia-checks.yml)
![Platform](https://img.shields.io/badge/Windows-10%20%7C%2011-0078d4)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX-76b900)
![Console](https://img.shields.io/badge/Xbox-Series%20X%7CS-107c10)
[![Built on Veyra](https://img.shields.io/badge/built%20on-Veyra%202.2.5-7a3cff)](https://github.com/Likely7/Veyra-NRVideo)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

[Start](#start-in-3-steps) · [Face swap](#face-swap) · [Video enhancement](#video-enhancement) · [Remote Play](#xbox-remote-play) · [Setup guide](scripts/xbox-portable/README.md) · [Changelog](CHANGELOG.md)

</div>

Installs beside the official Veyra package. Current release: **2.4.0**, on official Veyra 2.2.5.

> [!TIP]
> **Best paired with [GTA6-Save-Forge](https://github.com/SenjuWoo/GTA6-Save-Forge)**: outfits for GTA VI story saves, installed into your Xbox cloud saves in one go.

> [!WARNING]
> `veyra-nrv[.]com` impersonates Veyra and users report a trojanized launcher from it. Download only from this repository's [Releases](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/releases) and official Veyra only from [Likely7/Veyra-NRVideo](https://github.com/Likely7/Veyra-NRVideo/releases); check `SHA256SUMS.txt`. Setup verifies the official package against a pinned hash.

## What it does

- **One character, any face.** Pick who to replace and the face to put on (one photo is enough). Nobody else on screen is ever touched: 0 wrong-face frames on every test clip.
- **Holds and comes back fast.** Swapped on 93 % of the frames where the target can be swapped, 99 % with hats, glasses and new hairstyles; back within about 0.1 s after she leaves and re-enters the picture.
- **Real time on the GPU.** Swap, relighting, hair and hand occlusion all run on the GPU and never hold up a frame.
- **Smooth 1440p streams.** NVIDIA frame generation turns a 30 or 60 fps stream into 60-240 fps, with denoise, DLSS and RTX Video HDR.
- **Long sessions.** 1440p Remote Play past four hours with automatic reconnect.

## Start in 3 steps

1. Download `Veyra-2.4.0-Xbox-NVIDIA-Patch.zip` from [Releases](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/releases/latest) and extract it.
2. Double-click `Install.cmd`. Setup downloads and verifies the official Veyra NVIDIA package and creates a separate installation.
3. On the Xbox, enable Remote Play and set the display to 1440p or 4K. In Veyra open **Xbox**, pick **1440p**, connect. **Ctrl+Alt+Shift+S** shows the decoded resolution and bitrate.

Start with hardware decoding. For a 30 fps game streamed at 60, pick the **60→30 (Adaptive Dedup)** cadence before frame generation, or import a preset from the `presets` folder.

## Face swap

<div align="center">
<img src="docs/images/2.4.0/face-swap-panel.png" alt="The face swap panel in three states: models not installed with a Download button, searching for the target with the best match, and swapping with the match" width="100%">
<br><sub>The panel: one-click model download, searching, swapping</sub>
</div>

1. In the Beauty layer, turn on **Targeted face swap** and click **Download** on the status line (about 742 MB, every file checked by size and SHA-256). The models come under their publishers' own licences; **details** opens [the model list](licenses/face-swap-models.md). Models already in `runtime_local/models` are used instead.
2. **Replace**: pick who to replace. A built-in target ships with the player; **New target from photos…** builds one from screenshots of any character.
3. **With**: pick the face to put on, or **Add face from photo…**. Each photo is checked, and the status line says which were used and why others were skipped.
4. Play. The status line says what the swap is doing: searching (best match), swapping (match) or why not.

| Feature | What it means while playing |
| --- | --- |
| **Only the target** | A face is swapped only on positive identity evidence; look-alikes and cuts onto another person in the same spot stay untouched. |
| **Real time on the GPU** | Alignment, the swap network (ONNX Runtime DirectML), relighting and the paste all stay on the GPU. In the live preview the network runs on its own queue and never holds up a frame. |
| **Every angle and light** | The swap follows head turns, camera moves, scale and roll, and is relit to the scene, so it holds across time of day and lighting changes. |
| **Hair, glasses, masks, hands** | Occlusion and face-parsing models keep the game's hair, bangs, glasses, eye-hole masks, hats and hands in front of the face. |
| **Head shape** | The replacement face's jaw, chin and cheek outline replaces the character's, scaled to the character's face. A slider sets the strength. |

| Setting | What it does |
| --- | --- |
| **Swap strength** | Blend of the swapped face. |
| **Pose tolerance** | How far the face can turn before the swap fades out. |
| **Head shape** | 0 off, 100% the replacement face's measured jaw and cheek outline (default 115%, up to 200%). |
| **Identity match** | Only for older faces that carry their own target data: similarity needed to lock. |

## Video enhancement

<table align="center"><tr>
<td align="center" width="50%"><img src="docs/images/2.2.2/vfg-high-2x-before-after.png" alt="Frame generation before and after" width="100%"><br><sub>Frame generation, before and after</sub></td>
<td align="center" width="50%"><img src="docs/images/2.1.3/sr-comparison.png" alt="Super resolution comparison" width="100%"><br><sub>Super resolution</sub></td>
</tr></table>

| Feature | What it means while playing |
| --- | --- |
| **Frame generation** | NVIDIA frame generation turns a 30 or 60 fps stream into 60–240 fps output. |
| **Example presets** | A 60/90/120/240 fps ladder, a 240 fps HDR-input variant and a 240 fps Ultra with denoise, DLSS and super resolution. |
| **VRAM protection** | Optional fullscreen protection follows the Windows GPU budget and keeps the stream running when you return to a window. |

## Xbox Remote Play

| Feature | What it means while playing |
| --- | --- |
| **Auto, 1080p and 1440p** | Choose the stream resolution; Veyra shows what the console actually delivers. |
| **Native-size software decoding** | Software decoding keeps the decoded resolution, including 1440p. |
| **Independent controller forwarding** | Controller forwarding is a separate choice from the decoder. |
| **Clean disconnect and reconnect** | Recoverable network or service drops retry automatically without stalling playback. |
| **Sessions past four hours** | The streaming token is renewed before it expires. |
| **Stream health in the log** | Frame rate, bitrate, drops and decode time logged once a minute. |
The official 2.2.5 package already ships the current NVIDIA DLSS Super Resolution runtime (310.9.16). At native 1440p on a 1440p display you can leave Super Resolution off. The console sets the stream codec and bitrate; one live Series X test delivered H.264 at 2560×1440 and about 59.5 decoded fps.

## More

- [Setup guide](scripts/xbox-portable/README.md): installer options, copying settings from another Veyra folder, and update behaviour.
- [Upstream Veyra](https://github.com/Likely7/Veyra-NRVideo) and its [original documentation](README_UPSTREAM.md): the full feature list and the PlayStation builds.
- License: this project follows the [project license](LICENSE).
