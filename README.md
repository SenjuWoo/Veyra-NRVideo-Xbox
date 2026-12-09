# Veyra Xbox NVIDIA

**Xbox Remote Play on a Windows PC with an NVIDIA RTX GPU, with 1440p streaming, NVIDIA frame generation and AI video enhancement, and a real-time GPU face swap that follows the character through every angle, light and look.**

Veyra Xbox NVIDIA is built on [Veyra](https://github.com/Likely7/Veyra-NRVideo) and installs beside the official package. The current release is **2.3.0**, built on official Veyra 2.2.5.

> [!WARNING]
> **Download security alert.** `veyra-nrv[.]com` impersonates Veyra, and users report a trojanized launcher from that site. Download this build only from this repository's [Releases](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/releases), and the official Veyra builds only from [Likely7/Veyra-NRVideo Releases](https://github.com/Likely7/Veyra-NRVideo/releases). Compare the file's SHA-256 with `SHA256SUMS.txt` from the same release before running anything. Setup verifies the official package against a pinned hash.

**[Download the latest release](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/releases/latest)** · [Changelog](CHANGELOG.md) · [Setup guide](scripts/xbox-portable/README.md)

## Highlights

### Xbox Remote Play

| Feature | What it means while playing |
| --- | --- |
| **Auto, 1080p and 1440p** | Choose the stream resolution in the Xbox dialog. Veyra shows the resolution the console actually delivers. |
| **Native-size software decoding** | Software decoding keeps the decoded resolution, including 1440p. |
| **Independent controller forwarding** | Controller forwarding is a separate choice from the decoder. |
| **Clean disconnect and reconnect** | Ending a stream clears the old session. Recoverable network or service drops retry automatically without stalling playback. |
| **Sessions past four hours** | The streaming token is renewed before it expires, so the console keeps getting its keepalive. |
| **Stream health in the log** | Delivered frame rate, bitrate, drops and decode time are logged once a minute. |

### Video enhancement on NVIDIA

| Feature | What it means while playing |
| --- | --- |
| **Frame generation** | NVIDIA frame generation turns a 30 or 60 fps stream into 60–240 fps output. |
| **Example presets** | Six presets: a 60/90/120/240 fps ladder, a 240 fps HDR-input variant, and a 240 fps Ultra with denoise, DLSS and super resolution. |
| **VRAM protection** | Optional fullscreen protection follows the current Windows GPU budget and keeps the stream running when you return to a window. |

### Targeted face swap (beta)

| Feature | What it means while playing |
| --- | --- |
| **One character only** | Only the enrolled character is swapped; every other face on screen is left alone. |
| **Real time on the GPU** | Alignment, the swap network (ONNX Runtime DirectML), relighting and the paste all stay on the GPU. In the live preview the network runs on its own queue and never holds up a frame. |
| **Every angle and light** | The swap follows head turns, camera moves, scale and roll, and is relit to the scene, so it holds across time of day and lighting changes. |
| **Hair, glasses, masks, hands** | Occlusion and face-parsing models keep the game's hair, bangs, glasses, eye-hole masks, hats and hands in front of the face. |
| **New looks stay locked** | Haircut, weight, glasses or makeup changes are learned while the character stays locked, and are remembered next session. |
| **Head shape** | The replacement face's jaw, chin and cheek outline replaces the character's, scaled to the character's face. A slider sets the strength. |
| **No wrong-character swaps** | If tracking hands the face to another character, the swap unlocks instead of following the wrong person. |

The official 2.2.5 package already ships the current NVIDIA DLSS Super Resolution runtime (310.9.16). At native 1440p on a 1440p display you can leave Super Resolution off. The console sets the stream codec and bitrate; one live Series X test delivered H.264 at 2560×1440 and about 59.5 decoded fps.

## Get started

1. Open [Releases](https://github.com/SenjuWoo/Veyra-Xbox-NVIDIA/releases), download the patch ZIP under **Assets**, and extract it.
2. Double-click `Install.cmd`. Setup downloads and verifies the official Veyra NVIDIA package, creates a separate installation and opens Veyra.
3. Enable Remote Play on your Xbox Series X|S and set its display resolution to 1440p or 4K UHD. In Veyra, open **Xbox**, select **1440p**, and connect. Press **Ctrl+Alt+Shift+S** to check the decoded resolution and bitrate. See [Xbox Remote Play resolution requirements](https://news.xbox.com/en-us/2026/09/09/xbox-insiders-october-2026-console-features-3/).

Start with hardware decoding. If a game renders 30 fps and the stream repeats each frame at 60 fps, choose the **60→30 (Adaptive Dedup)** cadence before enabling interpolation, or import a preset from the `presets` folder. For a true 60 fps game, use the stream cadence.

## Face swap setup

1. Put the models in `runtime_local/models`. They are not part of the package. You need:
   - one swapper: `hyperswap_1a_256.onnx`, `inswapper_128.onnx`, `simswap_256.onnx` or `uniface_256.onnx`;
   - the recognizer `face_recognition_w600k_r50.onnx`;
   - optionally the occlusion models `xseg_3.onnx` and `bisenet_resnet_34.onnx`. They keep hair, glasses, masks and hands in front of the face and measure the head shape.
2. In the Beauty layer, build a pack. Give it a target folder with screenshots of the character to replace, a source folder with photos of the replacement face, and a pack name.
3. Pick the pack (this turns the swap on). If the character does not lock, adjust **Identity match**; the status line shows the live identity score.

| Setting | What it does |
| --- | --- |
| **Swap strength** | Blend of the swapped face. |
| **Identity match** | Similarity needed to lock onto the character. Raise it if the wrong face locks. |
| **Pose tolerance** | How far the face can turn before the swap fades out. |
| **Head shape** | 0 is off and 100% is the replacement face's measured outline. The default is 115%, up to 200%. Lower it if a face looks too warped; raise it if the character's jaw still shows through. |

Learned looks are saved with the pack as `learned-looks.bin`. Delete the file to forget them, or set `VEYRA_FACE_SWAP_LEARN=0` to turn learning off. `VEYRA_FACE_SWAP_SHAPE` (0 to 2) overrides the head-shape slider on every layer. Exports and stills render the swap in the same frame.

## More

- [Setup guide](scripts/xbox-portable/README.md): installer options, copying settings from another Veyra folder, and update behaviour.
- [Upstream Veyra](https://github.com/Likely7/Veyra-NRVideo) and its [original documentation](README_UPSTREAM.md): the full feature list and the PlayStation builds.
- License: this project follows the [project license](LICENSE).
