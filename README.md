# Veyra for Xbox Remote Play

An Xbox-focused fork of Veyra for Windows 11 and NVIDIA GPUs. It adds a 1440p Remote Play option, keeps sessions alive past the four-hour token limit, fixes Xbox session teardown and controller forwarding, and retains Veyra’s NVIDIA frame generation and video enhancement. The current patch (2.3.0) is built on official Veyra 2.2.5.

> [!WARNING]
> **Download security alert.** `veyra-nrv[.]com` impersonates Veyra, and users report a trojanized launcher from that site. Download this patch only from this repository's [Releases](https://github.com/SenjuWoo/Veyra-NRVideo-Xbox/releases), and the official Veyra builds only from [Likely7/Veyra-NRVideo Releases](https://github.com/Likely7/Veyra-NRVideo/releases). Compare the file's SHA-256 with `SHA256SUMS.txt` from the same release before running anything. Setup verifies the official package against a pinned hash.

**[Download the latest stable Xbox/NVIDIA patch](https://github.com/SenjuWoo/Veyra-NRVideo-Xbox/releases/latest)** · [Upstream pull request #274](https://github.com/Likely7/Veyra-NRVideo/pull/274)

## What this fork adds

| Improvement | What it means while playing |
| --- | --- |
| **Auto, 1080p, and 1440p** | Set the stream resolution in the Xbox dialog. Veyra displays the resolution the console delivers. |
| **Native-size software decoding** | If you switch to software decoding, Veyra preserves the decoded resolution, including 1440p. |
| **Independent controller forwarding** | Choose whether Veyra forwards controller input separately from your decoder choice. |
| **Fixed disconnect and reconnect** | Ending a stream clears the previous session from the Xbox dialog so you can connect again. |
| **Responsive automatic reconnect** | Retries after recoverable network or service interruptions without blocking the playback loop. |
| **Sessions longer than four hours** | Renews the Xbox streaming token before it expires, so the console keeps receiving the session keepalive. |
| **Stream health in the log** | Records the delivered frame rate, bitrate, drops and decode time once a minute. |
| **Example presets** | Six presets: a 60/90/120/240 fps ladder, a 240 fps HDR-input variant, and a 240 fps Ultra (denoise + DLSS + super resolution). |
| **VRAM protection** | Optional fullscreen protection follows the current Windows GPU budget and keeps the stream active when returning to a window. |
| **Targeted face swap (beta)** | Replaces one chosen character's face with another face in real time on the GPU. It follows head turns, camera moves, lighting and time of day, keeps hair, glasses, masks and hands in front of the face, and learns new looks of the character (haircut, weight, glasses) while you play. |

The official 2.2.5 package already ships the current NVIDIA DLSS Super Resolution runtime (310.9.16). At native 1440p on a 1440p display, you can leave Super Resolution off. Enable frame generation for smoother motion, or leave it off when you want the shortest processing path. The console determines the stream codec and bitrate. One live Series X test delivered H.264 at 2560×1440 and about 59.5 decoded fps. Individual games can render at a lower frame rate.

## Targeted face swap (beta)

The swap replaces only the character you enroll; every other face stays untouched. It runs inside the Beauty layer.

1. Place the models in `runtime_local/models` (they are not part of the package): one swapper (`hyperswap_1a_256.onnx`, `inswapper_128.onnx`, `simswap_256.onnx` or `uniface_256.onnx`), the recognizer `face_recognition_w600k_r50.onnx`, and optionally the occlusion models `xseg_3.onnx` and `bisenet_resnet_34.onnx`, which keep hair, glasses, masks and hands in front of the face.
2. In the Beauty layer, build a pack: a target folder with screenshots of the character to replace, a source folder with photos of the replacement face, and a pack name.
3. Pick the pack (this turns the swap on) and adjust the identity match if the character does not lock. The status line shows the live identity score.

While the character stays locked through a look change, the swap learns that look and saves it with the pack as `learned-looks.bin`. Delete that file to forget the learned looks, or set the environment variable `VEYRA_FACE_SWAP_LEARN=0` to turn learning off (stored looks are then ignored too).

The swap also carries the replacement face's head shape: its jaw, chin and cheek outline replace the character's, measured by the face parser (`bisenet_resnet_34.onnx`) and scaled to the character's face, so a heavier or thinner character keeps the new proportions. The **Head shape** slider sets how strongly (0 off, 100% the measured outline, default 115%, up to 200%); lower it if a donor face looks too warped, raise it if the character's jaw still shows through. The environment variable `VEYRA_FACE_SWAP_SHAPE` (0 to 2) overrides the slider on every layer. In the live preview the swap network runs on its own GPU queue and never holds up a frame; exports and stills render the swap in the same frame.

## Get started

1. Open [Releases](https://github.com/SenjuWoo/Veyra-NRVideo-Xbox/releases), download the patch ZIP under **Assets**, and extract it.
2. Double-click `Install.cmd`. Setup downloads and verifies the official Veyra NVIDIA package, then creates a separate installation and opens Veyra.
3. Enable Remote Play on your Xbox Series X|S and set its display resolution to 1440p or 4K UHD. In Veyra, open **Xbox**, select **1440p**, and connect. Press **Ctrl+Alt+Shift+S** to check the decoded resolution and bitrate. [Xbox Remote Play resolution requirements](https://news.xbox.com/en-us/2026/09/09/xbox-insiders-october-2026-console-features-3/)

Start with hardware decoding. If a game renders 30 fps and the stream repeats each frame at 60 fps, choose the **60→30 (Adaptive Dedup)** cadence before enabling interpolation, or import one of the presets from the `presets` folder. For a true 60 fps game, use the stream cadence.

See the [setup guide](scripts/xbox-portable/README.md) for installer options. See [upstream Veyra](https://github.com/Likely7/Veyra-NRVideo) and its [original documentation](README_UPSTREAM.md) for the full feature list and PlayStation builds. This fork follows the [project license](LICENSE).
