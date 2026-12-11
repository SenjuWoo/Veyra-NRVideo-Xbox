# Face swap models

Veyra does not ship the face swap models. They are downloaded only when you
click **Download** in the face swap's status line (Beauty layer → Targeted face
swap), straight from their publisher, into the `models` folder of Veyra's user
data. Each file is checked against the size and SHA-256 below before it is used;
a file that does not match is downloaded again.

The models are published by the FaceFusion project and by the research groups
behind each network under their own licences. Most of them are for research or
non-commercial use only. Read the licence published with each model before you
use it, and use the swap only with faces you have the right to use.

| File | Purpose | Size (bytes) | SHA-256 | Source |
| --- | --- | --- | --- | --- |
| `hyperswap_1a_256.onnx` | face swap network | 402742682 | `c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add` | FaceFusion assets, release `models-3.3.0` |
| `arcface_w600k_r50.onnx` | face recognition (who is replaced, identity of the face put on) | 174388474 | `f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1` | FaceFusion assets, release `models-3.0.0` |
| `xseg_3.onnx` | occlusion mask (hair, glasses, hands in front of the face) | 70327709 | `48ccd7e8541e159a5a754ec9e62df2f12065f7df8f9af842c1750342c6533559` | FaceFusion assets, release `models-3.2.0` |
| `bisenet_resnet_34.onnx` | face parsing (face regions, head shape) | 93632546 | `4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96` | FaceFusion assets, release `models-3.0.0` |

Download addresses, tried in this order:

- `https://github.com/facefusion/facefusion-assets/releases/download/<release>/<file>`
- `https://huggingface.co/facefusion/<release>/resolve/main/<file>` (the publisher's mirror)

Models you already have are used instead of a download when Veyra finds them:
any of `hyperswap_1a_256.onnx` (or `1b` / `1c`), `inswapper_128.onnx`,
`simswap_256.onnx` or `uniface_256.onnx` as the swap network; `face_recognition_w600k_r50.onnx`,
`arcface_w600k_r50.onnx`, `w600k_r50.onnx`, `face_recognition_w600k_mbf.onnx` or `w600k_mbf.onnx` as the recogniser; `xseg_3.onnx`,
`xseg_2.onnx` or `xseg_1.onnx`; `bisenet_resnet_34.onnx` or
`bisenet_resnet_18.onnx`. The folder named by the `VEYRA_FACE_SWAP_MODELS`
environment variable is searched first and is also where a download goes.

The face detector (`face_detection_yunet_2023mar.onnx`, OpenCV Zoo, MIT) and the
face landmark model (`face_landmark.tflite`, MediaPipe, Apache-2.0) ship with
Veyra; see `THIRD_PARTY_NOTICES.md`.
