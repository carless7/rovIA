# Contract between the model and the web app

The training code and the web app only share the files described here. Either side can change freely as long as
this contract holds. All paths are relative to `web/public/`.

## Classes

| Value | Meaning | Colour |
|---|---|---|
| 0 | soil | `#00A888` |
| 1 | bedrock | `#3D6FE0` |
| 2 | sand | `#E9A100` |
| 3 | big rock | `#A3195B` |
| 4 | out of range: sky, the rover itself, or ground further than 30 m | none, dimmed |
| 255 | no label (only in human labels) | none |

## `model/model.json`

```json
{
  "version": "string",
  "file": "rovia.onnx",
  "bytes": 0,
  "input": { "name": "image", "shape": [1, 1, 512, 512], "type": "float32", "range": [0, 1] },
  "output": { "name": "logits", "shape": [1, 5, 512, 512], "type": "float32" },
  "camera": { "height_m": 2.0, "fov_deg": 45.0 },
  "trained": true
}
```

- The input is a grey image, `byte / 255`. Normalisation is inside the model.
- Channels 0 to 3 are logits for the terrain classes: apply softmax over these four only.
- Channel 4 is one logit for "out of range": apply sigmoid. If it is above 0.5 the pixel is class 4 and its
  confidence is that sigmoid. Otherwise the class is the argmax of channels 0 to 3 and the confidence is its softmax.
- `trained: false` means the weights are random and the app must say so.

## `gallery/gallery.json`

```json
{
  "size": 512,
  "items": [
    {
      "id": "msl-001",
      "rover": "Curiosity",
      "source": "original AI4Mars file name",
      "split": "test",
      "kind": "success",
      "horizon": 100.5,
      "title": { "en": "", "ca": "" },
      "note": { "en": "", "ca": "" },
      "image": "msl-001/image.jpg",
      "thumb": "msl-001/thumb.jpg",
      "input": "msl-001/input.png",
      "prediction": "msl-001/prediction.png",
      "confidence": "msl-001/confidence.png",
      "label": "msl-001/label.png",
      "scores": { "accuracy": 0.0, "miou": 0.0 }
    }
  ]
}
```

- `image` (768 px) and `thumb` (160 px) are for display, with the contrast stretched. The other files are 8-bit grey PNG of `size` x `size`.
- `prediction` and `label` hold class values as raw bytes, `confidence` holds `round(confidence * 255)`.
- `kind` is `success`, `failure` or `other_rover`.
- `horizon` is the row computed by `estimate_horizon` on `prediction`.
- `label` only holds 0 to 3 and 255. `label`, `thumb` and `scores` can be missing.

## `results.json`

```json
{
  "final": true,
  "test_images": 322,
  "models": [
    {
      "id": "string",
      "name": { "en": "", "ca": "" },
      "val_miou": 0.0,
      "test_miou": null,
      "iou": { "soil": 0.0, "bedrock": 0.0, "sand": 0.0, "big_rock": 0.0 },
      "parameters": 0,
      "selected": false
    }
  ],
  "deployment": [
    { "variant": { "en": "", "ca": "" }, "megabytes": 0.0, "test_miou": 0.0, "cpu_ms": 0.0 }
  ]
}
```

`iou` and `test_miou` are measured on the photos labelled by at least one expert (`msl_min1`), and `val_miou` on
validation. For a model that was never scored on the test, `test_miou` is null and `iou` is on validation. `parameters` is null
for the baselines that are not networks.

`final: false` means the numbers are placeholders and the app must not show them as results.

## Planner

`src/rovia/planner.py` is the reference. The web app ports it to TypeScript and both are tested against
`tests/fixtures/planner/*.json`. Masks there are run-length encoded, row by row: `[value, count, value, count, ...]`.
Route costs must match within 1e-6. Two routes with the same cost are both correct.
