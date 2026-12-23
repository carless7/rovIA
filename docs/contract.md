# Contract between the model and the web app

The training code and the web app only share the files described here. Either side can change freely as long as
this contract holds. All paths are relative to `web/public/`.

## Classes

| Value | Meaning | Colour |
|---|---|---|
| 0 | soil | `#C98B5E` |
| 1 | bedrock | `#7FA7C9` |
| 2 | sand | `#F2C14E` |
| 3 | big rock | `#D1495B` |
| 4 | out of range: sky, the rover itself, or ground further than 30 m | none, dimmed |
| 255 | no label (only in human labels) | none |

## `model/model.json`

```json
{
  "version": "string",
  "file": "martia.onnx",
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
      "input": "msl-001/input.png",
      "prediction": "msl-001/prediction.png",
      "confidence": "msl-001/confidence.png",
      "label": "msl-001/label.png",
      "scores": { "accuracy": 0.0, "miou": 0.0 }
    }
  ]
}
```

- `image` is for display and may be larger than `size`. The other files are 8-bit grey PNG of `size` x `size`.
- `prediction` and `label` hold class values as raw bytes, `confidence` holds `round(confidence * 255)`.
- `kind` is `success`, `failure` or `other_rover`.
- `horizon` is the row computed by `estimate_horizon` on `prediction`.
- `label` and `scores` can be missing.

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
    { "variant": "float32", "megabytes": 0.0, "test_miou": 0.0, "cpu_ms": 0.0 }
  ]
}
```

`final: false` means the numbers are placeholders and the app must not show them as results.

## Planner

`src/martia/planner.py` is the reference. The web app ports it to TypeScript and both are tested against
`tests/fixtures/planner/*.json`. Masks there are run-length encoded, row by row: `[value, count, value, count, ...]`.
Route costs must match within 1e-6. Two routes with the same cost are both correct.
