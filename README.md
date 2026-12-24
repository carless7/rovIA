# rovIA

**Where can a Mars rover go?** A neural network colours the ground in real photos taken by NASA rovers, you choose a destination, and a planner finds a way there that avoids sand and big rocks. Everything runs in the browser, without a server.

**Try it: [rovia.carles.sh](https://rovia.carles.sh)**

![The page: the network colours the ground of a photo, and a small rover drives the route around the sand and the rocks](docs/demo.gif)

To run it on your computer:

```sh
cd web
npm install
npm run dev
```

> The routes are an illustration drawn on a photo, with approximate geometry. This is not real rover navigation, and it is not affiliated with NASA.

## Results

The network learned from photos of Curiosity labelled by volunteers. The final exam was on photos labelled by experts, opened only once, after the model had been [chosen and written down](results/selection.json) with validation photos.

mIoU is the overlap between the network and the labels, as a mean of four classes: 0 is none and 1 is perfect. In brackets, 95% intervals.

| Model | Validation | Test: Curiosity | Test: Spirit and Opportunity | Parameters |
|---|---|---|---|---|
| Always the most common class | 0.125 | 0.077 | 0.058 | – |
| Random forest on brightness and texture | 0.387 | 0.410 | 0.288 | – |
| U-Net of our own, from scratch | 0.708 | 0.654 | 0.611 | 3.7 M |
| U-Net with ResNet-18 | 0.806 | 0.663 | 0.664 | 12.7 M |
| SegFormer-B0 | 0.804 | 0.671 | 0.758 | 3.7 M |
| **U-Net with MobileNetV3 (chosen)** | **0.808** [0.77, 0.85] | **0.676** [0.64, 0.73] | **0.680** [0.62, 0.73] | 3.7 M |

![Four photos, what the network sees and what the experts say](docs/figures/examples.png)

The last column is there on purpose: the experts mark the sand between the slabs, and the network misses all of it with 99.7% confidence.

### What we found

**Photos of the Earth help to read Mars.** Starting from ImageNet weights takes the same network from 0.70 to 0.81. After that, almost nothing mattered: a network three times larger, a transformer, 512 pixels, a weighted loss and a search of the settings all ended in a tie.

![Every model on validation, with intervals](docs/figures/models.png)

**Big rocks are the weak point.** They are 0.2% of the Curiosity test, and their overlap is 0.11. Five photos of cliffs hold 72% of the false alarms: the network says big rock and the experts say bedrock. It also misses most rocks smaller than 1,600 pixels. Without this class, the mean is 0.91 in validation and 0.86 in the test.

![Overlap of each class on validation and on the tests](docs/figures/by_class.png)

**It works on rovers that it never saw.** Spirit and Opportunity have other cameras and landed in other places. The mean overlap does not fall, although bedrock and soil do get worse. SegFormer looks better here (0.758), but with 204 photos the difference is not clear: its interval goes from -0.02 to 0.13.

**Its doubts are useful, but not enough.** If a person reviewed the 8% of the Curiosity pixels where the network is least sure, the errors in the rest would go from 7.3% to 4.6%. Some mistakes come with full confidence, and doubts do not warn about them.

**The routes cut the danger by more than half, and most of them are still not clean.** We planned 1,216 trips on the Curiosity test. In 54, the straight line crossed sand or rock although a clean way existed. There, the part of the way in danger goes from 26% to 11%, but only 26% [12, 42] of the routes are completely clean.

![Danger on the way, in a straight line and with the planned route](docs/figures/routes.png)

### Two traps

**The test shares places with the training data.** Of the 322 test photos of Curiosity, 171 were taken at a stop that also has training photos. We took 494 photos out of the training: the 466 from those stops and 28 more from practically the same place. Then we trained once more with them inside: the exposed test photos went up by 0.008 and the rest did not change. That is a small effect, and less than what changes from repeating the training with another seed (up to 0.02), so we cannot tell it from luck.

**Our first measure of the routes was wrong.** It counted a trip as failed when the network drew the rover's body a little too large, and it did not say when no clean way existed. We saw it after opening the test. We corrected the measure looking only at validation photos, without changing the model or the planner. The first numbers are still in [results/test.json](results/test.json), and the corrected ones in [results/routes.json](results/routes.json).

## How it works

1. **Terrain.** A U-Net with a MobileNetV3 encoder gives each pixel a class (soil, bedrock, sand or big rock) and a confidence, and says which parts are not ground: sky, the rover itself, or anything beyond 30 m.
2. **Cost.** Soil is cheap, sand costs eight times more, and big rocks are forbidden, with a margin. Doubtful ground costs more. We chose these costs, and the page lets you change them.
3. **Route.** A* finds the cheapest way on a grid, counting metres on the ground instead of pixels.
4. **In the browser.** The network is an ONNX file of 4.3 MB, with the weights in 8 bits. It takes about 0.1 to 0.2 s on a laptop processor, and 99.9% of the pixels are the same as in Python.

More detail in the [model card](docs/model-card.md). The plan of the project, in Catalan, is in [docs/PLA.md](docs/PLA.md).

## Reproduce it

You need [uv](https://docs.astral.sh/uv/), about 12 GB of disk and, for training, a graphics card. Each training took about 24 minutes on a laptop RTX 3050 with 4 GB.

```sh
uv sync --extra export --extra experiments
uv run python scripts/download_ai4mars.py labels masks test mer images  # about 6 GB
uv run python scripts/build_cache.py  # shrinks the photos once
uv run python scripts/make_split.py  # checks the split in splits/
uv run python scripts/run_queue.py scripts/queue.txt --stop-at 2030-01-01T00:00
uv run python scripts/compare.py  # scores every model on validation
uv run pytest
```

| Folder | Contents |
|---|---|
| `src/rovia/` | Data, models, training, metrics and planner |
| `scripts/` | One script per step, with its usage at the top |
| `results/` | The numbers of every experiment, also of those that did not work |
| `splits/` | Which photo is for training, validation or test |
| `web/` | The page, in TypeScript |

## Data and licence

- Labels and photos: [AI4Mars](https://zenodo.org/records/15995036), CC BY 4.0. Swan et al. (2021), *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops. The dataset is not in this repository, except for the 12 photos of the page.
- Images: NASA/JPL-Caltech.
- Code: [MIT](LICENSE).

A Deep Learning course project.
