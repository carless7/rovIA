# Model card: rovIA terrain network

## What it is

- **Task:** give each pixel of a grey photo from a rover's navigation camera one of four classes (soil, bedrock, sand, big rock), and say which pixels are not ground to drive on (sky, the rover itself, or farther than 30 m).
- **Network:** U-Net with a MobileNetV3-large encoder that starts from ImageNet weights. 3,668,197 parameters. It works at 256 × 256 pixels.
- **Training:** cross-entropy plus Dice, AdamW, 12 epochs, 24 minutes on a laptop RTX 3050 with 4 GB.
- **File:** `web/public/model/rovia.onnx`, 4.3 MB, weights in 8 bits. Input 1 × 1 × 512 × 512, grey between 0 and 1. Output 1 × 5 × 512 × 512. The details are in the [contract](contract.md).
- **Version:** 2026-12-24. Run `e3_mobilenet_dice`.

## What it is for

Learning and showing how terrain segmentation can help to choose a route. **It is not for driving a rover**, or for any decision about safety.

## Data

[AI4Mars 0.6](https://zenodo.org/records/15995036), CC BY 4.0.

| Set | Photos | Rover | Labels |
|---|---|---|---|
| Training | 13,500 | Curiosity | volunteers |
| Validation | 2,070 | Curiosity, other places | volunteers |
| Test | 322 | Curiosity | experts, only the pixels where they agree |
| Test on other rovers | 204 | Spirit and Opportunity | experts, only the pixels where they agree |

We left out 494 photos taken at the same stops as the test, or practically at the same place. Half of the training pixels are bedrock, and only 0.9% are big rock.

## Results

Overlap (IoU) with the labels. In brackets, 95% intervals from a bootstrap over rover stops. They cover the choice of photos, not the luck of the training: three seeds of this recipe give between 0.803 and 0.814 on validation, and between 0.660 and 0.676 on the Curiosity test.

| | Validation | Test: Curiosity | Test: Spirit and Opportunity |
|---|---|---|---|
| Soil | 0.92 | 0.92 [0.87, 0.95] | 0.79 [0.71, 0.87] |
| Bedrock | 0.93 | 0.82 [0.77, 0.86] | 0.68 [0.55, 0.79] |
| Sand | 0.87 | 0.86 [0.77, 0.91] | 0.84 [0.74, 0.90] |
| Big rock | 0.52 | 0.11 [0.03, 0.29] | 0.40 [0.26, 0.48] |
| **Mean** | **0.808** [0.77, 0.85] | **0.676** [0.64, 0.73] | **0.680** [0.62, 0.73] |
| Pixels right | 95.5% | 92.7% | 87.3% |
| Calibration error | 0.019 | 0.052 | 0.081 |

These numbers are of the original network in 32 bits. Saved in other formats:

| Format | Size | Test mIoU | Time on a processor, 4 threads |
|---|---|---|---|
| 32 bits | 15.1 MB | 0.676 | 21 ms |
| **Weights in 8 bits (published)** | 4.3 MB | 0.672 | 27 ms |
| Everything in 8 bits | 4.1 MB | 0.084 | 27 ms |

In the browser, one photo takes between 0.1 and 0.2 s on the same laptop.

## Where not to trust it

- **Big rocks.** It misses most of the small ones, and takes cliffs and walls of bedrock for big rocks. In validation, a third of the pixels of big rock are taken for bedrock, which is the dangerous side to be wrong on.
- **Sand between slabs**, and very smooth soil, which it takes for sand.
- **Confident mistakes.** The worst photo of the test has 2% of the pixels right and 99.7% confidence. On rovers that it has not seen, it is more sure than it should be.
- **Doubtful labels.** Volunteers gave opposite labels to two photos of almost the same ground. The network cannot be better than that.
- **Other images.** It always answers, also for photos that are not of Mars.

## Licences

Our code is MIT. The labels are CC BY 4.0, and the images are from NASA/JPL-Caltech. The encoder starts from the ImageNet weights of torchvision.
