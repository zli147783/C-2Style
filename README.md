<h1 align="center">C²Style</h1>

<p align="center">
  <strong>When Local Matches Conflict: Rethinking Feature Reuse in Diffusion Style Transfer</strong>
</p>

<p align="center">
  <a href="#gallery">Gallery</a> ·
  <a href="#comparison">Comparison</a> ·
  <a href="#method">Method</a> ·
  <a href="#quick-start">Usage</a>
</p>

## Gallery

<p align="center">
  <a href="Fig/p.pdf"><img src="Fig/readme/portraits.jpg" width="50%" alt="Five portrait photographs rendered in four painting and drawing styles"></a>
  <a href="Fig/pp.pdf"><img src="Fig/readme/scenes.jpg" width="47%" alt="Eight outdoor scenes rendered with six style references"></a>
</p>

<p align="center">
  <em>Rows share a subject. Columns share a style. Select either grid to open the original PDF.</em>
</p>

## Comparison

<p align="center">
  <a href="Fig/readme/comparison.jpg"><img src="Fig/readme/comparison.jpg" width="100%" alt="Four examples from the paper comparing C²Style with StyleGallery, StyleID, CoCoDiff, Attention Distillation, StyleSSP, AdaIN and InST"></a>
</p>

<p align="center">
  <em>The third column shows C²Style. The next seven show competing methods. Select the figure to enlarge it.</em>
</p>

<details>
<summary><strong>Quantitative results on 900 image pairs</strong></summary>

Table 1 in the paper pairs 30 COCO images with 30 WikiArt references. Lower values are better for all four metrics.

| Method | FID ↓ | LPIPS ↓ | ArtFID ↓ | CFSD ↓ |
|:--|--:|--:|--:|--:|
| StyleSSP | 27.142 | 0.623 | 45.674 | 0.732 |
| StyleID | 22.376 | 0.512 | 35.345 | 0.635 |
| StyleGallery | 20.721 | 0.504 | 32.668 | 0.774 |
| CoCoDiff | 19.853 | 0.570 | 32.739 | 0.651 |
| Attention Distillation | 21.393 | 0.541 | 34.508 | 0.701 |
| AdaIN | 25.057 | 0.612 | 42.004 | 0.714 |
| InST | 29.112 | 0.665 | 50.136 | 0.839 |
| **C²Style** | **18.189** | **0.497** | **28.726** | **0.628** |

For InST, we use the released `modern` embedding for all 900 pairs.

> **Reproduction note**  
> The paper reports a positional penalty of 1.0 for matching. The current [inference script](inference.py) uses `lambda_pos = 0.05` for matching and `spatial_lambda = 1.0` for a separate latent constraint in smooth regions along the image border.

</details>

## Method

**C²Style** is a training-free method for diffusion style transfer. When dissimilar regions borrow the same brushstrokes, their boundaries can blur. **Calibrated and Consistent Matching (CCM)** controls which regions share a feature and where that feature can reappear in later rounds.

<p align="center">
  <a href="Fig/p2.pdf"><img src="Fig/readme/framework.png" width="100%" alt="C²Style pipeline from reverse transfer and shared feature extraction through matching, style injection and denoising"></a>
</p>

- **Conflict-Aware Matching (CAM)** lowers the scores of reference features that match many locations well. It also penalizes dissimilar content regions for choosing the same feature.
- **Position-Consistent Matching (PCM)** favors matches close to where each reference feature was used in the previous round.

The selected match determines which feature to inject. Its original cosine similarity determines the injection strength.

<details>
<summary><strong>Implementation and default settings</strong></summary>

Use [inference.py](inference.py) for the full pipeline. It loads [CAM](c2style/cam.py) and [PCM](c2style/pcm.py) from the local `c2style/` package, then calls [outer_transfer.py](outer_transfer.py) to carry matches between rounds. The lower-level [run.py](run.py) uses different defaults.

| Component | Implementation | Settings in `inference.py` |
|:--|:--|:--|
| CAM | [Candidate refinement](FFM/reuse_matching.py) | 10 neighbors, 8 candidates, reuse penalty 0.05 |
| PCM | [Position cost](FFM/matching.py) | `lambda_pos = 0.05` |
| Latent consistency | [Spatial constraint](c2style/spatial_position_loss.py) | `spatial_lambda = 1.0` |
| Generation | [Sampling and injection](run.py) | Seed 22, 50 DDIM steps, cosine thresholds 0.40 and 0.55 |

</details>

## Quick start

### 1. Set up the environment

Use Linux with an NVIDIA GPU, Conda and Git. Run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate c2style
```

The [environment file](environment.yml) pins Python 3.10, PyTorch 1.13.1 and CUDA 11.7. It also installs the packages in [requirements.txt](requirements.txt).

### 2. Prepare the weights

Download the weights separately. Use the paths below or pass your own paths with the corresponding flags.

| Model | Default location | Flag |
|:--|:--|:--|
| [SD 1.4](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/tree/main) · generation | `models/ldm/stable-diffusion-v1/model.ckpt` | `--ckpt` |
| [SD 2.1](https://huggingface.co/sd2-community/stable-diffusion-2-1/tree/main) · DIFT features | `models/sd2_1/` | `--model-id` |
| [VGG19](https://download.pytorch.org/models/vgg19-dcbb9e9d.pth) · adaptive selection | `models/metrics/vgg19-dcbb9e9d.pth` | `--vgg-weights` |

Save `sd-v1-4.ckpt` as `model.ckpt` next to the supplied `v1-inference.yaml`. For SD 2.1, use the full Diffusers directory containing `model_index.json`, or pass `--model-id sd2-community/stable-diffusion-2-1`.

The text encoder loads [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) on first use unless it is already cached.

### 3. Stylize the sailboat

The [examples directory](examples/) includes two pairs from the gallery. Start with the sailboat and *The Starry Night*.

```bash
python inference.py \
  --content examples/sailboat.jpg \
  --style examples/starry-night.jpg \
  --output-dir outputs/sailboat
```

Open **`outputs/sailboat/final.png`** to see the selected image. The default `v4` policy evaluates up to four rounds and may select an earlier image if later rounds distort the scene. Use `--rounds` to change the limit.

- To **use your own images**, replace the two input paths. The script takes a square center crop of each image and resizes it to 512 × 512.
- Choose a **new output directory** for every run. The script stops if the directory already exists.
- Append **`--dry-run`** to print the settings without reading images or loading weights. This works without a GPU.

<details>
<summary><strong>Try the portrait in one round without VGG19</strong></summary>

```bash
python inference.py \
  --content examples/portrait.jpg \
  --style examples/sketch.jpg \
  --output-dir outputs/portrait \
  --selection-policy fixed \
  --rounds 1
```

The `fixed` policy runs exactly the requested number of rounds and saves the last image. A single round has no previous matches for PCM to use. Choose at least two rounds to see its effect.

</details>

<details>
<summary><strong>Inspect each round and the selection decision</strong></summary>

| File inside the output directory | Contents |
|:--|:--|
| `final.png` | Selected stylization |
| `cycles/cycle_01.png`, `cycle_02.png`, … | Every completed round in order |
| `generation.json` | Settings, inputs, model paths, selected round and path to the detailed report |
| `work/<experiment>/<pair>/report.json` | Per-round measurements and, for `v4`, the stopping reason |

The [adaptive policy](configs/quality_v4.json) requires at least two rounds. It accepts a lower VGG Gram distance to the style reference only if changes in the content edges and spatial structure stay within the configured limits.

</details>

## Credits

C²Style builds on [CoCoDiff](https://github.com/ieen0/CoCoDiff), [StyleID](https://github.com/jiwoogit/StyleID), [DIFT](https://github.com/Tsingularity/dift) and [Latent Diffusion](https://github.com/CompVis/latent-diffusion). We thank the authors for sharing their work.

The [MIT license](LICENSE) covers original C²Style contributions. Inherited code, pretrained weights and images retain their own terms. As documented in the [third-party notices](THIRD_PARTY_NOTICES.md), permission to redistribute code derived from CoCoDiff remains unconfirmed.
