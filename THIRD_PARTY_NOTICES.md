# Third-party notices

The root [MIT license](LICENSE) covers original C²Style contributions. It does
not relicense inherited code, external dependencies, pretrained models or images.
Original in-file attribution is retained.

## Included code and notices

| Component | Inherited use | License notice |
|---|---|---|
| [StyleID](https://github.com/jiwoogit/StyleID) | Attention injection and query-preservation workflow | [MIT](licenses/StyleID-MIT.txt) |
| [CompVis latent diffusion](https://github.com/CompVis/latent-diffusion) | `ldm/` diffusion backbone | [MIT](licenses/Latent-Diffusion-MIT.txt) |
| [DIFT](https://github.com/Tsingularity/dift) | Diffusion feature-extractor lineage in `FFM/ffm_sd.py` | [MIT](licenses/DIFT-MIT.txt) |
| [x-transformers](https://github.com/lucidrains/x-transformers) | Transformer utility lineage in `ldm/modules/x_transformer.py` | [MIT](licenses/X-Transformers-MIT.txt) |
| [OpenAI guided diffusion](https://github.com/openai/guided-diffusion) | Diffusion-module implementation lineage | [MIT](licenses/OpenAI-Guided-Diffusion-MIT.txt) |

The StyleID notice is preserved from the existing source package. The other
notices were copied from the linked upstream projects on 2026-12-25 and retain
their original copyright holders. These records describe inherited code families;
they do not claim an exact upstream commit for the modified local implementation.

## CoCoDiff permission status

The runner and correspondence pipeline inherit code from the existing CoCoDiff
workspace. The [upstream repository](https://github.com/ieen0/CoCoDiff) was checked
on 2026-12-25. No project-level license was present in the local source snapshot;
the upstream `main/LICENSE` endpoint returned HTTP 404.

Redistribution permission for CoCoDiff-derived portions therefore remains
unconfirmed. Obtain applicable permission or a verified upstream license before
publishing those portions. The C²Style MIT license does not resolve this item.

## External dependencies and weights

Diffusers, CLIP, taming-transformers and other dependencies are installed
separately and retain their respective terms. Dependency source trees are not
vendored here.

SD v1.4 weights follow their
[model card and CreativeML Open RAIL-M terms](https://huggingface.co/CompVis/stable-diffusion-v1-4).
The SD 2.1 matching model has its own
[model card and OpenRAIL++ terms](https://huggingface.co/sd2-community/stable-diffusion-2-1).
VGG19 and CLIP assets are also external. No weights or image datasets are
distributed in this source release.
