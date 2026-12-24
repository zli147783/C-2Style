"""Frozen VGG measurements for completed-cycle selection."""
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image

class VGGMeasurements:
    """Multi-block normalized Gram distance and coarse spatial self-similarity."""
    def __init__(self, content, style, weights):
        from torchvision.models import vgg19
        torch.set_num_threads(2)
        # Creating the architecture must not perturb generation RNG.
        with torch.random.fork_rng(devices=[]):
            self.model = vgg19(weights=None).features[:27].eval()
        state = torch.load(weights, map_location='cpu')
        state = {k[len('features.'):]: v for k, v in state.items() if k.startswith('features.') and int(k.split('.')[1]) < 27}
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False)
        self.reference = self.extract(style)
        self.content = self.extract(content)

    @torch.no_grad()
    def extract(self, path):
        import numpy as np
        with Image.open(path) as im:
            x = torch.from_numpy(np.array(im.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS)).copy()).permute(2, 0, 1)[None].float()/255
        x = (x-torch.tensor([.485, .456, .406])[None, :, None, None])/torch.tensor([.229, .224, .225])[None, :, None, None]
        grams = []
        structure = None
        for i, layer in enumerate(self.model):
            x = layer(x)
            if i in (3, 8, 17, 26):
                f = x.flatten(2)
                grams.append((f@f.transpose(1, 2))/f.shape[-1])
            if i == 17:
                f = F.normalize(F.adaptive_avg_pool2d(x, (8, 8)).flatten(2), dim=1)
                structure = f.transpose(1, 2)@f
        return grams, structure

    def __call__(self, output):
        grams, structure = self.extract(output)
        per_block = [float((a-b).square().mean()/b.square().mean().clamp_min(1e-12))
                     for a, b in zip(grams, self.reference[0])]
        return dict(vgg_gram=sum(per_block)/len(per_block), vgg_gram_blocks=per_block,
                    spatial_self_similarity=float((structure-self.content[1]).square().mean()))
