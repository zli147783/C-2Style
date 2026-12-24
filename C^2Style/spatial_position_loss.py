"""Same-coordinate latent consistency for border-connected smooth regions.

This is an explicit additional spatial loss, distinct from matching-coordinate
regularization. No segmentation model, image compositing, or model training.
"""
from collections import deque
import math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

POLICY=dict(version='smooth_border_latent_position_v1',variance_radius=8,
            variance_limit=.0025,connectivity=4,anchor='first styled full-cycle DDIM trace')


def smooth_border_mask(image_path,latent_shape=(64,64)):
    with Image.open(image_path) as im:a=np.array(im.convert('RGB'),dtype=np.float32)/255.
    x=torch.from_numpy(a).permute(2,0,1)[None]
    radius=POLICY['variance_radius'];padded=F.pad(x,(radius,)*4,mode='reflect')
    mean=F.avg_pool2d(padded,2*radius+1,stride=1)
    second=F.avg_pool2d(padded.square(),2*radius+1,stride=1)
    variance=(second-mean.square()).clamp(min=0).mean(dim=1,keepdim=True)
    confidence=(1-variance/POLICY['variance_limit']).clamp(0,1)
    confidence=F.adaptive_avg_pool2d(confidence,latent_shape)
    valid=(confidence[0,0]>.5).numpy();height,width=valid.shape
    connected=np.zeros_like(valid);queue=deque()
    for row,col in [(r,c) for r in range(height) for c in (0,width-1)]+[(r,c) for c in range(width) for r in (0,height-1)]:
        if valid[row,col] and not connected[row,col]:connected[row,col]=True;queue.append((row,col))
    while queue:
        row,col=queue.popleft()
        for nr,nc in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
            if 0<=nr<height and 0<=nc<width and valid[nr,nc] and not connected[nr,nc]:
                connected[nr,nc]=True;queue.append((nr,nc))
    mask=confidence*torch.from_numpy(connected)[None,None]
    # Feather inward: no new positive support beyond the original smooth area.
    soft=F.avg_pool2d(F.pad(mask,(1,)*4,mode='replicate'),3,stride=1)
    return torch.minimum(mask,soft)


def proximal_step(proposal,reference,mask,weight):
    """Exact minimizer of .5||z-proposal||² + .5*lambda*||sqrt(M)(z-ref)||²."""
    if not math.isfinite(weight) or weight<0:raise ValueError('Spatial lambda must be finite and nonnegative.')
    if weight==0:return proposal
    if proposal.shape!=reference.shape or mask.shape[-2:]!=proposal.shape[-2:]:
        raise ValueError('Latent/reference/mask geometry mismatch.')
    reference=reference.to(device=proposal.device,dtype=proposal.dtype)
    mask=mask.to(device=proposal.device,dtype=proposal.dtype)
    if not bool(torch.isfinite(mask).all()) or bool(((mask<0)|(mask>1)).any()):
        raise ValueError('Spatial mask must be finite and in0..1.')
    effective=weight*mask
    return proposal+(effective/(1+effective))*(reference-proposal)


def attach(runner,original_content,weight,save_dir):
    """Wrap only matched sampling. Basic transfer and first cycle pass unchanged."""
    from pathlib import Path
    save_dir=Path(save_dir);save_dir.mkdir(parents=True,exist_ok=True)
    mask=smooth_border_mask(original_content)
    Image.fromarray(np.round(mask[0,0].numpy()*255).astype('uint8')).save(save_dir/'smooth_border_mask.png')
    torch.save(dict(mask=mask,policy=POLICY,original_content=str(original_content),weight=weight),save_dir/'mask.pt')
    trace={};state={'round':None};build=runner.build_runtime;matched=runner.run_matched_transfer
    def runtime(options):
        result=build(options)
        if state['round'] is None:return result
        step=result.sampler.p_sample_ddim
        def sample(*args,**kwargs):
            proposal,prediction=step(*args,**kwargs);index=kwargs['index']
            if state['round']==0:
                trace[index]=proposal.detach().cpu().clone()
            elif weight>0:
                if index not in trace:raise RuntimeError('Missing first-cycle latent at the same DDIM index.')
                proposal=proximal_step(proposal,trace[index],mask,weight)
            return proposal,prediction
        result.sampler.p_sample_ddim=sample
        return result
    def transfer(options):
        state['round']=options._match_context['round']
        try:
            result=matched(options)
            if state['round']==0:
                if len(trace)!=options.start_step:raise RuntimeError('Incomplete first-cycle DDIM trace.')
                torch.save(dict(trace=trace,policy=POLICY),save_dir/'first_cycle_trace.pt')
            return result
        finally:state['round']=None
    runner.build_runtime=runtime;runner.run_matched_transfer=transfer
    return mask
