"""Perceptual stopping and selection among completed style-transfer cycles."""
import math
from .vgg_measurements import VGGMeasurements

VERSION = 'constrained_perceptual_progress_v4_development'


def policy():
    return dict(max_steps=4, content_relative_allowance=.35, content_absolute_allowance=.075,
                structure_relative_allowance=.35, structure_absolute_allowance=.015,
                min_style_gain=.02, continuation_style_gain=.05)


class PerceptualProgressController:
    def __init__(self, measurements, **kwargs):
        settings = policy()
        if set(kwargs)-set(settings):raise ValueError('Unknown V4 policy setting.')
        settings.update(kwargs)
        if isinstance(settings['max_steps'], bool) or not isinstance(settings['max_steps'], int) or settings['max_steps']<2:
            raise ValueError('Need at least two possible real cycles for a progress comparison.')
        for key,value in settings.items():
            if key=='max_steps':continue
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<1:
                raise ValueError('Finite policy tolerances in (0,1) required: '+key)
        if settings['continuation_style_gain']<settings['min_style_gain']:
            raise ValueError('Continuation must require at least the acceptance gain.')
        self.settings,self.measurements = settings,measurements
        self.records,self.best,self.reason = [],None,None

    def observe(self,step,sobel,gram,output):
        if self.reason or isinstance(step,bool) or not isinstance(step,int) or step!=len(self.records)+1:
            raise ValueError('Expected the next real cycle before stopping.')
        measured=self.measurements(output['path'])
        if any(not math.isfinite(v) or v<0 for v in (sobel,gram,measured['vgg_gram'],measured['spatial_self_similarity'])):
            raise ValueError('Nonfinite or negative cycle loss.')
        r=dict(step=step,sobel=sobel,gram=gram,output=output,**measured)
        first=self.records[0] if self.records else r
        best=self.best if self.best is not None else r
        p=self.settings
        edge_delta=max(sobel-first['sobel'],sobel-best['sobel'])
        edge_relative=max((sobel-first['sobel'])/max(first['sobel'],1e-8),
                          (sobel-best['sobel'])/max(best['sobel'],1e-8))
        # Both initial and currently best spatial geometry remain independent guards.
        structure_ok=True
        structure_checks=[]
        for label,anchor in (('first',first),('best',best)):
            delta=r['spatial_self_similarity']-anchor['spatial_self_similarity']
            limit=max(p['structure_absolute_allowance'],p['structure_relative_allowance']*anchor['spatial_self_similarity'])
            structure_ok &= delta<=limit+1e-12
            structure_checks.append(dict(anchor=label,increase=delta,allowance=limit))
        style_gain=(best['vgg_gram']-r['vgg_gram'])/max(best['vgg_gram'],1e-8)
        rejection=None
        if step>1:
            if edge_delta>p['content_absolute_allowance']+1e-12 or edge_relative>p['content_relative_allowance']+1e-12:
                rejection='edge_drift_guard'
            elif not structure_ok:rejection='spatial_structure_guard'
            elif style_gain+1e-12<p['min_style_gain']:rejection='no_perceptual_style_gain'
        r.update(style_score=r['vgg_gram']/max(first['vgg_gram'],1e-8),
                 score=r['vgg_gram']/max(first['vgg_gram'],1e-8),accepted=rejection is None,
                 rejection_reason=rejection,relative_style_improvement=style_gain if step>1 else None,
                 relative_score_improvement=style_gain if step>1 else None,
                 edge_increase=edge_delta,edge_relative_increase=edge_relative,
                 structure_checks=structure_checks)
        if rejection is None:self.best=r.copy()
        if rejection:self.reason=rejection
        elif step>=p['max_steps']:self.reason='maximum_real_cycles_reached'
        elif step>=2 and style_gain+1e-12<p['continuation_style_gain']:self.reason='small_perceptual_gain'
        self.records.append(r)
        return {**r,'best_step':self.best['step'],'stop_reason':self.reason}

    def finish(self,reason='trajectory_exhausted'):
        if not self.records:raise ValueError('No generated candidate to select.')
        self.reason=self.reason or reason
        return dict(policy=self.settings,policy_version=VERSION,visited=self.records,best=self.best,
                    stop_reason=self.reason,interpretation='Development heuristic: minimize multiscale VGG Gram over safe visited cycles. RGB Gram is auxiliary only. No guarantee of human preference.')
