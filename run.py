import argparse
import copy
import gc
import json
import os
import pickle
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from einops import rearrange
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from torch import autocast

from FFM.ffm_sd import SDFeaturizer4Eval
from FFM.matching import match_cache_root, select_matches, validate_match_options
from FFM.reuse_matching import ReuseOptions, reuse_options, select_feature_matches
from FFM.match_state import (inversion_cache_path, precompute_scoped, read_manifest,
                             find_record, check_record, feature_config, image_identity,
                             reuse_cache_root, frozen_graph)
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
LOW_RES_UP_FT_INDEX = 1
HIGH_RES_UP_FT_INDEX = 2
LOW_RES_LAYERS = (6, 7, 8)
HIGH_RES_LAYERS = (9, 10, 11)
HIGH_RES_MATCH_THRESHOLD = 0.55
MATCH_LAYER_GROUPS = {
    LOW_RES_UP_FT_INDEX: LOW_RES_LAYERS,
    HIGH_RES_UP_FT_INDEX: HIGH_RES_LAYERS,
}


def is_image_file(filename: str) -> bool:
    return filename.lower().endswith(IMAGE_EXTENSIONS)


def stem(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename))[0]


def resolve_repo_path(path: str) -> str:
    if not path or os.path.isabs(path):
        return path
    return os.path.join(REPO_ROOT, path)


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def list_image_files(root: str) -> List[str]:
    image_files = [name for name in sorted(os.listdir(root)) if is_image_file(name)]
    if not image_files:
        raise FileNotFoundError(f"No image files found in {root}")
    return image_files


def load_pickle(path: str):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def save_pickle(obj, path: str) -> None:
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_empty_feature_maps(num_steps: int, gamma: float, temperature: float) -> List[Dict[str, object]]:
    return [
        {"config": {"gamma": gamma, "T": temperature, "timestep": step_index}}
        for step_index in range(num_steps)
    ]


def should_inject_step(step_index: int, total_steps: int, start_step: int) -> bool:
    return step_index >= max(0, total_steps - start_step)


def move_feature_dict_to_device(feature_dict: Dict[str, object], device: torch.device) -> Dict[str, object]:
    moved = {}
    for key, value in feature_dict.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def move_feature_maps_to_device(
    feature_maps: Sequence[Dict[str, object]], device: torch.device
) -> List[Dict[str, object]]:
    return [move_feature_dict_to_device(step_features, device) for step_features in feature_maps]


def parse_attn_layers(attn_layer_spec: str) -> List[int]:
    return [int(layer.strip()) for layer in attn_layer_spec.split(",") if layer.strip()]


@torch.no_grad()
def save_img_from_sample(model, samples_ddim: torch.Tensor, output_path: str) -> None:
    decoded = model.decode_first_stage(samples_ddim)
    decoded = torch.clamp((decoded + 1.0) / 2.0, min=0.0, max=1.0)
    image = decoded[0].detach().cpu()
    image = 255.0 * rearrange(image.numpy(), "c h w -> h w c")
    Image.fromarray(image.astype(np.uint8)).save(output_path)


def load_img(path: str, height: int = 512, width: int = 512) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    orig_width, orig_height = image.size
    print(f"Loaded input image of size ({orig_width}, {orig_height}) from {path}")
    image = transforms.CenterCrop(min(orig_width, orig_height))(image)
    image = image.resize((width, height), resample=Image.Resampling.LANCZOS)
    array = np.array(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array[None].transpose(0, 3, 1, 2))
    return 2.0 * tensor - 1.0


def adain(content_feature: torch.Tensor, style_feature: torch.Tensor) -> torch.Tensor:
    content_mean = content_feature.mean(dim=[0, 2, 3], keepdim=True)
    content_std = content_feature.std(dim=[0, 2, 3], keepdim=True)
    style_mean = style_feature.mean(dim=[0, 2, 3], keepdim=True)
    style_std = style_feature.std(dim=[0, 2, 3], keepdim=True)
    return ((content_feature - content_mean) / content_std) * style_std + style_mean


def load_model_from_config(config_path: str, checkpoint_path: str, verbose: bool = False):
    print(f"Loading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "global_step" in checkpoint:
        print(f"Global Step: {checkpoint['global_step']}")
    state_dict = checkpoint["state_dict"]
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing and verbose:
        print("missing keys:")
        print(missing)
    if unexpected and verbose:
        print("unexpected keys:")
        print(unexpected)

    model.eval()
    return model


def extract_unet_attention(
    style_features: Sequence[Dict[str, object]],
    style_pos_indices: Sequence[int],
    attn_layers: Sequence[int],
) -> List[Dict[str, torch.Tensor]]:
    extracted = []
    for step_features in style_features:
        step_output = {}
        for layer in attn_layers:
            for feature_type in ("q", "k", "v"):
                key = f"output_block_{layer}_self_attn_{feature_type}"
                if key in step_features:
                    step_output[key] = step_features[key][:, style_pos_indices, :]
        extracted.append(step_output)
    return extracted


class DDIMFeatureCollector:
    def __init__(
        self,
        unet_model,
        tracked_blocks: Sequence[int],
        idx_time_dict: Dict[int, int],
        gamma: float,
        temperature: float,
    ):
        self.unet_model = unet_model
        self.tracked_blocks = set(tracked_blocks)
        self.idx_time_dict = idx_time_dict
        self.gamma = gamma
        self.temperature = temperature
        self.num_steps = len(idx_time_dict)
        self.reset()

    def reset(self) -> None:
        self.feature_maps = build_empty_feature_maps(self.num_steps, self.gamma, self.temperature)

    def _save_feature_map(self, feature_map: torch.Tensor, key: str, timestep: int) -> None:
        step_index = self.idx_time_dict[int(timestep)]
        # Inversion visits every timestep; retaining these on CUDA grows GPU
        # memory with the step count before the cache can be written to disk.
        self.feature_maps[step_index][key] = feature_map.detach().cpu()

    def _save_output_block_attention(self, timestep: int) -> None:
        for block_index, block in enumerate(self.unet_model.output_blocks):
            if block_index not in self.tracked_blocks:
                continue
            if len(block) <= 1 or "SpatialTransformer" not in str(type(block[1])):
                continue
            attention = block[1].transformer_blocks[0].attn1
            self._save_feature_map(attention.q, f"output_block_{block_index}_self_attn_q", timestep)
            self._save_feature_map(attention.k, f"output_block_{block_index}_self_attn_k", timestep)
            self._save_feature_map(attention.v, f"output_block_{block_index}_self_attn_v", timestep)

    def callback(self, pred_x0: torch.Tensor, xt: torch.Tensor, timestep: int) -> None:
        del pred_x0
        self._save_output_block_attention(timestep)
        self._save_feature_map(xt, "z_enc", timestep)

    def snapshot(self) -> List[Dict[str, object]]:
        return copy.deepcopy(self.feature_maps)


@dataclass
class RuntimeContext:
    model: torch.nn.Module
    sampler: DDIMSampler
    collector: DDIMFeatureCollector
    device: torch.device
    uc: torch.Tensor
    shape: List[int]
    precision_scope: Callable[[], object]
    time_idx_dict: Dict[int, int]


def make_precision_scope(precision: str, device: torch.device) -> Callable[[], object]:
    if precision == "autocast" and device.type == "cuda":
        return lambda: autocast("cuda")
    return nullcontext


def build_runtime(args) -> RuntimeContext:
    seed_everything(22)
    model = load_model_from_config(args.model_config, args.ckpt)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)

    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=args.save_feat_steps, ddim_eta=args.ddim_eta, verbose=False)

    time_range = np.flip(sampler.ddim_timesteps)
    idx_time_dict = {int(timestep): index for index, timestep in enumerate(time_range)}
    time_idx_dict = {index: int(timestep) for index, timestep in enumerate(time_range)}

    collector = DDIMFeatureCollector(
        unet_model=model.model.diffusion_model,
        tracked_blocks=parse_attn_layers(args.attn_layer),
        idx_time_dict=idx_time_dict,
        gamma=args.gamma,
        temperature=args.T,
    )

    return RuntimeContext(
        model=model,
        sampler=sampler,
        collector=collector,
        device=device,
        uc=model.get_learned_conditioning([""]),
        shape=[args.C, args.H // args.f, args.W // args.f],
        precision_scope=make_precision_scope(args.precision, device),
        time_idx_dict=time_idx_dict,
    )


def compute_inversion_end_step(args, runtime: RuntimeContext) -> int:
    step_index = args.save_feat_steps - 1 - args.start_step
    if step_index not in runtime.time_idx_dict:
        raise ValueError(
            f"start_step={args.start_step} is incompatible with save_feat_steps={args.save_feat_steps}"
        )
    return runtime.time_idx_dict[step_index]


@torch.no_grad()
def encode_image_features(
    image_path: str,
    cache_path: str,
    runtime: RuntimeContext,
    args,
) -> tuple:
    if cache_path and os.path.isfile(cache_path):
        print(f"Loading precomputed inversion features: {cache_path}")
        feature_maps = load_pickle(cache_path)
        z_enc = torch.clone(feature_maps[0]["z_enc"]).to(runtime.device)
        return feature_maps, z_enc

    image = load_img(image_path, height=args.H, width=args.W).to(runtime.device)
    image_latent = runtime.model.get_first_stage_encoding(runtime.model.encode_first_stage(image))

    runtime.collector.reset()
    runtime.sampler.encode_ddim(
        image_latent.clone(),
        num_steps=args.ddim_inv_steps,
        unconditional_conditioning=runtime.uc,
        end_step=compute_inversion_end_step(args, runtime),
        callback_ddim_timesteps=args.save_feat_steps,
        img_callback=runtime.collector.callback,
    )

    feature_maps = move_feature_maps_to_device(runtime.collector.snapshot(), torch.device("cpu"))
    z_enc = torch.clone(feature_maps[0]["z_enc"]).to(runtime.device)
    if cache_path:
        save_pickle(feature_maps, cache_path)
    return feature_maps, z_enc


def cached_feature_path(cache_dir: str, image_name: str, suffix: str) -> str:
    if not cache_dir:
        return ""
    return os.path.join(cache_dir, f"{stem(image_name)}_{suffix}.pkl")


def merge_basic_features(
    args,
    content_features: Sequence[Dict[str, object]],
    style_features: Sequence[Dict[str, object]],
    device: torch.device,
) -> List[Dict[str, object]]:
    total_steps = min(len(content_features), len(style_features))
    merged = build_empty_feature_maps(total_steps, args.gamma, args.T)

    for step_index in range(total_steps):
        if not should_inject_step(step_index, total_steps, args.start_step):
            continue

        content_step = move_feature_dict_to_device(content_features[step_index], device)
        style_step = move_feature_dict_to_device(style_features[step_index], device)

        for key, style_value in style_step.items():
            if key.endswith("_q") and key in content_step:
                merged[step_index][key] = content_step[key]
            elif key.endswith("_k") or key.endswith("_v"):
                merged[step_index][key] = style_value

    return merged


def load_match_artifacts(
    match_root: str, content_name: str, style_name: str, up_ft_index: int,
    match_metric: str = "cosine", csls_k: int = 10, lambda_pos: float = 0.0,
    manifest=None, expected=None,
) -> tuple:
    validate_match_options(match_metric, csls_k, lambda_pos)
    if manifest is not None or match_metric == "csls":
        manifest = manifest if manifest is not None else read_manifest(match_root, match_metric, csls_k, lambda_pos)
        record = find_record(manifest, content_name, style_name, up_ft_index)
        check_record(record, metric=match_metric, k=csls_k, lambda_pos=lambda_pos, expected=expected)
        return load_pickle(record["matches"]), load_pickle(record["scores"])
    content_stem = stem(content_name)
    style_stem = stem(style_name)
    candidate_prefixes = [
        f"{content_stem}_{style_stem}",
        f"{content_stem}_{style_stem}_stylized_{content_stem}",
    ]
    match_dir = os.path.join(match_cache_root(match_root, match_metric, csls_k), f"up_ft_index_{up_ft_index}")

    for prefix in candidate_prefixes:
        matches_path = os.path.join(match_dir, f"{prefix}_matches.pkl")
        scores_path = os.path.join(match_dir, f"{prefix}_cos_sim_scores.pkl")
        if os.path.isfile(matches_path) and os.path.isfile(scores_path):
            return load_pickle(matches_path), load_pickle(scores_path)

    raise FileNotFoundError(
        "Missing match cache for "
        f"up_ft_index={up_ft_index}, content={content_name}, style={style_name} under {match_dir}"
    )


def build_layer_match_maps(
    match_root: str, content_name: str, style_name: str,
    match_metric: str = "cosine", csls_k: int = 10, lambda_pos: float = 0.0,
    manifest=None, args=None,
) -> tuple:
    matches_by_up_ft = {}
    scores_by_up_ft = {}
    reuse = reuse_options(args) if args is not None else ReuseOptions()
    match_root = reuse_cache_root(match_root, reuse)
    for up_ft_index in MATCH_LAYER_GROUPS:
        expected = None
        if args is not None and (manifest is not None or match_metric == "csls" or reuse.active):
            expected = {
                "content": image_identity(os.path.join(args.cnt, content_name)),
                "reference": image_identity(os.path.join(args.sty, style_name)),
                "feature": feature_config(args.model_id, args.match_timestep,
                                          [args.match_img_size] * 2, up_ft_index),
                "reuse": reuse.metadata(),
            }
            if hasattr(args, "_match_context"):
                expected["round"] = args._match_context.get("round", 0)
            active_manifest = manifest if manifest is not None else read_manifest(match_root, match_metric, csls_k, lambda_pos)
            record = find_record(active_manifest, content_name, style_name, up_ft_index)
            threshold = args.cos_sim_threshold if up_ft_index == LOW_RES_UP_FT_INDEX else HIGH_RES_MATCH_THRESHOLD
            if record["metadata"]["identity"]["threshold"] != threshold:
                raise ValueError("Match history acceptance threshold differs; rerun precomputation.")
            manifest = active_manifest
        matches, scores = load_match_artifacts(
            match_root, content_name, style_name, up_ft_index, match_metric, csls_k,
            lambda_pos, manifest, expected,
        )
        matches_by_up_ft[up_ft_index] = matches
        scores_by_up_ft[up_ft_index] = scores

    layer_matches = {}
    layer_scores = {}
    for up_ft_index, layers in MATCH_LAYER_GROUPS.items():
        for layer in layers:
            layer_matches[layer] = matches_by_up_ft[up_ft_index]
            layer_scores[layer] = scores_by_up_ft[up_ft_index]

    return matches_by_up_ft, layer_matches, layer_scores


def build_matched_attn_features(
    style_features: Sequence[Dict[str, object]], matches_by_up_ft: Dict[int, Sequence[tuple]]
) -> Dict[int, List[Dict[str, torch.Tensor]]]:
    low_res_style_indices = [style_pos_idx for _, style_pos_idx in matches_by_up_ft[LOW_RES_UP_FT_INDEX]]
    high_res_style_indices = [style_pos_idx for _, style_pos_idx in matches_by_up_ft[HIGH_RES_UP_FT_INDEX]]
    return {
        LOW_RES_UP_FT_INDEX: extract_unet_attention(style_features, low_res_style_indices, LOW_RES_LAYERS),
        HIGH_RES_UP_FT_INDEX: extract_unet_attention(style_features, high_res_style_indices, HIGH_RES_LAYERS),
    }


def merge_matched_features(
    args,
    content_features: Sequence[Dict[str, object]],
    style_features: Sequence[Dict[str, object]],
    layer_matches: Dict[int, Sequence[tuple]],
    attn_features_by_group: Dict[int, Sequence[Dict[str, torch.Tensor]]],
    layer_scores: Dict[int, Sequence[float]],
    device: torch.device,
) -> List[Dict[str, object]]:
    total_steps = min(len(content_features), len(style_features))
    merged = build_empty_feature_maps(total_steps, args.gamma, args.T)

    for step_index in range(total_steps):
        if not should_inject_step(step_index, total_steps, args.start_step):
            continue

        content_step = move_feature_dict_to_device(content_features[step_index], device)
        style_step = move_feature_dict_to_device(style_features[step_index], device)
        group_attn_features = {
            group: move_feature_dict_to_device(attn_features_by_group[group][step_index], device)
            for group in MATCH_LAYER_GROUPS
        }
        merged_step = {"config": merged[step_index]["config"]}

        for layer in LOW_RES_LAYERS + HIGH_RES_LAYERS:
            q_key = f"output_block_{layer}_self_attn_q"
            k_key = f"output_block_{layer}_self_attn_k"
            v_key = f"output_block_{layer}_self_attn_v"

            if q_key in content_step:
                merged_step[q_key] = content_step[q_key]
            if k_key in style_step:
                merged_step[k_key] = style_step[k_key].clone()
            if v_key in style_step:
                merged_step[v_key] = style_step[v_key].clone()

            group = LOW_RES_UP_FT_INDEX if layer in LOW_RES_LAYERS else HIGH_RES_UP_FT_INDEX
            layer_weight = args.weight_low if group == LOW_RES_UP_FT_INDEX else args.weight_high
            layer_threshold = args.cos_sim_threshold if group == LOW_RES_UP_FT_INDEX else HIGH_RES_MATCH_THRESHOLD
            matches = layer_matches[layer]
            scores = layer_scores[layer]
            attn_features = group_attn_features[group]

            for match_index, (content_pos_idx, _style_pos_idx) in enumerate(matches):
                similarity = float(scores[match_index])
                if layer_threshold is not None and similarity < layer_threshold:
                    continue

                weight = (similarity ** 2) * layer_weight
                if weight == 0.0:
                    continue

                if k_key in attn_features and k_key in merged_step:
                    merged_step[k_key][:, content_pos_idx, :] += weight * attn_features[k_key][:, match_index, :]
                if v_key in attn_features and v_key in merged_step:
                    merged_step[v_key][:, content_pos_idx, :] += weight * attn_features[v_key][:, match_index, :]

        merged[step_index] = merged_step

    return merged


def build_matched_output_name(args, content_name: str, style_name: str) -> str:
    if getattr(args, "mode", "") == "cycle":
        return (
            f"cycle{args.cos_sim_threshold}_{args.weight_low}_{args.weight_high}_"
            f"{stem(content_name)}_stylized_{stem(style_name)}.png"
        )
    return (
        f"{stem(content_name)}_stylized_{stem(style_name)}"
        f"_matched_thr{args.cos_sim_threshold}_w{args.weight_low}_{args.weight_high}.png"
    )


def run_basic_transfer(args) -> None:
    ensure_dir(args.output_path)
    ensure_dir(args.precomputed)

    runtime = build_runtime(args)
    content_images = list_image_files(args.cnt)
    style_images = list_image_files(args.sty)

    started = time.time()
    for style_name in style_images:
        style_path = os.path.join(args.sty, style_name)
        style_cache_path = inversion_cache_path(sys.modules[__name__], args, args.precomputed, style_path, "sty")
        style_features, style_z_enc = encode_image_features(style_path, style_cache_path, runtime, args)

        for content_name in content_images:
            content_path = os.path.join(args.cnt, content_name)
            content_cache_path = inversion_cache_path(sys.modules[__name__], args, args.precomputed, content_path, "cnt")
            content_features, content_z_enc = encode_image_features(content_path, content_cache_path, runtime, args)

            start_latent = content_z_enc if args.without_init_adain else adain(content_z_enc, style_z_enc)
            injected_features = None
            if not args.without_attn_injection:
                injected_features = merge_basic_features(args, content_features, style_features, torch.device("cpu"))

            with torch.no_grad():
                with runtime.precision_scope():
                    with runtime.model.ema_scope():
                        samples_ddim, _ = runtime.sampler.sample(
                            S=args.save_feat_steps,
                            batch_size=1,
                            shape=runtime.shape,
                            verbose=False,
                            unconditional_conditioning=runtime.uc,
                            eta=args.ddim_eta,
                            x_T=start_latent,
                            injected_features=injected_features,
                            start_step=args.start_step,
                        )

            output_name = f"{stem(content_name)}_stylized_{stem(style_name)}.png"
            save_img_from_sample(runtime.model, samples_ddim, os.path.join(args.output_path, output_name))
            clear_cuda_cache()

    print(f"Finished basic transfer in {time.time() - started:.2f}s")


def run_matched_transfer(args) -> None:
    ensure_dir(args.output_path)
    feature_cache_dir = args.output_feat or args.precomputed
    ensure_dir(feature_cache_dir)

    runtime = build_runtime(args)
    content_images = list_image_files(args.cnt)
    style_images = list_image_files(args.sty)

    started = time.time()
    for style_name in style_images:
        style_path = os.path.join(args.sty, style_name)
        style_cache_path = inversion_cache_path(sys.modules[__name__], args, feature_cache_dir, style_path, "sty")
        style_features, style_z_enc = encode_image_features(style_path, style_cache_path, runtime, args)

        for content_name in content_images:
            content_path = os.path.join(args.cnt, content_name)
            content_cache_path = inversion_cache_path(sys.modules[__name__], args, feature_cache_dir, content_path, "cnt")
            content_features, content_z_enc = encode_image_features(content_path, content_cache_path, runtime, args)

            injected_features = None
            if not args.without_attn_injection:
                matches_by_up_ft, layer_matches, layer_scores = build_layer_match_maps(
                    args.precomputed, content_name, style_name,
                    getattr(args, "match_metric", "cosine"), getattr(args, "csls_k", 10),
                    getattr(args, "lambda_pos", 0.0), getattr(args, "_match_manifest", None), args,
                )
                attn_features_by_group = build_matched_attn_features(style_features, matches_by_up_ft)
                injected_features = merge_matched_features(
                    args,
                    content_features,
                    style_features,
                    layer_matches,
                    attn_features_by_group,
                    layer_scores,
                    torch.device("cpu"),
                )

            start_latent = content_z_enc if args.without_init_adain else adain(content_z_enc, style_z_enc)
            with torch.no_grad():
                with runtime.precision_scope():
                    with runtime.model.ema_scope():
                        samples_ddim, _ = runtime.sampler.sample(
                            S=args.save_feat_steps,
                            batch_size=1,
                            shape=runtime.shape,
                            verbose=False,
                            unconditional_conditioning=runtime.uc,
                            eta=args.ddim_eta,
                            x_T=start_latent,
                            injected_features=injected_features,
                            start_step=args.start_step,
                        )

            output_name = build_matched_output_name(args, content_name, style_name)
            save_img_from_sample(runtime.model, samples_ddim, os.path.join(args.output_path, output_name))
            clear_cuda_cache()

    print(f"Finished matched transfer in {time.time() - started:.2f}s")


@torch.no_grad()
def match_features_all_pixels(
    featurizer,
    cnt_img_path: str,
    sty_img_path: str,
    img_size=(512, 512),
    t: int = 261,
    up_ft_index: int = 1,
    match_metric: str = "cosine",
    csls_k: int = 10,
    lambda_pos: float = 0.0,
    history=None, history_identity=None, round_index=0,
    return_state=False, acceptance_threshold=0.4,
    reuse=ReuseOptions(), reuse_graph_root=None, reuse_graph_identity=None,
):
    validate_match_options(match_metric, csls_k, lambda_pos)
    reuse.validate()
    cnt_img = Image.open(cnt_img_path).convert("RGB")
    sty_img = Image.open(sty_img_path).convert("RGB")

    cnt_ft = featurizer.forward(cnt_img, img_size=img_size, t=t, up_ft_index=up_ft_index)
    sty_ft = featurizer.forward(sty_img, img_size=img_size, t=t, up_ft_index=up_ft_index)

    if cnt_ft.numel() == 0 or sty_ft.numel() == 0:
        raise ValueError("Content and reference feature maps must be non-empty.")
    if cnt_ft.shape[0] != 1 or sty_ft.shape[0] != 1:
        raise ValueError("Single-image matching requires one feature batch item; match batch items separately.")

    height, width = cnt_ft.shape[2], cnt_ft.shape[3]
    print(f"Matching up_ft_index={up_ft_index} with feature map size {height}x{width}")

    cnt_flat = F.normalize(cnt_ft.flatten(2).transpose(1, 2)[0], dim=-1)
    sty_flat = F.normalize(sty_ft.flatten(2).transpose(1, 2)[0], dim=-1)
    similarity = None if reuse.active else cnt_flat @ sty_flat.t()

    diagnostics = {}
    started = time.perf_counter() if return_state else None
    if return_state and cnt_flat.is_cuda:
        torch.cuda.synchronize(cnt_flat.device)
        started = time.perf_counter()
    if reuse.active:
        factory = None
        if reuse_graph_root is not None:
            factory = lambda: frozen_graph(cnt_flat, reuse_graph_root, reuse_graph_identity,
                reuse, (height, width), batch_index=0, round_index=round_index)
        elif round_index > 0:
            raise ValueError("Later RCM rounds require the first-round graph cache.")
        content_indices, style_indices, sim_scores = select_feature_matches(
            cnt_flat, sty_flat, match_metric, csls_k, lambda_pos, history,
            (height, width), tuple(sty_ft.shape[2:]), history_identity, round_index,
            diagnostics, reuse, acceptance_threshold, graph_factory=factory)
    else:
        content_indices, style_indices, sim_scores = select_matches(
            similarity, match_metric, csls_k, lambda_pos, history,
            (height, width), tuple(sty_ft.shape[2:]), history_identity, round_index,
            diagnostics if return_state or lambda_pos > 0 else None,
        )
    if return_state and cnt_flat.is_cuda:
        torch.cuda.synchronize(cnt_flat.device)
    if return_state:
        diagnostics["selection_seconds"] = time.perf_counter() - started
    if lambda_pos and not diagnostics.get("position_active", False):
        print(f"Outer r={round_index}, group={up_ft_index}: 位置约束尚未生效 (no valid history).")

    matches = list(zip(content_indices.cpu().tolist(), style_indices.cpu().tolist()))
    scores = sim_scores.cpu().tolist()
    if return_state:
        valid = torch.ones_like(sim_scores, dtype=torch.bool) if acceptance_threshold is None else ~(sim_scores < acceptance_threshold)
        state = {"identity": history_identity, "round": round_index,
                 "grid_shape": [height, width], "reference_shape": list(sty_ft.shape[2:]),
                 "matches": style_indices.detach().cpu(), "valid": valid.detach().cpu(),
                 "diagnostics": diagnostics}

    del cnt_ft, sty_ft, cnt_flat, sty_flat, similarity, style_indices, content_indices, sim_scores
    clear_cuda_cache()
    return (matches, scores, state) if return_state else (matches, scores)


def precompute_matches(
    cnt_dir: str,
    sty_dir: str,
    output_dir: str,
    model_id: str,
    t: int,
    up_ft_index: int,
    img_size,
    match_metric: str = "cosine",
    csls_k: int = 10,
    lambda_pos: float = 0.0, context=None,
    reuse=ReuseOptions(),
):
    validate_match_options(match_metric, csls_k, lambda_pos)
    reuse.validate()
    if match_metric == "csls" or context is not None or reuse.active:
        return precompute_scoped(sys.modules[__name__], cnt_dir, sty_dir, output_dir,
                                 model_id, t, img_size, match_metric, csls_k, lambda_pos, context, reuse)
    del up_ft_index
    output_dir = match_cache_root(output_dir, match_metric, csls_k)
    ensure_dir(output_dir)
    content_images = list_image_files(cnt_dir)
    style_images = list_image_files(sty_dir)

    for current_up_ft_index in MATCH_LAYER_GROUPS:
        output_dir_up = os.path.join(output_dir, f"up_ft_index_{current_up_ft_index}")
        ensure_dir(output_dir_up)
        featurizer = None
        try:
            for style_name in style_images:
                style_path = os.path.join(sty_dir, style_name)
                for content_name in content_images:
                    content_path = os.path.join(cnt_dir, content_name)
                    prefix = f"{stem(content_name)}_{stem(style_name)}"
                    matches_path = os.path.join(output_dir_up, f"{prefix}_matches.pkl")
                    scores_path = os.path.join(output_dir_up, f"{prefix}_cos_sim_scores.pkl")
                    if featurizer is None:
                        featurizer = SDFeaturizer4Eval(sd_id=model_id, null_prompt="", cat_list=[])
                    matches, scores = match_features_all_pixels(
                        featurizer,
                        content_path,
                        style_path,
                        img_size=img_size,
                        t=t,
                        up_ft_index=current_up_ft_index,
                        match_metric=match_metric,
                        csls_k=csls_k,
                    )
                    save_pickle(matches, matches_path)
                    save_pickle(scores, scores_path)
        finally:
            del featurizer
            clear_cuda_cache()


def first(opt) -> None:
    run_basic_transfer(opt)


def main(cos, wei1, wei2, opt) -> None:
    opt.cos_sim_threshold = cos
    opt.weight_low = wei1
    opt.weight_high = wei2
    if not hasattr(opt, "output_feat"):
        opt.output_feat = ""
    run_matched_transfer(opt)


def run_cycle_transfer(args):
    temp_output_path = args.cycle_temp_output_path or os.path.join(args.output_path, "_cycle_tmp")
    temp_output_path = resolve_repo_path(temp_output_path)

    print(f"Stage 1/3: reverse basic transfer -> {temp_output_path}")
    reverse_args = copy.deepcopy(args)
    reverse_args.mode = "basic"
    reverse_args.cnt = args.sty
    reverse_args.sty = args.cnt
    reverse_args.output_path = temp_output_path
    reuse = reuse_options(args)
    scoped = getattr(args, "match_metric", "cosine") == "csls" or hasattr(args, "_match_context") or reuse.active
    if scoped:
        reverse_args._isolated_matching = True
    run_basic_transfer(reverse_args)

    print(f"Stage 2/3: precompute matches using reverse outputs under {args.precomputed}")
    extra = {}
    if scoped:
        context = dict(getattr(args, "_match_context", {}))
        context.update(cycle=True, reference_dir=args.sty, low_threshold=args.cos_sim_threshold)
        extra = {"lambda_pos": getattr(args, "lambda_pos", 0.0), "context": context}
        if reuse.active:
            extra["reuse"] = reuse
    manifest = precompute_matches(
        args.cnt,
        temp_output_path,
        args.precomputed,
        args.model_id,
        args.match_timestep,
        HIGH_RES_UP_FT_INDEX,
        [args.match_img_size, args.match_img_size],
        match_metric=getattr(args, "match_metric", "cosine"),
        csls_k=getattr(args, "csls_k", 10),
        **extra,
    )
    if scoped:
        args._match_manifest = manifest

    print(f"Stage 3/3: matched transfer -> {args.output_path}")
    run_matched_transfer(args)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CoCoDiff runner with basic transfer, match precomputation, and correspondence-aware transfer."
    )
    parser.add_argument(
        "--mode",
        choices=("basic", "precompute_matches", "matched", "cycle"),
        default="basic",
        help="Which workflow to run. Use cycle to reproduce the old r.py pipeline.",
    )
    parser.add_argument("--cnt", "--cnt_dir", dest="cnt", type=str, required=True, help="Content image directory.")
    parser.add_argument("--sty", "--sty_dir", dest="sty", type=str, required=True, help="Style image directory.")
    parser.add_argument("--output_path", type=str, default="outputs", help="Output directory for stylized images.")
    parser.add_argument(
        "--precomputed",
        "--output_dir",
        dest="precomputed",
        type=str,
        default="precomputed_feats",
        help="Cache directory. Used for inversion features in basic mode and match files in matched/precompute modes.",
    )
    parser.add_argument(
        "--output_feat",
        type=str,
        default="",
        help="Feature cache directory for matched mode. Defaults to --precomputed when empty.",
    )
    parser.add_argument(
        "--cycle_temp_output_path",
        type=str,
        default="",
        help="Temporary directory used by --mode cycle for reverse basic-transfer outputs. Defaults to <output_path>/_cycle_tmp.",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default="models/ldm/stable-diffusion-v1/v1-inference.yaml",
        help="Stable Diffusion config path.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/ldm/stable-diffusion-v1/model.ckpt",
        help="Stable Diffusion checkpoint path.",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="models/sd2_1",
        help="Diffusers Stable Diffusion model id used for feature-match precomputation.",
    )
    parser.add_argument("--ddim_inv_steps", type=int, default=50, help="Number of DDIM inversion steps.")
    parser.add_argument(
        "--save_feat_steps",
        type=int,
        default=50,
        help="Number of DDIM steps used for feature capture and sampling.",
    )
    parser.add_argument(
        "--start_step",
        type=int,
        default=49,
        help="Skip the earliest denoising steps and start injecting from later steps.",
    )
    parser.add_argument("--ddim_eta", type=float, default=0.0, help="DDIM eta.")
    parser.add_argument("--H", type=int, default=512, help="Input image height.")
    parser.add_argument("--W", type=int, default=512, help="Input image width.")
    parser.add_argument("--C", type=int, default=4, help="Latent channel count.")
    parser.add_argument("--f", type=int, default=8, help="Downsampling factor.")
    parser.add_argument("--T", type=float, default=1.5, help="Attention temperature scaling.")
    parser.add_argument("--gamma", type=float, default=0.75, help="Query preservation weight.")
    parser.add_argument(
        "--attn_layer",
        type=str,
        default="6,7,8,9,10,11",
        help="Comma-separated output-block attention layers to capture.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="autocast",
        choices=("full", "autocast"),
        help="Precision mode.",
    )
    parser.add_argument("--without_init_adain", action="store_true", help="Disable initial latent AdaIN.")
    parser.add_argument(
        "--without_attn_injection",
        action="store_true",
        help="Disable attention feature injection.",
    )
    parser.add_argument(
        "--cos_sim_threshold",
        type=float,
        default=0.4,
        help="Low-resolution cosine similarity threshold for matched injection.",
    )
    parser.add_argument(
        "--weight_low",
        type=float,
        default=0.6,
        help="Matched injection weight for layers 6-8.",
    )
    parser.add_argument(
        "--weight_high",
        type=float,
        default=0.6,
        help="Matched injection weight for layers 9-11.",
    )
    parser.add_argument(
        "--match_metric", choices=("cosine", "csls"), default="cosine",
        help="Correspondence ranking metric; injection scores always remain raw cosine similarities.",
    )
    parser.add_argument(
        "--csls_k", type=int, default=10,
        help="Positive cross-image neighborhood size for CSLS (ignored by cosine ranking).",
    )
    parser.add_argument("--lambda_pos", type=float, default=0.0,
                        help="Non-negative outer-position penalty; requires CSLS. Default disabled.")
    parser.add_argument("--enable_reuse_conflict", action="store_true",
                        help="Enable training-free RCM coordinate refinement (default off).")
    parser.add_argument("--lambda_reuse", type=float, default=0.05)
    parser.add_argument("--reuse_topk", type=int, default=8)
    parser.add_argument("--reuse_negatives_per_query", type=int, default=8)
    parser.add_argument("--reuse_negative_cos_threshold", type=float, default=0.2)
    parser.add_argument("--reuse_refine_steps", type=int, default=2)
    parser.add_argument("--reuse_graph_seed", type=int, default=0)
    parser.add_argument("--outer_rounds", type=int, default=1,
                        help="Explicit cycle output feedback rounds. Default retains single-round behavior.")
    parser.add_argument("--match_manifest", default="",
                        help="Explicit scoped precomputation manifest for matched mode (required for positive lambda_pos).")
    parser.add_argument(
        "--match_timestep",
        "--t",
        dest="match_timestep",
        type=int,
        default=261,
        help="DDIM timestep used for FFM matching.",
    )
    parser.add_argument(
        "--match_img_size",
        "--img_size",
        dest="match_img_size",
        type=int,
        default=512,
        help="Image size used for FFM matching.",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args) -> None:
    try:
        validate_match_options(getattr(args, "match_metric", "cosine"), getattr(args, "csls_k", 10), getattr(args, "lambda_pos", 0.0))
        reuse_options(args).validate()
    except ValueError as error:
        parser.error(str(error))
    if args.outer_rounds <= 0:
        parser.error("--outer_rounds must be a positive integer.")
    if args.outer_rounds > 1 and args.mode != "cycle":
        parser.error("--outer_rounds > 1 requires --mode cycle; basic/matched/precompute keep their original roles.")
    if args.mode == "matched" and args.lambda_pos > 0 and not args.match_manifest:
        parser.error("Positive lambda_pos in matched mode requires --match_manifest from the intended precomputation/round.")
    if args.mode == "matched" and reuse_options(args).active and not args.match_manifest:
        parser.error("RCM matched mode requires --match_manifest from its RCM precomputation.")
    if not os.path.isdir(args.cnt):
        parser.error(f"--cnt/--cnt_dir not found: {args.cnt}")
    if not os.path.isdir(args.sty):
        parser.error(f"--sty/--sty_dir not found: {args.sty}")

    if args.mode in {"basic", "matched", "cycle"}:
        if args.ddim_inv_steps != args.save_feat_steps:
            parser.error("--ddim_inv_steps and --save_feat_steps must match in this runner.")
        if not 0 <= args.start_step < args.save_feat_steps:
            parser.error("--start_step must be in [0, save_feat_steps).")

        args.model_config = resolve_repo_path(args.model_config)
        args.ckpt = resolve_repo_path(args.ckpt)
        if not os.path.isfile(args.model_config):
            parser.error(f"Model config not found: {args.model_config}")
        if not os.path.isfile(args.ckpt):
            parser.error(f"Checkpoint not found: {args.ckpt}")
        if args.mode == "cycle":
            args.cycle_temp_output_path = resolve_repo_path(
                args.cycle_temp_output_path or os.path.join(args.output_path, "_cycle_tmp")
            )

    if args.mode in {"precompute_matches", "cycle"}:
        if not args.model_id:
            parser.error("--model_id is required in precompute_matches and cycle modes.")
        if args.mode == "precompute_matches" and not args.precomputed:
            parser.error("--precomputed/--output_dir is required in precompute_matches mode.")

    if args.mode in {"matched", "cycle"} and not args.without_attn_injection and not args.precomputed:
        parser.error("--precomputed must point to the match cache root in matched and cycle modes.")


def run_cli() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    if args.mode == "matched" and args.match_manifest:
        with open(args.match_manifest) as handle:
            args._match_manifest = json.load(handle)

    if args.mode == "basic":
        run_basic_transfer(args)
        return

    if args.mode == "precompute_matches":
        extra = {"lambda_pos": args.lambda_pos} if args.lambda_pos else {}
        if args.match_metric == "csls" or reuse_options(args).active:
            extra["context"] = {"low_threshold": args.cos_sim_threshold}
        if reuse_options(args).active:
            extra["reuse"] = reuse_options(args)
        precompute_matches(
            args.cnt,
            args.sty,
            args.precomputed,
            args.model_id,
            args.match_timestep,
            HIGH_RES_UP_FT_INDEX,
            [args.match_img_size, args.match_img_size],
            match_metric=args.match_metric,
            csls_k=args.csls_k,
            **extra,
        )
        return

    if args.mode == "cycle":
        if args.outer_rounds > 1:
            from outer_transfer import run_outer_transfer
            run_outer_transfer(args, sys.modules[__name__])
        else:
            run_cycle_transfer(args)
        return

    run_matched_transfer(args)


if __name__ == "__main__":
    run_cli()
