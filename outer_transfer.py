"""Explicit pairwise output feedback, reusing the unchanged single-cycle generator."""

import copy
import os
import shutil
import time
from pathlib import Path

import torch
from PIL import Image

from FFM.match_state import digest, image_identity, model_identity
from FFM.reuse_matching import reuse_options
from FFM.match_state import reuse_cache_root
from jud import compute_image_quality_metrics, load_and_preprocess_image
from c2style.io import write_json


def experiment_config(args):
    config = {key: getattr(args, key) for key in (
        "match_metric", "csls_k", "lambda_pos", "outer_rounds", "match_timestep", "match_img_size",
        "H", "W", "C", "f", "ddim_inv_steps", "save_feat_steps", "start_step", "ddim_eta",
        "attn_layer", "precision", "gamma", "T", "cos_sim_threshold", "weight_low", "weight_high",
        "without_init_adain", "without_attn_injection")}
    config.update(ckpt=model_identity(args.ckpt), model_config=model_identity(args.model_config),
                  match_model=model_identity(args.model_id), seed_policy="existing build_runtime seed_everything(22)",
                  geometry="original CenterCrop + LANCZOS once; fixed square grids; row-major yx",
                  evaluation="jud.py / original content / 256px", stopping="outer_rounds only; no existing online FIC")
    if getattr(args, "style_strength", 1.0) != 1.0:
        config["style_strength"] = args.style_strength
    if reuse_options(args).active:
        config["reuse"] = reuse_options(args).metadata()
    if getattr(args, "_outer_quality", None) is not None:
        config["quality_control"] = args._outer_quality
        config["stopping"] = "explicit experimental quality policy after complete cycles; not paper FIC"
    return config


def link_input(source, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    source = Path(source).resolve()
    if target.is_symlink() and target.resolve() == source:
        return
    if target.exists() or target.is_symlink():
        raise ValueError(f"Outer input already exists with a different identity: {target}")
    target.symlink_to(source)


def run_outer_transfer(args, runner, controller_factory=None):
    if args.mode != "cycle" or args.outer_rounds < 1:
        raise ValueError("Outer driver requires cycle with outer_rounds >= 1.")
    # Existing DIFT resizes the full image, whereas inversion center-crops it.
    # Explicit outer mode canonicalizes once with the existing inversion geometry.
    if not args.H == args.W == args.match_img_size:
        raise ValueError("Outer matching requires H=W=match_img_size for comparable grids.")
    contents, styles = runner.list_image_files(args.cnt), runner.list_image_files(args.sty)
    config = experiment_config(args)
    experiment = digest(config)[:20]
    reports = []
    for original_name in contents:
        for reference_name in styles:
            original = os.path.abspath(os.path.join(args.cnt, original_name))
            reference = os.path.abspath(os.path.join(args.sty, reference_name))
            pair = [image_identity(original), image_identity(reference)]
            pair_key = digest(pair)[:20]
            output_root = Path(args.output_path) / experiment / pair_key
            cache_root = Path(args.precomputed) / "outer_v1" / experiment / pair_key
            feature_root = Path(args.output_feat or args.precomputed) / "outer_v1" / experiment / pair_key
            style_input = output_root / "inputs" / "style"
            content_name, style_name = "content.png", "style.png"
            canonical_content = output_root / "inputs" / "original" / content_name
            canonical_style = style_input / style_name
            for source, destination in ((original, canonical_content), (reference, canonical_style)):
                destination.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(source) as image:
                    image = runner.transforms.CenterCrop(min(image.size))(image.convert("RGB"))
                    image.resize((args.W, args.H), Image.Resampling.LANCZOS).save(destination)
            print("Explicit outer geometry: original CenterCrop + LANCZOS once for I_c^(0) and fixed I_s.")
            current, previous = str(canonical_content), {}
            report = {"config": config, "pair": pair, "rounds": []}
            controller = (controller_factory(**args._outer_quality)
                          if getattr(args, "_outer_quality", None) is not None else None)
            original_eval = load_and_preprocess_image(original)
            reference_eval = load_and_preprocess_image(reference)
            for r in range(args.outer_rounds):
                current_identity = image_identity(current)
                content_input = output_root / "inputs" / f"r{r:03d}"
                link_input(current, content_input, content_name)
                step = copy.deepcopy(args)
                step.cnt, step.sty = str(content_input), str(style_input)
                step.output_path = str(output_root / f"r{r:03d}")
                step.precomputed = str(cache_root / f"r{r:03d}" / current_identity["sha256"])
                # Deliberately scope even reusable inversion features to each r:
                # consistent cache-hit/RNG behavior across independent A/B/C runs.
                step.output_feat = str(feature_root / f"r{r:03d}" / current_identity["sha256"] / "features")
                step.cycle_temp_output_path = str(Path(step.output_path) / "_cycle_tmp")
                step._isolated_matching = True
                step._match_context = {"round": r, "pair": pair, "trajectory": experiment,
                                       "previous": previous if args.lambda_pos else {}}
                if reuse_options(args).active:
                    step._match_context["reuse_graph_root"] = str(cache_root / "reuse_graphs")
                print(f"Outer r={r}/{args.outer_rounds - 1}: I_c={current}, fixed I_s={reference}")
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                manifest = runner.run_cycle_transfer(step)
                output = os.path.join(step.output_path, runner.build_matched_output_name(step, content_name, style_name))
                if not os.path.isfile(output):
                    raise FileNotFoundError(f"Single cycle did not produce its expected feedback image: {output}")
                sobel, gram = compute_image_quality_metrics(original_eval, reference_eval, load_and_preprocess_image(output))
                states = ({record["metadata"]["feature"]["group"]: runner.load_pickle(record["state"])
                           for record in manifest["records"]} if args.lambda_pos else {})
                record = {"r": r, "content": current_identity, "reference": pair[1], "output": image_identity(output),
                          "seconds": time.perf_counter() - started,
                          "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                          "sobel_to_original": sobel, "gram_to_reference": gram,
                          "matching": {item["metadata"]["feature"]["group"]: item.get("diagnostics", {})
                                       for item in manifest["records"]},
                          "match_manifest": os.path.join(runner.match_cache_root(reuse_cache_root(step.precomputed, reuse_options(args)), args.match_metric, args.csls_k, args.lambda_pos), "manifest.json")}
                expected = getattr(args, "_expected_first_output", None)
                if r == 0 and expected is not None:
                    record["oct19_reference"] = {"expected": expected,
                        "byte_identical": record["output"]["sha256"] == expected["sha256"]}
                    if not record["oct19_reference"]["byte_identical"]:
                        raise RuntimeError("First complete cycle differs from the October 19 reference.")
                report["rounds"].append(record)
                if controller is not None:
                    record["quality_control"] = controller.observe(r + 1, sobel, gram, record["output"])
                    # Persist the current best at every round, including during
                    # long-running trajectories and before normal completion.
                    best = output_root / "best.png"
                    shutil.copyfile(controller.best["output"]["path"], best)
                    report["best_output"] = image_identity(best)
                write_json(str(output_root / "report.json"), report)
                previous = states if args.lambda_pos else {}
                current = output
                runner.clear_cuda_cache()
                if controller is not None and controller.reason is not None:
                    break
            if controller is None:
                report["stop_reason"] = "outer_rounds reached; repository has no online FIC stopping condition"
            else:
                report["quality_control"] = controller.finish("outer_rounds_reached")
                report["stop_reason"] = controller.reason
                best = output_root / "best.png"
                shutil.copyfile(controller.best["output"]["path"], best)
                report["best_output"] = image_identity(best)
                if report["best_output"]["sha256"] != controller.best["output"]["sha256"]:
                    raise RuntimeError("Selected output copy differs from its visited candidate.")
            write_json(str(output_root / "report.json"), report)
            reports.append(str(output_root / "report.json"))
    return reports
