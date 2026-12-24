"""Small opt-in match artifacts and outer-history identities; legacy cosine is untouched."""

import hashlib
import json
import os
from pathlib import Path

import torch

from FFM.matching import match_cache_root, validate_history
from FFM.reuse_matching import ReuseOptions, build_negative_graph, reuse_options


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def image_identity(path):
    return {"path": os.path.abspath(path), "sha256": file_digest(path)}


def model_identity(path):
    """Local model/config identity without repeatedly hashing multi-GB weights."""
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return {"path": str(path.resolve()), "files": [
        [str(p.relative_to(path) if path.is_dir() else p.name), p.stat().st_size, p.stat().st_mtime_ns]
        for p in files if p.is_file()
    ]}


def history_digest(history):
    if history is None:
        return "none"
    # Actual maps and masks distinguish different trajectories at the same r.
    return digest({**{k: v for k, v in history.items() if k not in ("matches", "valid", "diagnostics")},
                   "matches": history["matches"].tolist(), "valid": history["valid"].tolist()})


def feature_config(model_id, timestep, img_size, group):
    return {"model": model_identity(model_id), "timestep": timestep,
            "img_size": list(img_size), "group": group, "ensemble_size": 8,
            "preprocess": "PIL_RGB_resize_default", "flatten": "row_major_yx"}


def reuse_cache_root(root, options):
    return os.path.join(root, "rcm_v1", digest(options.metadata())) if options.active else root


def frozen_graph(features, root, identity, options, grid_shape, batch_index=0, round_index=0):
    """Persist Fc0 and undirected edges; never reconstruct from a later Ic(r)."""
    key = dict(identity=identity, grid=list(grid_shape), channels=features.shape[-1],
               batch_index=batch_index, negatives=options.reuse_negatives_per_query,
               threshold=options.reuse_negative_cos_threshold, seed=options.reuse_graph_seed,
               version="frozen_proxy_graph_v1")
    path = os.path.join(root, digest(key) + ".pkl")
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            import pickle
            payload = pickle.load(handle)
        if payload["key"] != key or payload["features"].shape != features.shape:
            raise ValueError("Frozen content graph cache identity mismatch.")
        return payload["edges"]
    if round_index > 0:
        raise ValueError("Missing first-round frozen content graph; refusing to use current content.")
    frozen, edges = build_negative_graph(features, options.reuse_negatives_per_query,
        options.reuse_negative_cos_threshold, options.reuse_graph_seed)
    os.makedirs(root, exist_ok=True)
    import pickle
    # Replace atomically so interrupted writes cannot look like a graph hit.
    temporary = path + f".{os.getpid()}.tmp"
    with open(temporary, "wb") as handle:
        pickle.dump(dict(key=key, features=frozen, edges=edges), handle)
    os.replace(temporary, path)
    return edges


def manifest_path(root, metric, k, lambda_pos):
    return os.path.join(match_cache_root(root, metric, k, lambda_pos), "manifest.json")


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


def read_manifest(root, metric, k, lambda_pos=0.0):
    with open(manifest_path(root, metric, k, lambda_pos)) as handle:
        manifest = json.load(handle)
    if manifest.get("version") != 2:
        raise ValueError("Unsupported match manifest; rerun precompute_matches.")
    return manifest


def find_record(manifest, content_name, style_name, group):
    candidates = [record for record in manifest["records"]
                  if record["content_name"] == os.path.basename(content_name)
                  and record["reference_name"] == os.path.basename(style_name)
                  and record["metadata"]["feature"]["group"] == group]
    # Offline diagnostics may name the actual intermediate instead of I_s.
    if not candidates:
        candidates = [record for record in manifest["records"]
                      if record["content_name"] == os.path.basename(content_name)
                      and record["intermediate_name"] == os.path.basename(style_name)
                      and record["metadata"]["feature"]["group"] == group]
    if len(candidates) != 1:
        raise ValueError("Missing or ambiguous match identity; rerun precomputation for this pair/configuration.")
    return candidates[0]


def check_record(record, *, metric, k, lambda_pos, expected=None):
    metadata = record["metadata"]
    if (metadata["metric"], metadata["k"], metadata["lambda_pos"]) != (metric, k, lambda_pos):
        raise ValueError("Match cache metric/k/lambda_pos mismatch.")
    for key in ("content", "intermediate", "reference"):
        identity = metadata[key]
        if image_identity(identity["path"]) != identity:
            raise ValueError(f"Match cache {key} image changed; rerun precomputation.")
    if expected is not None:
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"Match cache {key} mismatch; rerun precomputation.")


def precompute_scoped(runner, cnt_dir, sty_dir, output_dir, model_id, t, img_size,
                      metric, k, lambda_pos, context=None, reuse=ReuseOptions()):
    """Once per pair/group/r: full features -> selection -> raw scores + small state."""
    context = context or {}
    graph_root = context.get("reuse_graph_root", os.path.join(output_dir, "reuse_graphs"))
    output_dir = reuse_cache_root(output_dir, reuse)
    round_index = context.get("round", 0)
    previous = context.get("previous", {}) if lambda_pos else {}  # no history load at lambda=0
    reference_dir = context.get("reference_dir", sty_dir)
    records = []
    for group in runner.MATCH_LAYER_GROUPS:
        featurizer = None
        try:
            for content_name in runner.list_image_files(cnt_dir):
                for reference_name in runner.list_image_files(reference_dir):
                    intermediate_name = (f"{runner.stem(reference_name)}_stylized_{runner.stem(content_name)}.png"
                                         if context.get("cycle") else reference_name)
                    content_path = os.path.join(cnt_dir, content_name)
                    reference_path = os.path.join(reference_dir, reference_name)
                    intermediate_path = os.path.join(sty_dir, intermediate_name)
                    feature = feature_config(model_id, t, img_size, group)
                    identity = {"pair": context.get("pair", [image_identity(content_path), image_identity(reference_path)]),
                                "reference": image_identity(reference_path), "feature": feature,
                                "trajectory": context.get("trajectory", "single_round"),
                                "threshold": context.get("low_threshold", 0.4) if group == 1 else runner.HIGH_RES_MATCH_THRESHOLD}
                    history = previous.get(group)
                    if lambda_pos and round_index > 0 and history is None:
                        raise ValueError(f"Missing history for outer round {round_index}, group {group}.")
                    if history is not None:
                        if not isinstance(history, dict) or not {"grid_shape", "reference_shape"} <= history.keys():
                            raise ValueError("Corrupt history: missing grid metadata.")
                        validate_history(history, history["grid_shape"], history["reference_shape"], identity, round_index)
                    metadata = {"version": 2, "metric": metric, "k": k, "lambda_pos": lambda_pos,
                                "round": round_index, "feature": feature,
                                "content": image_identity(content_path), "reference": image_identity(reference_path),
                                "intermediate": image_identity(intermediate_path),
                                "history": history_digest(history), "identity": identity, "score_type": "raw_cosine"}
                    graph_identity = None
                    if reuse.active:
                        graph_identity = {"pair": identity["pair"], "reference": identity["reference"],
                                          "feature": feature, "trajectory": identity["trajectory"]}
                        metadata.update(reuse=reuse.metadata(), reuse_graph_identity=graph_identity)
                    folder = os.path.join(match_cache_root(output_dir, metric, k, lambda_pos), "jobs", digest(metadata))
                    os.makedirs(folder, exist_ok=True)
                    paths = {key: os.path.join(folder, name) for key, name in (
                        ("matches", "matches.pkl"), ("scores", "cos_sim_scores.pkl"), ("state", "state.pkl"))}
                    meta_path = os.path.join(folder, "metadata.json")
                    if all(os.path.isfile(p) for p in [*paths.values(), meta_path]):
                        with open(meta_path) as handle:
                            if json.load(handle) != metadata:
                                raise ValueError("Corrupt match metadata.")
                        state = runner.load_pickle(paths["state"])
                        validate_history(history, state["grid_shape"], state["reference_shape"], identity, round_index)
                        print(f"Using scoped matches: {folder}")
                    else:
                        if featurizer is None:
                            featurizer = runner.SDFeaturizer4Eval(sd_id=model_id, null_prompt="", cat_list=[])
                        matches, scores, state = runner.match_features_all_pixels(
                            featurizer, content_path, intermediate_path, img_size=img_size,
                            t=t, up_ft_index=group, match_metric=metric, csls_k=k,
                            lambda_pos=lambda_pos, history=history, history_identity=identity,
                            round_index=round_index, return_state=True,
                            acceptance_threshold=identity["threshold"],
                            **(dict(reuse=reuse, reuse_graph_root=graph_root,
                                    reuse_graph_identity=graph_identity) if reuse.active else {}))
                        runner.save_pickle(matches, paths["matches"])
                        runner.save_pickle(scores, paths["scores"])
                        runner.save_pickle(state, paths["state"])
                        write_json(meta_path, metadata)
                    records.append({"content_name": content_name, "reference_name": reference_name,
                                    "intermediate_name": intermediate_name, "metadata": metadata,
                                    "diagnostics": state.get("diagnostics", {}), **paths})
        finally:
            del featurizer
            runner.clear_cuda_cache()
    manifest = {"version": 2, "records": records}
    write_json(manifest_path(output_dir, metric, k, lambda_pos), manifest)
    print(f"Match manifest: {manifest_path(output_dir, metric, k, lambda_pos)}")
    return manifest


def inversion_cache_path(runner, args, cache_dir, image_path, suffix):
    if not (getattr(args, "_isolated_matching", False) or
            (getattr(args, "mode", "matched") != "basic" and getattr(args, "match_metric", "cosine") == "csls")):
        return runner.cached_feature_path(cache_dir, os.path.basename(image_path), suffix)
    if not cache_dir:
        return ""
    config = {key: getattr(args, key) for key in (
        "H", "W", "C", "f", "ddim_inv_steps", "save_feat_steps", "start_step", "ddim_eta",
        "attn_layer", "precision", "gamma", "T")}
    config.update(ckpt=model_identity(args.ckpt), model_config=model_identity(args.model_config), seed=22)
    folder = os.path.join(cache_dir, "inversion_v2", digest(config))
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{file_digest(image_path)}_{suffix}.pkl")
