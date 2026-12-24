"""C²Style: complete CAM + PCM inference for one content/style pair."""
import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent

MODEL_ARGS = dict(
    match_metric='csls', csls_k=10, lambda_pos=.05, gamma=.75, T=1.5,
    weight_low=.6, weight_high=.6, cos_sim_threshold=.4,
    enable_reuse_conflict=True, lambda_reuse=.05, reuse_topk=8,
    reuse_negatives_per_query=8, reuse_negative_cos_threshold=.2,
    reuse_refine_steps=2, reuse_graph_seed=0,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--content', type=Path, required=True)
    parser.add_argument('--style', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New directory for this independent trajectory.')
    parser.add_argument('--rounds', type=int, default=4,
                        help='Maximum complete cycles (default: 4).')
    parser.add_argument('--selection-policy', choices=('v4', 'fixed'), default='v4')
    parser.add_argument('--ckpt', type=Path,
                        default=ROOT / 'models/ldm/stable-diffusion-v1/model.ckpt')
    parser.add_argument('--model-id', default=str(ROOT / 'models/sd2_1'))
    parser.add_argument('--vgg-weights', type=Path,
                        default=ROOT / 'models/metrics/vgg19-dcbb9e9d.pth')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print configuration without loading models or reading images.')
    return parser


def prepare_spec(options):
    if isinstance(options.rounds, bool) or not isinstance(options.rounds, int) or options.rounds < 1:
        raise ValueError('--rounds must be a positive integer.')
    spec = dict(project='C²Style', model='CAM + PCM', rounds=options.rounds,
                selection_policy=options.selection_policy, seed=22, image_size=512,
                ddim_steps=50, start_step=49, spatial_lambda=1., high_threshold=.55,
                args=dict(MODEL_ARGS))
    if options.selection_policy == 'v4':
        if options.rounds < 2:
            raise ValueError('V4 needs at least two complete cycles; use --selection-policy fixed for one cycle.')
        policy = json.loads((ROOT / 'configs/quality_v4.json').read_text(encoding='utf-8'))
        policy['max_steps'] = options.rounds
        spec['quality_policy'] = policy
    return spec


def install_components(runner, spec, content, style, output, vgg_weights):
    from c2style import pcm
    # Preserve the existing cold path, avoiding large serialized inversion caches.
    runner.inversion_cache_path = lambda *args, **kwargs: ''
    runner.HIGH_RES_MATCH_THRESHOLD = spec['high_threshold']
    pcm.install(runner, content, spec['spatial_lambda'], output / 'spatial_state')
    if spec['selection_policy'] == 'v4':
        from c2style.selection_v4 import PerceptualProgressController, VGGMeasurements
        measurements = VGGMeasurements(content, style, vgg_weights)
        return lambda **settings: PerceptualProgressController(measurements, **settings)
    return None


def run(options):
    spec = prepare_spec(options)
    if options.dry_run:
        print(json.dumps(spec, ensure_ascii=False, indent=2))
        return
    if not options.content.is_file() or not options.style.is_file():
        raise FileNotFoundError('Both --content and --style must be image files.')
    if not options.ckpt.is_file():
        raise FileNotFoundError('Supply the external SD v1.4 checkpoint with --ckpt.')
    if spec['selection_policy'] == 'v4' and not options.vgg_weights.is_file():
        raise FileNotFoundError('V4 requires the external VGG19 checkpoint; use --vgg-weights.')
    output = options.output_dir.resolve()
    if output.exists():
        raise FileExistsError('Use a new --output-dir for each image pair: ' + str(output))

    # One pair per process isolates correspondence history and latent anchors.
    import run as runner
    from outer_transfer import run_outer_transfer
    from c2style.cam import configure
    from c2style.io import canonical_content, identity, write_json

    output.mkdir(parents=True, exist_ok=False)
    for role, source in (('content', options.content), ('style', options.style)):
        folder = output / 'inputs' / role
        folder.mkdir(parents=True)
        canonical_content(source, (512, 512)).save(folder / (role + '.png'))
    content = output / 'inputs/content/content.png'
    style = output / 'inputs/style/style.png'
    controller_factory = install_components(
        runner, spec, content, style, output, options.vgg_weights.resolve())
    model_id = str(Path(options.model_id).resolve()) if Path(options.model_id).exists() else options.model_id
    parser = runner.build_parser()
    args = parser.parse_args([
        '--mode', 'cycle', '--cnt', str(content.parent), '--sty', str(style.parent),
        '--output_path', str(output / 'work'), '--precomputed', str(output / 'matches'),
        '--output_feat', str(output / 'features'), '--outer_rounds', str(options.rounds),
        '--ckpt', str(options.ckpt.resolve()), '--model_id', model_id,
    ])
    for key, value in spec['args'].items():
        setattr(args, key, value)
    configure(args, spec)
    runner.validate_args(parser, args)
    if spec['selection_policy'] == 'v4':
        args._outer_quality = spec['quality_policy']
    reports = run_outer_transfer(args, runner, controller_factory=controller_factory)
    if len(reports) != 1:
        raise RuntimeError('Expected exactly one image pair per process.')
    report = json.loads(Path(reports[0]).read_text(encoding='utf-8'))
    selected = (report['quality_control']['best']['step']
                if spec['selection_policy'] == 'v4' else len(report['rounds']))
    cycles = output / 'cycles'
    cycles.mkdir()
    candidates = []
    for record in report['rounds']:
        cycle = record['r'] + 1
        destination = cycles / f'cycle_{cycle:02d}.png'
        shutil.copyfile(record['output']['path'], destination)
        candidates.append(dict(cycle=cycle, output=identity(destination), selected=cycle == selected,
                               sobel=record['sobel_to_original'], rgb_gram=record['gram_to_reference']))
    shutil.copyfile(candidates[selected - 1]['output']['path'], output / 'final.png')
    write_json(output / 'generation.json', dict(
        project='C²Style', spec=spec, generated_cycles=len(candidates), selected_cycle=selected,
        candidates=candidates, output=identity(output / 'final.png'), report=reports[0],
        models=dict(checkpoint=str(options.ckpt.resolve()), matching_model=model_id,
                    vgg_weights=str(options.vgg_weights.resolve()) if spec['selection_policy'] == 'v4' else None),
        inputs={role: identity(output / 'inputs' / role / (role + '.png')) for role in ('content', 'style')},
    ))
    print('C²Style complete:', output / 'final.png')


if __name__ == '__main__':
    run(build_parser().parse_args())
