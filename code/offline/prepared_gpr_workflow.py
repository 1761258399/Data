"""Repository entry points for exact, prepared 32-feature training events."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OFFLINE = Path(__file__).resolve().parent


def uses_prepared_training(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/raw/train.csv')
    args, _ = parser.parse_known_args(argv)
    if not args.train.is_file():
        return False
    with args.train.open(encoding='utf-8-sig', newline='') as stream:
        return 'PreparedSampleSchemaVersion' in next(csv.reader(stream), [])


def _parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/raw/train.csv')
    parser.add_argument('--test', type=Path, default=ROOT / 'data/raw/test.csv')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/EN3_GPR32_2000.pkl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blas-threads', type=int, default=4)
    return parser


def _configure(parser, args):
    if args.blas_threads < 1:
        parser.error('--blas-threads must be positive')
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[key] = str(args.blas_threads)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONUNBUFFERED'] = '1'
    for name in ['train', 'test']:
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file():
            parser.error(f'{name} data file does not exist: {path}')
        setattr(args, name, path)
    if args.train == args.test:
        parser.error('Training and test files must be different')
    args.output = args.output.expanduser().resolve()
    args.model = args.model.expanduser().resolve()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error('--output must be a new or empty directory')
    if args.model in {args.train, args.test}:
        parser.error('The model path must not overwrite an input data file')


def _validate_pair(args):
    # Import after BLAS limits are configured. Prepared events are read directly;
    # their neighbours must never be reinterpreted as adjacent raw boundaries.
    import train_gpr_from_pose_data as native
    options = dict(step_limit=0.5, motion_mismatch_limit=0.4,
                   span_steps=[1], ndi_edge_guard=2, model_format_version=9)
    train, training = native.build_samples_from_csvs([args.train], **options)
    test, testing = native.build_samples_from_csvs([args.test], **options)
    if not set(training['session_ids']).isdisjoint(testing['session_ids']):
        raise ValueError('Training and test sessions overlap')
    for key in ['calibration_version', 'condition_signature']:
        if training[key] != testing[key]:
            raise ValueError(f'Training and test {key} differ')
    if any(len(sample['features']) != 32 for sample in train + test):
        raise ValueError('This workflow requires 32-feature format9 samples')
    return dict(training_events=len(train), test_events=len(test), feature_dimension=32,
                training_source=training, test_source=testing,
                training_file=str(args.train), test_file=str(args.test),
                train_test_sessions_disjoint=True,
                feature_names=native.feature_names_for_model_format(9))


def main_train(argv=None):
    parser = _parser('Train ordinary GPR on the exact prepared 32-feature events.')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-restarts', type=int, default=0)
    parser.add_argument('--optimizer-maxiter', type=int, default=100)
    parser.add_argument('--heartbeat-seconds', type=float, default=15.0)
    parser.add_argument('--overwrite-model', action='store_true')
    args = parser.parse_args(argv)
    _configure(parser, args)
    if args.n_restarts < 0 or args.optimizer_maxiter < 1 or args.heartbeat_seconds <= 0:
        parser.error('Invalid optimizer or heartbeat setting')
    if not args.prepare_only and args.model.exists() and not args.overwrite_model:
        parser.error('Model exists; choose a new path or use --overwrite-model')
    summary = _validate_pair(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'prepared_dataset_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.prepare_only:
        print(json.dumps({
            'training_events': summary['training_events'],
            'test_events': summary['test_events'],
            'feature_dimension': summary['feature_dimension'],
            'train_test_sessions_disjoint': True,
            'summary_file': str(args.output / 'prepared_dataset_summary.json')
        }, ensure_ascii=False, indent=2))
        return
    args.model.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(OFFLINE / 'train_gpr_from_pose_data.py'),
               '--train-csv', str(args.train), '--test-csv', str(args.test),
               '--train-model', '--estimator-family', 'gpr', '--kernel-mode', 'ard',
               '--feature-transform', 'raw', '--max-train-samples', '0',
               '--target-outlier-z', '0', '--step-limit', '0.5',
               '--motion-mismatch-limit', '0.4', '--ndi-edge-guard', '2', '--span-steps', '1',
               '--seed', str(args.seed), '--gpr-restarts', str(args.n_restarts),
               '--optimizer-maxiter', str(args.optimizer_maxiter),
               '--heartbeat-seconds', str(args.heartbeat_seconds), '--print-limit', '0',
               '--outdir', str(args.output), '--model-name', str(args.model)]
    subprocess.run(command, check=True)


def main_evaluate(argv=None):
    parser = _parser('Predict every independent test event with a saved 32-feature model.')
    args = parser.parse_args(argv)
    _configure(parser, args)
    if not args.model.is_file():
        parser.error(f'Model does not exist: {args.model}')
    summary = _validate_pair(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'prepared_dataset_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    command = [sys.executable, str(OFFLINE / 'predict_gpr_from_saved_model.py'),
               '--csv', str(args.test), '--test-only', '--model-path', str(args.model),
               '--predict-split', 'test', '--max-predict-samples', '0',
               '--step-limit', '0.5', '--motion-mismatch-limit', '0.4',
               '--ndi-edge-guard', '2', '--span-steps', '1', '--print-limit', '0',
               '--outdir', str(args.output)]
    subprocess.run(command, check=True)
