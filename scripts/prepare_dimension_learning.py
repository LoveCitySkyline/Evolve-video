"""Rebuild learning from a completed pilot and prepare a same-budget continuation, offline."""
import argparse
import json
from pathlib import Path
from evovideo_skill.benchmarks import BenchmarkSuite
from evovideo_skill.evolution_data import stratified_task_split
from evovideo_skill.conditioning_continuation import prepare
from evovideo_skill.h3_api import portable_interprocess_lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True, help='Original pilot config (fallback for uncaptured runtime fields)')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--max-searches', type=int, required=True, help='Total iterations including those already finished')
    args = p.parse_args()
    with portable_interprocess_lock(args.run_dir / '.lock', timeout_seconds=1):
        protocol = json.loads((args.run_dir / 'protocol.json').read_text())
        original = json.loads(args.config.read_text())
        # Effective source config includes past CLI overrides. The importer
        # restores captured runtime settings over this file's fallback values;
        # normal startup still checks all resolved model/tool/verifier settings.
        config = {**protocol['config'], 'runtime': original.get('runtime', {}),
                  'max_searches': args.max_searches}
        tasks = BenchmarkSuite.from_file(config['task_file']).tasks
        dataset = stratified_task_split(tasks)
        result = prepare(args.run_dir, args.output_dir, config, dataset)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
