"""Repair an unstarted learning import offline, without replacing its directory."""
import argparse
import json
from pathlib import Path

from evovideo_skill.benchmarks import BenchmarkSuite
from evovideo_skill.conditioning_continuation import repair_import
from evovideo_skill.evolution_data import stratified_task_split
from evovideo_skill.h3_api import portable_interprocess_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    with portable_interprocess_lock(args.run_dir / '.lock', timeout_seconds=1):
        audit = json.loads((args.run_dir / 'learning_import.json').read_text())
        config = json.loads((args.run_dir / 'continuation_config.json').read_text())
        tasks = BenchmarkSuite.from_file(config['task_file']).tasks
        with portable_interprocess_lock(Path(audit['source']) / '.lock', timeout_seconds=1):
            result = repair_import(args.run_dir, stratified_task_split(tasks))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
