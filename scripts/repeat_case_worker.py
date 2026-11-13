"""Private per-round worker; the parent owns the wall deadline and scoring."""
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.repeat_case import _one
from agent_mfem.accuracy import AccuracyPolicy
from agent_mfem.dsl import HeatDSL
from agent_mfem.result_review import ReviewPolicy


async def run(config_path):
    config = json.loads(Path(config_path).read_text())
    workdir = Path(config.pop('workdir'))
    config['accuracy_policy'] = AccuracyPolicy.model_validate(config['accuracy_policy'])
    if config.get('result_review_policy') is not None:
        config['result_review_policy'] = ReviewPolicy.model_validate(config['result_review_policy'])
    if config.get('initial_dsl') is not None:
        config['initial_dsl'] = HeatDSL.model_validate(config['initial_dsl'])
    result = await _one(workdir=workdir, **config)
    target = workdir / 'worker_result.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(target)


if __name__ == '__main__':
    asyncio.run(run(sys.argv[1]))
