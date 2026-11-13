"""Evaluate existing Agent/Codex artifacts using the same frozen contract; no API/solve."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agent_mfem.benchmark_acceptance import digest, evaluate_run, load_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--layout', choices=('repeat', 'agent', 'codex'), required=True)
    parser.add_argument('--prompt', type=Path, help='saved original NL, for identity verification')
    parser.add_argument('--output-dir', type=Path, help='new report directory; never overwrite historical results')
    args = parser.parse_args()
    if load_contract(args.case) is None:
        parser.error('尚未注册该用例的共同验收契约；目前支持 case113、case116、case119')
    result = evaluate_run(args.case, args.run_dir, args.layout,
                          prompt_sha256=digest(args.prompt) if args.prompt else None)
    target = args.output_dir or ROOT/'workspace/common_acceptance'/(
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid4().hex[:8])
    target.mkdir(parents=True, exist_ok=False)
    (target/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(f"{args.case}: {result['overall'].upper()}")
    for check in result['checks']:
        if check['status'] != 'pass':
            print(f"  {check['status']}: {check['name']} {check['message']}")
    print(f"Report: {(target/'report.json').resolve()}")
    return {'pass':0,'fail':1,'error':2,'incomplete':3}[result['overall']]


if __name__ == '__main__':
    raise SystemExit(main())
