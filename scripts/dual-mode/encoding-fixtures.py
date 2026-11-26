"""Write token IDs and readout positions from the pinned original D1A encoder."""
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from d1a.core.api import SystemOneRequest, to_record
from d1a.core.encoding import SERVE_MAX_BRANCH, SERVE_MAX_STATE, encode

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tokenizer", type=Path)
parser.add_argument("cases", type=Path, nargs="+")
args = parser.parse_args()
tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
for path in args.cases:
    for line in path.read_text().splitlines():
        case = json.loads(line)
        request = SystemOneRequest.model_validate(case["request"])
        expected = {}
        for qid, question in request.questions.items():
            record, _ = to_record(request.model_copy(update={"questions": {qid: question}}))
            enc = encode(tok, record, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH, strict=True)
            expected[qid] = dict(ids=enc["ids"], markers=enc["opt_idx"][0], pointer=enc["decide_idx"][0])
        print(json.dumps(dict(id=case["id"], request=case["request"], expected=expected), ensure_ascii=False))
