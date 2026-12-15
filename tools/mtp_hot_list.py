#!/usr/bin/env python3
"""Hot vocabulary of the MTP draft head, step 2 of 2: token frequencies of the corpus of mtp_hot_corpus.py with the
model's own tokenizer, then the N most frequent ids plus every special/added token, one id per line, sorted.

usage: mtp_hot_list.py CORPUSDIR OUT.txt [MODEL_DIR] [N]   (default N 65536; needs transformers, e.g. in qengine:dev:
  docker run --rm -v $MODEL:/model:ro -v $PWD:/w -w /w --entrypoint python3 qengine:dev tools/mtp_hot_list.py corpus data/mtp_hot64.txt)
"""
import json, os, sys, glob, collections
CORP, OUTF = sys.argv[1], sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else '/model'
NHOT = int(sys.argv[4]) if len(sys.argv) > 4 else 65536
import transformers.dynamic_module_utils as _dmu
_ci = _dmu.check_imports
def _opt(f):
    try: return _ci(f)
    except ImportError as e:
        if 'xgrammar' in str(e): return _dmu.get_relative_imports(f)
        raise
_dmu.check_imports = _opt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
cnt = collections.Counter(); per = {}
for f in sorted(glob.glob(CORP + '/*.txt')):
    t = open(f).read(); c = collections.Counter()
    for i in range(0, len(t), 200000): c.update(tok.encode(t[i:i + 200000], add_special_tokens=False))
    per[os.path.basename(f)] = sum(c.values()); cnt.update(c)
print('corpus tokens', sum(cnt.values()), 'distinct', len(cnt), per, flush=True)
special = sorted(set(getattr(tok, 'all_special_ids', [])) | set(int(k) for k in (getattr(tok, 'added_tokens_decoder', {}) or {}).keys()))
hot = sorted(set([i for i, _ in cnt.most_common()][:NHOT]) | set(special))  # same order and cut as the committed list
open(OUTF, 'w').write('\n'.join(map(str, hot)) + '\n')
print('%s: %d ids (%d most frequent + %d special)' % (OUTF, len(hot), min(NHOT, len(cnt)), len(special)), flush=True)
