#!/usr/bin/env python3
"""Public corpus for the MTP draft head's hot vocabulary (data/mtp_hot64.txt), step 1 of 2.

usage: mtp_hot_corpus.py OUTDIR      (network access; then mtp_hot_list.py OUTDIR data/mtp_hot64.txt)

Sources, all public and unrelated to any benchmark or evaluation prompt: 12 Project Gutenberg books (French and
English), random Wikipedia articles (fr, en, zh, es, de; plain-text extracts, fetched slowly because the API
rate-limits bursts), the README files of 50 well-known GitHub projects (markdown, shell, SQL, several languages) and
6 MB of the CPython 3.12 standard library (/usr/lib/python3.12). The Wikipedia articles are drawn at random, so a
new run gives a slightly different list; the committed list is the reference (14/12/2026).
"""
import glob, json, os, random, sys, time, urllib.parse, urllib.request
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
UA = {'User-Agent': 'corpus-fetch/1.0 (research script)'}
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read().decode('utf-8', 'replace')
for i in (17489, 13951, 14155, 5097, 4650, 800, 1342, 2701, 84, 11, 98, 1661):
    p = '%s/gut_%d.txt' % (OUT, i)
    if os.path.exists(p): continue
    try:
        t = get('https://www.gutenberg.org/cache/epub/%d/pg%d.txt' % (i, i))
        a, b = t.find('*** START'), t.find('*** END')
        t = t[t.find('\n', a) + 1 if a >= 0 else 0: b if b > 0 else len(t)]
        open(p, 'w').write(t); print('gutenberg', i, len(t), 'fr' if t.count(' le ') > t.count(' the ') else 'en', flush=True)
    except Exception as e: print('gutenberg', i, 'FAIL', e, flush=True)
    time.sleep(1)
for lang in ('fr', 'en', 'zh', 'es', 'de'):
    p = '%s/wiki2_%s.txt' % (OUT, lang); parts = []
    for k in range(20):
        q = urllib.parse.urlencode({'action': 'query', 'format': 'json', 'generator': 'random', 'grnnamespace': 0, 'grnlimit': 20,
                                    'prop': 'extracts', 'explaintext': 1, 'exlimit': 20, 'exintro': 0})
        for att in range(3):
            try:
                d = json.loads(get('https://%s.wikipedia.org/w/api.php?%s' % (lang, q)))
                parts += [pg.get('extract', '') for pg in d.get('query', {}).get('pages', {}).values()]; break
            except Exception as e: time.sleep(10)
        time.sleep(3)
    open(p, 'w').write('\n\n'.join(parts)); print('wiki', lang, len(parts), 'articles', sum(map(len, parts)), 'chars', flush=True)
repos = ['torvalds/linux/master/README', 'python/cpython/main/README.rst', 'pallets/flask/main/README.md', 'django/django/main/README.rst',
         'psf/requests/main/README.md', 'numpy/numpy/main/README.md', 'pandas-dev/pandas/main/README.md', 'docker/compose/main/README.md',
         'kubernetes/kubernetes/master/README.md', 'golang/go/master/README.md', 'rust-lang/rust/master/README.md', 'nodejs/node/main/README.md',
         'facebook/react/main/README.md', 'vuejs/core/main/README.md', 'microsoft/vscode/main/README.md', 'ohmyzsh/ohmyzsh/master/README.md',
         'postgres/postgres/master/README.md', 'sqlite/sqlite/master/README.md', 'redis/redis/unstable/README.md', 'nginx/nginx/master/README',
         'ansible/ansible/devel/README.md', 'tensorflow/tensorflow/master/README.md', 'pytorch/pytorch/main/README.md', 'scikit-learn/scikit-learn/main/README.rst',
         'jekyll/jekyll/master/README.markdown', 'git/git/master/README.md', 'neovim/neovim/master/README.md', 'tmux/tmux/master/README',
         'curl/curl/master/README.md', 'ggerganov/llama.cpp/master/README.md', 'huggingface/transformers/main/README.md', 'fastapi/fastapi/master/README.md',
         'tiangolo/sqlmodel/main/README.md', 'sveltejs/svelte/main/README.md', 'denoland/deno/main/README.md', 'apache/spark/master/README.md',
         'elastic/elasticsearch/main/README.asciidoc', 'grafana/grafana/main/README.md', 'prometheus/prometheus/main/README.md', 'home-assistant/core/dev/README.rst',
         'freeCodeCamp/freeCodeCamp/main/README.md', 'EbookFoundation/free-programming-books/main/README.md', 'jwasham/coding-interview-university/main/README.md',
         'donnemartin/system-design-primer/master/README.md', 'trimstray/the-book-of-secret-knowledge/master/README.md', 'sindresorhus/awesome/main/readme.md',
         'public-apis/public-apis/master/README.md', 'kamranahmedse/developer-roadmap/master/readme.md', 'jwasham/coding-interview-university/main/translations/README-fr.md',
         'ryanmcdermott/clean-code-javascript/master/README.md', 'goldbergyoni/nodebestpractices/master/README.md', 'airbnb/javascript/master/README.md']
p = '%s/github_md.txt' % OUT; parts = []
for r in repos:
    try: parts.append(get('https://raw.githubusercontent.com/' + r))
    except Exception as e: print('github', r, 'FAIL', e, flush=True)
    time.sleep(0.3)
open(p, 'w').write('\n\n'.join(parts)); print('github', len(parts), 'files', sum(map(len, parts)), 'chars', flush=True)

p = '%s/py_stdlib.txt' % OUT
if not os.path.exists(p):
    fs = sorted(glob.glob('/usr/lib/python3.12/**/*.py', recursive=True)); random.Random(1).shuffle(fs)
    s, n = [], 0
    for f in fs:
        try: t = open(f).read()
        except Exception: continue
        s.append(t); n += len(t)
        if n > 6_000_000: break
    open(p, 'w').write('\n'.join(s)); print('python stdlib', len(s), 'files', n, 'chars', flush=True)
