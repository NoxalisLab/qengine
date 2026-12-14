import json, time, urllib.request, hashlib
def stream(url, model, prompt, max_new, temp, seed, timeout=1200):
    """One streamed chat request. Client-side timing. Returns a dict."""
    b = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': max_new, 'temperature': temp,
         'stream': True, 'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'enable_thinking': False}}
    if temp > 0:
        b.update(top_k=20, top_p=0.95, seed=seed)
    req = urllib.request.Request(url + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); first = None; usage = None; parts = []; finish = None; nchunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            d = json.loads(line[5:])
            if d.get('usage'):
                usage = d['usage']
            if d.get('choices'):
                ch = d['choices'][0]
                piece = (ch.get('delta') or {}).get('content') or ''
                if piece:
                    if first is None:
                        first = time.time()
                    parts.append(piece); nchunks += 1
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
    t1 = time.time(); text = ''.join(parts)
    ct = (usage or {}).get('completion_tokens', 0); pt = (usage or {}).get('prompt_tokens', 0)
    first = first or t1
    return {'t_start': round(t0, 3), 'ttft_s': round(first - t0, 3), 'total_s': round(t1 - t0, 3),
            'decode_s': round(t1 - first, 3), 'completion_tokens': ct, 'prompt_tokens': pt,
            'decode_tok_s': round(ct / max(1e-6, t1 - first), 2), 'end_to_end_tok_s': round(ct / max(1e-6, t1 - t0), 2),
            'finish_reason': finish, 'chunks': nchunks, 'chars': len(text),
            'text_sha1': hashlib.sha1(text.encode()).hexdigest()[:12], 'text_head': text[:160]}
