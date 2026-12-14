# Benchmarks and proofs

Everything here runs on the head node with Python 3 and its standard library, against the HTTP API.
Site values come from `../package/qengine.conf`. `URL` below is `http://127.0.0.1:<API_PORT>` and
`MODEL` the served name (`qengine` in the configuration template).

The two machines hold one engine at a time. A comparison is therefore always: start engine A, measure,
stop it, start engine B, measure with **the same script**, the same day.

| File | Purpose | Needs |
|---|---|---|
| `reproduce.py` | one command: the published table re-measured, plus the sound benchmark, in one JSON | service running |
| `speed.py` | decode speed, concurrency sweep, time to first token, multi-turn; any OpenAI-compatible endpoint | an endpoint |
| `agents.py` | four agents build and test a small project | endpoint, Docker for the sandbox |
| `outputs.py` | 24 greedy / 24 seeded generations with token ids; samples for `dist.py`; `diff` | service, `return_token_ids` |
| `reread.py` | a reference engine re-reads qengine's greedy tokens; reference samples | a vLLM endpoint |
| `dist.py` | sampling-distribution tests on those samples | files only |
| `fidelity/` | teacher-forced fidelity against an FP32 reference | see below |
| `offline_tp2.sh` | runs `qengine score`, `dump` or `generate` on both nodes | service stopped |
| `page/` | HTML page replaying recorded four-agent builds | files only |
| `prompts.py`, `published.json` | the prompts; the published figures with their sources and defects | |
| `../tests/` | `exactness_test.py`, `seeded_test.py`, `sampler_test.py`, `api_test.py` | service running |

## 1. The published table

```bash
python3 reproduce.py --out results.json                       # under an hour (estimate)
python3 reproduce.py --full --out results.json                # all prompts, 4000-token runs: several hours
python3 reproduce.py --agents-runs 5 --sandbox-image IMAGE --out results.json
```

The file records the engine commit, the commit the installed binary was built from, the sha256 of the
binary on each node, of NCCL and of the draft head, every `QE_*` setting, and for each machine the
GPU, driver, CPU, memory, kernel, OS, link speed and MTU (no host name, no address). Durations above
are estimates from the token counts, not measurements.

It prints two groups of rows. "Published method" repeats what was done on 13 December 2026 so that the
figures can be compared; the group below it is the method to quote from now on.

## 2. Speed (`speed.py`)

```bash
python3 speed.py --url URL --model MODEL --conf ../package/qengine.conf --out qengine.json
python3 speed.py --url VLLM_URL --model VLLM_MODEL --engine-note "vLLM tuned: baselines/vllm/bin/serve.py start, image …" --out vllm.json
```

- One client-side timer for every engine: streaming, decode speed = `usage.completion_tokens` divided
  by the time from the first content piece to the last; time to first token reported separately.
- 30 prompts per category (French prose, English prose, code), written for this benchmark after the
  retrained draft head was trained (`prompts.py` explains what that does and does not guarantee).
- 500-token and 4000-token runs; temperature 0 and 0.6; thinking disabled.
- Median, quartiles, minimum and maximum over the prompts, never a single run.
- Concurrency 1, 2, 4, 8 with a different prompt in every stream. 8 exceeds qengine's four slots on
  purpose: the queue then shows in the time to first token.
- Time to first token for prompts of about 1000, 8000 and 32000 tokens (the last one needs
  `MAX_CONTEXT` above 32768, otherwise it is recorded as refused), each with a different text.
- A 10-turn conversation.
- `--legacy` adds the 13 December method. Its four-stream figure at temperature 0 uses one prompt for
  all streams and is not valid for independent streams; the output says so.

Record what you compare with. For qengine, `--conf` stores the settings and the hashes of the binary
and of the draft head. For anything else, describe it in `--engine-note`.

### The vLLM configurations of the published comparison

They are launched by `baselines/vllm/bin/serve.py` of this repository (`config.env` from `baselines/vllm/config.example.env`),
image `vllm/vllm-openai:qwen4` (reported version: vLLM 0.1.dev26393), tensor parallel 2 over the
same link. Flags common to all three, from `baselines/vllm/bin/serve.py`: `--tensor-parallel-size 2
--max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 8192 --enable-chunked-prefill
--gpu-memory-utilization 0.68 --kv-cache-memory 27917287424 --disable-flashinfer-autotune
--enable-prefix-caching --language-model-only`, plus the tool and reasoning parsers.

| Name in the tables | Command | What it is |
|---|---|---|
| vLLM tuned ("best known") | `python3 baselines/vllm/bin/serve.py start` | every patch of `baselines/vllm/patches/manifest.json` mounted; `--speculative-config {"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}`; `--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8` |
| vLLM stock, FP8 cache | `python3 baselines/vllm/bin/serve.py start --no-patch --spec none` | no patch, no speculative decoding, FP8 attention cache |
| vLLM stock, BF16 cache | `python3 baselines/vllm/bin/serve.py start --no-patch --spec none --drop=--kv-cache-dtype --drop=--attention-config.indexer_kv_dtype` | the same without the two FP8 flags |

vLLM proposes drafts with the checkpoint's own MTP head (quantised to NVFP4 in the tuned
configuration); qengine was measured with a retrained head. Not verified here: that the copy of
`baselines/vllm/bin/serve.py` and of the patches on the machines that day was exactly the committed one (the
development tree had uncommitted changes to `baselines/vllm/bin/serve.py` and `baselines/vllm/patches/model.py`).

## 3. The four-agent build (`agents.py`)

```bash
python3 agents.py --url URL --model MODEL --out demo1 --sandbox-image IMAGE [--pylib DIR] [--worker-ssh USER@HOST]
```

Four agents each write one module of a small task manager with its tests, run them, read the failures
and fix them; a last step runs the whole suite and a live smoke test. The generated code runs only in
`docker run --network none` containers of `IMAGE`, which must provide bash, Python 3.12 or later and
pytest (or pass a directory holding pytest with `--pylib`). The published runs used the vLLM image as
sandbox with pytest in such a directory.

It is a demonstration, not a speed result: at temperature 0.6 the agents never write the same code
twice and the wall time follows the number of correction rounds (119 to 678 s over five qengine runs).
`page/build_page.py` turns recorded runs into a self-contained HTML replay.

## 4. Exactness of decoding (`../tests/exactness_test.py`, `../tests/seeded_test.py`)

```bash
python3 ../tests/exactness_test.py run --url URL --model MODEL --out exactness.json            # 1 to 2 h (estimate)
python3 ../tests/exactness_test.py run --url URL --model MODEL --max-tokens 2000 --out exactness-long.json
python3 ../tests/seeded_test.py --url URL --model MODEL --out seeded.json
```

`exactness_test.py`: 214 prompts (8 aimed above 2051 prompt tokens, 8 above 4096; they need
`MAX_CONTEXT` of 8192 or more), temperature 0. Reference: 1 draft, alone. Compared with: 4 and 7
drafts alone, and four concurrent streams with different prompts and draft counts 1 to 7, with
sampled requests mixed in. Any difference is a failure. The service cannot decode without drafts;
the engine's non-speculative mode is `qengine generate`, one prompt per model load:
`--write-generate DIR`, then `offline_tp2.sh generate` and `exactness_test.py check-generate DIR`
compare a few prompts with it (see the script's header for why a difference there is not necessarily
a fault of the drafts).

`seeded_test.py`: same seed alone, with other draft counts, and among four concurrent streams. On an
engine without the sampling correction only the plain repeat is expected to hold; pass
`--schedule-dependent` there.

Compare two builds or two settings:

```bash
python3 outputs.py greedy --url URL --model MODEL --out a_greedy.json     # with build or setting A
python3 outputs.py greedy --url URL --model MODEL --out b_greedy.json     # with B
python3 outputs.py diff a_greedy.json b_greedy.json
```

## 5. Fidelity against an FP32 reference (`fidelity/`)

The question: how far are the engine's next-token predictions from those of the model computed
without rounding of activations? Every engine reads the same tokens (teacher forcing).

```bash
# a. Token file. Needs the checkpoint's tokenizer: run it in the head's runtime image.
docker run --rm --network none -v MODEL_DIR:/model:ro -v REPO:/work:ro -v $PWD:/out --entrypoint python3 \
    QE_IMAGE /work/bench/fidelity/fidelity.py tokens /model /out/probe.tok
# b. qengine, service stopped: steps of 8 positions through the decode kernels.
./offline_tp2.sh score probe.tok score.txt
# c. FP32 reference and the BF16 noise floor, on CPU. Needs PyTorch and a Transformers build that
#    contains the model: the published run used the Python environment of the vLLM image.
docker run --rm --network none -v MODEL_DIR:/model:ro -v REPO:/work:ro -v $PWD:/out --entrypoint python3 \
    VLLM_IMAGE /work/bench/fidelity/hf_reference.py capture --model /model --tokens /out/probe.tok --dtype fp32 --out /out/cap_fp32.json
#    ... the same with --dtype bf16 --out /out/cap_hfbf16.json
# d. Another engine with prompt_logprobs (vLLM), service of that engine running:
python3 fidelity/quality_probe.py capture VLLM_URL VLLM_MODEL cap_vllm.json
# e. Compare.
python3 fidelity/fidelity.py compare cap_fp32.json score.txt --expect-positions 1698
python3 fidelity/fidelity.py compare cap_fp32.json cap_vllm.json
python3 fidelity/fidelity.py paired cap_fp32.json score.txt cap_vllm.json
```

Published figures (8 texts, 1698 positions, `score` mode of build `56d2b9a`, byte-identical score
output re-checked on `09d3f9b`): README, "Exactness", point 4.

That measurement is too small to rank engines and covers one of three arithmetic paths. To do better:

- **More texts.** `fidelity.py texts OUT.jsonl --from-dir YOUR_CORPUS` cuts your own files into
  chunks; `fidelity.py tokens MODEL OUT.tok --texts OUT.jsonl` tokenises them. Aim for 100 texts and
  20000 positions or more. No corpus is shipped: choose one you may redistribute if you publish it.
- **Chat-templated inputs.** A line of the texts file may be `{"name": …, "messages": […]}`: it goes
  through the chat template (`--thinking` for the thinking variant). Or
  `fidelity.py from-outputs q_greedy.json OUT.tok` takes real served sequences (template, prompt and
  generated tokens) from `outputs.py`.
- **The prompt path.** `QE_OFFLINE_ENV="QE_SCORE_CHUNK=512" ./offline_tp2.sh score …` scores through
  the tensor-core prompt path instead of the decode kernels. The 2-to-5-row decode path has no
  scoring mode: it is covered only by the output-identity tests of section 4.
- **Paired bootstrap.** `fidelity.py paired REF A B` resamples texts and gives a 95 % interval on the
  difference between two engines. With 8 texts it warns that the interval is unreliable.
- `bench/fidelity/quality_probe.py capture` only handles the 8 built-in texts; capturing another engine on a
  custom text set needs a small extension of that script (not done).

`hf_reference.py probs` gives the exact sampling probabilities of the first two generated tokens of
four prompts under the FP32 reference, for `dist.py --fp32`.

## 6. Sampling

Two questions, two tests.

*Does drafting change the distribution?* It must not.

```bash
python3 outputs.py dist --url URL --model MODEL --out q_dist.json --samples 1000    # 12 sets of 1000 samples
python3 dist.py q_dist.json --out dist_report.json
```

The line "1 draft per step against 4 drafts per step" must look like the noise-floor line above it
(p-values spread over [0, 1], none tiny). `--native v_dist.json` (from `reread.py sample` against
another engine) and `--fp32 reference.json` add comparisons that are informative only: two engines,
or BF16 and FP32, do not have the same distribution at positions where a token sits at the top-p cut.

*Does the sampler draw from the distribution its own logits define?*

```bash
python3 ../tests/sampler_test.py sample --url URL --model MODEL --out S.json     # 10000 seeds x 32 tokens x 3 prompts, alone: hours
../package/stop.sh && ./offline_tp2.sh dump S.tok D
python3 ../tests/sampler_test.py analyse S.json D --out sampler_report.json
```

Read the header of `sampler_test.py` before quoting its result: the first token of each prompt is
tested against an exact reference; the tokens produced in speculative steps are tested against
logits from another arithmetic path, with a tolerance, because the engine has no mode that writes
decode-path logits.

## 7. A reference engine re-reads qengine's output (`reread.py`)

```bash
python3 outputs.py greedy --url URL --model MODEL --out q_greedy.json      # qengine running
# stop qengine, start vLLM
python3 reread.py reread --url VLLM_URL --model VLLM_MODEL --greedy q_greedy.json --out reread.json
```

Reports, for qengine's tokens and for the reference engine's own greedy tokens, how many are not the
reference engine's first choice when it re-reads them. The second figure is the floor: an engine
whose prompt pass and decode pass round differently disagrees with itself.

## What was imported, what was not

Imported from the scripts of 13 December 2026, with hard-coded addresses and paths turned into
arguments: `agents.py`, `outputs.py` (was `q1.py`), `reread.py` (`v1.py`), `dist.py`,
`page/` (`build_page.py`, `page_template.html`, `meta.json`; the builder reproduces that day's page
byte for byte from the recorded runs), `fidelity/hf_reference.py` (the two CPU reference scripts
merged). Rewritten: `speed.py` (the earlier script existed only on the machines and sent one prompt
to all streams), `fidelity/fidelity.py` (earlier `tools/validate.py`, with a hard-coded import path).

Not imported: `v2.py` and `tv3.py`. They relied on running vLLM in FP32 as arbiter, which that vLLM
build cannot do for this model; the Hugging Face CPU reference replaced them.

Changes of behaviour made while importing: `agents.py` kills a sandbox container that timed out and
runs its sandbox commands with `pipefail`; `reread.py` counts two greedy outputs as identical only if
they also have the same length.
