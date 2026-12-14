# Banc 2026-12-14 : qengine contre vLLM, Qwen4-35B-A3B BF16 sur 2 DGX Spark

Mesures faites le 14/12/2026 entre 11:03 et 17:08, sur la meme paire de machines, un seul moteur a la fois, memes
invites, memes parametres d'echantillonnage, memes graines. Tous les chiffres sont mesures cote client et repris tels
quels des fichiers bruts (`raw/`). Les executions qui ont ete ecartees sont gardees et listees, avec la raison.

## En bref

**Ou qengine gagne**
- Flux unique : 1,28 a 1,57 fois le debit de decodage de vLLM optimise (cache FP8) dans les 12 cas
  (prose FR, prose EN, code ; 500 et 1000 tokens ; T=0 et T=0,6) ; un peu plus contre vLLM en meme precision
  (cache BF16). Exemples (medianes de 3 passes) : code T=0 1000 tokens 130,8 contre 83,5 tok/s ;
  prose FR T=0 1000 tokens 91,7 contre 60,6 ; prose EN T=0,6 1000 tokens 82,9 contre 62,2.
- Concurrence (16 invites distinctes) : debit total 1,50x a 1 requete, 1,38x a 2, 1,20-1,21x a 4 et 1,21-1,23x a 8
  (177 contre 146 tok/s a 4 requetes, T=0).
- Reproductibilite : avec les memes graines, qengine a refait les 3 projets a l'identique (3 paires d'executions sur 3, toutes les
  reponses identiques octet pour octet, temps total a 1 % pres). vLLM ne reproduit pas ses sorties d'une execution a
  l'autre avec la meme graine des que plusieurs requetes tournent ensemble (0 reponse identique sur 32).
- Projets de bout en bout, en temps total median : Eval Arena 76,7 s contre 121,5 s ; RAG Pocket 133,8 s contre 144,1 s.

**Ou qengine ne gagne pas**
- Projets de bout en bout, MCP Forge : vLLM est plus rapide en temps total median (104,3 s contre 119,9 s) et par
  token genere (7,19 contre 7,49 s pour 1000 tokens).
- Les temps des projets dependent d'abord du nombre de tokens que les agents ecrivent (11 800 a 47 700 selon
  l'essai, sur les deux moteurs) et du nombre de tours de correction, pas seulement du moteur : l'avantage de vitesse
  brute de qengine (1,2x a 4 flux) ne se retrouve pas systematiquement dans le temps d'un projet.
- Demarrage a froid : la premiere salve de requetes longues apres le demarrage de qengine reste bloquee 50 a 80 s
  (TTFT 45-65 s mesure sur 4 executions, echauffement de 60-81 s ensuite). vLLM n'a pas ce defaut (echauffement 1,3-2,1 s).
  Les executions touchees ont ete refaites avec un echauffement identique pour les deux moteurs (voir plus bas).
- Prefill sous concurrence : quand 4 agents envoient en meme temps des invites de ~1 200 tokens, le premier token
  arrive plus tard sur qengine (mediane 2,64 s, max 4,68 s) que sur vLLM (mediane 1,09 s, max 4,03 s) : qengine
  traite les prefills l'un apres l'autre (TTFT echelonnes 1, 2, 3, 4 s). Meme echauffement a chaud : 4,1 s contre 1,3-2,1 s.
- Puissance : a charge comparable (utilisation GPU ~88-92 % des deux cotes pendant les projets), qengine tire
  ~55 W par GB10 contre ~34 W pour vLLM (moyennes nvidia-smi de la phase parallele des projets). Le chiffre
  d'utilisation nvidia-smi ne dit pas combien d'unites travaillent ; la puissance montre que qengine charge plus le GPU.
- Les deux moteurs sont limites a 4 requetes simultanees dans leur configuration : a 8 requetes, le debit plafonne et
  le TTFT monte a 7-9 s pour les deux.
- Tests des projets : 100 % de reussite des deux cotes (projets fonctionnels, suite complete et test de fumee) ;
  aucune difference de qualite mesurable sur ce critere.

Variance a T>0 : la longueur des reponses et donc le nombre de tokens d'un projet varient d'un essai a l'autre parce
que l'echantillonnage (T=0,6, top_k 20, top_p 0,95) tire des textes differents selon la graine, sur les deux moteurs.
Chaque essai a sa graine (101, 202, 303) ; avec une graine fixe, qengine redonne exactement la meme sortie, vLLM non.
En flux unique a T=0,6, les graines 7001/7002/7003 (passes 1/2/3) donnent trois textes differents par moteur, d'ou
l'etendue (par exemple 78,5-84,2 tok/s en prose FR 1000 tokens pour qengine : le taux d'acceptation de la speculation
depend du texte tire). A T=0, les trois passes donnent un texte identique pour chaque moteur.

## Methode

Tout est mesure cote client (Python, `urllib`, flux SSE `stream: true`), sur la machine tete, contre l'API OpenAI-compatible
de chaque moteur, avec les memes invites, les memes parametres d'echantillonnage et les memes graines.
Un seul moteur BF16 tourne a la fois ; chaque bloc de mesure tient le verrou GPU partage pendant toute la vie du moteur
(demarrage, mesures, arret), 25 min au plus, puis le relache.

Definitions (identiques pour tous les moteurs) :
- **TTFT** : temps entre l'envoi de la requete et le premier fragment de texte recu.
- **tok/s de decodage** : `completion_tokens` (compte exact renvoye par le serveur dans `usage`) / (fin du flux - premier fragment).
- **temps total** : envoi de la requete -> fin du flux.
- Les deux serveurs ont le cache de prefixe actif (qengine : cache interne ; vLLM : `--enable-prefix-caching` dans serve.py) ;
  les invites font ~40 tokens, le TTFT mesure donc surtout la latence de mise en route, pas un prefill long.
- T=0 : decodage glouton. T=0,6 : `top_k=20`, `top_p=0.95`, `seed` fixe (7000 + numero de passe en flux unique,
  4242 + numero d'invite en concurrence, 101/202/303 + 1000 x agent + tour pour les projets).
- Pensee desactivee (`chat_template_kwargs: {enable_thinking: false}`) pour tous.
- Aucun `ignore_eos` (qengine le refuse) : les invites demandent un texte plus long que la limite, et toutes les requetes de
  flux unique ont atteint exactement la limite (`finish_reason = length`, voir `completion_tokens`).

## Materiel et versions

| element | valeur |
|---|---|
| Machines | 2 x NVIDIA DGX Spark (GB10, 128 Go de memoire unifiee chacune), relies en direct par ConnectX-7 200 GbE (RoCE) |
| Systeme | Ubuntu 24.04.5 LTS, noyau 7.0.0-1025-nvidia, pilote NVIDIA 580.178.04, CUDA 13.0 (nvcc V13.0.88) |
| Modele | Qwen4-35B-A3B (MoE, ~3 milliards de parametres actifs par token), poids BF16 d'origine, identiques pour les deux moteurs |
| Parallelisme | tensor parallel 2 (une moitie du modele par machine) pour les deux moteurs |
| qengine | binaire `qengine.int2`, sha256 `3df0705b6f1b7c29e8becc571958e5799c3b5cfc1223bc5f3ccfb0f37a54dd28` ; serveur HTTP `qengine_server.py` sha256 `cea72706816428b7fae73b04e8dd8cb20c077daa4b0c66fef4198aa88c6a279d` ; tete MTP `mtp2.safetensors` sha256 `71a1065b019f47a0741557b68a26c988e5f1ecb05fac6757275dc457d0c03985` ; image `qengine:dev` `sha256:6d18e2447c43...` |
| qengine, reglages | `QE_STEP_AHEAD=1 QE_LAZY_HEAD=1`, 4 brouillons MTP (`QE_DRAFTS=4`), 4 emplacements (`QE_SLOTS=4`), `QE_BATCH_ROWS=8`, contexte max 32768, cache KV BF16 |
| vLLM | image `vllm/vllm-openai:qwen4` (`sha256:b20a53a612d5...`, vLLM `0.1.dev26393+gf247de72b`, torch `2.14.0+cu132`), lancee par `bin/serve.py` (sha256 `3cab9ad30a98...`) (aujourd hui `baselines/vllm/` du depot qengine) |
| vLLM optimise | defaut de serve.py : 5 correctifs montes (patches/manifest.json : low_latency_gemm, model, mtp_speculator, ngram_speculator, model_config), speculation MTP `{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}`, cache KV FP8 (`--kv-cache-dtype fp8`, `--attention-config.indexer_kv_dtype fp8`), `--max-num-seqs 4`, prefix caching, chunked prefill |
| vLLM meme precision | identique, cache KV BF16 : `serve.py start --drop=--kv-cache-dtype --drop=--attention-config.indexer_kv_dtype` (verifie dans le journal du moteur : `kv_cache_dtype=auto`, c.-a-d. BF16) |
| Charge GPU | `nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,clocks.sm -lms 1000` sur les deux machines (fonctionne sur GB10 ; seule `memory.used` vaut N/A, la memoire etant unifiee). DCGM / tegrastats non utilises. |

Les deux moteurs servent jusqu'a 4 requetes a la fois (qengine `QE_SLOTS=4`, vLLM `--max-num-seqs 4`) : a 8 requetes
simultanees, 4 attendent dans les deux cas (d'ou le TTFT de 7-9 s a 8 requetes). Aucun des deux n'a ete reconfiguré pour 8.

## Tableaux

### Flux unique (medianes, [min-max], n passes)

| cas | tokens max | T | graine | qengine (int2) tok/s | vLLM optimise (FP8 KV) tok/s | vLLM meme precision (BF16 KV) tok/s | qengine (int2) TTFT s | vLLM optimise (FP8 KV) TTFT s | vLLM meme precision (BF16 KV) TTFT s | qengine (int2) total s / tokens | vLLM optimise (FP8 KV) total s / tokens | vLLM meme precision (BF16 KV) total s / tokens | qengine / vLLM opt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| code | 500 | 0.0 | glouton | 124.6 [123.8-124.9] n=3 | 81.6 [81.1-83.1] n=3 | 79.7 [79.6-80.2] n=3 | 0.12 [0.01-0.12] n=3 | 0.10 [0.10-0.17] n=3 | 0.10 [0.10-0.11] n=3 | 4.1 / 500 | 6.3 / 500 | 6.4 / 500 | x1.53 |
| prose_en | 500 | 0.0 | glouton | 88.7 [88.3-89.6] n=3 | 66.4 [65.9-66.6] n=3 | 62.4 [61.7-62.4] n=3 | 0.01 [0.01-0.02] n=3 | 0.11 [0.11-0.12] n=3 | 0.12 [0.11-0.12] n=3 | 5.6 / 500 | 7.6 / 500 | 8.1 / 500 | x1.34 |
| prose_fr | 500 | 0.0 | glouton | 92.8 [92.1-93.4] n=3 | 62.1 [62.1-62.4] n=3 | 61.2 [60.7-61.3] n=3 | 0.11 [0.02-0.12] n=3 | 0.09 [0.09-0.09] n=3 | 0.12 [0.09-0.12] n=3 | 5.5 / 500 | 8.1 / 500 | 8.3 / 500 | x1.49 |
| code | 1000 | 0.0 | glouton | 130.8 [130.1-131.3] n=3 | 83.5 [83.2-83.6] n=3 | 80.9 [80.7-81.9] n=3 | 0.02 [0.01-0.02] n=3 | 0.10 [0.10-0.13] n=3 | 0.13 [0.13-0.15] n=3 | 7.7 / 1000 | 12.1 / 1000 | 12.5 / 1000 | x1.57 |
| prose_en | 1000 | 0.0 | glouton | 88.5 [88.1-89.0] n=3 | 63.2 [62.8-63.5] n=3 | 61.6 [61.5-62.3] n=3 | 0.01 [0.01-0.01] n=3 | 0.09 [0.09-0.12] n=3 | 0.09 [0.09-0.09] n=3 | 11.3 / 1000 | 15.9 / 1000 | 16.3 / 1000 | x1.40 |
| prose_fr | 1000 | 0.0 | glouton | 91.7 [91.1-92.3] n=3 | 60.6 [59.8-61.1] n=3 | 61.4 [60.6-61.6] n=3 | 0.02 [0.01-0.02] n=3 | 0.12 [0.12-0.14] n=3 | 0.12 [0.12-0.12] n=3 | 10.9 / 1000 | 16.6 / 1000 | 16.4 / 1000 | x1.51 |
| code | 500 | 0.6 | 7001/7002/7003 (passe 1/2/3) | 117.9 [114.2-125.3] n=3 | 80.7 [78.2-82.2] n=3 | 76.1 [75.8-76.5] n=3 | 0.02 [0.02-0.02] n=3 | 0.13 [0.13-0.15] n=3 | 0.13 [0.13-0.13] n=3 | 4.3 / 500 | 6.3 / 500 | 6.7 / 500 | x1.46 |
| prose_en | 500 | 0.6 | 7001/7002/7003 (passe 1/2/3) | 81.3 [78.4-86.4] n=3 | 63.8 [59.4-66.0] n=3 | 62.8 [62.2-62.9] n=3 | 0.01 [0.01-0.02] n=3 | 0.10 [0.09-0.12] n=3 | 0.12 [0.11-0.12] n=3 | 6.2 / 500 | 7.9 / 500 | 8.1 / 500 | x1.28 |
| prose_fr | 500 | 0.6 | 7001/7002/7003 (passe 1/2/3) | 84.4 [81.1-85.7] n=3 | 60.0 [59.4-62.0] n=3 | 60.2 [57.0-60.5] n=3 | 0.02 [0.02-0.02] n=3 | 0.12 [0.10-0.13] n=3 | 0.10 [0.09-0.14] n=3 | 5.9 / 500 | 8.4 / 500 | 8.4 / 500 | x1.41 |
| code | 1000 | 0.6 | 7001/7002/7003 (passe 1/2/3) | 123.8 [116.2-129.3] n=3 | 81.5 [80.2-81.6] n=3 | 80.3 [78.1-81.0] n=3 | 0.02 [0.01-0.21] n=3 | 0.12 [0.10-0.13] n=3 | 0.10 [0.10-0.14] n=3 | 8.1 / 1000 | 12.4 / 1000 | 12.6 / 1000 | x1.52 |
| prose_en | 1000 | 0.6 | 7001/7002/7003 (passe 1/2/3) | 82.9 [80.7-86.5] n=3 | 62.2 [60.6-62.5] n=3 | 60.1 [59.5-60.2] n=3 | 0.02 [0.01-0.02] n=3 | 0.10 [0.09-0.12] n=3 | 0.09 [0.09-0.13] n=3 | 12.1 / 1000 | 16.2 / 1000 | 16.7 / 1000 | x1.33 |
| prose_fr | 1000 | 0.6 | 7001/7002/7003 (passe 1/2/3) | 83.2 [78.5-84.2] n=3 | 60.4 [60.0-61.0] n=3 | 59.6 [56.6-59.9] n=3 | 0.02 [0.01-0.17] n=3 | 0.10 [0.09-0.14] n=3 | 0.11 [0.09-0.12] n=3 | 12.0 / 1000 | 16.7 / 1000 | 16.9 / 1000 | x1.38 |

### Concurrence (16 invites distinctes, 400 tokens max ; debit total / par requete en tok/s ; TTFT moyen s)

| T | requetes simultanees | qengine (int2) | vLLM optimise (FP8 KV) | vLLM meme precision (BF16 KV) | qengine / vLLM opt (total) |
|---|---|---|---|---|---|
| 0.0 | 1 | 102.0 total / 107.6 par req / TTFT 0.10 (n=2, 6400 tk) | 67.8 total / 70.0 par req / TTFT 0.11 (n=2, 6379 tk) | 68.2 total / 70.1 par req / TTFT 0.11 (n=1, 6400 tk) | x1.50 |
| 0.0 | 2 | 139.9 total / 75.5 par req / TTFT 0.15 (n=2, 6400 tk) | 101.4 total / 52.5 par req / TTFT 0.16 (n=2, 6393 tk) | 100.0 total / 51.8 par req / TTFT 0.16 (n=1, 6383 tk) | x1.38 |
| 0.0 | 4 | 177.2 total / 48.9 par req / TTFT 0.19 (n=2, 6400 tk) | 146.5 total / 38.2 par req / TTFT 0.20 (n=2, 6386 tk) | 144.3 total / 38.0 par req / TTFT 0.20 (n=1, 6382 tk) | x1.21 |
| 0.0 | 8 | 178.2 total / 49.5 par req / TTFT 7.04 (n=2, 6400 tk) | 144.3 total / 38.2 par req / TTFT 8.55 (n=2, 6398 tk) | 145.6 total / 37.8 par req / TTFT 8.62 (n=1, 6400 tk) | x1.23 |
| 0.6 | 1 | 93.8 total / 98.2 par req / TTFT 0.10 (n=2, 6369 tk) | 66.7 total / 68.6 par req / TTFT 0.10 (n=2, 6382 tk) | 66.8 total / 68.8 par req / TTFT 0.10 (n=1, 6394 tk) | x1.41 |
| 0.6 | 2 | 134.7 total / 71.2 par req / TTFT 0.15 (n=2, 6369 tk) | 100.5 total / 52.0 par req / TTFT 0.15 (n=2, 6382 tk) | 98.8 total / 51.9 par req / TTFT 0.15 (n=1, 6400 tk) | x1.34 |
| 0.6 | 4 | 170.6 total / 46.7 par req / TTFT 0.20 (n=2, 6369 tk) | 142.4 total / 37.7 par req / TTFT 0.20 (n=2, 6400 tk) | 141.9 total / 37.2 par req / TTFT 0.19 (n=1, 6400 tk) | x1.20 |
| 0.6 | 8 | 171.1 total / 46.5 par req / TTFT 7.25 (n=2, 6369 tk) | 141.2 total / 37.2 par req / TTFT 8.69 (n=2, 6398 tk) | 143.3 total / 37.4 par req / TTFT 8.69 (n=1, 6397 tk) | x1.21 |

### Projets de bout en bout (4 agents simultanes, T=0,6, graines 101/202/303)

| projet | moteur | essai | reussi | temps total s | tokens generes | tests (passes/echoues) | iterations agents + integration | s / 1000 tokens | tok/s phase parallele | GPU moyen tete/worker % | puissance moy. W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Eval Arena | qengine (int2) | 1 | oui | 76.7 | 14456 | 102/0 | 4 + 1 | 5.31 | 191.8 | 92.2/92.2 | 59.1/57.1 |
| Eval Arena | qengine (int2) | 2 | oui | 76.4 | 14345 | 95/0 | 4 + 1 | 5.33 | 191.1 | 91.0/91.0 | 59.7/56.8 |
| Eval Arena | qengine (int2) | 3 | oui | 95.5 | 16474 | 117/0 | 5 + 1 | 5.80 | 175.0 | 89.8/89.5 | 56.7/54.2 |
| Eval Arena | vLLM optimise (FP8 KV) | 1 | oui | 121.5 | 15640 | 81/0 | 5 + 1 | 7.77 | 130.2 | 89.3/89.1 | 34.6/33.4 |
| Eval Arena | vLLM optimise (FP8 KV) | 2 | oui | 133.9 | 17515 | 116/0 | 5 + 1 | 7.64 | 132.1 | 89.9/89.5 | 34.7/33.5 |
| Eval Arena | vLLM optimise (FP8 KV) | 3 | oui | 87.0 | 13663 | 93/0 | 4 + 1 | 6.37 | 159.6 | 90.9/89.5 | 33.5/32.9 |
| MCP Forge | qengine (int2) | 1 | oui | 119.9 | 16011 | 90/0 | 5 + 2 | 7.49 | 155.4 | 89.4/87.7 | 55.5/52.7 |
| MCP Forge | qengine (int2) | 2 | oui | 309.0 | 34939 | 86/0 | 13 + 1 | 8.84 | 113.9 | 91.0/91.0 | 54.6/53.6 |
| MCP Forge | qengine (int2) | 3 | oui | 119.0 | 16989 | 110/0 | 7 + 1 | 7.00 | 145.9 | 89.3/88.4 | 56.6/54.8 |
| MCP Forge | vLLM optimise (FP8 KV) | 1 | oui | 160.8 | 18855 | 123/0 | 6 + 1 | 8.53 | 119.0 | 88.3/87.6 | 34.6/33.5 |
| MCP Forge | vLLM optimise (FP8 KV) | 2 | oui | 94.7 | 13400 | 99/0 | 4 + 1 | 7.07 | 145.0 | 87.6/86.4 | 33.2/32.1 |
| MCP Forge | vLLM optimise (FP8 KV) | 3 | oui | 104.3 | 14500 | 105/0 | 5 + 1 | 7.19 | 142.1 | 88.2/86.3 | 34.7/32.8 |
| RAG Pocket | qengine (int2) | 1 | oui | 133.8 | 19058 | 81/0 | 7 + 1 | 7.02 | 144.0 | 90.7/89.6 | 55.2/52.9 |
| RAG Pocket | qengine (int2) | 2 | oui | 101.1 | 15572 | 83/0 | 5 + 1 | 6.49 | 156.2 | 90.2/90.0 | 56.3/54.3 |
| RAG Pocket | qengine (int2) | 3 | oui | 338.8 | 38024 | 89/0 | 13 + 2 | 8.91 | 116.9 | 91.6/91.3 | 55.0/52.4 |
| RAG Pocket | vLLM optimise (FP8 KV) | 1 | oui | 133.6 | 16838 | 75/0 | 6 + 1 | 7.93 | 127.3 | 88.5/89.3 | 35.3/33.5 |
| RAG Pocket | vLLM optimise (FP8 KV) | 2 | oui | 209.2 | 21920 | 67/0 | 9 + 1 | 9.54 | 105.5 | 87.9/88.0 | 35.2/33.5 |
| RAG Pocket | vLLM optimise (FP8 KV) | 3 | oui | 144.1 | 17017 | 70/0 | 6 + 1 | 8.47 | 119.2 | 88.2/88.0 | 34.8/33.3 |

| projet | moteur | essais reussis | temps total median [min-max] s | tokens medians [min-max] | s / 1000 tokens median | tok/s phase parallele median [min-max] | tests passes (somme) |
|---|---|---|---|---|---|---|---|
| Eval Arena | qengine (int2) | 3/3 | 76.7 [76.4-95.5] | 14456 [14345-16474] | 5.33 | 191.1 [175.0-191.8] | 314 |
| Eval Arena | vLLM optimise (FP8 KV) | 3/3 | 121.5 [87.0-133.9] | 15640 [13663-17515] | 7.64 | 132.1 [130.2-159.6] | 290 |
| MCP Forge | qengine (int2) | 3/3 | 119.9 [119.0-309.0] | 16989 [16011-34939] | 7.49 | 145.9 [113.9-155.4] | 286 |
| MCP Forge | vLLM optimise (FP8 KV) | 3/3 | 104.3 [94.7-160.8] | 14500 [13400-18855] | 7.19 | 142.1 [119.0-145.0] | 327 |
| RAG Pocket | qengine (int2) | 3/3 | 133.8 [101.1-338.8] | 19058 [15572-38024] | 7.02 | 144.0 [116.9-156.2] | 253 |
| RAG Pocket | vLLM optimise (FP8 KV) | 3/3 | 144.1 [133.6-209.2] | 17017 [16838-21920] | 8.47 | 119.2 [105.5-127.3] | 212 |

### Projets, graines fixes par agent et par tour (2 executions par moteur)

| projet | moteur | exec. | reussi | temps total s | tokens | s / 1000 tokens | tok/s phase parallele | tests passes/echoues | requetes | sorties identiques a l'exec. 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Eval Arena | qengine (int2) | 1 | oui | 181.1 | 25334 | 7.15 | 140.9 | 101/0 | 8 | ref |
| Eval Arena | qengine (int2) | 2 | oui | 180.8 | 25334 | 7.14 | 141.1 | 101/0 | 8 | oui (8/8 reponses) |
| Eval Arena | vLLM optimise (FP8 KV) | 1 | oui | 156.8 | 20791 | 7.54 | 133.7 | 103/0 | 8 | ref |
| Eval Arena | vLLM optimise (FP8 KV) | 2 | oui | 152.9 | 19133 | 7.99 | 126.3 | 117/0 | 6 | non (0/8 reponses) |
| MCP Forge | qengine (int2) | 1 | oui | 131.2 | 18086 | 7.25 | 140.2 | 88/0 | 7 | ref |
| MCP Forge | qengine (int2) | 2 | oui | 129.8 | 18086 | 7.18 | 141.6 | 88/0 | 7 | oui (7/7 reponses) |
| MCP Forge | vLLM optimise (FP8 KV) | 1 | oui | 142.0 | 16849 | 8.43 | 120.6 | 106/0 | 6 | ref |
| MCP Forge | vLLM optimise (FP8 KV) | 2 | oui | 171.7 | 19930 | 8.62 | 117.6 | 105/0 | 9 | non (0/9 reponses) |
| RAG Pocket | qengine (int2) | 1 | oui | 102.0 | 16349 | 6.24 | 162.5 | 86/0 | 5 | ref |
| RAG Pocket | qengine (int2) | 2 | oui | 103.5 | 16349 | 6.33 | 160.3 | 86/0 | 5 | oui (5/5 reponses) |
| RAG Pocket | vLLM optimise (FP8 KV) | 1 | oui | 503.3 | 47730 | 10.54 | 98.3 | 75/0 | 15 | ref |
| RAG Pocket | vLLM optimise (FP8 KV) | 2 | oui | 77.4 | 11829 | 6.54 | 155.6 | 61/0 | 4 | non (0/15 reponses) |

### Executions ecartees (conservees dans les donnees brutes)

| lot | projet | moteur | exec. | reussi | temps total s | tokens | TTFT 1er tour des 4 agents (s) |
|---|---|---|---|---|---|---|---|
| seeds 101/202/303 | RAG Pocket | qengine (int2) | t1 | oui | 179.8 | 18941 | [48.5, 50.4, 51.3, 49.4] |
| seeds 101/202/303 | RAG Pocket | qengine (int2) | t2 | oui | 155.1 | 15603 | [54.7, 56.6, 55.7, 53.7] |
| graines fixes, harnais v1 | Eval Arena | qengine (int2) | r1 | oui | 152.2 | 22478 | [3.8, 1.0, 2.0, 2.9] |
| graines fixes, harnais v1 | MCP Forge | qengine (int2) | r1 | oui | 185.2 | 18093 | [63.6, 62.6, 64.7, 61.5] |
| graines fixes, harnais v1 | MCP Forge | qengine (int2) | r2 | oui | 130.2 | 19100 | [3.3, 1.2, 2.3, 4.4] |
| graines fixes, harnais v1 | RAG Pocket | qengine (int2) | r1 | oui | 104.0 | 16535 | [3.1, 1.1, 4.0, 2.1] |

## Projets de bout en bout

Trois projets d'IA, chacun ecrit par 4 agents simultanes (un module chacun, avec ses tests), puis une etape
d'integration. Tout tourne hors ligne : Python 3 standard + pytest, conteneur sans reseau (`--network none`), aucune cle.

| projet | contenu | agents |
|---|---|---|
| **MCP Forge** | serveur MCP (Model Context Protocol) minimal, JSON-RPC 2.0 sur stdio, 3 outils (calcul sur, recherche dans des notes, lecture de fichier confinee) + client | protocol, tools, server, client |
| **RAG Pocket** | mini RAG local : decoupage Markdown, index BM25 ecrit a la main, reponse extractive qui cite ses sources, CLI ; 4 notes fournies | text, index, answer, cli |
| **Eval Arena** | harnais d'evaluation d'agents : scenarios JSON, modele simule deterministe, 7 types de verifications, scores, rapport Markdown/JSON, CLI | scenarios, model, scoring, report |

Deroulement (identique pour les deux moteurs, `scripts/agents2.py`, contrat complet dans `scripts/projects.py`) :
- meme invite systeme, meme contrat, `max_tokens` 7000 par reponse (9000 pour l'integration), T=0,6, top_k 20, top_p 0,95 ;
- chaque agent : ecrit ses fichiers, lance ses tests (`pytest -x`), recoit la sortie de pytest et corrige, 6 tours au plus ;
  un agent qui depend d'un autre attend que celui-ci ait fini avant de lancer ses tests ;
- integration : suite complete + test de fumee du vrai programme (sorties attendues fixees a l'avance, par ex. pour
  MCP Forge `14`, la ligne trouvee dans les notes, refus de `../outside.txt`, codes d'erreur JSON-RPC -32601/-32700 ;
  pour RAG Pocket la reponse « 93 degrees » citee `espresso.md#` ; pour Eval Arena 3/4 scenarios reussis et les codes
  de sortie 0/1/2), 4 tours au plus ;
- verification finale independante : la suite complete est relancee une derniere fois, sans correction ;
  la colonne « tests » donne ses tests passes / echoues ;
- plafond de 600 s (720 s pour les essais pilotes) au-dela duquel aucune nouvelle requete n'est envoyee : jamais atteint ;
- « reussi » = suite complete verte ET test de fumee conforme ; « iterations » = reponses des agents + tours d'integration ;
  « tok/s phase parallele » = tokens des 4 agents / duree de la phase ou ils travaillent (tests compris) ;
  « s / 1000 tokens » = temps total / tokens generes x 1000 (normalise par le volume ecrit).
- graines : essais 1/2/3 = 101/202/303 + 1000 x numero d'agent + tour ; passe a graines fixes = crc32(« projet/agent/tour »),
  2 executions par moteur.

Echauffement et executions ecartees. Les essais RAG Pocket 1 et 2 de qengine etaient chacun le premier travail apres le
demarrage du moteur et ont subi le blocage de demarrage a froid (TTFT ~50 s au premier tour). Ils ont ete refaits avec
les memes graines apres l'ajout d'un echauffement non chronometre, identique pour les deux moteurs (4 requetes
simultanees d'un texte neutre de ~1 500 tokens, 8 tokens generes, sans lien avec les invites des projets pour ne rien
mettre en cache d'utile). Les originaux sont gardes dans `raw/proj_cold/` et dans le tableau « executions ecartees ».
Les essais vLLM n'ont pas d'echauffement, mais n'en avaient pas besoin (premier TTFT 0,4-4,0 s). La premiere version de la passe a
graines fixes (`raw/projfix_v1/`) a ete refaite parce que le texte renvoye par pytest contenait des durees (« in 0.52s »)
et des chemins temporaires, ce qui changeait l'invite suivante d'une execution a l'autre : le harnais v2
(`scripts/agents3.py`) les normalise et enregistre l'empreinte de chaque invite et de chaque reponse. Les deux moteurs
ont tourne la passe a graines fixes avec le harnais v2 et l'echauffement. Essais pilotes (t0, un par projet, qengine)
non comptes.

## Fichiers

| fichier | contenu |
|---|---|
| `single_stream_summary.json` | flux unique, par cas et par moteur : medianes, min, max, n, finish_reason, nombre de textes distincts |
| `concurrency_summary.json` | concurrence, par temperature, niveau et moteur |
| `projects_runs.json`, `projects_summary.json` | projets (graines 101/202/303) : une ligne par essai, puis agregats par projet et moteur |
| `projects_fixed_seed.json` | passe a graines fixes : chaque execution, avec la liste (agent, graine, empreinte) de chaque reponse et l'identite avec l'execution 1 |
| `projects_excluded_runs.json` | executions ecartees et pourquoi (TTFT du premier tour) |
| `tables.md` | tous les tableaux ci-dessus |
| `replay/<projet>_<moteur>_t<essai>.json` | **captures pour la video** : une image par seconde depuis le debut du chantier : tokens cumules exacts par agent (interpoles a l'interieur d'une reponse d'apres les caracteres recus, recales sur le compte exact du serveur a la fin de chaque reponse), etat de chaque agent (writing, testing, fixing, waiting, done), charge GPU des deux machines (`node_a`, `node_b` : utilisation %, puissance W, temperature C, frequence SM MHz), nombre d'agents actifs et en generation ; plus la liste horodatee des evenements (reponse, tests reussis/echoues, fin) et la sortie du test de fumee |
| `raw/` | donnees brutes : `single.jsonl` et `conc.jsonl` (une ligne par requete / par niveau, avec horodatage epoch, TTFT, tokens, empreinte du texte), `gpu_sNN.jsonl` (charge GPU 1 s pendant chaque bloc), `proj*/<moteur>/<projet>/<essai>/run.json` (evenements, chaque reponse avec sa trace (temps, caracteres), echantillons GPU) et `log.txt`, `journal.log` (verrou, demarrages, etapes) |
| `projects_sources.tgz` | le code source produit par les agents pour chaque essai (tests compris), pour verification |
| `scripts/` | les scripts utilises (adresses et noms d'hote remplaces par des marqueurs) |

Les donnees pour la video ne contiennent ni adresse IP, ni nom d'hote, ni nom d'utilisateur, ni chemin personnel
(remplaces par `<ip>`, `<host>`, `~`).

## Limites et ce qui n'est pas verifie

- 3 passes par cas en flux unique, 2 executions par niveau de concurrence (1 pour vLLM cache BF16), 3 essais par projet
  et par moteur (+ 2 a graines fixes) : les etendues sont donnees, pas d'intervalle de confiance.
- L'ordre alterne a ete respecte par blocs (qengine, vLLM optimise, vLLM BF16, qengine, vLLM optimise, ...) et non
  requete par requete : changer de moteur prend 2-3 min. Les blocs d'autres utilisateurs du GPU (fusion de noyaux, Codex)
  se sont intercales ; un seul moteur tournait a chaque mesure (verrou partage tenu toute la vie du moteur).
- Les projets n'ont ete faits que contre vLLM optimise (la meilleure configuration vLLM), pas contre vLLM cache BF16.
- vLLM sans speculation (annexe) n'a pas ete remesure aujourd'hui (41,9-42,0 tok/s mesures le 13/12 avec l'ancien outil).
- Fidelite au modele : non rejouee sur ce binaire (resultat du 13/12 dans `../2026-12-13-fidelity-fp32.json`, top-1
  qengine 96,11 %, vLLM cache BF16 95,76 %, cache FP8 95,52 %).
- Le TTFT en flux unique porte sur des invites courtes (~40 tokens) avec cache de prefixe actif des deux cotes ; il ne
  mesure pas un long prefill. Le TTFT avec des invites de ~1 200 tokens est donne pour les projets (premier tour).
- qengine n'accepte pas `ignore_eos` ; toutes les requetes de flux unique ont neanmoins atteint exactement la limite
  (500 ou 1000 tokens, `finish_reason = length`), et en concurrence les totaux de tokens different de moins de 0,5 %.
- La charge GPU vient de nvidia-smi a 1 s (utilisation, puissance, temperature, frequence SM) ; la memoire utilisee
  n'est pas disponible sur GB10 (memoire unifiee). Les echantillons GPU de la passe a graines fixes et des projets
  couvrent les deux machines ; DCGM et tegrastats n'ont pas ete utilises.
- Un projet « reussi » veut dire : les tests ecrits par les agents passent et le test de fumee impose passe ; la qualite
  du code au-dela n'est pas jugee.
- Le binaire qengine teste est `int2` ; un binaire plus rapide (branche `fuse`) n'est pas mesure ici.
