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
