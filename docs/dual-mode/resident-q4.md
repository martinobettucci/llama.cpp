# Benchmark du serveur résident avec Gemma Q4_K_M édité

RTX 4070 Laptop, modèle Q4 édité, LoRA et tête D1A F32 d’origine. Quatre vagues synchronisées par combinaison, même binaire et mêmes requêtes courtes que le [benchmark Q8 antérieur](resident-q8.md). Chaque vague lance tous ses clients ensemble. À deux clients, les fractions non entières sont réalisées sur les vagues successives. Les deux placements sont exécutés successivement.

Le serveur dispose de 64 slots de 512 tokens. Chaque chat diffuse 32 tokens. Une décision oui/non doit retrouver la probabilité du contrôle isolé à 0,001 près et produire zéro token. Les latences sont mesurées par le client entre l’envoi et la fin de la réponse. Le premier texte est le premier contenu reçu en streaming. P95 est le percentile empirique et le débit est calculé sur la durée cumulée des vagues. Les valeurs de VRAM sont des relevés du processus entre les vagues.

SHA-256 du GGUF vérifié : `56099e16ea6e6f98355711ffd65277336e33eb2d7242d0d3727a3ac3091038a9`.

## Table en RAM

2 016 réponses valides sur 2 016, soit 1 260 chats et 756 décisions. Un chargement du modèle. Démarrage en 11.19 s. Avant et après les 15 s de repos : 2330 et 2330 Mio de VRAM. RAM au repos (PSS) : 2.44 Gio. Première décision après la pause en 21.3 ms.

| Clients | Chat | Q4 req/s | Q8 req/s | Chat p50 / p95 (ms) | Premier texte p50 / p95 (ms) | Décision p50 / p95 (ms) | Pic clients / slots | VRAM après cellule (Mio) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25 % | 11.46 | 7.99 | 314 / 317 | 48 / 49 | 19 / 37 | 2 / 1 | 2338 |
| 2 | 50 % | 6.31 | 4.37 | 317 / 318 | 52 / 52 | 21 / 21 | 2 / 1 | 2338 |
| 2 | 75 % | 6.07 | 2.88 | 318 / 367 | 53 / 83 | 21 / 21 | 2 / 2 | 2340 |
| 2 | 100 % | 5.83 | 2.16 | 341 / 352 | 50 / 69 | — | 2 / 2 | 2340 |
| 4 | 25 % | 11.45 | 8.03 | 348 / 355 | 83 / 89 | 43 / 66 | 4 / 3 | 2340 |
| 4 | 50 % | 11.33 | 4.08 | 352 / 355 | 71 / 72 | 35 / 37 | 4 / 3 | 2340 |
| 4 | 75 % | 5.71 | 2.85 | 700 / 704 | 83 / 85 | 20 / 21 | 4 / 3 | 2340 |
| 4 | 100 % | 5.49 | 2.83 | 714 / 767 | 78 / 135 | — | 4 / 4 | 2340 |
| 8 | 25 % | 13.68 | 7.62 | 584 / 756 | 144 / 159 | 97 / 98 | 8 / 7 | 2340 |
| 8 | 50 % | 10.37 | 5.34 | 771 / 776 | 133 / 142 | 66 / 90 | 8 / 7 | 2340 |
| 8 | 75 % | 7.39 | 4.13 | 1081 / 1090 | 135 / 137 | 36 / 36 | 8 / 7 | 2340 |
| 8 | 100 % | 7.10 | 3.99 | 1132 / 1145 | 136 / 153 | — | 8 / 8 | 2340 |
| 16 | 25 % | 14.40 | 8.15 | 1182 / 1184 | 277 / 279 | 188 / 189 | 16 / 15 | 2340 |
| 16 | 50 % | 13.03 | 7.61 | 1225 / 1234 | 231 / 233 | 128 / 129 | 16 / 15 | 2340 |
| 16 | 75 % | 10.26 | 6.24 | 1555 / 1568 | 206 / 211 | 67 / 71 | 16 / 15 | 2340 |
| 16 | 100 % | 9.43 | 6.05 | 1693 / 1721 | 184 / 222 | — | 16 / 16 | 2340 |
| 32 | 25 % | 17.33 | 11.66 | 1916 / 2064 | 531 / 543 | 264 / 428 | 32 / 31 | 2340 |
| 32 | 50 % | 16.72 | 11.08 | 1910 / 1917 | 402 / 406 | 250 / 252 | 32 / 31 | 2340 |
| 32 | 75 % | 13.40 | 9.37 | 2387 / 2395 | 343 / 366 | 131 / 188 | 32 / 31 | 2340 |
| 32 | 100 % | 13.03 | 9.01 | 2440 / 2490 | 281 / 370 | — | 32 / 32 | 2342 |
| 64 | 25 % | 16.69 | 10.27 | 3828 / 3852 | 1049 / 1067 | 595 / 958 | 64 / 63 | 2342 |
| 64 | 50 % | 10.53 | 8.91 | 6070 / 6093 | 1013 / 1039 | 328 / 668 | 64 / 63 | 2342 |
| 64 | 75 % | 17.30 | 9.77 | 3672 / 3724 | 614 / 765 | 267 / 299 | 64 / 63 | 2342 |
| 64 | 100 % | 25.75 | 24.37 | 2455 / 2525 | 406 / 541 | — | 64 / 64 | 2354 |


## Table en VRAM

2 016 réponses valides sur 2 016, soit 1 260 chats et 756 décisions. Un chargement du modèle. Démarrage en 12.08 s. Avant et après les 15 s de repos : 3870 et 3870 Mio de VRAM. RAM au repos (PSS) : 0.94 Gio. Première décision après la pause en 25.4 ms.

| Clients | Chat | Q4 req/s | Q8 req/s | Chat p50 / p95 (ms) | Premier texte p50 / p95 (ms) | Décision p50 / p95 (ms) | Pic clients / slots | VRAM après cellule (Mio) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25 % | 11.40 | 7.55 | 317 / 322 | 48 / 49 | 19 / 36 | 2 / 1 | 3880 |
| 2 | 50 % | 6.28 | 4.37 | 319 / 320 | 53 / 53 | 20 / 21 | 2 / 1 | 3880 |
| 2 | 75 % | 6.04 | 4.33 | 322 / 370 | 52 / 84 | 20 / 21 | 2 / 2 | 3882 |
| 2 | 100 % | 5.78 | 3.88 | 343 / 353 | 50 / 70 | — | 2 / 2 | 3882 |
| 4 | 25 % | 11.47 | 8.05 | 349 / 350 | 83 / 85 | 43 / 52 | 4 / 3 | 3882 |
| 4 | 50 % | 11.31 | 7.81 | 353 / 355 | 72 / 74 | 36 / 38 | 4 / 3 | 3882 |
| 4 | 75 % | 5.71 | 4.05 | 701 / 702 | 83 / 86 | 21 / 21 | 4 / 3 | 3882 |
| 4 | 100 % | 5.43 | 3.93 | 735 / 740 | 100 / 103 | — | 4 / 4 | 3882 |
| 8 | 25 % | 13.59 | 9.75 | 587 / 766 | 145 / 160 | 97 / 99 | 8 / 7 | 3882 |
| 8 | 50 % | 10.32 | 7.43 | 774 / 780 | 135 / 145 | 66 / 90 | 8 / 7 | 3882 |
| 8 | 75 % | 7.38 | 5.25 | 1082 / 1089 | 137 / 143 | 36 / 67 | 8 / 7 | 3882 |
| 8 | 100 % | 6.98 | 5.00 | 1136 / 1173 | 138 / 185 | — | 8 / 8 | 3882 |
| 16 | 25 % | 13.48 | 10.34 | 1186 / 1190 | 279 / 282 | 188 / 189 | 16 / 15 | 3882 |
| 16 | 50 % | 13.03 | 9.47 | 1224 / 1238 | 232 / 234 | 128 / 129 | 16 / 15 | 3882 |
| 16 | 75 % | 10.20 | 7.43 | 1564 / 1572 | 206 / 212 | 66 / 68 | 16 / 15 | 3882 |
| 16 | 100 % | 9.30 | 7.10 | 1710 / 1726 | 188 / 236 | — | 16 / 16 | 3882 |
| 32 | 25 % | 17.20 | 11.86 | 1922 / 2074 | 533 / 547 | 279 / 431 | 32 / 31 | 3882 |
| 32 | 50 % | 16.66 | 12.57 | 1918 / 1928 | 404 / 410 | 250 / 252 | 32 / 31 | 3882 |
| 32 | 75 % | 13.45 | 10.44 | 2375 / 2383 | 335 / 355 | 133 / 134 | 32 / 31 | 3882 |
| 32 | 100 % | 12.92 | 9.87 | 2452 / 2509 | 303 / 346 | — | 32 / 32 | 3884 |
| 64 | 25 % | 18.95 | 15.56 | 3373 / 3520 | 1014 / 1028 | 602 / 928 | 64 / 63 | 3884 |
| 64 | 50 % | 13.63 | 10.16 | 4675 / 4741 | 895 / 972 | 464 / 631 | 64 / 64 | 3884 |
| 64 | 75 % | 13.22 | 10.46 | 4794 / 4855 | 684 / 857 | 262 / 287 | 64 / 63 | 3884 |
| 64 | 100 % | 25.13 | 23.82 | 2472 / 2642 | 467 / 615 | — | 64 / 64 | 3896 |


## Reproduction

[Launch and benchmark instructions](README.md#resident-server-and-parallel-http-replay).
