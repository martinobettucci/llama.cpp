# Serveur Gemma et D1A résident sur la RTX 4070 Laptop

Mesures HTTP locales sur deux exécutions successives du même binaire, de la même distribution Q8 et du même scénario. Chaque exécution utilise un seul serveur. Le second essai ajoute uniquement le placement de la table `per_layer_token_embd.weight` sur CUDA0. Le système peut conserver des pages de fichiers entre les exécutions.

Les 64 slots partagent un contexte total de 32 768 tokens, soit 512 par slot. Chaque cellule comprend quatre vagues. Les connexions sont établies avant la barrière de départ. À deux clients et 25 % de chat, les vagues comptent alternativement zéro et un chat. À 75 %, elles en comptent un puis deux. Les deux requêtes de chat diffusent 32 tokens, cache de prompt désactivé. Les deux décisions testent une question oui/non et leur probabilité est comparée à celle de la même entrée isolée avec une tolérance absolue de 0,001.

Les latences comprennent l’attente et le traitement côté serveur après la barrière, jusqu’à la fin de la réponse. TTFT mesure le délai jusqu’au premier contenu de chat. P95 est le rang supérieur empirique, qui peut coïncider avec le maximum dans les petites cellules. Le débit divise les succès par la somme des durées des vagues. La colonne slots donne le plus grand nombre de slots actifs observé dans le journal. Le pic client compte les intervalles HTTP qui se chevauchent. Ces vagues de texte court ne mesurent ni un trafic continu ni les conversations longues.

## Table sur hôte

Préparation du serveur en 18.09 s. VRAM du processus avant et après 15 s sans trafic HTTP : 3342 et 3342 Mio. Première décision après cette pause en 25.3 ms. Un seul chargement du modèle. 2 016 réponses validées dont 1 260 chats et 756 décisions.

| Clients | Part chat | Req/s | Chat p50 / p95 (ms) | TTFT p50 / p95 (ms) | Décision p50 / p95 (ms) | Pic client / slots | VRAM après cellule (Mio) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25 % | 7.99 | 459 / 463 | 65 / 67 | 41 / 42 | 2 / 2 | 3350 |
| 2 | 50 % | 4.37 | 458 / 458 | 66 / 67 | 24 / 24 | 2 / 1 | 3350 |
| 2 | 75 % | 2.88 | 916 / 931 | 66 / 94 | 24 / 24 | 2 / 2 | 3350 |
| 2 | 100 % | 2.16 | 928 / 929 | 80 / 94 | — | 2 / 2 | 3350 |
| 4 | 25 % | 8.03 | 498 / 500 | 106 / 109 | 61 / 78 | 4 / 3 | 3350 |
| 4 | 50 % | 4.08 | 980 / 986 | 126 / 130 | 43 / 72 | 4 / 3 | 3350 |
| 4 | 75 % | 2.85 | 1404 / 1407 | 143 / 144 | 24 / 25 | 4 / 3 | 3350 |
| 4 | 100 % | 2.83 | 1409 / 1417 | 134 / 154 | — | 4 / 4 | 3350 |
| 8 | 25 % | 7.62 | 1048 / 1055 | 198 / 200 | 118 / 120 | 8 / 6 | 3350 |
| 8 | 50 % | 5.34 | 1497 / 1498 | 203 / 205 | 81 / 83 | 8 / 7 | 3350 |
| 8 | 75 % | 4.13 | 1938 / 1939 | 205 / 208 | 43 / 44 | 8 / 7 | 3350 |
| 8 | 100 % | 3.99 | 1991 / 2053 | 208 / 304 | — | 8 / 8 | 3352 |
| 16 | 25 % | 8.15 | 2065 / 2070 | 386 / 388 | 231 / 232 | 16 / 14 | 3352 |
| 16 | 50 % | 7.61 | 2101 / 2105 | 323 / 326 | 156 / 158 | 16 / 15 | 3352 |
| 16 | 75 % | 6.24 | 2561 / 2564 | 298 / 303 | 82 / 142 | 16 / 15 | 3352 |
| 16 | 100 % | 6.05 | 2628 / 2696 | 286 / 380 | — | 16 / 16 | 3352 |
| 32 | 25 % | 11.66 | 2848 / 2856 | 678 / 684 | 323 / 532 | 32 / 31 | 3352 |
| 32 | 50 % | 11.08 | 2884 / 2892 | 531 / 536 | 307 / 308 | 32 / 31 | 3352 |
| 32 | 75 % | 9.37 | 3407 / 3428 | 441 / 461 | 149 / 163 | 32 / 30 | 3352 |
| 32 | 100 % | 9.01 | 3540 / 3585 | 385 / 489 | — | 32 / 32 | 3352 |
| 64 | 25 % | 10.27 | 6125 / 6540 | 1383 / 1426 | 764 / 1250 | 64 / 63 | 3352 |
| 64 | 50 % | 8.91 | 7169 / 7210 | 1204 / 1232 | 564 / 807 | 64 / 63 | 3352 |
| 64 | 75 % | 9.77 | 6493 / 6557 | 882 / 1118 | 327 / 335 | 64 / 63 | 3352 |
| 64 | 100 % | 24.37 | 2572 / 2631 | 448 / 561 | — | 64 / 64 | 3364 |


## Table sur CUDA0

Préparation du serveur en 17.88 s. VRAM du processus avant et après 15 s sans trafic HTTP : 5722 et 5722 Mio. Première décision après cette pause en 24.3 ms. Un seul chargement du modèle. 2 016 réponses validées dont 1 260 chats et 756 décisions.

| Clients | Part chat | Req/s | Chat p50 / p95 (ms) | TTFT p50 / p95 (ms) | Décision p50 / p95 (ms) | Pic client / slots | VRAM après cellule (Mio) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25 % | 7.55 | 486 / 515 | 66 / 69 | 23 / 46 | 2 / 1 | 5732 |
| 2 | 50 % | 4.37 | 457 / 458 | 66 / 66 | 24 / 24 | 2 / 1 | 5732 |
| 2 | 75 % | 4.33 | 465 / 466 | 48 / 67 | 24 / 24 | 2 / 2 | 5732 |
| 2 | 100 % | 3.88 | 510 / 521 | 84 / 105 | — | 2 / 2 | 5732 |
| 4 | 25 % | 8.05 | 497 / 497 | 104 / 105 | 43 / 63 | 4 / 3 | 5732 |
| 4 | 50 % | 7.81 | 512 / 517 | 95 / 99 | 43 / 64 | 4 / 3 | 5732 |
| 4 | 75 % | 4.05 | 987 / 989 | 107 / 109 | 24 / 24 | 4 / 3 | 5732 |
| 4 | 100 % | 3.93 | 994 / 1091 | 86 / 186 | — | 4 / 4 | 5732 |
| 8 | 25 % | 9.75 | 819 / 1065 | 183 / 202 | 118 / 121 | 8 / 7 | 5732 |
| 8 | 50 % | 7.43 | 1076 / 1077 | 167 / 169 | 81 / 82 | 8 / 7 | 5732 |
| 8 | 75 % | 5.25 | 1524 / 1527 | 170 / 172 | 43 / 43 | 8 / 7 | 5732 |
| 8 | 100 % | 5.00 | 1597 / 1649 | 184 / 241 | — | 8 / 8 | 5732 |
| 16 | 25 % | 10.34 | 1648 / 1652 | 351 / 353 | 230 / 232 | 16 / 15 | 5732 |
| 16 | 50 % | 9.47 | 1687 / 1696 | 289 / 292 | 156 / 157 | 16 / 15 | 5732 |
| 16 | 75 % | 7.43 | 2150 / 2155 | 263 / 271 | 82 / 134 | 16 / 15 | 5732 |
| 16 | 100 % | 7.10 | 2231 / 2290 | 235 / 258 | — | 16 / 16 | 5734 |
| 32 | 25 % | 11.86 | 2696 / 3339 | 674 / 728 | 350 / 550 | 32 / 31 | 5734 |
| 32 | 50 % | 12.57 | 2541 / 2553 | 502 / 508 | 311 / 313 | 32 / 31 | 5734 |
| 32 | 75 % | 10.44 | 3062 / 3101 | 416 / 438 | 162 / 231 | 32 / 31 | 5734 |
| 32 | 100 % | 9.87 | 3208 / 3293 | 386 / 535 | — | 32 / 32 | 5734 |
| 64 | 25 % | 15.56 | 4010 / 4423 | 1214 / 1245 | 715 / 1131 | 64 / 63 | 5734 |
| 64 | 50 % | 10.16 | 6295 / 6312 | 1141 / 1152 | 367 / 778 | 64 / 63 | 5734 |
| 64 | 75 % | 10.46 | 6087 / 6130 | 849 / 1064 | 329 / 339 | 64 / 63 | 5734 |
| 64 | 100 % | 23.82 | 2589 / 2866 | 463 / 723 | — | 64 / 64 | 5746 |


## Reproduction

[Launch and benchmark instructions](README.md#resident-server-and-parallel-http-replay).
