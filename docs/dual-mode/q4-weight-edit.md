# Gemma dual-mode en Q4_K_M sur RTX 4070 Laptop

Le Q4_K_M standard constitue l’option compacte retenue pour cet essai. Le fichier Gemma occupe 3 106 738 272 octets contre 5 048 352 864 pour le Q8_0, soit une réduction de 38,46 %. La distribution principale reste le Q8_0.

| Backbone et adaptateur décisionnel | Bonnes décisions sur 320 | Brier multiclasse ↓ | Perplexité ↓ | KL par rapport au BF16 ↓ | Même premier token que BF16 |
|---|---:|---:|---:|---:|---:|
| Q8_0 + D1A d’origine | 255 | 0,2705 | 130,15 | 0,00690 | 96,85 % |
| Q4_K_M + D1A d’origine | 257 | 0,2798 | 133,09 | 0,15680 | 85,04 % |
| Q4_K_M édité + D1A d’origine | 257 | 0,2792 | 133,34 | 0,15579 | 84,51 % |
| Q4_K_M + LoRA édité | 252 | 0,2771 | 133,09 | 0,15680 | 85,04 % |
| Q4_K_M édité + LoRA édité | 253 | 0,2766 | 133,34 | 0,15579 | 84,51 % |

Le LoRA D1A est actif seulement pour les décisions. Les mesures de génération sont donc communes aux deux adaptateurs pour un même backbone. Elles portent sur 762 positions dans 18 extraits, avec BF16, Q8 et les deux Q4 rejoués en série sur CUDA0. Les buffers de poids sur GPU dans ce test représentaient 2 419,40 Mio en Q8 et 1 407,73 Mio en Q4. Ces valeurs excluent notamment le cache KV et les buffers de calcul.

L’édition a modifié les échelles de 6 318 943 des 7 790 592 blocs présents dans 212 tenseurs Q4_K. Tous les codes entiers et les autres types de tenseurs ont été vérifiés octet par octet. La somme des erreurs quadratiques face aux poids BF16 diminue de 0,2033 % sur ces tenseurs. Le format, le nombre d’octets du modèle et le rang du LoRA sont identiques à ceux de leurs témoins.

Les 320 questions publiques proviennent du lot déjà utilisé pour l’étude Q8. Les quatre combinaisons en Q4 ont été exécutées sur la RTX. Le résultat Q8 des décisions a été repris du passage précédent sur les mêmes questions. Le Q4 standard gagne neuf réponses et en perd sept face au Q8. À LoRA d’origine, l’édition des échelles du Q4 corrige une réponse et en dégrade une. L’édition du LoRA (attention ×1,25, MLP ×0,75) dégrade l’exactitude sur les deux backbones Q4. Ce test de régression ne permet pas de conclure à une supériorité générale du Q4 sur le Q8.


[Q4 block refit script](../../scripts/dual-mode/refit-q4.py) · [Resident server benchmark](resident-q4.md)
