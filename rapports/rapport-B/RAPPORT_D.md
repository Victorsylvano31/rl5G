# Rapport D — horizon long, rappel renforcé vers TdmaPF, et CMA-ES (scénario B)

Rédigé le 2026-12-10 à 12:15. Chaque chiffre renvoie à son fichier source ; aucun n'est estimé. Le déroulé (heures, commandes, incidents) est dans `rapport-B/JOURNAL.md`, section « D ». Les tableaux viennent de `rapport-B/scripts/summarize_D.py` (sortie complète : `rapport-B/D_stats.txt`).

**Question posée :** un horizon plus long empêche-t-il PPO-C de s'éloigner de l'ordonnanceur à équité proportionnelle (TdmaPF) ? Et une correction de TdmaPF, quelle qu'elle soit, peut-elle le battre ?

## Résumé

- **Échec du critère de succès fixé à l'avance, pour toutes les politiques D.** PPO-D final : reward B 1.4072 ± 0.0017. PPO-D best : 1.4114. CMA-ES : 1.4167. Seuil : 1.4325. Aucune ne passe non plus sous 0.057 de part hors budget.
- **L'horizon long et le rappel β = 0.2 suppriment presque toute la dérive de C.**
  - PPO-D final perd −0.0043 ± 0.0017 en reward B par rapport à TdmaPF (apparié). PPO-C perdait −0.0514.
  - Part hors budget : 0.080, contre 0.113 pour PPO-C et 0.076 pour TdmaPF.
  - Débit : −0.13 %, contre −1.71 % pour PPO-C.
  - PPO-D reste collé à TdmaPF : mean(a²) en évaluation sur les 9 épisodes vaut 0.0086 ± 0.0013, contre 0.1395 ± 0.0112 pour C.
- **Mais PPO-D n'améliore jamais TdmaPF.** Sur aucune des 3 graines, aucune évaluation de suivi (tous les 20k pas) n'a dépassé la valeur à 0 pas, qui est exactement TdmaPF.
  - Le modèle BEST de chaque graine est donc le modèle initial. Son évaluation reproduit TdmaPF à l'identique (écart 0 sur les 27 épisodes).
- **CMA-ES** a optimisé directement la reward d'épisode sur une règle à 3 paramètres. Il trouve une correction un peu meilleure en reward B (+0.0053, meilleure sur 6/9 épisodes).
  - Ce gain est 4 fois trop faible pour le critère (+0.0211 requis) et n'est pas robuste. La règle gagne sur les 6 épisodes simSeed 101 et 103, mais perd sur les 3 épisodes simSeed 102 (−0.026 à −0.053).
  - Elle dégrade nettement les flux critiques : part hors budget 0.095 contre 0.076, p95 DC-GBR 10.96 contre 5.27 ms.
- **Conclusion :** même l'optimisation directe n'atteint pas le critère dans la famille de corrections testée. **L'échec à battre nettement TdmaPF ne vient donc pas principalement de PPO.**
  - Avec cette reward et ce scénario, TdmaPF est très proche du meilleur ordonnancement atteignable par une correction de ses poids.
  - PPO a sa part : il ne trouve même pas le petit gain moyen que trouve CMA-ES.
  - Ce constat vaut pour la famille de règles testée (3 paramètres, 15 générations). Ce n'est pas une preuve qu'aucune correction n'existe.

## 1. Ce qui a été fait

### D1. Script

`ns3-opt/python/train_ppo_D.py` est une copie de `train_ppo_C.py`, qui reste inchangé. Changements, et seulement ceux-là :
- gamma 0.95 et gae_lambda 0.95 (C : 0.3 et 0.9) ;
- β = 0.2 (C : 0.05). Rappel : la récompense d'entraînement vaut reward B − β·mean(a²) ;
- sauvegarde de `results/B/<tag>_seedX_best.zip` à chaque évaluation de suivi (t = 0, puis tous les 20k pas) lorsque la moyenne des 3 épisodes de suivi dépasse strictement le meilleur score déjà vu. À t = 0, c'est le modèle initial, c'est-à-dire TdmaPF ;
- tag par défaut `ppo_D`.

Le reste est identique à C : DlSortMode 3, couche de sortie de l'acteur initialisée à 0, log_std_init −1.5, ent_coef 0, lr 1e-4, n_steps 2000, batch 100, 10 époques, clip 0.1, réseau 64×64.

### D2. Test court

Graine 9201, 30k pas, tmux `D_test`, log `logs/ppo_D_test_seed9201.log`.
- Suivi : 1.428546 à 0 pas (= TdmaPF), 1.427397 à 20k, 1.427573 à 30k. À comparer à C3 : 1.417689 puis 1.407202.
- Pas de NaN, pas d'erreur. std 0.223, approx_kl 0.0029.

### D3. Entraînement complet

3 graines de 300k pas en parallèle, une session tmux par graine.

**Incidents** (détails dans `JOURNAL.md`). Pendant que CMA-ES tournait en parallèle (charge ≈ 10 pour 8 cœurs) :
- la graine 9203 s'est bloquée vers 38k pas : le python et la simulation ns-3 attendaient chacun un message de l'autre via ZMQ ;
- la graine 9201 s'est arrêtée vers 66k pas sur `google.protobuf.message.DecodeError: Field number 0 is illegal.`, un message ns3gym illisible.

Aucun NaN, aucune erreur d'apprentissage.

Les deux graines ont été relancées une fois la charge revenue à environ 3, sous le tag `ppo_D_r2` : mêmes graines, nouveaux noms de fichiers, rien n'est écrasé. Script : `rapport-B/scripts/run_D_seed_v2.sh`.
- Les runs sont déterministes : les relances redonnent exactement les mêmes valeurs de suivi que les premiers runs (9201 : 1.427397 à 20k, 1.426945 à 40k, 1.425742 à 60k ; 9203 : 1.426440 à 20k).
- Elles ont dépassé les points d'arrêt sans incident.
- Cause probable du problème de communication : la surcharge CPU. C'est une hypothèse, non prouvée.

Runs retenus :
- 9201 : `ppo_D_r2_seed9201`, de 07:44 à 11:51 ;
- 9202 : `ppo_D_seed9202`, de 07:00 à 10:54 ;
- 9203 : `ppo_D_r2_seed9203`, de 07:44 à 11:51.

Les trois se sont terminés sans Traceback et ont produit leur modèle final.

Le script `run_D_seed.sh`, comme `run_C_seed.sh` dont il est copié, lisait `$?` après `$(date)`. Le code affiché valait donc toujours 0, y compris pour le plantage de 9201. C'est corrigé dans `run_D_seed_v2.sh`. Les « code 0 » de C ne prouvent donc rien à eux seuls, mais les logs de C ne contiennent aucun Traceback et tous les modèles sont présents.

### D4. Évaluation finale

Modèles FINAL et BEST de chaque graine, évalués sur les 9 épisodes de REFERENCES_B.md (flowSeed {27, 1, 51} × simSeed {101, 102, 103}) avec `evaluate_C.py` → `evalC_<run>.csv` et `evalC_<run>_best.csv`.

**Biais de sélection, à signaler clairement : les 3 épisodes de suivi (flowSeed 27, 1, 51 ; simSeed 101) font partie des 9 épisodes d'évaluation.** La sélection du modèle BEST est donc biaisée en sa faveur sur 3 des 9 épisodes (tableau 4).
- En pratique, ce biais n'a pas d'effet ici : aucune évaluation de suivi n'a dépassé t = 0, et le BEST de chaque graine est le modèle initial, c'est-à-dire TdmaPF.
- PPO-D best est donc TdmaPF par construction, pas un modèle appris.

### D6. CMA-ES

Le nombre de cœurs et la charge ont été vérifiés pendant D3 : nproc = 8, 64.8 % de CPU libre, soit environ 5 cœurs libres, au moins 2 comme demandé. CMA-ES a donc été lancé en parallèle de D3.

Lancement : `cmaes_C.py --port-base 7700` tel qu'il est écrit, sous `timeout 7200` (`rapport-B/scripts/run_D_cmaes.sh`).
- Valeurs par défaut : popsize 8, 15 générations, sigma0 0.5, bornes [−3, 3].
- Règle optimisée : a_i = tanh(T1·urgence_i + T2·(1 − débit_i/débit moyen) + T3).
- Fitness : reward B moyenne sur 3 épisodes d'optimisation (555001 à 555003), disjoints de l'évaluation.

Résultats :
- durée 40 min 38 s, code 0, sous la limite de 2 h ;
- θ = 0 (TdmaPF) : 1.395100 sur les épisodes d'optimisation ;
- meilleur candidat : θ = [2.084998, −0.982416, −1.286989], soit 1.409399 (+0.0143) à la génération 14 (`ns3-opt/logs/B/D_cmaes.out`, `ns3-opt/results/B/cmaes_C_history.csv`, figure `D_cmaes.png`).

Cette règle a ensuite été évaluée sur les 9 épisodes → `evalC_cmaes_D_best.csv`.

## 2. Résultats

### Tableau 1 : moyenne des moyennes par graine (± écart-type entre graines), 9 épisodes

TdmaPF et CMA-ES n'ont qu'une seule exécution, donc pas d'écart-type.

| métrique | TdmaPF | PPO-C | PPO-D final | PPO-D best | CMA-ES |
|---|---|---|---|---|---|
| récompense B | 1.4114 | 1.3600 ± 0.0013 | 1.4072 ± 0.0017 | 1.4114 ± 0.0000 | 1.4167 |
| débit total (Mb/s) | 37.94 | 37.29 ± 0.03 | 37.90 ± 0.01 | 37.94 ± 0.00 | 38.05 |
| débit UE1 (Mb/s) | 8.18 | 8.18 ± 0.00 | 8.18 ± 0.00 | 8.18 ± 0.00 | 8.10 |
| débit UE5 (Mb/s) | 7.46 | 6.79 ± 0.03 | 7.41 ± 0.02 | 7.46 ± 0.00 | 7.82 |
| Jain épisode | 0.990 | 0.987 ± 0.000 | 0.990 ± 0.000 | 0.990 ± 0.000 | 0.990 |
| part hors budget (tous flux) | 0.076 | 0.113 ± 0.001 | 0.080 ± 0.001 | 0.076 ± 0.000 | 0.095 |
| part hors budget DC-GBR | 0.0120 | 0.0388 ± 0.0019 | 0.0143 ± 0.0010 | 0.0120 ± 0.0000 | 0.0784 |
| p95 DC-GBR (ms) | 5.27 | 11.53 ± 0.45 | 6.04 ± 0.26 | 5.27 ± 0.00 | 10.96 |
| p95 BE (ms) | 351.1 | 414.8 ± 4.8 | 355.6 ± 5.2 | 351.1 ± 0.0 | 320.4 |
| mean(a²) en évaluation | — | 0.1395 ± 0.0112 | 0.0086 ± 0.0013 | 0.0000 | 0.5512 |

Sources :
- `evalB_pf.csv` ;
- `evalC_ppo_C_seed910{1,2,3}.csv` ;
- `evalC_ppo_D_r2_seed9201.csv`, `evalC_ppo_D_seed9202.csv`, `evalC_ppo_D_r2_seed9203.csv` et leurs `_best` ;
- `evalC_cmaes_D_best.csv`.

### Tableau 2 : récompense B par graine

| politique | 9201 / 9101 | 9202 / 9102 | 9203 / 9103 |
|---|---|---|---|
| PPO-C | 1.3597 | 1.3588 | 1.3614 |
| PPO-D final | 1.4072 | 1.4055 | 1.4088 |
| PPO-D best | 1.4114 | 1.4114 | 1.4114 |

### Tableau 3 : écart apparié à TdmaPF (même flowSeed, même simSeed)

| politique | Δ récompense B | meilleur que TdmaPF | Δ part hors budget | Δ p95 DC-GBR (ms) | perte de débit |
|---|---|---|---|---|---|
| PPO-C | −0.05143 ± 0.00131 | 0/27 | +0.0368 ± 0.0012 | +6.25 ± 0.45 | 1.71 % |
| PPO-D final | −0.00425 ± 0.00167 | 7/27 | +0.0039 ± 0.0014 | +0.76 ± 0.26 | 0.13 % |
| PPO-D best | 0.00000 ± 0.00000 | 0/27 (égal partout) | 0.0000 | 0.00 | 0.00 % |
| CMA-ES | +0.00526 | 6/9 | +0.0187 | +5.68 | −0.27 % (gain) |

Écart de reward B de CMA-ES par épisode, (flowSeed, simSeed) :

| simSeed | flowSeed 27 | flowSeed 1 | flowSeed 51 |
|---|---|---|---|
| 101 | +0.0353 | +0.0184 | +0.0301 |
| 102 | −0.0257 | −0.0532 | −0.0323 |
| 103 | +0.0197 | +0.0152 | +0.0398 |

Le gain dépend du tirage radio (simSeed) : la règle gagne sur les 6 épisodes simSeed 101 et 103 et perd sur les 3 épisodes simSeed 102.

### Tableau 4 : biais de sélection, épisodes de suivi (simSeed 101) contre les 6 autres

| politique | 3 épisodes de suivi | 6 autres épisodes |
|---|---|---|
| TdmaPF | 1.4285 | 1.4028 |
| PPO-C | 1.3543 ± 0.0006 | 1.3628 ± 0.0016 |
| PPO-D final | 1.4193 ± 0.0022 | 1.4011 ± 0.0014 |
| PPO-D best | 1.4285 ± 0.0000 | 1.4028 ± 0.0000 |
| CMA-ES | 1.4565 | 1.3968 |

### Évolution pendant l'entraînement (figure `figures/D_apprentissage.png`)

Suivi sur les 3 épisodes de suivi (`results/B/<run>_eval.csv`). TdmaPF sur ces 3 mêmes épisodes vaut 1.428546.

| pas | 9201 | 9202 | 9203 |
|---|---|---|---|
| 0k | 1.428546 | 1.428546 | 1.428546 |
| 20k | 1.427397 | 1.426646 | 1.426439 |
| 40k | 1.426945 | 1.425060 | 1.422221 |
| 60k | 1.425742 | 1.417560 | 1.424037 |
| 80k | 1.425627 | 1.421734 | 1.420789 |
| 100k | 1.425265 | 1.419825 | 1.422575 |
| 120k | 1.424184 | 1.420305 | 1.423327 |
| 140k | 1.422789 | 1.418865 | 1.426915 |
| 160k | 1.422916 | 1.415534 | 1.424112 |
| 180k | 1.418940 | 1.418873 | 1.423480 |
| 200k | 1.423223 | 1.418299 | 1.424538 |
| 220k | 1.417432 | 1.419332 | 1.425362 |
| 240k | 1.419434 | 1.421079 | 1.426430 |
| 260k | 1.420838 | 1.417853 | 1.424409 |
| 280k | 1.418067 | 1.417514 | 1.426123 |
| 300k | 1.420622 | 1.419149 | 1.425243 |

- Meilleure valeur après 0 pas : 9201 1.427397 (20k), 9202 1.426646 (20k), 9203 1.426915 (140k). Toutes sont inférieures à 1.428546 (t = 0).
- C, aux mêmes moments (graines 9101 / 9102 / 9103) :
  - à 100k : 1.3824 / 1.3870 / 1.3875 ;
  - à 300k : 1.3568 / 1.3529 / 1.3552.
- **D se stabilise à −0.003 à −0.010 sous TdmaPF, là où C chutait de façon continue.**
- Récompense B d'entraînement, par bloc de 30k pas (`ppo_checkpoints/rewards_<run>.npy`) : bruitée, sans tendance (9201 : 1.3755 → 1.3972 ; 9202 : 1.3944 → 1.3847 ; 9203 : 1.3919 → 1.3875).
  - Elle est plus basse que le suivi, car elle inclut le bruit d'exploration : std 0.22, donc mean(a²) d'entraînement ≈ 0.05, presque entièrement dû à ce bruit.
- mean(a²) en évaluation déterministe à 300k, sur les 3 épisodes de suivi : 0.0086 / 0.0090 / 0.0064. La moyenne de la politique bouge à peine.

## 3. Verdict au regard du critère (D5)

Rappel du critère : la moyenne des 3 graines doit dépasser 1.4114 + 0.0211 = 1.4325 en reward B, **ou** donner une part hors budget < 0.057 avec une perte de débit total ≤ 2 %.

| politique | reward B (> 1.4325 ?) | part hors budget (< 0.057 ?) | perte de débit (≤ 2 % ?) | verdict |
|---|---|---|---|---|
| PPO-D final | 1.4072 — non | 0.0802 — non | 0.13 % — oui | **NON ATTEINT** |
| PPO-D best | 1.4114 — non | 0.0763 — non | 0.00 % — oui | **NON ATTEINT** (= TdmaPF) |
| CMA-ES | 1.4167 — non | 0.0950 — non | −0.27 % — oui | **NON ATTEINT** |

## 4. Que peut-on en conclure ?

1. **L'horizon court était bien la cause de la dérive de C. C'est confirmé pour l'essentiel.**
   - Avec γ = 0.95, gae_λ = 0.95 et β = 0.2, toutes choses égales par ailleurs, la perte de reward B passe de −0.051 à −0.004, et l'UE lointain n'est plus sacrifié (UE5 : 7.41 contre 6.79 Mb/s).
   - Limite : deux paramètres ont changé en même temps, γ/λ et β. Cette expérience ne permet pas de dire lequel compte le plus.
2. **Un PPO stable n'est pas un PPO qui progresse.**
   - En 300k pas, PPO-D n'a jamais dépassé TdmaPF sur les épisodes de suivi.
   - Sa récompense d'entraînement n'a pas de tendance, et ses corrections restent minuscules (mean(a²) ≤ 0.009).
   - Le gradient de PPO ne trouve pas, à cette échelle, de direction qui améliore TdmaPF.
3. **CMA-ES, qui optimise directement la reward d'épisode, n'atteint pas le critère non plus.**
   - Son gain moyen (+0.005) est faible, dépend du tirage radio et s'accompagne d'une forte dégradation des flux DC-GBR (part hors budget ×6.5, p95 ×2).
   - La reward B récompense donc surtout le débit et l'équité. Elle tolère qu'une correction pénalise les flux critiques, ce qui suggère qu'elle est mal alignée avec l'objectif de QoS.
   - Le gain obtenu sur les épisodes d'optimisation (+0.0143) diminue fortement sur l'évaluation (+0.0053). Il y a de la sur-adaptation aux 3 épisodes d'optimisation.
4. **Comme demandé : la limite principale ne vient pas de PPO.** Dans ce scénario et avec cette reward, aucune correction trouvée de TdmaPF ne le bat nettement : ni par PPO (C, D), ni par optimisation directe (CMA-ES).
   - Les 4 essais (B, C, D, CMA-ES) convergent vers la même conclusion : TdmaPF est quasi optimal pour cette reward B, et la marge exploitable est de l'ordre de 0.005, pas de 0.02.
   - Réserve : CMA-ES n'a exploré qu'une famille de règles à 3 paramètres, avec 15 générations et 3 épisodes d'optimisation. C'est un indice fort, pas une preuve.
5. **Pour le mémoire**, le résultat est un résultat négatif solide et reproductible : 3 graines, écarts-types entre graines ≤ 0.002, runs déterministes. Il est plus informatif que « PPO a échoué » : le problème posé (cette reward, cette charge, ce pas de décision) laisse très peu de marge au-dessus d'un ordonnanceur classique bien choisi.

## 5. Figures (`rapport-B/figures/`, script `rapport-B/scripts/figures_D.py`)

- `D_apprentissage.png` : trois panneaux.
  - Suivi tous les 20k pas des graines D (traits pleins) et C (pointillés), avec en repère TdmaPF à 1.4285.
  - Récompense B d'entraînement de D, en moyenne glissante sur 5 épisodes.
  - mean(a²) d'entraînement de D.
- `D_comparaison.png` : distribution par épisode de la reward B, de la part hors budget et du p95 DC-GBR, pour TdmaPF, PPO-C, PPO-D final, PPO-D best et CMA-ES.
- `D_cmaes.png` : fitness de chaque candidat CMA-ES par génération, meilleur cumulé, et repère θ = 0 à 1.3951.

## 6. Fichiers produits pour D

Aucun fichier existant de B ou de C n'a été modifié ; tous les fichiers de D sont nouveaux.

- **Python** : `ns3-opt/python/train_ppo_D.py`.
- **Scripts** : `rapport-B/scripts/run_D_seed.sh`, `run_D_seed_v2.sh`, `run_D_cmaes.sh`, `summarize_D.py`, `figures_D.py`.
- **Résultats** (`ns3-opt/results/B/`) :
  - runs retenus :
    - `ppo_D_r2_seed9201_*` ;
    - `ppo_D_seed9202_*` ;
    - `ppo_D_r2_seed9203_*`.
    - Fichiers de chaque run : `model.zip`, `best.zip`, `init_model.zip`, `eval.csv`.
  - évaluations sur 9 épisodes :
    - `evalC_ppo_D_r2_seed9201{,_best}.csv` ;
    - `evalC_ppo_D_seed9202{,_best}.csv` ;
    - `evalC_ppo_D_r2_seed9203{,_best}.csv` ;
    - `evalC_cmaes_D_best.csv`.
  - CMA-ES : `cmaes_C_history.csv` ;
  - test D2 : `ppo_D_test_seed9201_*` ;
  - runs interrompus, conservés mais non utilisés : `ppo_D_seed9201_*`, `ppo_D_seed9203_*` ;
  - `ppo_checkpoints/` : 56 fichiers `*ppo_D*`.
- **Logs** :
  - `logs/ppo_D_test_seed9201.log` ;
  - `logs/ppo_D_seed920{1,2,3}.log`, dont 9201 et 9203 interrompus ;
  - `logs/ppo_D_r2_seed920{1,3}.log` ;
  - `ns3-opt/logs/B/D_cmaes.out` ;
  - `ns3-opt/logs/B/final_*D*.out` ;
  - `rapport-B/run_D9202.out`, `run_D920{1,3}r2.out`, `run_D920{1,3}.out` (interrompus), `run_D_cmaes.out`.
- **Rapport** : `rapport-B/RAPPORT_D.md`, `rapport-B/D_stats.txt`, figures `D_*.png`.

## 7. État final

- Toutes mes sessions D sont terminées : `D_test`, `D9201`, `D9202`, `D9203`, `D9201r2`, `D9203r2`, `D_cmaes`. Il ne reste que `claudeB`, `ppo1` et `ppo3`, qui n'ont pas été touchées.
- `~/rl5g-project/ns3` n'a été ni modifié, ni compilé, ni exécuté. Aucun résultat B, C ou D n'a été supprimé ou écrasé.
- Écarts et incidents, détaillés en D3 et dans le journal :
  - blocage ZMQ de 9203 et plantage ZMQ de 9201 sous surcharge, traités par une relance sous un nouveau tag ;
  - codes de retour erronés de `run_D_seed.sh` et `run_C_seed.sh` ;
  - un `pkill -f` trop large a tué mon propre shell, sans autre conséquence.
