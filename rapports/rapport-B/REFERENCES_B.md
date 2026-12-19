# REFERENCES_B : politiques de référence dans le scénario B

Rédigé le 2026-12-09 à 19:05. Tous les chiffres viennent des fichiers cités ; aucun n'est estimé.

## 1. Scénario mesuré

- Exécutable : `ns3-opt/build/contrib/nr/examples/ns3.49-gsoc-nr-rl-sched-b-optimized`, source `ns3-opt/contrib/nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc`.
- Arguments : ceux de `SCENARIO_B` dans `ns3-opt/python/ns3_gymnasium_wrapper_B.py` :
  - 5 UE à 20, 60, 120, 200 et 300 m ;
  - un flux BE (5QI 9, budget 300 ms) par UE, en ON/OFF exponentiel 100/100 ms, **7 Mb/s de débit moyen offert**, paquets de 1200 octets ;
  - deux UE tirés au sort par `flowSeed` portent en plus un flux DC-GBR (5QI 82, budget 10 ms) à 1 Mb/s, paquets de 200 octets ;
  - RewardMode 1, FairnessWindowSlots 200, RewardJainPenalty 1, RewardDelayPenalty 1, ObservationFields 9.
- Durée d'un épisode : simTime 10 s, identique à l'entraînement (même `SimB`).
- Ensemble d'évaluation : flowSeed ∈ {27, 1, 51} × simSeed ∈ {101, 102, 103}, soit 9 épisodes par politique.
  - Les paires d'UE DC obtenues sont 1-4 (flowSeed 27), 1-2 (flowSeed 1) et 3-5 (flowSeed 51). Source : colonne `dc_ues` des CSV.

## 2. Calibration de charge (avant mesure)

Rapports flowmon : `ns3-opt/logs/B/calib_*`, avec simSeed 101.

- **Saturation** (`--saturation=1 --simTime=3`) : débit par UE en RR = 9.885 / 9.895 / 9.860 (8.721 BE + 1.139 DC) / 7.659 / 5.993 (4.854 + 1.139) Mb/s. La capacité de la cellule est d'environ 43 Mb/s.
- **beRate = 4** (valeur initiale) : offre 22.86 Mb/s, aucune violation de budget, débit identique pour toutes les politiques (`ns3-opt/logs/B/valid_emul_*.out`). Ce réglage ne discrimine pas.
- **Balayage beRate ∈ {6, 7, 8, 10}** pour Qos/PF/RR (`ns3-opt/logs/B/calib_be*_*`) :
  - à 6 Mb/s, aucune violation ;
  - à 7 Mb/s (offre 38.29), les violations BE apparaissent, et ce ne sont pas les mêmes UE qui sont pénalisés :
    - TdmaQos : UE1 0.19, UE2 0.05, UE4 0.25 ;
    - TdmaPF : UE5 0.32 ;
    - RR : UE5 0.16 ;
  - à 10 Mb/s, la cellule sature (débit ≤ 43.16 Mb/s pour 53.72 offerts).
- Valeur retenue : **beRate = 7 Mb/s**.

## 3. Mesure de TdmaQos et TdmaPF avec la même reward B

TdmaQos et TdmaPF sont mesurés avec l'ordonnanceur AI réglé par `DlSortMode` = 1 (tri QoS) ou 2 (tri PF), et LastAvgTPutWeight 99. La reward B est donc calculée par le même code pour toutes les politiques.

Validation de cette émulation : sur flowSeed = simSeed = 101, les rapports flowmon de l'émulation et des vrais ordonnanceurs `--ueLevelSchedulerType=Qos` / `PF` sont identiques (débits et délais moyens/p95 de chaque flux). Fichiers comparés : `ns3-opt/logs/B/valid_real_{Qos,PF}` et `ns3-opt/logs/B_valid_emul_{qos,pf}_f101_s101`.

## 4. Résultats

Moyenne ± écart-type sur les 9 épisodes.
- Sources : `ns3-opt/results/B/evalB_{qos,pf,equal,priority,priority_inv}.csv` ; logs `ns3-opt/logs/B/refs_*.out`.
- Tableau produit par `rapport-B/scripts/summarize_B.py`.
- Définition des politiques :
  - « qos » : ordonnanceur QoS natif (TdmaQos) ;
  - « pf » : ordonnanceur à équité proportionnelle (TdmaPF) ;
  - « equal » : poids AI identiques ;
  - « priority » : poids haut pour les UE dont le LC principal a une priorité > 50, c'est-à-dire les UE à 1 flux BE ;
  - « priority_inv » : l'inverse.
- Pour DC et BE, les colonnes « p95 » sont la moyenne sur les flux des p95 par flux.

| métrique | qos | pf | equal | priority | priority_inv |
|---|---|---|---|---|---|
| reward B | 1.3819 ± 0.0405 | 1.4114 ± 0.0211 | 1.3503 ± 0.0471 | 1.3721 ± 0.0218 | 1.3249 ± 0.0532 |
| débit total (Mb/s) | 37.68 ± 1.39 | 37.94 ± 1.68 | 37.59 ± 1.29 | 37.84 ± 1.53 | 37.32 ± 1.07 |
| Jain épisode | 0.986 ± 0.007 | 0.990 ± 0.004 | 0.986 ± 0.007 | 0.992 ± 0.004 | 0.984 ± 0.009 |
| part hors budget (tous flux) | 0.105 ± 0.065 | 0.076 ± 0.041 | 0.140 ± 0.082 | 0.168 ± 0.067 | 0.162 ± 0.081 |
| part hors budget BE | 0.146 ± 0.091 | 0.102 ± 0.058 | 0.195 ± 0.114 | 0.134 ± 0.078 | 0.226 ± 0.113 |
| part hors budget DC | 0.0028 ± 0.0044 | 0.0120 ± 0.0076 | 0.0023 ± 0.0032 | 0.2541 ± 0.0555 | 0.0038 ± 0.0057 |
| délai moyen DC (ms) | 3.77 ± 0.53 | 3.98 ± 0.59 | 3.78 ± 0.49 | 7.10 ± 0.76 | 3.76 ± 0.53 |
| p95 DC (ms) | 4.98 ± 1.40 | 5.27 ± 1.43 | 5.11 ± 1.26 | 13.91 ± 0.82 | 5.01 ± 1.36 |
| p95 BE (ms) | 414.6 ± 207.3 | 351.1 ± 160.8 | 450.1 ± 226.4 | 392.2 ± 202.3 | 513.6 ± 262.6 |
| V moyen | 0.0890 ± 0.0627 | 0.0639 ± 0.0398 | 0.1186 ± 0.0823 | 0.0870 ± 0.0537 | 0.1399 ± 0.0821 |
| Jl moyen | 0.804 ± 0.034 | 0.826 ± 0.044 | 0.810 ± 0.039 | 0.794 ± 0.041 | 0.807 ± 0.033 |
| débit UE1 (Mb/s) | 8.09 ± 0.73 | 8.18 ± 0.58 | 8.10 ± 0.71 | 7.99 ± 0.49 | 8.07 ± 0.78 |
| débit UE2 (Mb/s) | 7.15 ± 1.17 | 7.34 ± 1.23 | 7.04 ± 1.09 | 7.15 ± 0.95 | 6.97 ± 1.10 |
| débit UE3 (Mb/s) | 7.80 ± 0.66 | 7.80 ± 0.66 | 7.70 ± 0.68 | 7.79 ± 0.64 | 7.66 ± 0.70 |
| débit UE4 (Mb/s) | 7.05 ± 0.76 | 7.16 ± 0.70 | 6.89 ± 0.82 | 7.00 ± 0.50 | 6.83 ± 0.86 |
| débit UE5 (Mb/s) | 7.58 ± 1.17 | 7.46 ± 0.51 | 7.87 ± 0.97 | 7.91 ± 0.50 | 7.79 ± 1.03 |

Épisodes par politique : qos=9, pf=9, equal=9, priority=9, priority_inv=9

### Comparaison appariée de TdmaPF aux autres (même flowSeed et simSeed)

Différence pf − autre, moyenne ± écart-type sur 9 épisodes, et nombre d'épisodes où pf est meilleur. Calcul fait en ligne à partir des CSV ci-dessus.

| critère | pf − qos | pf − equal | pf − priority |
|---|---|---|---|
| reward B | +0.0295 ± 0.0425 (9/9) | +0.0611 ± 0.0525 (9/9) | +0.0393 ± 0.0166 (9/9) |
| débit total (Mb/s) | +0.263 ± 0.325 (5/9) | +0.351 ± 0.424 (6/9) | +0.109 ± 0.233 (4/9) |
| Jain épisode | +0.0045 ± 0.0066 (7/9) | +0.0045 ± 0.0070 (6/9) | −0.0020 ± 0.0031 (1/9) |
| part hors budget (tous flux) | −0.0289 ± 0.0406 (8/9) | −0.0640 ± 0.0443 (9/9) | −0.0921 ± 0.0293 (9/9) |
| délai moyen DC (ms) | +0.214 ± 0.168 (0/9) | +0.203 ± 0.179 (2/9) | −3.123 ± 0.596 (9/9) |
| p95 DC (ms) | +0.294 ± 0.942 (3/9) | +0.161 ± 0.825 (4/9) | −8.633 ± 1.058 (9/9) |
| part hors budget DC | +0.0092 ± 0.0067 (0/9) | +0.0098 ± 0.0067 (0/9) | −0.2421 ± 0.0580 (9/9) |
| p95 BE (ms) | −63.5 ± 59.6 (9/9) | −99.0 ± 71.6 (9/9) | −41.1 ± 52.2 (8/9) |

## 5. Lecture et décision (règle de l'étape 4)

- **Aucune référence ne domine sur tous les critères.**
  - TdmaPF a la meilleure reward B (meilleur sur 9/9 épisodes face à chacune des autres), le moins de violations de budget et le meilleur p95 BE.
  - Il est en revanche moins bon que TdmaQos et « equal » sur les flux critiques : délai moyen DC plus élevé de 0.2 ms (pf meilleur sur 0/9 épisodes face à qos) et part hors budget DC plus élevée (0.0120 contre 0.0028, pf meilleur sur 0/9).
  - Il est aussi moins bon que « priority » sur le Jain d'épisode (0.990 contre 0.992, pf meilleur sur 1/9).
  - Donc pas d'ajustement du scénario : l'ajustement unique reste disponible.
- **Le professeur est TdmaPF**, la référence de meilleure reward B (1.4114 ± 0.0211). C'est contre lui que le critère de succès de l'étape 6 sera évalué.
- Comme le professeur est un ordonnanceur natif, **le pré-entraînement par imitation imite « priority »**, meilleure de priority (1.3721) et equal (1.3503). Le point de départ du PPO est donc inférieur au professeur de 0.039 en reward B.
- Ce que PPO peut chercher :
  - TdmaQos protège les flux DC mais sacrifie les BE des UE à 1 flux ;
  - TdmaPF protège les BE mais dégrade légèrement les DC ;
  - « priority » est équitable en débit mais fait rater leur budget à 25 % des paquets DC.
  - Une politique qui combine ces avantages battrait TdmaPF sur la reward B ET sur un critère QoS (part DC hors budget ou p95 DC).
- Remarque : les écarts-types non appariés (±0.02 à ±0.05 en reward) viennent surtout de la variabilité entre épisodes. Les comparaisons appariées sont plus informatives.
