# Journal du scénario B « QoS réelle »

Note : à la demande de l'utilisateur, le dossier de travail est `~/rl5g-project/rapport-B/` (avec un tiret) et non `rapport_B/`. Tous les livrables B (JOURNAL, DESIGN_B, REFERENCES_B, RAPPORT_FINAL_B, figures/) y sont écrits.

## Étape 0 : sauvegarde — 2026-12-09 17:27

Commande :
```
B=backups/2026-12-09_B; mkdir -p $B/ns3-opt rapport-B/figures
rsync -a ns3-opt/results ns3-opt/python ns3-opt/logs $B/ns3-opt/ && rsync -a logs $B/
```
Résultat : `~/rl5g-project/backups/2026-12-09_B/` = 83 Mo au total
(ns3-opt/results 71 Mo, ns3-opt/python 176 Ko, ns3-opt/logs 2,9 Mo, logs/ 8,8 Mo).
Disque : 273 Go libres. Machine : 8 cœurs, charge 0,05. Sessions tmux existantes : ppo1, ppo3 (inactives), claudeB.

## Étape 1 : graines de confirmation 8005 et 8006 — lancement 2026-12-09 17:28

Réglage de 8004 retrouvé dans `logs/ppo_binary_bc_g0_5ue_seed8004.log` (tag `ppo_binary_bc_g0_5ue`, gamma 0, lr 1e-4, 100k pas, n_steps 2000, batch 100 codé en dur dans `train_ppo_binary_bc.py`).
Ports libres vérifiés avec `ss -ltnp` (occupés : 22, 53, 7410, 22401, 35443, 40007, 43511, 44025).
Ports retenus : 8005 → entraînement 7925, évaluations intermédiaires 8025, évaluation finale 7975 ; 8006 → 7926 / 8026 / 7976.
Script : `rapport-B/scripts/chain_bc2.sh`, lancé dans la session tmux `bin_bc2` :
```
tmux new-session -d -s bin_bc2 -c ~/rl5g-project/ns3-opt ~/rl5g-project/rapport-B/scripts/chain_bc2.sh
```
Particularité : chaque reset ns3gym exécute `./ns3 run` (qui recompile si une source a changé). Pour ne pas casser un run en modifiant le C++ (étape 3), la chaîne attend entre 8005 et 8006 tant que le fichier `rapport-B/HOLD` existe. Les fichiers `rapport-B/RUNNING_800x` signalent un run en cours.
Sorties attendues : `ns3-opt/results/ppo_binary_bc_g0_5ue_seed800{5,6}_{model.zip,bc_model.zip,eval.csv}`, `ns3-opt/results/randomized_ppo_binary_bc_g0_5ue_seed800{5,6}_model.csv`, `logs/ppo_binary_bc_g0_5ue_seed800{5,6}{,_final_eval}.log`.

## Étape 2 : conception — 2026-12-09 17:30 → 17:41

Lecture du code (lecture seule). Livrable : `rapport-B/DESIGN_B.md`.
Constat important : chaque reset ns3gym exécute `./ns3 run` (recompilation si une source change). Je ne modifie donc pas `ns3-opt` pendant 8005. Les fichiers C++ modifiés sont préparés dans `rapport-B/staging/` et vérifiés par compilation isolée des 4 unités (commandes de `cmake-cache/compile_commands.json`, objets écrits dans le dossier scratch, hors de `build/`) : 4/4 sans erreur.
Sauvegarde des originaux avant toute modification : `backups/2026-12-09_B/ns3-opt/contrib/nr/model/nr-mac-scheduler-{tdma-ai,ue-info-ai,ai-ns3-gym-env}.{h,cc}`, `.../examples/CMakeLists.txt`, `.../gsoc-nr-rl-based-sched.cc`.
Nouveaux fichiers Python, créés directement dans `ns3-opt/python/` (aucun original n'est modifié) : `ns3_gymnasium_wrapper_B.py`, `evaluate_B.py`, `train_ppo_B.py`.
Rythme de 8005 : 10 000 pas en environ 11 min, donc fin de l'entraînement vers 19h20 et fin de l'évaluation finale vers 19h35.
17:41 : création de `rapport-B/HOLD`. La chaîne `bin_bc2` attendra après 8005. J'appliquerai les modifications C++, compilerai et ferai la non-régression et les mesures de l'étape 4 sans aucun run en parallèle, puis je retirerai HOLD pour lancer 8006.

## 18:52 — Étape 1 : seed 8005 terminée
- Fin de l'entraînement à 18:40:22 (code 0), fin de l'évaluation finale à 18:51:25 (code 0). Source : `rapport-B/chain_bc2.out`.
- Évaluations en cours d'entraînement (`ns3-opt/results/ppo_binary_bc_g0_5ue_seed8005_eval.csv`) :
  - de 0 à 80k pas, identiques à la politique « priority » (1-2 : 1.742610, 1-4 : 1.742597, 3-5 : 1.742597, favours 1.000) ;
  - à 100k : 1-2 = 1.742732 (favours 0.807), 3-5 = 1.742763 (favours 0.739).
- Évaluation finale sur les 10 affectations (`ns3-opt/results/randomized_ppo_binary_bc_g0_5ue_seed8005_model.csv`, ligne mean) :
  - reward 1.742716, favours 0.8128, Jain 0.9738, débit total 50.493 Mb/s, délai DC-GBR 3783.0 ms ;
  - pour comparaison, 8004 donne reward 1.742651, favours 0.9216, Jain 0.9878, débit 50.485 Mb/s, délai 3754.3 ms.
- Sorties :
  - `ns3-opt/results/ppo_binary_bc_g0_5ue_seed8005_{model,bc_model}.zip` et `.png` ;
  - `logs/ppo_binary_bc_g0_5ue_seed8005*.log` ;
  - `ns3-opt/logs/randomized_ppo_binary_bc_g0_5ue_seed8005_model_*`.
- HOLD est toujours en place : la chaîne `bin_bc2` attend avant 8006. J'enchaîne avec l'étape 3 (application du C++ et compilation), sans aucun run en parallèle.

## 18:52 — Étape 3 : application du C++ et compilation
- Les sauvegardes dans `backups/2026-12-09_B/ns3-opt/contrib/nr/...` ont été vérifiées avec `cmp` : elles sont identiques aux originaux.
- J'ai copié dans `ns3-opt` les 6 fichiers `contrib/nr/model/nr-mac-scheduler-{ue-info-ai,tdma-ai,ai-ns3-gym-env}.{h,cc}`, le fichier `contrib/nr/examples/CMakeLists.txt` et le nouveau `contrib/nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc`, tous depuis `rapport-B/staging/`.
- Commande lancée : `./ns3 build gsoc-nr-rl-based-sched gsoc-nr-rl-sched-b` (profil optimized). Log : `logs/build_B.log`.
- 18:53 : 1er build rc=1, « Target to build does not exist: gsoc-nr-rl-sched-b » (cache CMake pas encore régénéré). La lib nr et gsoc-nr-rl-based-sched ont bien compilé, en 36 s. Je relance avec `./ns3 build` (sans cible), log `logs/build_B2.log`.
- 18:55 : 2e build (`./ns3 build`, 2 min 28 s). rc=1 uniquement à cause de 4 erreurs déjà présentes dans les exemples opengym incompatibles avec ns-3.49 : `contrib/opengym/examples/linear-mesh{,-2}/sim.cc` (SetTos) et `rl-tcp/tcp-rl.h` (GetInstanceTypeId final). Aucune n'est liée à B.
  - Les cibles utiles ont été produites : `build/contrib/nr/examples/ns3.49-gsoc-nr-rl-sched-b-optimized` (18:55) et `ns3.49-gsoc-nr-rl-based-sched-optimized` (18:53). Aucune erreur dans les fichiers nr.
  - Remarque : `./ns3 run <cible>` ne reconstruit que sa cible, donc ces erreurs opengym ne gênent pas les entraînements.
- 18:55 : non-régression lancée : `venv-rl/bin/python ../rapport-B/scripts/regression_B.py`, log `logs/regression_B.log`.
- 18:57 : NON-RÉGRESSION RÉUSSIE (`logs/regression_B.log`). equal = 1.465227 (attendu 1.465227, écart 4.2e-07) ; priority = 1.742610 (attendu 1.742604, écart 5.7e-06), favours 1.000.
- 18:58 : calibration de saturation : `build/contrib/nr/examples/ns3.49-gsoc-nr-rl-sched-b-optimized --ueLevelSchedulerType={RR,Qos} --saturation=1 --simTime=3 --simSeed=101 --outputDir=logs/B --simTag=calib_sat_{RR,Qos}`. Rapports dans `ns3-opt/logs/B/calib_sat_*`. Débit en RR par UE (BE+DC) : 9.885 / 9.895 / 8.721+1.139 / 7.659 / 4.854+1.139 Mb/s ; en Qos : 5.637 / 5.637 / 14.376+1.139 / 5.348 / 8.413+1.139 Mb/s. Validation de l'émulation lancée (`logs/B/valid_*`).
- 18:58 : ÉMULATION VALIDÉE. Sur flow=sim=101 (scénario B par défaut), AI+DlSortMode=1 donne des rapports flowmon identiques à TdmaQos réel (`logs/B/valid_real_Qos` vs `ns3-opt/logs/B_valid_emul_qos_f101_s101`), et AI+DlSortMode=2 identiques à TdmaPF réel (`logs/B/valid_real_PF` vs `logs/B_valid_emul_pf_f101_s101`) : débits et délais moyens/p95 égaux au µs près. Avec beRate=4 (ρ≈0.54), aucun flux ne dépasse son budget ; débit total 22.849 Mb/s pour une offre de 22.855 (`logs/B/valid_emul_*.out`). Ce scénario ne discrimine pas assez, je lance un balayage de charge : beRate ∈ {6,7,8,10}, Qos/PF/RR, simSeed 101.
- 18:59 : balayage de charge (Qos/PF/RR natifs, simSeed 101), rapports `ns3-opt/logs/B/calib_be{6,7,8,10}_{Qos,PF,RR}`. Résultats, au format UE type : débit Mb/s / p95 ms / part hors budget :
  - be=6 : offre 33.14, tout est servi, aucune violation.
  - be=7 : offre 38.29, débit Qos 37.50 / PF 37.39 / RR 37.83.
    - Qos : violations BE UE1 0.19, UE2 0.05, UE4 0.25.
    - PF : violation UE5 0.32.
    - RR : violation UE5 0.16.
  - be=8 : offre 43.43, débit 39.98 / 40.68 / 40.94 ; violations jusqu'à 0.67.
  - be=10 : offre 53.72, débit 40.48 / 43.16 / 43.00 (saturé).
  - Les flux DC (82, 1 Mb/s) ont toujours un p95 ≈ 4 ms pour un budget de 10 ms, et leur part hors budget est ≤ 0.02, quel que soit l'ordonnanceur. Ce critère ne discriminera donc pas.
  - Ce qui discrimine, ce sont les violations des flux BE (budget 300 ms). TdmaQos sacrifie les UE à 1 flux, TdmaPF et RR sacrifient l'UE lointain (UE5).
- DÉCISION de calibration : beRateMbps = 7 (ρ ≈ 0.9). J'ai modifié `SCENARIO_B` dans `ns3-opt/python/ns3_gymnasium_wrapper_B.py` (mon fichier créé aujourd'hui, utilisé jusqu'ici seulement pour la validation) : 4.0 → 7.0. Il ne s'agit pas encore de « l'ajustement unique » de l'étape 4 : c'est la calibration de charge prévue dans DESIGN_B.
- 18:59 : étape 4, lancement des références : tmux `B_refs`, `rapport-B/scripts/refs_B.sh` (qos, pf, equal, priority, priority_inv en parallèle, ports 7940-7944). CSV attendus : `ns3-opt/results/B/evalB_<pol>.csv`. Logs : `ns3-opt/logs/B/refs_<pol>.out`.
- 19:05 : références terminées à 19:04 (9 épisodes × 5 politiques, aucune erreur). Reward B (moyenne ± std, `ns3-opt/results/B/evalB_*.csv`) : qos 1.3819 ± 0.0405, **pf 1.4114 ± 0.0211**, equal 1.3503 ± 0.0471, priority 1.3721 ± 0.0218, priority_inv 1.3249 ± 0.0532.
  - Aucune référence ne domine sur tous les critères : pf est le moins bon sur les délais DC face à qos (0/9 épisodes) et sur le Jain face à priority (1/9).
  - DÉCISION : le professeur est TdmaPF ; l'imitation porte sur « priority » ; aucun ajustement du scénario.
  - Détails : `rapport-B/REFERENCES_B.md`.

## 19:05 — Étape 5 : test court (B_test)
- Deux corrections apportées avant le tout premier lancement de `ns3-opt/python/train_ppo_B.py` (fichier créé aujourd'hui, jamais exécuté) :
  1. EvalLogger : un tag unique par épisode d'évaluation, pour qu'aucun rapport flowmon ne soit écrasé ;
  2. la tête de valeur est pré-entraînée sur r_prof/(1−γ), le retour actualisé d'une récompense constante, au lieu de r_prof.
- Un épisode fait 1997 pas (`results/B/evalB_priority.csv`).
- Cibles de l'évaluation au pas 0 (= priority, `evalB_priority.csv`) : (27,101) 1.410887 ; (1,101) 1.401452 ; (51,101) 1.380190.
- Commande, dans tmux `B_test` : `cd ns3-opt && ~/rl5g-project/venv-rl/bin/python -u python/train_ppo_B.py --seed 9000 --port 7950 --teacher priority --tag ppo_B_test --steps 50000 > ../logs/ppo_B_test_seed9000.log 2>&1`.
- 19:10 : imitation : n=3994, accuracy par UE 1.0000, all5 1.0000, value_mean 2.7088 (cible 1.354919/0.5 = 2.71). Éval au pas 0 : (27,101) 1.410887 = prof ; (1,101) 1.401452 = prof ; (51,101) 1.379134 contre 1.380190 (écart 1.1e-3, 0.08 %, imitation quasi exacte). Pas de NaN. Log : `logs/ppo_B_test_seed9000.log`.
- 19:21 : B_test terminé (code 0). Sorties : `ns3-opt/results/B/ppo_B_test_seed9000_{model,bc_model}.zip`, `_eval.csv`, `.png`.
  - Évaluations (27 / 1 / 51, sim 101) :
    - 20k : 1.410887 / 1.401452 / 1.386260 (moyenne 1.3995) ;
    - 40k : 1.413476 / 1.392926 / 1.376164 (moyenne 1.3942) ;
    - pas 0 : moyenne 1.3972.
  - Pas de NaN ; ep_rew_mean 2.83e3 par épisode de 1997 pas (≈1.417 par pas) ; approx_kl final 0.0035 ; entropy_loss −0.877.
  - CRITÈRES ÉTAPE 5 SATISFAITS : pas de NaN, pas 0 ≈ prof, pas d'effondrement. Aucune correction nécessaire.
  - Au bout de 50k pas, aucun gain net sur le prof (variations de ±0.01 selon l'épisode).
- 19:21 : HOLD retiré (`rapport-B/HOLD`), donc la chaîne `bin_bc2` lance la seed 8006 seule.
- Étape 6 préparée :
  - tmux `B9001`, `B9002`, `B9003` lancent `rapport-B/scripts/run_B_seed.sh SEED PORT FINAL_PORT` avec les ports 7961/7962/7963 (éval +100) et 7977/7978/7979 pour l'évaluation finale ;
  - chaque script attend « fin évaluation 8006 » dans `chain_bc2.out`, puis lance `train_ppo_B.py --teacher priority --tag ppo_B --steps 300000` et ensuite `evaluate_B.py results/B/ppo_B_seed900X_model.zip` sur les 9 épisodes de l'étape 4 ;
  - les 3 tournent en parallèle (8 cœurs, environ 2 cœurs chacun).
  - Critère de succès fixé à l'avance : PPO bat le **professeur TdmaPF** (reward B 1.4114) sur la reward B ET sur la part hors budget ou le p95 DC, avec une perte de débit total ≤ 2 %, en moyenne sur 3 seeds, et un écart supérieur à l'écart-type.

## 20:24 — Étape 1 terminée (seed 8006)
- `chain_bc2.out` : début 8006 à 19:21:25, fin de l'évaluation à 20:24:48 (code 0) ; la chaîne est terminée.
- 8006 : évaluations en cours d'entraînement identiques à priority jusqu'à 80k (`ns3-opt/results/ppo_binary_bc_g0_5ue_seed8006_eval.csv`).
- Moyenne ± écart-type sur 8004/8005/8006, produite par `rapport-B/scripts/step1_stats.py` :
  - sources : `ns3-opt/results/randomized_ppo_binary_bc_g0_5ue_seed800{4,5,6}_model.csv` (ligne mean) et rapports `ns3-opt/logs/randomized_ppo_binary_bc_g0_5ue_seed800X_model_<simSeed>` ;
  - le débit d'un UE à 2 flux inclut son flux DC-GBR.

| métrique | 8004 | 8005 | 8006 | moyenne ± écart-type |
|---|---|---|---|---|
| reward | 1.74265 | 1.74272 | 1.74295 | 1.74277 ± 0.000157 |
| favours | 0.921615 | 0.812813 | 0.418906 | 0.717778 ± 0.264 |
| jain | 0.98779 | 0.97379 | 0.880958 | 0.947513 ± 0.0581 |
| total_mbps | 50.4848 | 50.4929 | 50.5237 | 50.5005 ± 0.0205 |
| tput_ue_1flux | 9.27291 | 9.08905 | 8.43214 | 8.93137 ± 0.442 |
| tput_ue_2flux | 11.333 | 11.6129 | 12.6136 | 11.8532 ± 0.673 |
| dc_gbr_delay_ms | 3754.32 | 3783.01 | 3571.43 | 3702.92 ± 115 |

- Lecture : la reward est identique à 1.6e-4 près (1.74277 ± 0.00016), mais la politique finale diffère d'une seed à l'autre. favours vaut 0.92 / 0.81 / 0.42 et Jain 0.988 / 0.974 / 0.881. Le gain de reward sur priority (1.742604 sur 1-2) est négligeable, alors que l'équité varie fortement : la reward d'origine est presque plate dans cette zone.

## 22:02 — Étape 6 : suivi
- Les 3 seeds ont démarré à 20:25:45 (`rapport-B/run_B900X.out`). Disque : 274 Go libres ; charge 3.9 sur 8 cœurs.
- Évaluations moyennes sur 3 épisodes (`ns3-opt/results/B/ppo_B_seed900X_eval.csv`), aux pas 0 / 20k / 40k / 60k / 100k / 160k / 240k :
  - 9001 : 1.3950 / 1.3996 / 1.4107 / 1.3510 / 1.3453 / 1.3383 / 1.3406 ;
  - 9002 : 1.3971 / 1.3988 / 1.3959 / 1.3662 / 1.3440 / 1.3403 / 1.3402 ;
  - 9003 : 1.3968 / 1.3991 / 1.3971 / 1.3502 / 1.3508 / 1.3527 / 1.3549.
- Constat : les 3 seeds se dégradent de façon reproductible vers 60k pas, puis se stabilisent autour de 1.34–1.35, sous le point de départ (priority) et sous TdmaPF (1.4114 sur l'ensemble complet).
  - À 240k, Vc ≈ 0 à 0.0045 : les flux DC sont mieux protégés que par priority (Vc 0.013 à 0.020 au pas 0).
  - En contrepartie, V ≈ 0.086 à 0.110 contre 0.045 à 0.061 au départ, et Jl ≈ 0.75 contre 0.77 à 0.80.
  - Le PPO a appris à protéger les DC au prix des BE, et y perd en reward B.
  - L'étape 6 ne prévoit pas de correction : je laisse finir les runs et l'évaluation finale.

## 22:26 — Étape 6 terminée
- Fins d'entraînement : 22:21:25 / 22:21:15 / 22:21:19 ; fins d'évaluation : 22:25:36 / 22:25:30 / 22:25:26, toutes en code 0 (`rapport-B/run_B900X.out`).
- Évaluation finale sur les 9 épisodes de l'étape 4 : `ns3-opt/results/B/evalB_ppo_B_seed900X.csv` (logs `ns3-opt/logs/B/final_ppo_B_seed900X.out`).
- Statistiques (`rapport-B/step6_stats.txt`, calculées en ligne depuis les CSV) :
  - reward B PPO = 1.3499 ± 0.0054 sur 3 seeds (1.3487 / 1.3451 / 1.3558), contre TdmaPF 1.4114 et priority 1.3721 ;
  - écart apparié avec pf : −0.0615 ± 0.0054, PPO meilleur sur 0/27 épisodes ;
  - débit −1.92 % ; part hors budget +0.051 ; part DC hors budget +0.036 ; p95 DC +3.08 ms ; débit de l'UE5 −0.74 Mb/s.
- **CRITÈRE DE SUCCÈS NON ATTEINT** : PPO est moins bon que le professeur TdmaPF sur tous les critères.
  - Face à priority, sa politique de départ, PPO améliore nettement les DC (part hors budget −0.206, 27/27 ; p95 −5.56 ms, 27/27), mais perd en reward B (−0.022) et en débit de l'UE5 (−1.18 Mb/s).
- Figures : `rapport-B/figures/fig_B_{apprentissage,debit_par_ue,delais}.png` (`rapport-B/scripts/figures_B.py`).
- 22:27 : étape 7 terminée : `rapport-B/RAPPORT_FINAL_B.md` écrit, figures dans `rapport-B/figures/`. Verdict : critère de succès non atteint. Prochaine étape recommandée : test court avec γ=0.95 et sélection du meilleur checkpoint.

# C — PPO résiduel par-dessus TdmaPF (`rapport-B/PROMPT_C.md`)

## 22:28 — C1 : vérification (lecture du code)
- `DlSortMode = 2` (`contrib/nr/model/nr-mac-scheduler-tdma-ai.cc:141-154`, version B) trie sur la seule métrique PF, pow(potentiel, α)/max(1e-9, débit moyen). **Le poids IA n'y intervient pas.** Le test « a = 0 en mode 2 » redonnerait donc TdmaPF par construction, sans rien apprendre de plus.
- Il faut un nouveau mode (C2).
- Chemin de l'action : `NrMacSchedulerAiNs3GymEnv::ExecuteActions` (`nr-mac-scheduler-ai-ns3-gym-env.cc:140-157`) puis `UpdateAllUeWeightsDl` (`nr-mac-scheduler-tdma-ai.cc`) puis `UpdateDlWeight`. **Aucune normalisation ni borne côté C++.** Le poids initial est `m_weightDl{1.0}` (`nr-mac-scheduler-ue-info-ai.h`).
- La softmax n'existe que côté Python, dans le wrapper B. En C, on envoie exp(s·a) brut.

## 22:28 — C2 : implémentation
- Sauvegardes : `backups/2026-12-09_C/ns3-opt/contrib/nr/model/nr-mac-scheduler-{tdma-ai.h,tdma-ai.cc,ue-info-ai.h}`, `.../examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc` et `.../python/*_B.py`.
- `DlSortMode` accepte désormais 0..3 (défaut 0 inchangé). Le **mode 3** vaut métrique PF × poids IA, via la nouvelle méthode statique `NrMacSchedulerUeInfoAi::CompareUeWeightsPfDl` (dans `nr-mac-scheduler-ue-info-ai.h`, car `m_weightDl` est privé).
  - Les modes ≠ 0 utilisent déjà α = FairnessIndex et la mise à jour de débit moyen de TdmaQos (fenêtre 99), comme le mode 2.
  - Avec des poids égaux (a = 0, donc poids exactement 1.0), l'ordre est celui du mode 2.
- Le texte d'aide de `--dlSortMode` du script B a été mis à jour.
- Compilation : `./ns3 build gsoc-nr-rl-based-sched gsoc-nr-rl-sched-b`, log `logs/build_C.log`.
- 22:32 : build OK, rc=0 en 1 min 02 s (`logs/build_C.log`). Non-régression refaite avec des tags suffixés `_C` pour ne pas écraser les rapports B : equal 1.465227 et priority 1.742610, RÉUSSIE (`logs/regression_C.log`). Nouveau fichier `ns3-opt/python/evaluate_C.py` (poids = exp(ln2·a) sans softmax, DlSortMode 3). Test C1 lancé : a=0 sur les 9 épisodes, `logs/B/C1_zero.out`.
- 22:38 : TEST C1 RÉUSSI. evalC_zero (a=0, mode 3) est identique à evalB_pf sur les 9 épisodes : reward B et débit égaux bit pour bit, écart 0.0 sur chaque épisode. Moyenne 1.4114 (`results/B/evalC_zero.csv` contre `evalB_pf.csv`).
- 22:39 : `ns3-opt/python/train_ppo_C.py` créé (copie adaptée de `train_ppo_B.py`).
  - Action continue Box(-1,1,(5,)), poids = exp(ln2·a) sans softmax, DlSortMode 3.
  - Couche `action_net` initialisée à zéro, donc moyenne 0 = TdmaPF ; log_std_init −1.5.
  - Pénalité −β·mean(a²) avec β = 0.05 dans la récompense d'entraînement ; les évaluations donnent la reward B seule.
  - PPO : γ 0.3, gae_λ 0.9, ent 0, lr 1e-4, n_steps 2000, batch 100, n_epochs 10, clip 0.1, réseau 64×64.
  - Pourquoi γ = 0.3 : la reward est calculée par fenêtre de 5 ms ; une décision n'agit directement que sur les quelques fenêtres suivantes, par l'ordre de service et la file DC de 10 ms de budget, soit environ 2 décisions. L'horizon effectif 1/(1−γ) ≈ 1.4 décision couvre cette dépendance.
    - Le retard BE (budget 300 ms) dépend de décisions bien plus lointaines : ni γ 0.3 ni γ 0.5 ne le couvrent (hypothèse 1 du rapport B). En C, TdmaPF gère déjà ce terme ; PPO n'apprend qu'une correction locale.
- 22:39 : **C3**, tmux `C_test` : `cd ns3-opt && ~/rl5g-project/venv-rl/bin/python -u python/train_ppo_C.py --seed 9101 --port 7820 --tag ppo_C_test --steps 30000 > ../logs/ppo_C_test_seed9101.log 2>&1`. Cible à 0 pas : TdmaPF sur (27,101),(1,101),(51,101) = 1.433731 / 1.431800 / 1.420108, moyenne 1.428546 (`evalB_pf.csv`).
- 22:58 : C_test terminé (code 0). Log `logs/ppo_C_test_seed9101.log` ; résultats `ns3-opt/results/B/ppo_C_test_seed9101_{eval.csv,model.zip,init_model.zip}`.
  - Évaluation moyenne sur 3 épisodes :
    - 0 pas : 1.428546 (= TdmaPF exactement, mean_a2 = 0) ;
    - 20k : 1.417689 (mean_a2 ≈ 0.003) ;
    - 30k : 1.407202, soit −0.0213 sous TdmaPF (mean_a2 ≈ 0.009).
  - Pas de NaN ; std de la politique 0.22 ; approx_kl 0.0043.
  - CRITÈRES C3 SATISFAITS : la baisse de 0.021 reste sous le seuil de 0.03, donc pas de relance avec lr/3 et β×2.
  - Point d'attention : la tendance est à la baisse, et sur les 3 épisodes. Des corrections très faibles (|a| ≈ 0.07–0.09, facteur de poids d'environ ±6 %) dégradent déjà la reward B.
- 22:58 : **C4 lancé**, tmux `C9101`, `C9102`, `C9103` : `rapport-B/scripts/run_C_seed.sh SEED 783X 784X`, 300k pas chacun, évaluation finale par `evaluate_C.py` sur les 9 épisodes. Charge avant le lancement : 1.1 sur 8 cœurs.
  - Critère de succès fixé à l'avance : moyenne des 3 graines > 1.4325 en reward B, OU part hors budget < 0.057, avec une perte de débit ≤ 2 %.

## 03:58 (10/12) — C4 terminé ; C6 sur demande de l'utilisateur
- Fins d'entraînement à 01:28:47 / 01:28:58 / 01:28:57, évaluations finales à 01:35:05 / 01:35:08 / 01:35:05, toutes en code 0 (`rapport-B/run_C910X.out`).
- **Suivi toutes les 30 min non fait.** Les runs ont tourné sans surveillance entre 22:58 et 01:35, sans incident : codes 0, aucun NaN dans les logs. Je le signale comme un écart au prompt.
- Évaluation sur 3 épisodes (`ns3-opt/results/B/ppo_C_seed910X_eval.csv`) : baisse monotone pour les 3 graines.
  - 9101 : 1.4285 au pas 0, 1.3824 à 100k, 1.3607 à 200k, 1.3568 à 300k ;
  - 9102 et 9103 suivent la même trajectoire (1.3529 et 1.3552 à 300k).
- Évaluation finale sur les 9 épisodes (`evalC_ppo_C_seed910X.csv`, calculs `rapport-B/C_stats.txt` par `rapport-B/scripts/summarize_C.py`) :
  - reward B 1.3600 ± 0.0013 sur 3 graines, contre TdmaPF 1.4114 ; écart apparié −0.0514 ± 0.0013, PPO-C meilleur sur 0/27 épisodes ;
  - part hors budget 0.113 contre 0.076 ; débit −1.71 % ; p95 DC-GBR 11.53 ms contre 5.27 ms ; débit de l'UE5 −0.67 Mb/s.
  - **CRITÈRE DE SUCCÈS C NON ATTEINT.**
- Récompense B d'entraînement par bloc de 30k pas (`ppo_checkpoints/rewards_ppo_C_seed910X.npy`) : plate à légèrement décroissante (9101 : 1.3848 → 1.3633), alors que mean(a²) passe de 0.05 à 0.15–0.18 malgré la pénalité β = 0.05.
- **C5 (CMA-ES) non lancé**, sur instruction de l'utilisateur (« arrête-toi sans rien lancer d'autre »). Le paquet `cma` 4.6.0 est installé dans le venv et le script `ns3-opt/python/cmaes_C.py` est écrit, mais jamais exécuté.
- Figures : `rapport-B/figures/C_{apprentissage,debit_par_ue,delais}.png` (`rapport-B/scripts/figures_C.py`).
- 04:00 : C6 terminé : `rapport-B/RAPPORT_C.md` écrit. Arrêt sur instruction de l'utilisateur, rien d'autre n'est lancé. Prochaine étape possible, non lancée : C5 (`ns3-opt/python/cmaes_C.py`).

## D — horizon long, rappel renforcé, CMA-ES (validé par Sylva le 10/12)

- 06:37 : nproc = 8, charge 0.21, disque 274 Go libres. Sessions tmux présentes : `claudeB`, `ppo1`, `ppo3` (non touchées).
- **D1** : `ns3-opt/python/train_ppo_D.py` = copie de `train_ppo_C.py` (inchangé). Seuls changements : gamma 0.95, gae_lambda 0.95, β 0.2, tag par défaut `ppo_D`, sauvegarde `results/B/ppo_D_seedX_best.zip` à chaque évaluation (t = 0, tous les 20k pas) si la moyenne des 3 épisodes de suivi dépasse strictement le meilleur score vu (à t = 0, c'est le modèle initial = TdmaPF). Reste identique à C (mode 3, init à zéro, log_std_init −1.5, ent_coef 0, lr 1e-4, n_steps 2000, batch 100, clip 0.1, 10 époques, 64×64). `py_compile` OK.
- **Remarque de biais (D4)** : les 3 épisodes de suivi (flowSeed 27, 1, 51 ; simSeed 101) **font partie** des 9 épisodes d'évaluation (flowSeed {27,1,51} × simSeed {101,102,103}). La sélection du modèle BEST est donc biaisée sur 3 des 9 épisodes.
- 06:37 : **D2** lancé, tmux `D_test` : `train_ppo_D.py --seed 9201 --port 7920 --tag ppo_D_test --steps 30000` → `logs/ppo_D_test_seed9201.log`.
- 07:00 : D_test terminé (code 0), log `logs/ppo_D_test_seed9201.log`, résultats `ns3-opt/results/B/ppo_D_test_seed9201_{eval.csv,model.zip,init_model.zip,best.zip}`.
  - Moyenne sur les 3 épisodes de suivi : 0 pas 1.428546 (= TdmaPF exactement, BEST sauvé à t = 0) ; 20k 1.427397 (mean_a2 ≈ 0.00014) ; 30k 1.427573 (mean_a2 ≈ 0.0004). À comparer à C3 : 1.417689 puis 1.407202.
  - Pas de NaN ni de Traceback ; std 0.223 ; approx_kl 0.0029 ; explained_variance 0.739 ; value_loss 9.63.
  - **D2 OK**, pas de diagnostic nécessaire.
- Nouveaux scripts : `rapport-B/scripts/run_D_seed.sh` (entraînement 300k, puis évaluation 9 épisodes du FINAL `evalC_ppo_D_seedX.csv` et du BEST `evalC_ppo_D_seedX_best.csv`) et `rapport-B/scripts/run_D_cmaes.sh` (`cmaes_C.py --port-base 7700` avec les valeurs par défaut du script, sous `timeout 7200`, puis évaluation 9 épisodes de la meilleure règle → `evalC_cmaes_D_best.csv`).
- 07:00 : **D3 lancé**, tmux `D9201`, `D9202`, `D9203` : `run_D_seed.sh 920X 785X 786X 787X` (300k pas, ports d'évaluation de suivi 795X) → `rapport-B/run_D920X.out`, `logs/ppo_D_seed920X.log`.
- 07:01 : D3 tourne, charge mesurée (top, 20 s) 64.8 % idle sur 8 cœurs ≈ 5 cœurs libres ≥ 2 → **D6 (CMA-ES) lancé en parallèle de D3**, tmux `D_cmaes` : `run_D_cmaes.sh` → `rapport-B/run_D_cmaes.out`, `ns3-opt/logs/B/D_cmaes.out`, `ns3-opt/results/B/cmaes_C_history.csv`. Avec 8 workers + 3 graines PPO, la machine est légèrement surchargée (≈ 11 processus actifs pour 8 cœurs), ce qui ralentit le calcul sans changer les résultats (simulations déterministes).
- 07:09 : suivi. D3 : les 3 graines donnent 1.428546 à t = 0 (= TdmaPF), BEST sauvé à t = 0. D6 : référence θ = 0 sur les épisodes d'optimisation 555001–555003 = 1.395100 ; génération 1 : meilleur 1.401757 (θ = [0.812, −0.306, −0.264]), moyenne 1.390854 (`ns3-opt/logs/B/D_cmaes.out`). Une génération prend environ 4 min avec la surcharge.
- 07:26 : suivi. D6 génération 8 : meilleur cumulé 1.406216 (θ = [1.443, −0.206, −0.869]), moyenne de génération 1.403173, contre θ = 0 1.395100. D3 : suivi à 20k = 1.427397 / 1.426646 / 1.426440 (9201/9202/9203), contre TdmaPF 1.428546. Ni NaN ni Traceback.
- 07:41 : **D6 CMA-ES terminé** en 40 min 38 s (code 0, sous la limite de 2 h), 15 générations × 8 candidats. Référence θ = 0 : 1.395100 sur les épisodes d'optimisation 555001–555003 ; meilleur θ = [2.084998, −0.982416, −1.286989] → 1.409399 (+0.0143), génération 14 (`ns3-opt/logs/B/D_cmaes.out`, `ns3-opt/results/B/cmaes_C_history.csv`). Évaluation de cette règle sur les 9 épisodes lancée (port 7880 → `evalC_cmaes_D_best.csv`).
- 07:42–07:45 : **INCIDENTS D3** (pendant la fin de CMA-ES, charge ≈ 10 pour 8 cœurs) :
  - **Graine 9203 bloquée** depuis 07:25:44, vers 38k pas (dernier épisode `sim_seed=9203019`). Le python (`train_ppo_D.py`, wchan `do_poll`) et la simulation ns-3 (port 7853, 1 % CPU) attendaient chacun un message de l'autre : blocage ZMQ, sans aucune erreur dans le log.
  - **Graine 9201 plantée** à 07:42:23, vers 66k pas (épisode `sim_seed=9201033`) : `google.protobuf.message.DecodeError: Field number 0 is illegal.` dans `ns3env.rx_env_state`. Un message reçu de la simulation était illisible. Pas de NaN, l'entraînement était sain jusque-là (approx_kl 0.0027, std 0.221).
  - **Bogue de `run_D_seed.sh`** (même construction que `run_C_seed.sh`) : `$?` était lu après `$(date)` dans le même `echo`, donc le code affiché valait toujours 0. Le plantage de 9201 a donc été affiché « code 0 ». Pour C, c'est sans conséquence (modèles et évaluations présents, logs sans Traceback), mais les « code 0 » de `run_C910X.out` ne prouvent rien par eux-mêmes.
  - Actions, uniquement sur mes propres processus : arrêt de l'évaluation BEST de 9201, lancée automatiquement sur le modèle du run planté (aucun CSV `evalC_ppo_D_*` écrit, aucun rapport `logs/C_ppo_D*` créé), puis arrêt de 9203 et fermeture des sessions `D9201` et `D9203`. Les fichiers partiels sont conservés : `results/B/ppo_D_seed920{1,3}_{eval.csv,best.zip,init_model.zip}`, `logs/ppo_D_seed920{1,3}.log`, `ns3-opt/logs/B/final_ppo_D_seed920{1,3}*.out`.
  - Incident annexe : un `pkill -f -- "--openGymPort=7871 "` a aussi tué mon propre shell, car la chaîne figurait dans sa ligne de commande. Les processus suivants ont ensuite été arrêtés par PID.
  - **Diagnostic** (hypothèse, non prouvée) : les deux défauts de communication ns3gym/ZMQ sont survenus pendant la forte surcharge CPU due à CMA-ES (8 workers + 3 graines + leurs simulations). En B et en C, 3 graines en parallèle sous une charge d'environ 3 n'ont jamais eu ce problème sur 3 × 300k pas. Ce n'est pas une erreur de calcul de PPO. La graine 9202 continue normalement.
  - **Relance** sans écraser : tag `ppo_D_r2`, mêmes graines (les runs sont déterministes : D2 et D3 donnent 1.427397 à 20k pour 9201), nouveau script `rapport-B/scripts/run_D_seed_v2.sh` (tag en argument, codes de retour corrects). La charge est maintenant faible, car CMA-ES est terminé.
- 07:44 : relance lancée, tmux `D9201r2` (`run_D_seed_v2.sh ppo_D_r2 9201 7854 7864 7874`) et `D9203r2` (`... 9203 7855 7865 7875`) → `rapport-B/run_D920{1,3}r2.out`, `logs/ppo_D_r2_seed920{1,3}.log`. Les résultats D3 utiliseront 9201 et 9203 de `ppo_D_r2` et 9202 de `ppo_D`.
- 07:48 : **D6 évaluation de la meilleure règle CMA-ES** sur les 9 épisodes terminée (code 0, `ns3-opt/results/B/evalC_cmaes_D_best.csv`, `ns3-opt/logs/B/final_cmaes_D_best.out`). Récompense B 1.41666 contre TdmaPF 1.41140 (`evalB_pf.csv`), soit Δ apparié +0.00526, meilleure sur 6/9 épisodes. En revanche, part hors budget 0.0950 contre 0.0763, p95 DC-GBR 10.96 ms, débit total 38.05 contre 37.94 Mb/s, mean(a²) 0.551. Résultat sous le seuil de 1.4325 et part hors budget pire : critère non atteint pour CMA-ES.
- 08:15 : suivi D3. Dernières évaluations de suivi : timesteps=40000 mean_reward=1.426945  ; timesteps=100000 mean_reward=1.419825  ; timesteps=40000 mean_reward=1.422221  ; (9201r2 / 9202 / 9203r2). Les relances reproduisent exactement le premier run (9201 : 1.427397 à 20k et 1.426945 à 40k ; 9203 : 1.426440 à 20k), et 9203r2 a dépassé le point de blocage. Aucun Traceback.
- 09:33 : suivi D3. 9202 à 200k : 1.418299 (mean_a2 ≈ 0.0057) ; 9201r2 à 120k : 1.424184 (≈ 0.0033) ; 9203r2 à 120k : 1.423327 (≈ 0.0029). Aucune évaluation de suivi n'a dépassé le score de t = 0, donc le BEST de chaque graine est jusqu'ici le modèle initial (= TdmaPF). Aucun Traceback.
- 11:17 : graine 9202 terminée. Entraînement fini à 10:54:18 (code 0, aucun Traceback, `ppo_D_seed9202_model.zip` présent). Évaluation FINAL (9 épisodes, `evalC_ppo_D_seed9202.csv`) : récompense B 1.40547, part hors budget 0.0813, p95 DC-GBR 6.16 ms, débit 37.88 Mb/s, mean_a2 0.0091. Évaluation BEST (`evalC_ppo_D_seed9202_best.csv`) : BEST = modèle de t = 0, puisque aucun point de suivi n'a dépassé 1.428546.
- 11:51 : 9201r2 et 9203r2 ont fini l'entraînement (11:51:39 et 11:51:29, code 0 réel, aucun Traceback, modèles présents). Évaluations FINAL terminées à 12:00, BEST à 12:10, toutes en code 0 (`rapport-B/run_D920{1,3}r2.out`).
- **D4** : évaluations sur 9 épisodes : `evalC_ppo_D_r2_seed9201{,_best}.csv`, `evalC_ppo_D_seed9202{,_best}.csv`, `evalC_ppo_D_r2_seed9203{,_best}.csv`. **Biais signalé** : les 3 épisodes de suivi (27/1/51, simSeed 101) font partie des 9. Ici sans effet : le BEST de chaque graine est le modèle de t = 0, puisque aucun point de suivi n'a dépassé 1.428546. PPO-D best = TdmaPF à l'identique (Δ = 0 sur 27/27).
- **D5** (`rapport-B/D_stats.txt`, `rapport-B/scripts/summarize_D.py`). Correctif dans ce script : `mean_a2` absent de `evalB_pf.csv` → nan.
  - PPO-D final : 1.4072 ± 0.0017, hors budget 0.0802, perte de débit 0.13 %, Δ apparié −0.00425 ± 0.00167 (meilleur sur 7/27) → NON ATTEINT.
  - PPO-D best : 1.4114 (= TdmaPF) → NON ATTEINT.
  - CMA-ES : 1.4167, hors budget 0.0950, débit +0.27 % → NON ATTEINT. Gain par épisode positif sur simSeed 101/103, négatif sur les 3 épisodes simSeed 102.
  - **CRITÈRE D5 NON ATTEINT.**
- **D7** : figures `rapport-B/figures/D_{apprentissage,comparaison,cmaes}.png` (`rapport-B/scripts/figures_D.py`) et `rapport-B/RAPPORT_D.md` écrits à 12:15. Verdict : la limite ne vient pas principalement de PPO, puisque CMA-ES n'atteint pas le critère non plus.

### Décision D-bis (demande du 10/12, après D7)

- Tableau des valeurs de suivi par graine tous les 20k pas : `RAPPORT_D.md` §2 (« Évolution pendant l'entraînement »). Meilleure valeur par graine : 1.428546 à 0 pas pour les 3 graines (modèle initial = TdmaPF). Meilleure valeur après 0 pas : 9201 1.427397 (20k), 9202 1.426646 (20k), 9203 1.426915 (140k).
- **Précision sur le seuil.** 1.4114 est la moyenne de TdmaPF sur les **9** épisodes d'évaluation. Les valeurs de suivi portent sur **3** épisodes (simSeed 101), où TdmaPF vaut 1.428546. Comparées à 1.4114, toutes les valeurs de suivi le « dépassent » dès 0 pas, sans aucun apprentissage. La comparaison pertinente se fait donc à 1.428546, et aucune graine ne l'a jamais dépassé. Le modèle BEST de chaque graine est d'ailleurs le modèle initial : recharger « le meilleur modèle » reviendrait à repartir de TdmaPF.
- Décision : rien n'est préparé, aucun fichier Dbis n'est créé, rien n'est lancé.
- Rechargement du meilleur modèle inutile : aucun modèle n'a battu TdmaPF.
