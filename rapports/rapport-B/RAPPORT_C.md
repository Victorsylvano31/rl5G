# Rapport C — PPO résiduel par-dessus l'ordonnanceur à équité proportionnelle (TdmaPF), scénario B

Rédigé le 2026-12-10 à 04:00. Chaque chiffre renvoie à son fichier source ; aucun n'est estimé. Le déroulé, avec heures et commandes, est dans `rapport-B/JOURNAL.md`, section « C ».

## Résumé

- **Échec du critère de succès fixé à l'avance.** PPO-C obtient une reward B de 1.3600 ± 0.0013 sur 3 graines, contre 1.4114 pour TdmaPF : écart apparié −0.0514 ± 0.0013, PPO-C meilleur sur 0 des 27 épisodes.
- Sa part de paquets hors budget est de 0.113, contre 0.076 pour TdmaPF ; le seuil de succès était < 0.057.
- PPO-C part **exactement** de TdmaPF : vérifié bit pour bit sur les 9 épisodes. Il s'en éloigne ensuite de façon monotone et reproductible sur les 3 graines, sans que la récompense d'entraînement ne monte.
- Il converge vers une politique proche de PPO-B : il retire du débit à l'UE lointain (UE5, −0.67 Mb/s) et dégrade le p95 DC-GBR (+6.25 ms).
- Partir du meilleur ordonnanceur ne suffit donc pas : avec cette récompense et cet horizon (γ = 0.3), le gradient de PPO éloigne la politique de TdmaPF.

## 1. Ce qui a été fait

### C1. Vérification

- **Lecture du code.** En `DlSortMode = 2` (`contrib/nr/model/nr-mac-scheduler-tdma-ai.cc`, fonction `GetUeCompareDlFn`, branche « m_dlSortMode == 2 »), le tri utilise la seule métrique PF pow(potentiel, α)/max(1e-9, débit moyen). **Le poids IA ne multiplie pas la métrique PF.** Un nouveau mode était donc nécessaire.
- **Chemin de l'action.** Il passe par `NrMacSchedulerAiNs3GymEnv::ExecuteActions`, puis `NrMacSchedulerTdmaAi::UpdateAllUeWeightsDl`, puis `UpdateDlWeight`. Il n'y a ni normalisation ni borne côté C++, et le poids initial vaut `m_weightDl{1.0}`. La softmax n'existe que dans le wrapper Python B.

### C2. Implémentation minimale

- **C++.** `DlSortMode` accepte 0..3 ; le défaut 0 est inchangé.
  - Le mode 3 donne score = poids IA × métrique PF, via la nouvelle méthode statique `NrMacSchedulerUeInfoAi::CompareUeWeightsPfDl` (`nr-mac-scheduler-ue-info-ai.h`). Elle est placée là car `m_weightDl` est privé.
  - Sauvegardes : `~/rl5g-project/backups/2026-12-09_C/ns3-opt/...`.
  - Compilation : `./ns3 build gsoc-nr-rl-based-sched gsoc-nr-rl-sched-b`, rc=0 en 1 min 02 s (`logs/build_C.log`).
- **Non-régression** du scénario d'origine, affectation 1-2 (`logs/regression_C.log`) : equal 1.465227, priority 1.742610. **Réussie.**
- **Test C1** : a = 0 en mode 3 sur les 9 épisodes de REFERENCES_B.md (`results/B/evalC_zero.csv`). Le résultat est **identique à TdmaPF** : écart maximal de reward B par épisode de 0 (`rapport-B/C_stats.txt`), moyenne 1.4114.
- **Python** :
  - `python/evaluate_C.py` : poids = exp(ln2·a), sans softmax ;
  - `python/train_ppo_C.py`, copie adaptée de `train_ppo_B.py` :
    - action Box(−1, 1, (5,)) ;
    - couche de sortie de l'acteur initialisée à 0, donc moyenne = TdmaPF ; log_std_init −1.5 ;
    - **pénalité de régularisation vers TdmaPF : −β·mean(a²), avec β = 0.05, ajoutée à la récompense d'entraînement.** Les évaluations donnent la reward B seule ;
    - PPO : γ 0.3, gae_λ 0.9, ent_coef 0, lr 1e-4, n_steps 2000, batch 100, n_epochs 10, clip 0.1, réseau 64×64 ;
    - l'observation B est inchangée.
- **Pourquoi γ = 0.3.** Une décision dure 5 ms. Elle agit directement sur l'ordre de service des fenêtres suivantes et sur la file DC-GBR, dont le budget est de 10 ms, soit environ 2 décisions. L'horizon effectif 1/(1−γ) ≈ 1.4 décision couvre cette dépendance courte. TdmaPF est censé gérer le reste.

### C3. Test court

Graine 9101, 30k pas, tmux `C_test`, log `logs/ppo_C_test_seed9101.log`.

- Évaluation sur 3 épisodes :
  - 0 pas : 1.428546, égale à TdmaPF sur ces mêmes épisodes ;
  - 20k : 1.417689 ;
  - 30k : 1.407202, soit −0.0213.
- Pas de NaN. La baisse reste sous le seuil de 0.03, donc pas de relance avec lr/3 et β×2. La tendance était déjà à la baisse.

### C4. Entraînement complet

- 3 graines (9101, 9102, 9103) de 300k pas, en parallèle dans tmux `C9101` à `C9103` (`rapport-B/scripts/run_C_seed.sh`).
- Horaires : de 22:58 à 01:28, puis évaluation finale sur les 9 épisodes jusqu'à 01:35. Tout s'est terminé en code 0.
- **Écart au prompt :** le suivi toutes les 30 min n'a pas été fait pendant ces runs, qui ont tourné sans surveillance. Aucun incident (pas de NaN, codes 0).

### C5. Non exécuté

L'utilisateur a demandé de s'arrêter après C6 sans rien lancer d'autre. Le script `python/cmaes_C.py` (règle à 3 paramètres, CMA-ES, épisodes d'optimisation 555001 à 555003 disjoints de l'évaluation) est écrit et le paquet `cma` 4.6.0 est installé dans le venv. **Le script n'a jamais été exécuté**, aucun résultat n'existe.

## 2. Résultats

Sources :
- `ns3-opt/results/B/evalB_{pf,qos,priority,equal}.csv` ;
- `evalB_ppo_B_seed900{1,2,3}.csv` (PPO-B) ;
- `evalC_ppo_C_seed910{1,2,3}.csv` (PPO-C).

Tous portent sur les 9 mêmes épisodes (flowSeed {27, 1, 51} × simSeed {101, 102, 103}). Tableaux produits par `rapport-B/scripts/summarize_C.py`, sortie complète dans `rapport-B/C_stats.txt`.

### Tableau 1 : moyenne ± écart-type sur les épisodes (9 par référence, 27 par PPO)

| métrique | TdmaPF | TdmaQos | priority | equal | PPO-B | PPO-C |
|---|---|---|---|---|---|---|
| récompense B | 1.4114 ± 0.0211 | 1.3819 ± 0.0405 | 1.3721 ± 0.0218 | 1.3503 ± 0.0471 | 1.3499 ± 0.0149 | 1.3600 ± 0.0185 |
| débit total (Mb/s) | 37.94 ± 1.68 | 37.68 ± 1.39 | 37.84 ± 1.53 | 37.59 ± 1.29 | 37.22 ± 1.12 | 37.29 ± 1.24 |
| débit UE1 (Mb/s) | 8.18 ± 0.58 | 8.09 ± 0.73 | 7.99 ± 0.49 | 8.10 ± 0.71 | 8.18 ± 0.56 | 8.18 ± 0.55 |
| débit UE2 (Mb/s) | 7.34 ± 1.23 | 7.15 ± 1.17 | 7.15 ± 0.95 | 7.04 ± 1.09 | 7.35 ± 1.19 | 7.36 ± 1.19 |
| débit UE3 (Mb/s) | 7.80 ± 0.66 | 7.80 ± 0.66 | 7.79 ± 0.64 | 7.70 ± 0.68 | 7.80 ± 0.64 | 7.80 ± 0.64 |
| débit UE4 (Mb/s) | 7.16 ± 0.70 | 7.05 ± 0.76 | 7.00 ± 0.50 | 6.89 ± 0.82 | 7.15 ± 0.69 | 7.16 ± 0.68 |
| débit UE5 (Mb/s) | 7.46 ± 0.51 | 7.58 ± 1.17 | 7.91 ± 0.50 | 7.87 ± 0.97 | 6.73 ± 0.86 | 6.79 ± 0.70 |
| Jain épisode | 0.990 ± 0.004 | 0.986 ± 0.007 | 0.992 ± 0.004 | 0.986 ± 0.007 | 0.985 ± 0.007 | 0.987 ± 0.005 |
| part hors budget (tous flux) | 0.076 ± 0.041 | 0.105 ± 0.065 | 0.168 ± 0.067 | 0.140 ± 0.082 | 0.127 ± 0.031 | 0.113 ± 0.021 |
| part hors budget DC-GBR | 0.0120 ± 0.0076 | 0.0028 ± 0.0044 | 0.2541 ± 0.0555 | 0.0023 ± 0.0032 | 0.0484 ± 0.0349 | 0.0388 ± 0.0292 |
| délai moyen DC-GBR (ms) | 3.98 ± 0.59 | 3.77 ± 0.53 | 7.10 ± 0.76 | 3.78 ± 0.49 | 4.55 ± 0.57 | 4.84 ± 0.85 |
| p95 DC-GBR (ms) | 5.27 ± 1.43 | 4.98 ± 1.40 | 13.91 ± 0.82 | 5.11 ± 1.26 | 8.35 ± 2.21 | 11.53 ± 6.60 |
| p95 BE (ms) | 351.1 ± 160.8 | 414.6 ± 207.3 | 392.2 ± 202.3 | 450.1 ± 226.4 | 454.5 ± 208.2 | 414.8 ± 191.2 |

### Tableau 2 : agrégat par graine (moyenne des 3 moyennes par graine ± écart-type entre graines)

| métrique | PPO-B (9001/9002/9003) | PPO-C (9101/9102/9103) | TdmaPF |
|---|---|---|---|
| récompense B | 1.3499 ± 0.0054 (1.3487 / 1.3451 / 1.3558) | 1.3600 ± 0.0013 (1.3597 / 1.3588 / 1.3614) | 1.4114 |
| débit total (Mb/s) | 37.22 ± 0.11 (37.20 / 37.11 / 37.33) | 37.29 ± 0.03 (37.27 / 37.28 / 37.33) | 37.94 |
| débit UE1 (Mb/s) | 8.18 ± 0.00 (8.18 / 8.18 / 8.18) | 8.18 ± 0.00 (8.18 / 8.18 / 8.18) | 8.18 |
| débit UE2 (Mb/s) | 7.35 ± 0.00 (7.35 / 7.36 / 7.36) | 7.36 ± 0.00 (7.36 / 7.36 / 7.36) | 7.34 |
| débit UE3 (Mb/s) | 7.80 ± 0.00 (7.80 / 7.80 / 7.80) | 7.80 ± 0.00 (7.80 / 7.80 / 7.80) | 7.80 |
| débit UE4 (Mb/s) | 7.15 ± 0.02 (7.16 / 7.16 / 7.13) | 7.16 ± 0.00 (7.16 / 7.16 / 7.16) | 7.16 |
| débit UE5 (Mb/s) | 6.73 ± 0.13 (6.71 / 6.61 / 6.86) | 6.79 ± 0.03 (6.77 / 6.78 / 6.83) | 7.46 |
| Jain épisode | 0.985 ± 0.000 (0.985 / 0.985 / 0.986) | 0.987 ± 0.000 (0.986 / 0.986 / 0.987) | 0.990 |
| part hors budget (tous flux) | 0.127 ± 0.002 (0.129 / 0.129 / 0.125) | 0.113 ± 0.001 (0.113 / 0.114 / 0.112) | 0.076 |
| part hors budget DC-GBR | 0.0484 ± 0.0050 (0.0471 / 0.0442 / 0.0540) | 0.0388 ± 0.0019 (0.0377 / 0.0410 / 0.0378) | 0.0120 |
| délai moyen DC-GBR (ms) | 4.55 ± 0.11 (4.55 / 4.44 / 4.65) | 4.84 ± 0.06 (4.77 / 4.88 / 4.86) | 3.98 |
| p95 DC-GBR (ms) | 8.35 ± 0.99 (8.32 / 7.37 / 9.36) | 11.53 ± 0.45 (11.06 / 11.96 / 11.57) | 5.27 |
| p95 BE (ms) | 454.5 ± 26.8 (466.7 / 473.0 / 423.8) | 414.8 ± 4.8 (418.6 / 416.4 / 409.4) | 351.1 |

### Tableau 3 : PPO-C − TdmaPF, apparié (même flowSeed et simSeed)

Moyenne sur les 9 épisodes puis moyenne ± écart-type sur les 3 graines ; nombre d'épisodes (sur 27) où PPO-C est meilleur.

| métrique | PPO-C − TdmaPF | PPO-C meilleur |
|---|---|---|
| récompense B | -0.05143 ± 0.00131 | 0/27 |
| débit total (Mb/s) | -0.651 ± 0.031 | 0/27 |
| débit UE5 (Mb/s) | -0.670 ± 0.031 | 0/27 |
| Jain épisode | -0.0036 ± 0.0002 | 6/27 |
| part hors budget (tous flux) | +0.0368 ± 0.0012 | 3/27 |
| part hors budget DC-GBR | +0.02678 ± 0.00186 | 6/27 |
| délai moyen DC-GBR (ms) | +0.858 ± 0.056 | 0/27 |
| p95 DC-GBR (ms) | +6.254 ± 0.451 | 0/27 |
| p95 BE (ms) | +63.69 ± 4.78 | 4/27 |

Perte de débit total PPO-C vs TdmaPF : 1.71 %
mean(a²) en évaluation finale par graine : 0.1413 / 0.1497 / 0.1275
Contrôle C1 : max |evalC_zero - evalB_pf| sur les 9 épisodes = 0

### Évolution pendant l'entraînement

Sources : `ns3-opt/results/B/ppo_C_seed910X_eval.csv` et `ppo_checkpoints/rewards_ppo_C_seed910X.npy` ; figure `figures/C_apprentissage.png`.

- **Évaluation sur 3 épisodes fixes : baisse monotone** pour les 3 graines.
  - Graine 9101 : 1.4285 (0) → 1.4177 (20k) → 1.3824 (100k) → 1.3607 (200k) → 1.3568 (300k).
  - Graine 9102 : → 1.3529 (300k). Graine 9103 : → 1.3552 (300k).
- **Récompense B d'entraînement**, moyenne par bloc de 30k pas : plate à légèrement décroissante.
  - Graine 9101 : 1.3848 sur le 1er bloc, 1.3633 sur le dernier.
  - Graine 9102 : 1.3856 → 1.3771. Graine 9103 : 1.4024 → 1.3651.
- **Amplitude de la correction mean(a²)** : de 0.05 à 0.15–0.18, malgré β = 0.05. En évaluation finale, elle vaut 0.141 / 0.150 / 0.127.

## 3. Verdict au regard du critère fixé à l'avance

Rappel : la moyenne des 3 graines doit dépasser 1.4114 + 0.0211 = 1.4325 en reward B, **ou** donner une part hors budget < 0.057, avec une perte de débit total ≤ 2 %.

- **Reward B : 1.3600, non atteint.** C'est moins que TdmaPF lui-même, sur 27/27 épisodes.
- **Part hors budget : 0.113, non atteint.** Elle augmente de 0.037 par rapport à TdmaPF.
- **Débit : −1.71 %**, dans la limite de 2 %, mais sans objet vu les deux points précédents.

**PPO-C n'améliore TdmaPF sur aucun critère.** Il est moins bon partout de façon nette et reproductible : l'écart-type entre graines est de 0.0013 en reward B.

Face à PPO-B, PPO-C est légèrement meilleur en reward B (+0.010), en part hors budget (0.113 contre 0.127) et en p95 BE (414.8 contre 454.5 ms). Il est en revanche nettement moins bon sur le p95 DC-GBR (11.53 contre 8.35 ms).

## 4. Que peut-on en conclure ?

1. **TdmaPF n'est pas un optimum local instable dont PPO aurait pu s'écarter par hasard.**
   - La politique a été initialisée exactement sur TdmaPF, avec une petite exploration (std 0.22) et une pénalité de rappel.
   - Les 3 graines s'en éloignent pourtant toutes, dans la même direction et à la même vitesse.
   - C'est donc **le signal d'apprentissage lui-même** (avantages estimés avec γ = 0.3) qui pousse hors de TdmaPF.
2. **Ce signal n'améliore même pas la récompense qu'il optimise.** La récompense d'entraînement ne monte pas, alors que l'amplitude des corrections augmente.
   - Interprétation (hypothèse, non testée ici) : avec γ = 0.3, l'avantage d'une action mesure surtout l'effet immédiat sur D. Servir maintenant un UE proche, qui a un bon MCS, augmente le débit de la fenêtre suivante.
   - Le coût de cette action n'apparaît que bien plus tard : retard des flux BE de l'UE5 (budget 300 ms, soit 60 décisions), baisse de J_long sur 200 slots.
   - L'estimateur d'avantage ne relie pas ce coût à l'action qui l'a causé. La dérive vers « moins de débit pour l'UE5 » est la même que dans B (γ = 0.5), avec une autre paramétrisation et un autre point de départ. Cela renforce l'hypothèse d'un problème d'horizon et d'attribution plutôt que d'initialisation.
3. **La reward B est très sensible à de petites corrections autour de TdmaPF.** Dès 20k pas, mean(a²) ≈ 0.003 à 0.009, c'est-à-dire des facteurs de poids de quelques pourcents, et la reward B perd déjà 0.011 en évaluation (C3).
   - TdmaPF est donc bien placé pour cette reward. Une correction utile, si elle existe, est fine et demande un signal précis.
4. **Pour le mémoire**, ce résultat négatif est informatif : dans ce scénario, un PPO standard ne fait pas mieux qu'un ordonnanceur classique bien choisi, même quand on le fait partir de cet ordonnanceur. Le point limitant est l'attribution de crédit sur des horizons de délai (centaines de ms), bien plus longs que le pas de décision (5 ms). Ce n'est ni l'expressivité de l'action, ni l'initialisation.

**Pistes, non exécutées** :
- C5 (CMA-ES sur une règle à 3 paramètres, script prêt), pour savoir si une optimisation directe de la reward d'épisode trouve une correction utile là où PPO échoue ;
- un γ élevé (0.95–0.99) avec un pas de décision plus long ;
- une reward retardée qui attribue les violations de budget au moment de l'arrivée des paquets.

## 5. Figures (`rapport-B/figures/`, script `rapport-B/scripts/figures_C.py`)

- `C_apprentissage.png` : trois panneaux.
  - Évaluation tous les 20k pas sur 3 épisodes fixes, avec en repère TdmaPF sur ces mêmes épisodes (1.4285).
  - Récompense B d'entraînement, en moyenne glissante sur 5 épisodes.
  - mean(a²), en moyenne glissante.
- `C_debit_par_ue.png` : débit par UE pour TdmaQos, TdmaPF, equal, priority, PPO-B et PPO-C, moyenne ± écart-type.
- `C_delais.png` : distribution par épisode du p95 DC-GBR, du p95 BE et de la part de paquets hors budget.

## 6. Fichiers produits pour C

**Code C++ modifié** (`~/rl5g-project/ns3-opt`, sauvegardes dans `~/rl5g-project/backups/2026-12-09_C/ns3-opt/`) :
- `contrib/nr/model/nr-mac-scheduler-tdma-ai.cc` : DlSortMode 0..3 et mode 3 ;
- `contrib/nr/model/nr-mac-scheduler-tdma-ai.h` : commentaire du membre ;
- `contrib/nr/model/nr-mac-scheduler-ue-info-ai.h` : `CompareUeWeightsPfDl` ;
- `contrib/nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc` : texte d'aide de `--dlSortMode`.

**Python** :
- `ns3-opt/python/evaluate_C.py`, `ns3-opt/python/train_ppo_C.py` ;
- `ns3-opt/python/cmaes_C.py` (écrit, jamais exécuté).

**Scripts** :
- `rapport-B/scripts/run_C_seed.sh`, `summarize_C.py`, `figures_C.py` ;
- `rapport-B/scripts/regression_B.py` : ajout d'un suffixe de tag optionnel, pour que le test refait en C n'écrase pas les rapports de B.

**Résultats** (`ns3-opt/results/B/`) :
- `evalC_zero.csv` ;
- `evalC_ppo_C_seed910{1,2,3}.csv` ;
- `ppo_C_seed910{1,2,3}_{model,init_model}.zip` et `_eval.csv` ;
- `ppo_C_test_seed9101_{model,init_model}.zip` et `_eval.csv` ;
- `ppo_checkpoints/` : 50 fichiers `ppo_C*`, checkpoints tous les 20k pas et `rewards_ppo_C*.npy`.

**Logs** :
- `logs/build_C.log`, `logs/regression_C.log` ;
- `logs/ppo_C_test_seed9101.log`, `logs/ppo_C_seed910{1,2,3}.log` ;
- `ns3-opt/logs/B/C1_zero.out` et `final_ppo_C_seed910X.out` ;
- rapports flowmon `ns3-opt/logs/C_*` (36) et `ns3-opt/logs/ppo_C*_eval_t*` ;
- `rapport-B/run_C910{1,2,3}.out`.

**Rapport et figures** :
- `rapport-B/RAPPORT_C.md`, `rapport-B/C_stats.txt` ;
- `rapport-B/figures/C_apprentissage.png`, `C_debit_par_ue.png`, `C_delais.png`.

## 7. État final

- Aucun run en cours lancé par moi : `C_test` et `C9101` à `C9103` sont terminées.
- `ppo1`, `ppo3` et `claudeB` n'ont pas été touchées.
- `~/rl5g-project/ns3` n'a été ni modifié, ni compilé, ni exécuté. Aucun fichier de résultats n'a été supprimé.
- Incident : pendant son écriture, `ns3-opt/python/train_ppo_C.py` a été vidé une fois par un script d'édition fautif. C'était mon nouveau fichier, encore jamais exécuté ; il a été réécrit entièrement avant tout lancement.
