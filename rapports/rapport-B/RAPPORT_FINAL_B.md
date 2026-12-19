# Rapport final — Scénario B « QoS réelle »

Rédigé le 2026-12-09 à 22:27, sur le VPS. Chaque chiffre renvoie à son fichier source ; aucun n'est estimé. Le déroulé complet, avec heures et commandes, est dans `rapport-B/JOURNAL.md`.

## Résumé

1. **Confirmation de 8004 (étape 1).** Les seeds 8005 et 8006 reproduisent la reward de 8004 (1.74277 ± 0.00016 sur 3 seeds). En revanche, la politique apprise varie beaucoup d'une seed à l'autre : favours 0.92 / 0.81 / 0.42, Jain 0.988 / 0.974 / 0.881. La reward d'origine est presque plate autour de « priority » ; elle ne départage pas ces politiques.
2. **Scénario B implémenté et validé (étapes 2 et 3).**
   - Implémentation : nouveaux attributs ns-3 dont les valeurs par défaut gardent l'ancien comportement, et un nouveau script de scénario.
   - La non-régression est réussie : equal 1.465227 (attendu 1.465227) et priority 1.742610 (attendu 1.742604).
   - L'émulation de TdmaQos et TdmaPF dans l'ordonnanceur AI est identique aux vrais ordonnanceurs.
3. **Références (étape 4).** L'ordonnanceur à équité proportionnelle (TdmaPF) a la meilleure reward B (1.4114 ± 0.0211), mais il ne domine pas sur tous les critères : l'ordonnanceur QoS natif (TdmaQos) protège mieux les flux DC-GBR. Le professeur retenu est donc TdmaPF, et l'imitation porte sur « priority ».
4. **PPO B (étapes 5 et 6) : échec du critère de succès fixé à l'avance.**
   - Sur 3 seeds × 300k pas, PPO obtient une reward B de 1.3499 ± 0.0054, contre 1.4114 pour TdmaPF : écart apparié −0.0615 ± 0.0054, PPO meilleur sur 0 des 27 épisodes.
   - PPO est aussi moins bon que TdmaPF sur les violations de budget, le p95 DC et le débit.
   - Les 3 seeds se dégradent de la même manière vers 60k pas, en dessous de leur point de départ (priority, 1.3721).

## 1. Étape 1 — Confirmation des seeds 8005 et 8006 (scénario d'origine)

Mêmes réglages que 8004 : `train_ppo_binary_bc.py`, γ 0, lr 1e-4, 100k pas, n_steps 2000, batch 100. Lancées une à une dans tmux `bin_bc2` (`rapport-B/scripts/chain_bc2.sh`).

- Sources : `ns3-opt/results/randomized_ppo_binary_bc_g0_5ue_seed800{4,5,6}_model.csv` (ligne mean, 10 affectations) et rapports `ns3-opt/logs/randomized_ppo_binary_bc_g0_5ue_seed800X_model_<simSeed>`.
- Agrégation : `rapport-B/scripts/step1_stats.py`.
- Le débit « UE à 2 flux » inclut le flux DC-GBR.

| métrique | 8004 | 8005 | 8006 | moyenne ± écart-type |
|---|---|---|---|---|
| reward | 1.74265 | 1.74272 | 1.74295 | 1.74277 ± 0.000157 |
| favours | 0.921615 | 0.812813 | 0.418906 | 0.717778 ± 0.264 |
| jain | 0.98779 | 0.97379 | 0.880958 | 0.947513 ± 0.0581 |
| total_mbps | 50.4848 | 50.4929 | 50.5237 | 50.5005 ± 0.0205 |
| tput_ue_1flux | 9.27291 | 9.08905 | 8.43214 | 8.93137 ± 0.442 |
| tput_ue_2flux | 11.333 | 11.6129 | 12.6136 | 11.8532 ± 0.673 |
| dc_gbr_delay_ms | 3754.32 | 3783.01 | 3571.43 | 3702.92 ± 115 |

**Lecture.** Les trois seeds partent exactement de « priority » ; les évaluations restent identiques jusqu'à 80k pas (`*_eval.csv`). L'écart final à « priority » (1.742604 sur 1-2, `results/randomized_priority.csv`) est de l'ordre de 1e-4. Pendant ce temps, l'équité et le délai DC-GBR varient fortement selon la seed : l'agent dérive dans une zone où la reward d'origine est presque constante. Cela confirme la motivation de B, qui veut une reward sensible à la QoS.

## 2. Étapes 2 et 3 — Conception et implémentation

La conception détaillée est dans `rapport-B/DESIGN_B.md`.

**Reward B** (attribut `RewardMode=1`) :

r = log1p(D/10) − 1·max(0, 0.7 − J_long) − 1·V

- J_long : Jain sur une fenêtre glissante de 200 slots ;
- V : part des flux dont le délai en tête de file dépasse leur budget.

**Nouveaux attributs** (le défaut garde l'ancien comportement) :
- `RewardMode`, `FairnessWindowSlots`, `RewardDelayPenalty` et `DlSortMode` sur `NrMacSchedulerTdmaAi` ;
- `ObservationFields` (4 ou 9) sur `NrMacSchedulerAiNs3GymEnv`.

L'observation B a 9 champs : elle ajoute MCS, budget, buffer, urgence et un indicateur de flux critique.

**Compilation** : `./ns3 build`, 2 min 28 s, log `logs/build_B2.log`. Les seules erreurs viennent des exemples opengym `linear-mesh` et `rl-tcp`, déjà incompatibles avec ns-3.49 et sans lien avec B.

**Non-régression** (`logs/regression_B.log`) : scénario d'origine, attributs par défaut, affectation 1-2.

| politique | attendu | obtenu | écart |
|---|---|---|---|
| equal | 1.465227 | 1.465227 | 4.2e-07 |
| priority | 1.742604 | 1.742610 | 5.7e-06 |

Les deux écarts sont sous la tolérance de 1e-4 : le test est réussi.

**Émulation des ordonnanceurs natifs** : l'ordonnanceur AI avec `DlSortMode` = 1 ou 2 donne des rapports flowmon identiques à `--ueLevelSchedulerType=Qos` ou `PF` (`ns3-opt/logs/B/valid_real_*` contre `ns3-opt/logs/B_valid_emul_*_f101_s101`). TdmaQos et TdmaPF sont ainsi mesurés avec exactement le même code de reward B que PPO.

## 3. Étape 4 — Scénario B calibré et références

**Calibration**, détaillée dans `rapport-B/REFERENCES_B.md` §2 :
- avec beRate = 4 Mb/s, aucune violation de budget : le réglage ne discrimine pas ;
- à **7 Mb/s** (offre 38.29 Mb/s pour une capacité d'environ 43 Mb/s, ρ ≈ 0.9), les ordonnanceurs sacrifient des UE différents ;
- la cible du DESIGN était ρ ≈ 0.8 ; 7 Mb/s a été retenu car 6 Mb/s ne produisait encore aucune violation.

**Ensemble d'évaluation** : flowSeed {27, 1, 51} × simSeed {101, 102, 103}, soit 9 épisodes de 10 s (1997 décisions).

## 4. Résultats comparés (références et PPO B)

Moyenne ± écart-type sur les 9 épisodes.
- Sources : `ns3-opt/results/B/evalB_<politique>.csv` ; tableau produit par `rapport-B/scripts/summarize_B.py`.
- Les colonnes ppo_B_seed900X sont les modèles finaux à 300k pas.

| métrique | qos | pf | equal | priority | priority_inv | ppo_B_seed9001 | ppo_B_seed9002 | ppo_B_seed9003 |
|---|---|---|---|---|---|---|---|---|
| reward B | 1.3819 ± 0.0405 | 1.4114 ± 0.0211 | 1.3503 ± 0.0471 | 1.3721 ± 0.0218 | 1.3249 ± 0.0532 | 1.3487 ± 0.0120 | 1.3451 ± 0.0175 | 1.3558 ± 0.0142 |
| débit total (Mb/s) | 37.68 ± 1.39 | 37.94 ± 1.68 | 37.59 ± 1.29 | 37.84 ± 1.53 | 37.32 ± 1.07 | 37.20 ± 1.17 | 37.11 ± 1.16 | 37.33 ± 1.16 |
| Jain épisode | 0.986 ± 0.007 | 0.990 ± 0.004 | 0.986 ± 0.007 | 0.992 ± 0.004 | 0.984 ± 0.009 | 0.985 ± 0.007 | 0.985 ± 0.007 | 0.986 ± 0.007 |
| part hors budget (tous flux) | 0.105 ± 0.065 | 0.076 ± 0.041 | 0.140 ± 0.082 | 0.168 ± 0.067 | 0.162 ± 0.081 | 0.129 ± 0.030 | 0.129 ± 0.032 | 0.125 ± 0.036 |
| part hors budget BE | 0.146 ± 0.091 | 0.102 ± 0.058 | 0.195 ± 0.114 | 0.134 ± 0.078 | 0.226 ± 0.113 | 0.162 ± 0.033 | 0.163 ± 0.036 | 0.153 ± 0.042 |
| part hors budget DC | 0.0028 ± 0.0044 | 0.0120 ± 0.0076 | 0.0023 ± 0.0032 | 0.2541 ± 0.0555 | 0.0038 ± 0.0057 | 0.0471 ± 0.0348 | 0.0442 ± 0.0399 | 0.0540 ± 0.0333 |
| délai moyen DC (ms) | 3.77 ± 0.53 | 3.98 ± 0.59 | 3.78 ± 0.49 | 7.10 ± 0.76 | 3.76 ± 0.53 | 4.55 ± 0.59 | 4.44 ± 0.64 | 4.65 ± 0.52 |
| p95 DC (ms) | 4.98 ± 1.40 | 5.27 ± 1.43 | 5.11 ± 1.26 | 13.91 ± 0.82 | 5.01 ± 1.36 | 8.32 ± 2.13 | 7.37 ± 2.38 | 9.36 ± 1.87 |
| p95 BE (ms) | 414.6 ± 207.3 | 351.1 ± 160.8 | 450.1 ± 226.4 | 392.2 ± 202.3 | 513.6 ± 262.6 | 466.7 ± 207.7 | 473.0 ± 212.4 | 423.8 ± 225.9 |
| V moyen | 0.0890 ± 0.0627 | 0.0639 ± 0.0398 | 0.1186 ± 0.0823 | 0.0870 ± 0.0537 | 0.1399 ± 0.0821 | 0.1026 ± 0.0243 | 0.1045 ± 0.0248 | 0.0984 ± 0.0324 |
| Jl moyen | 0.804 ± 0.034 | 0.826 ± 0.044 | 0.810 ± 0.039 | 0.794 ± 0.041 | 0.807 ± 0.033 | 0.755 ± 0.016 | 0.754 ± 0.014 | 0.754 ± 0.018 |
| débit UE1 (Mb/s) | 8.09 ± 0.73 | 8.18 ± 0.58 | 8.10 ± 0.71 | 7.99 ± 0.49 | 8.07 ± 0.78 | 8.18 ± 0.58 | 8.18 ± 0.58 | 8.18 ± 0.58 |
| débit UE2 (Mb/s) | 7.15 ± 1.17 | 7.34 ± 1.23 | 7.04 ± 1.09 | 7.15 ± 0.95 | 6.97 ± 1.10 | 7.35 ± 1.24 | 7.36 ± 1.24 | 7.36 ± 1.24 |
| débit UE3 (Mb/s) | 7.80 ± 0.66 | 7.80 ± 0.66 | 7.70 ± 0.68 | 7.79 ± 0.64 | 7.66 ± 0.70 | 7.80 ± 0.66 | 7.80 ± 0.66 | 7.80 ± 0.66 |
| débit UE4 (Mb/s) | 7.05 ± 0.76 | 7.16 ± 0.70 | 6.89 ± 0.82 | 7.00 ± 0.50 | 6.83 ± 0.86 | 7.16 ± 0.71 | 7.16 ± 0.71 | 7.13 ± 0.72 |
| débit UE5 (Mb/s) | 7.58 ± 1.17 | 7.46 ± 0.51 | 7.87 ± 0.97 | 7.91 ± 0.50 | 7.79 ± 1.03 | 6.71 ± 0.92 | 6.61 ± 0.80 | 6.86 ± 0.93 |

Épisodes par politique : qos=9, pf=9, equal=9, priority=9, priority_inv=9, ppo_B_seed9001=9, ppo_B_seed9002=9, ppo_B_seed9003=9

**Agrégat sur 3 seeds et comparaison appariée** (même flowSeed et simSeed). Source : `rapport-B/step6_stats.txt`. La valeur PPO est la moyenne ± écart-type des moyennes par seed.

| critère | PPO B (3 seeds) | TdmaPF (professeur) | PPO − TdmaPF apparié | PPO meilleur |
|---|---|---|---|---|
| reward B | 1.3499 ± 0.0054 | 1.4114 | −0.0615 ± 0.0054 | 0/27 |
| débit total (Mb/s) | 37.217 ± 0.112 | 37.945 | −0.728 ± 0.112 (−1.92 %) | 0/27 |
| part hors budget (tous flux) | 0.1275 ± 0.0025 | 0.0763 | +0.0512 ± 0.0025 | 3/27 |
| part hors budget DC | 0.0484 ± 0.0050 | 0.0120 | +0.0364 ± 0.0050 | 3/27 |
| p95 DC (ms) | 8.35 ± 0.99 | 5.27 | +3.08 ± 0.99 | 0/27 |
| débit UE5 (Mb/s) | 6.726 ± 0.127 | 7.463 | −0.737 ± 0.127 | 0/27 |

Face à « priority », sa politique de départ, PPO protège beaucoup mieux les flux DC :
- part DC hors budget −0.206 (meilleur sur 27/27 épisodes) ;
- p95 DC −5.56 ms (27/27).

Il perd en revanche en reward B (−0.022 ± 0.005), en débit total (−0.62 Mb/s) et surtout en débit de l'UE5, le plus lointain (−1.18 Mb/s).

## 5. Verdict au regard du critère fixé à l'avance

Rappel du critère : PPO bat le professeur sur la reward B **et** sur au moins un critère QoS (violations ou p95), avec une perte de débit total ≤ 2 %, en moyenne sur 3 seeds, et un écart supérieur à l'écart-type.

- **Reward B : non atteint.** −0.0615, soit plus de 11 fois l'écart-type entre seeds, dans le mauvais sens.
- **QoS : non atteint.** Les violations sont plus nombreuses (+0.051) et le p95 DC est plus élevé (+3.08 ms).
- **Débit : la perte est de 1.92 %**, juste sous la limite de 2 %.

**Conclusion : échec du scénario B dans sa forme actuelle.** PPO ne dépasse ni l'ordonnanceur à équité proportionnelle (TdmaPF), ni même la règle « priority » qu'il imitait au départ.

## 6. Analyse de l'échec

Ce que montrent les données :
- La dégradation est **reproductible** : les 3 seeds passent de 1.397 environ à 1.34–1.35 entre 40k et 60k pas, puis restent sur ce plateau jusqu'à 300k (`ppo_B_seed900X_eval.csv`, figure `fig_B_apprentissage.png`).
  - Ce n'est ni un NaN ni un effondrement aléatoire : c'est une convergence vers une autre politique.
- Cette politique **réduit Vc** (les DC en retard au moment de la décision) mais **augmente V** (0.10 contre 0.06–0.09 pour les références) et **baisse J_long** (0.754 contre 0.79–0.83).
- Elle prend du débit à l'UE lointain (UE5) : `fig_B_debit_par_ue.png`.

Hypothèses, non vérifiées expérimentalement ici :
1. **Horizon trop court.** Avec γ = 0.5, l'horizon effectif est d'environ 2 décisions (10 ms), alors que le budget des flux BE est de 300 ms (60 décisions). Pénaliser un UE BE ne coûte rien dans l'horizon de l'agent ; le retard ne se manifeste que des dizaines de décisions plus tard. L'agent optimise donc à court terme D et Vc, au détriment de V et de J_long. C'est l'hypothèse la plus cohérente avec le motif observé.
2. **Action peu expressive.** L'action binaire fort/faible (rapport ×100) ne peut pas représenter la métrique PF continue (potentiel/débit moyen). Même parfaitement entraîné, PPO ne pourrait pas reproduire exactement TdmaPF. Sur les 3 épisodes d'évaluation, le meilleur point observé (9001 à 40k : 1.4107) reste sous TdmaPF sur ces mêmes épisodes (1.4285).

## 7. Prochaine étape recommandée

Relancer **un seul** test court de B (50k pas, tmux dédié) avec **γ = 0.95**, sans rien changer d'autre, pour tester l'hypothèse 1. Ajouter une **sélection du modèle sur l'évaluation** (garder le meilleur checkpoint au lieu du dernier).

Si la reward reste sous « priority » à 50k pas, il faut envisager une action qui module le tri PF au lieu de le remplacer : DlSortMode 2 × poids IA. Cela demande une modification C++ (nouvel attribut).

## 8. Figures (`rapport-B/figures/`, script `rapport-B/scripts/figures_B.py`)

- `fig_B_apprentissage.png` :
  - à gauche, la récompense d'entraînement en moyenne glissante sur 5 épisodes (`ns3-opt/results/B/ppo_checkpoints/rewards_ppo_B_seed900X.npy`) ;
  - à droite, l'évaluation tous les 20k pas sur 3 épisodes fixes (`ppo_B_seed900X_eval.csv`), avec en repère TdmaPF et priority sur ces mêmes épisodes.
- `fig_B_debit_par_ue.png` : débit par UE, moyenne ± écart-type sur les épisodes d'évaluation ; PPO regroupe ses 27 épisodes.
- `fig_B_delais.png` : distribution par épisode du p95 DC, du p95 BE et de la part de paquets hors budget.

## 9. Liste des fichiers

**Livrables** (`~/rl5g-project/rapport-B/`) :
- `JOURNAL.md`, `DESIGN_B.md`, `REFERENCES_B.md`, `RAPPORT_FINAL_B.md`, `step6_stats.txt` ;
- `figures/fig_B_apprentissage.png`, `figures/fig_B_debit_par_ue.png`, `figures/fig_B_delais.png` ;
- `staging/` : copies des fichiers C++ préparés ;
- `scripts/` : `chain_bc2.sh`, `regression_B.py`, `refs_B.sh`, `run_B_seed.sh`, `summarize_B.py`, `step1_stats.py`, `figures_B.py` ;
- sorties tmux : `chain_bc2.out`, `refs_B.out`, `run_B900{1,2,3}.out`.

**Code modifié dans `~/rl5g-project/ns3-opt`** (originaux sauvegardés dans `~/rl5g-project/backups/2026-12-09_B/ns3-opt/`) :
- `contrib/nr/model/nr-mac-scheduler-{tdma-ai,ue-info-ai,ai-ns3-gym-env}.{h,cc}` ;
- `contrib/nr/examples/CMakeLists.txt`.

**Code nouveau** :
- `contrib/nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc` ;
- `python/ns3_gymnasium_wrapper_B.py`, `python/evaluate_B.py`, `python/train_ppo_B.py`.

**Résultats de l'étape 1** (`ns3-opt/results/`) :
- `ppo_binary_bc_g0_5ue_seed800{5,6}_{model,bc_model}.zip`, `_eval.csv`, `.png` ;
- `randomized_ppo_binary_bc_g0_5ue_seed800{5,6}_model.csv`.

**Logs de l'étape 1** :
- `logs/ppo_binary_bc_g0_5ue_seed800{5,6}*.log` ;
- `ns3-opt/logs/randomized_ppo_binary_bc_g0_5ue_seed800{5,6}_model_*`.

**Résultats B** (`ns3-opt/results/B/`) :
- `evalB_{qos,pf,equal,priority,priority_inv}.csv` ;
- `evalB_valid_emul_{qos,pf}.csv` ;
- `evalB_ppo_B_seed900{1,2,3}.csv` ;
- `ppo_B_seed900{1,2,3}_{model,bc_model}.zip`, `_eval.csv`, `.png` ;
- `ppo_B_test_seed9000_*` ;
- `ppo_checkpoints/` : 51 fichiers, checkpoints tous les 20k pas et `rewards_*.npy`.

**Logs B** :
- `logs/build_B.log`, `logs/build_B2.log`, `logs/regression_B.log` ;
- `logs/ppo_B_test_seed9000.log`, `logs/ppo_B_seed900{1,2,3}.log` ;
- `ns3-opt/logs/B/` : calibration, validation, `refs_*.out`, `final_*.out` ;
- `ns3-opt/logs/B_*` : rapports flowmon par épisode.

**Exécutable** : `ns3-opt/build/contrib/nr/examples/ns3.49-gsoc-nr-rl-sched-b-optimized`.

## 10. État final

- Aucun run en cours lancé par moi : les sessions tmux `B9001`, `B9002`, `B9003`, `B_test`, `B_refs` et `bin_bc2` sont terminées.
- `ppo1`, `ppo3` et `claudeB` n'ont pas été touchées.
- `~/rl5g-project/ns3` n'a été ni modifié, ni compilé, ni exécuté.
- Aucun fichier de résultats n'a été supprimé.
