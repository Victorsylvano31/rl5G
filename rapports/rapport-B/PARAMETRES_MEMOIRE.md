# Paramètres pour le mémoire : scénario B, récompense B, graine 8003, TdmaQos

Rédigé le 2026-12-10, en lecture seule : aucun code ni résultat n'a été modifié, lancé ou recompilé.

Chemins abrégés :
- `ns3-opt/…` = `~/rl5g-project/ns3-opt/…` ;
- `nr/` = `ns3-opt/contrib/nr/` ;
- `scénario B` = `nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc` ;
- `wrapper B` = `ns3-opt/python/ns3_gymnasium_wrapper_B.py`.

Le répertoire `~/rl5g-project/rapport_B/` (avec un tiret bas) n'existe pas. Le journal consulté est `~/rl5g-project/rapport-B/JOURNAL.md`.

Pour les fichiers lus dans `~/rl5g-project/ns3/` : `nr-mac-scheduler-tdma-qos.cc`, `nr-mac-scheduler-ue-info-qos.cc/.h` et `nr-qos-flow.cc` y sont identiques octet pour octet à ceux de `ns3-opt` (vérifié avec `cmp`). Les numéros de ligne ci-dessous valent donc pour les deux arbres.

## 1. Paramètres du scénario B

**Sources.**
- Script ns-3 : `scénario B`. Il n'existe pas de `scratch/` propre au scénario.
- Valeurs effectivement passées pendant l'entraînement et l'évaluation : dictionnaire `SCENARIO_B` du `wrapper B`, lignes 26-31. Il remplace certaines valeurs par défaut du script. En particulier, le débit BE vaut 7 Mbit/s et non la valeur par défaut 4.
- `train_ppo_B.py` ne fixe aucun paramètre de scénario : il passe par le `wrapper B`.

**Topologie et canal.**
- Nombre d'UE : 5 (`scénario B`:106 ; `wrapper B`:20 `NUM_UES = 5`).
- Distances gNB–UE : UE1 20 m, UE2 60 m, UE3 120 m, UE4 200 m, UE5 300 m (`wrapper B`:27 ; défaut identique `scénario B`:124).
  - Les UE sont répartis sur les angles 2πj/5, à 1.5 m de hauteur ; la gNB est à 10 m (`scénario B`:125 et 198-203).
  - Les rapports flowmon le confirment, par exemple `ns3-opt/logs/B_qos_f27_s101`:1-5.
- Canal : 3GPP UMi, condition « Default » (LOS/NLOS selon le modèle 3GPP), ombrage désactivé, canal statique (UpdatePeriod 0) (`scénario B`:284-287).
  - Porteuse 4 GHz (`scénario B`:110), puissance gNB 43 dBm (`scénario B`:112).
  - Antennes isotropes 1×1, beamforming DirectPath (`scénario B`:272-281).
  - Modèle d'erreur NrEesmIrT2, AMC ErrorModel (`scénario B`:114 et 267-271).

**Trafic.**
- Flux best-effort (BE) : 1 flux ON/OFF par UE (`scénario B`:379-399).
  - Durées ON et OFF de loi exponentielle, de moyenne 100 ms chacune (`scénario B`:387-390 ; `wrapper B`:28).
  - Débit moyen offert : 7 Mbit/s (`wrapper B`:28).
  - Débit pendant ON : 7 / duty = 7 / (100 / (100 + 100)) = **14 Mbit/s** (formule `scénario B`:380-381). Ce chiffre est calculé à partir du code, il n'est écrit nulle part.
  - Paquets de 1200 octets (`wrapper B`:28).
- Flux à délai critique (DC) : 2 UE sur 5 reçoivent en plus un flux DC-GBR **constant**, sans ON/OFF (UdpClient périodique).
  - 1 Mbit/s, paquets de 200 octets, soit un paquet toutes les 200 × 8 / 1e6 s = 1.6 ms (`scénario B`:401-408 ; `wrapper B`:29).
  - GBR = MBR = 1 Mbit/s (`scénario B`:330-333).
  - Les 2 UE sont tirés par `flowSeed` (`scénario B`:211-217).
  - Paires de l'ensemble d'évaluation (colonne `dc_ues` de `ns3-opt/results/B/evalB_qos.csv`, confirmée par les rapports flowmon `ns3-opt/logs/B_qos_f{27,1,51}_s101`:1-5) :

| flowSeed | UE portant un flux DC |
|---|---|
| 27 | 1-2 |
| 1 | 1-4 |
| 51 | 3-5 |

  - ⚠ `rapport-B/REFERENCES_B.md`:15 inverse flowSeed 27 et flowSeed 1 (« 1-4 (flowSeed 27), 1-2 (flowSeed 1) »). Cette ligne est **erronée** et n'a pas été corrigée (lecture seule).

**5QI, priorité et budget de délai (PDB).** Table `nr/model/nr-qos-flow.cc`:110-143 ; tuple = (type, priorité, PDB ms, PER, MDBV, fenêtre), voir `nr/model/nr-qos-flow.h`:194-199.
- BE : 5QI 9 (`NGBR_VIDEO_TCP_DEFAULT`, `nr-qos-flow.h`:95-96), non-GBR, **priorité 90, PDB 300 ms** (`nr-qos-flow.cc`:123).
- DC : 5QI 82 (`DGBR_DISCRETE_AUT_SMALL`, `nr-qos-flow.h`:102-103), DC-GBR, **priorité 19, PDB 10 ms** (`nr-qos-flow.cc`:133).
- Ces budgets sont ceux qu'utilisent le rapport flowmon (`scénario B`:334-335) et la pénalité V de la récompense (`m_delayBudget`, `nr/model/nr-mac-scheduler-lcg.cc`:21).

**Radio.**
- Bande passante 10 MHz (`scénario B`:111), numérologie 0, soit SCS 15 kHz et slot de 1 ms (`scénario B`:109 ; SCS = 15000·2^µ, `nr/model/nr-phy.cc`:294).
- Nombre de RB : floor(10e6 × (1 − 0.04) / (15e3 × 12)) = floor(53.33) = **53 RB**. Calculé à partir de :
  - `nr/model/nr-phy.cc`:582-590 ;
  - surcoût RbOverhead 0.04 (`nr/helper/nr-helper.cc`:161-165) ;
  - 12 sous-porteuses par RB (`nr/helper/nr-spectrum-value-helper.h`:30).
  - Ce nombre n'est imprimé dans aucun log consulté.

**Épisode et décision.**
- Durée d'un épisode : simTime 10 s (`wrapper B`:75 `sim_time=10.0`), applications démarrées à 0.4 s (`scénario B`:108). Un épisode compte **1997 pas** (colonne `steps` de `ns3-opt/results/B/evalB_qos.csv` ; `rapport-B/JOURNAL.md`:84).
- Pas de décision PPO : `DlDecisionPeriod` = 5 slots (`nr/model/nr-mac-scheduler-tdma-ai.cc`:59-63, défaut non modifié par le script). Avec la numérologie 0, cela fait **5 ms**.

**Charge.**
- Offre totale nominale : 5 × 7 + 2 × 1 = 37 Mbit/s (calcul). Offre mesurée par flowmon : **38.29 Mbit/s** (`rapport-B/JOURNAL.md`:65 ; `REFERENCES_B.md`:25).
- Capacité de la cellule : environ **43 Mbit/s** (`REFERENCES_B.md`:21, mesure de saturation, `ns3-opt/logs/B/calib_sat_*`).
- Charge retenue : **ρ ≈ 0.9** (`rapport-B/JOURNAL.md`:73). DESIGN_B définit ρ comme une part de temps radio (`DESIGN_B.md`:48). Le rapport 38.29 / 43 ≈ 0.89 est cohérent avec cette valeur.

## 2. Formule exacte de la récompense B

**Calcul.** La récompense est calculée côté C++, dans `NrMacSchedulerTdmaAi::ComputeDlWindowRewardB` (`nr/model/nr-mac-scheduler-tdma-ai.cc`:345-446). Python la reçoit telle quelle (`wrapper B`:149) ; la pénalité β·mean(a²) n'est ajoutée qu'à l'entraînement en C et D (`train_ppo_C.py`, `train_ppo_D.py`).

**Code recopié** (`nr-mac-scheduler-tdma-ai.cc`:437-439) :

```
const double reward = std::log1p(sum / m_rewardRefTput) -
                      m_rewardJainPenalty * std::max(0.0, m_rewardMinJain - jainLong) -
                      m_rewardDelayPenalty * std::min(1.0, v);
```

**Notation mathématique :**

r_t = ln(1 + D_t / R_ref) − w_J · max(0, J_min − J_long,t) − w_D · min(1, V_t)

**Constantes :**
- R_ref = 10 Mbit/s (`RewardRefThroughput`, :69-73) ;
- J_min = 0.7, sans unité (`RewardMinJain`, :74-78) ;
- w_J = 1 (`RewardJainPenalty`, :79-83 ; `wrapper B`:30) ;
- w_D = 1 (`RewardDelayPenalty`, :97-101 ; `wrapper B`:30) ;
- RewardMode = 1 (`wrapper B`:30).

**Termes :**
- **D_t** : débit total des données nouvelles servies pendant la fenêtre de décision, en Mbit/s (`m_dlNewDataBytes`·8 / durée de la fenêtre, :352-363).
- **J_long** : indice de Jain des débits par UE, (Σx)² / (n·Σx²), sur une fenêtre glissante de **200 slots = 200 ms** (`FairnessWindowSlots` = 200, `wrapper B`:30 ; calcul :366-397). Le Jain sur la seule fenêtre de 5 ms (Jw) est calculé (:364) mais n'entre pas dans r.
- **V_t** : pénalité de délai, **ni par paquet, ni en part de paquets hors budget**. C'est la **part des flux (LC) de trafic dont le délai en tête de file (HOL) dépasse leur PDB, à l'instant de la décision** (:399-435) :
  - un LC est compté s'il a un budget > 0 et a déjà eu des données ;
  - il est « en retard » si son buffer n'est pas vide et que HOL > PDB (:427) ;
  - V = retard / nombre de LC de trafic (:435), soit 7 flux en régime établi (`DESIGN_B.md`:25).
  - Un flux en retard sur 7 coûte donc 1/7 ≈ 0.14.
  - La « part hors budget » des tableaux de résultats est une autre mesure, calculée a posteriori par flowmon par paquet (`scénario B`:85-100 et 475).

**Différence avec le scénario saturé.** RewardMode 0, `ComputeDlWindowReward`, :326-343 : `return std::log1p(sum / m_rewardRefTput) - m_rewardJainPenalty * std::max(0.0, m_rewardMinJain - jain);` (:341-342).

r = ln(1 + D / 10) − 1 · max(0, 0.7 − J_w)

- Le Jain J_w y est calculé sur la seule fenêtre de décision (5 slots = 5 ms), au lieu de 200 slots.
- **Il n'y a pas de terme de délai V.**

## 3. Valeur exacte de l'essai graine 8003

**Source :** `ns3-opt/results/randomized_ppo_binary_g0_5ue_seed8003_model.csv`, lignes 2-11 (10 épisodes) et ligne 12 (moyenne écrite par `evaluate_randomized.py`:103). Log : `logs/ppo_binary_g0_5ue_seed8003_final_eval.log`, qui contient 11 lignes `RESULT`.

**Valeurs :**
- Récompense moyenne : **1.4652319208218432**, sur **10 épisodes d'évaluation**.
  - Les 10 affectations des 2 UE à deux flux sont fixées par simSeed (`ns3-opt/python/evaluate_randomized.py`:21-24) : 27 (1,2), 7 (1,3), 1 (1,4), 2 (1,5), 10 (2,3), 20 (2,4), 4 (2,5), 21 (3,4), 51 (3,5), 13 (4,5).
- Écart-type : 1.72089e-05 (échantillon, ddof = 1) ou 1.63258e-05 (population). Calculé à partir des 10 lignes ; il n'est écrit dans aucun fichier.

**Nature de l'essai :** PPO seul, sans imitation, en **affectation aléatoire**. Les UE à deux flux sont tirés à chaque épisode (docstring de `ns3-opt/python/train_ppo_binary_gamma.py`:2). L'action est binaire haut/bas par UE (MultiBinary). Il a tourné 100 000 pas (`logs/ppo_binary_g0_5ue_seed8003.log`, dernière ligne `total_timesteps`).
- La valeur de γ n'est enregistrée dans aucun fichier consulté. Le tag `g0` et l'argument obligatoire `--gamma` (`train_ppo_binary_gamma.py`:78) **suggèrent** γ = 0, sans preuve écrite.

**Constat :** la valeur de 8003 est **identique à toutes les décimales** à celle de la politique « equal » (`randomized_equal.csv`) et à celle de 8002. PPO a convergé vers « equal ».

**Mêmes valeurs pour les autres essais** (même format, 10 épisodes, `ns3-opt/results/randomized_*.csv`, moyenne = ligne 12 du fichier, écart-type ddof = 1 recalculé) :

| essai | récompense moyenne | écart-type |
|---|---|---|
| 5001 (ppo_randomized) | 1.4396438093670365 | 0.0272762 |
| 5002 (ppo_randomized) | 1.424318146587545 | 0.0468149 |
| 5003 (ppo_randomized) | 1.4501382676758616 | 0.0166502 |
| 6001 (ppo_lowstd) | 1.460573202882513 | 0.00748462 |
| 7001 (lowstd600k ns8000) | 1.4608461580885614 | 0.00952623 |
| 7002 (lowstd600k ns8000) | 1.4695565465793412 | 0.00317477 |
| 7003 (lowstd600k ns20000) | 1.4675095194628913 | 0.00316626 |
| 8001 (ppo_binary) | 1.4649728820190526 | 0.00011638 |
| 8002 (ppo_binary ns2000) | 1.4652319208218432 | 1.72089e-05 |
| **8003 (ppo_binary g0)** | **1.4652319208218432** | **1.72089e-05** |
| equal (référence) | 1.4652319208218432 | 1.72089e-05 |
| priority (référence) | 1.7426010048866616 | 1.15215e-05 |
| 8004 à 8006 (avec BC) | 1.7426507667958753 / 1.7427156796924208 / 1.7429495795828125 | 5.4e-05 / 9.9e-05 / 3.0e-04 |

## 4. Vérification TdmaQos

**Contexte.** Le constat (UE 2 et 4 très favorisés) vient du **scénario saturé** (`gsoc-nr-rl-based-sched.cc`), pas du scénario B. Dans `ns3-opt/logs/baseline_qos_seed3002` :
- UE 2 et UE 4 reçoivent chacun 12.493023 Mbit/s sur le flux non-GBR plus 12.493023 Mbit/s sur le flux DC-GBR (lignes 32-67) ;
- UE 1, 3 et 5 reçoivent 0.229623 Mbit/s (lignes 2-27).

Dans le scénario B, TdmaQos ne montre pas cet écart : débit UE1 à UE5 = 8.09 / 7.15 / 7.80 / 7.05 / 7.58 Mbit/s (`rapport-B/RAPPORT_C.md`, tableau 1).

**Comment TdmaQos trie les UE.**
- `NrMacSchedulerTdmaQos::GetUeCompareDlFn` renvoie `NrMacSchedulerUeInfoQos::CompareUeWeightsDl` (`nr/model/nr-mac-scheduler-tdma-qos.cc`:93-95).
- L'ordonnanceur TDMA trie les UE avec `std::stable_sort` sur cette fonction (`nr/model/nr-mac-scheduler-tdma.cc`:313 et 344).
- Critère (`nr/model/nr-mac-scheduler-ue-info-qos.h`:133-142) : `return (lQoSMetric > rQoSMetric);`, avec la métrique `CalculateDlWeight` (:156-183) :

```
weight += (100 - LCPtr->m_priority) *
          std::pow(uePtr->m_potentialTputDl, uePtr->m_alpha) /
          std::max(1E-9, uePtr->m_avgTputDl) * delayBudgetFactor;
```

(:176-178), soit une **somme sur tous les LC actifs de l'UE**. Pour un LC DC-GBR (QBT_DGBR), delayBudgetFactor = PDB / (PDB − HOL), ou PDB / 0.1 si HOL ≥ PDB (:170-174 et 198-203). Sinon, il vaut 1. α = FairnessIndex = 1 par défaut (`nr-mac-scheduler-tdma-qos.cc`:28-31).

**Rôle du 5QI.**
- Sa priorité entre par le facteur (100 − priorité) : `m_priority = flow.GetPriority()` (`nr/model/nr-mac-scheduler-lcg.cc`:25).
- Son PDB entre par le delayBudgetFactor (`m_delayBudget`, même fichier, ligne 21).

**Priorités réelles** (`nr/model/nr-qos-flow.cc`) :
- 5QI 87 (`DGBR_INTER_SERV_87`) : **priorité 25, PDB 5 ms** (:138) ;
- 5QI 80 (`NGBR_LOW_LAT_EMBB`, flux non-GBR du scénario saturé) : priorité 68, PDB 10 ms (:127) ;
- scénario B : 5QI 9, priorité 90, PDB 300 ms (:123) ; 5QI 82, priorité 19, PDB 10 ms (:133).
- Le scénario B **n'utilise pas** le 5QI 87.

**Quels UE portent un flux 5QI 87.**
- Scénario saturé sans mélange : l'UE d'indice j a 2 flux si j est impair, soit **UE 2 et UE 4** (`gsoc-nr-rl-based-sched.cc`:258-262). Le flux DC est `DGBR_INTER_SERV_87` (:551). `baseline_qos_seed3002.log` ne contient pas la ligne « Flows per UE », donc shuffleFlows = false (:263-271).
- Scénario B : aucun UE.

**Conclusion : hypothèse confirmée, avec une précision.** La règle n'est pas « le flux 5QI 87 passe en tête ». Le poids de l'UE est la **somme** des métriques de ses LC actifs. Pour un UE à deux flux, ce poids vaut (100 − 68) + (100 − 25) × delayBudgetFactor, contre (100 − 68) = 32 pour un UE à un flux.
- En saturation, le délai des flux DC-GBR (≈ 2330 ms, `baseline_qos_seed3002`:38-68) dépasse largement le PDB de 5 ms. Le facteur vaut donc 5 / 0.1 = 50, et le poids 32 + 75 × 50 = 3782 contre 32, soit **environ 118 fois plus** (calcul à partir du code).
- Le rapport de débit mesuré est 24.986 / 0.2296 ≈ 109. C'est le même ordre de grandeur. Que le débit soit à peu près proportionnel au poids sous une métrique PF est une hypothèse non vérifiée ici.
- **L'écart ne vient pas de la distance.** Les UE du scénario saturé sont dans une zone de 3 m × 3 m (`gsoc-nr-rl-based-sched.cc`:224-225). Surtout, avec mélange des flux (simSeed 27, UE 1 et 2 à deux flux), les UE favorisés deviennent **UE 1 et UE 2**, avec les mêmes débits 12.493023 / 0.229623 Mbit/s (`ns3-opt/logs/randomized_qos_27`:2-67). L'avantage suit les UE porteurs du 5QI 87, pas leur position.

## Tableau récapitulatif

| Paramètre | Valeur | Unité | Source (fichier:ligne) |
|---|---|---|---|
| Nombre d'UE | 5 | — | wrapper B:20 ; scénario B:106 |
| Distances UE1..UE5 | 20, 60, 120, 200, 300 | m | wrapper B:27 ; scénario B:124 |
| Hauteur gNB / UE | 10 / 1.5 | m | scénario B:125, 202 |
| Canal | 3GPP UMi, Default, sans ombrage, statique | — | scénario B:284-287 |
| Porteuse / puissance | 4 / 43 | GHz / dBm | scénario B:110, 112 |
| Bande passante | 10 | MHz | scénario B:111 |
| Numérologie (SCS, slot) | 0 (15 kHz, 1 ms) | — | scénario B:109 ; nr-phy.cc:294 |
| Nombre de RB | 53 (calculé) | RB | nr-phy.cc:582-590 ; nr-helper.cc:163 ; nr-spectrum-value-helper.h:30 |
| Trafic BE | 1 flux ON/OFF par UE | — | scénario B:379-399 |
| ON / OFF | exponentielle, moyenne 100 / 100 | ms | scénario B:387-390 ; wrapper B:28 |
| Débit moyen BE | 7 | Mbit/s | wrapper B:28 |
| Débit BE pendant ON | 14 (calculé) | Mbit/s | scénario B:380-381 |
| Taille paquet BE | 1200 | octets | wrapper B:28 |
| 5QI BE / priorité / PDB | 9 / 90 / 300 | — / — / ms | wrapper B:28 ; nr-qos-flow.cc:123 |
| Trafic DC | constant, 2 UE tirés par flowSeed | — | scénario B:211-217, 401-408 |
| Débit DC (GBR = MBR) | 1 | Mbit/s | wrapper B:29 ; scénario B:330-333 |
| Taille / intervalle paquet DC | 200 / 1.6 (calculé) | octets / ms | wrapper B:29 ; scénario B:406-407 |
| 5QI DC / priorité / PDB | 82 / 19 / 10 | — / — / ms | wrapper B:29 ; nr-qos-flow.cc:133 |
| UE DC (flowSeed 27 / 1 / 51) | 1-2 / 1-4 / 3-5 | — | evalB_qos.csv (dc_ues) ; logs/B_qos_f*_s101:1-5 |
| Durée d'épisode | 10 (trafic dès 0.4) | s | wrapper B:75 ; scénario B:108 |
| Pas par épisode | 1997 | pas | evalB_qos.csv (steps) ; JOURNAL.md:84 |
| Pas de décision | 5 slots = 5 | ms | tdma-ai.cc:59-63 |
| Offre totale mesurée | 38.29 | Mbit/s | JOURNAL.md:65 |
| Capacité cellule | ≈ 43 | Mbit/s | REFERENCES_B.md:21 |
| Charge ρ | ≈ 0.9 | — | JOURNAL.md:73 |
| R_ref | 10 | Mbit/s | tdma-ai.cc:69-73 |
| J_min | 0.7 | — | tdma-ai.cc:74-78 |
| w_J | 1 | — | tdma-ai.cc:79-83 ; wrapper B:30 |
| w_D | 1 | — | tdma-ai.cc:97-101 ; wrapper B:30 |
| Fenêtre de J_long | 200 slots = 200 | ms | wrapper B:30 ; tdma-ai.cc:366-397 |
| Pénalité V | part des LC avec HOL > PDB à la décision, ≤ 1 | — | tdma-ai.cc:399-439 |
| Récompense saturée | log1p(D/10) − max(0, 0.7 − J_5ms), sans V | — | tdma-ai.cc:326-343 |
| Récompense 8003 | 1.4652319208218432 | — | randomized_ppo_binary_g0_5ue_seed8003_model.csv:12 |
| Écart-type 8003 (ddof = 1) | 1.72089e-05 (calculé) | — | même fichier, lignes 2-11 |
| Épisodes d'évaluation 8003 | 10 | épisodes | même fichier ; evaluate_randomized.py:21-24 |
| Tri TdmaQos | Σ_LC (100 − prio)·pot^α / avgTput · DBF, décroissant | — | ue-info-qos.h:133-142, 176-178 ; tdma-qos.cc:93-95 |
| 5QI 87 : priorité / PDB | 25 / 5 | — / ms | nr-qos-flow.cc:138 |
| 5QI 80 : priorité / PDB | 68 / 10 | — / ms | nr-qos-flow.cc:127 |
| Débit TdmaQos saturé UE 2, 4 / UE 1, 3, 5 | 12.49 + 12.49 / 0.23 | Mbit/s | logs/baseline_qos_seed3002:7-67 |
