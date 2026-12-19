# DESIGN_B : scénario « QoS réelle »

Rédigé le 2026-12-09 à partir de la lecture du code de `~/rl5g-project/ns3-opt` (lecture seule pendant les graines 8005/8006).
Dossier des livrables : `~/rl5g-project/rapport-B/` (avec un tiret, à la demande de l'utilisateur).

## 0. Constat de départ (code lu)

- `NrMacSchedulerTdmaAi::NotifyDlSlot` (`nr-mac-scheduler-tdma-ai.cc:282-341`) prend une décision toutes les `DlDecisionPeriod` = 5 slots, calcule la récompense de la fenêtre écoulée (`ComputeDlWindowReward`, l. 262-280) puis envoie l'observation de tous les UE (triés par RNTI). La chaîne `extraInfo` du callback est vide (l. 337).
- Le tri DL est « poids IA × poids QoS » (`nr-mac-scheduler-ue-info-ai.h:235-250`). Le poids QoS (`nr-mac-scheduler-ue-info-qos.h:155-182`) vaut Σ_LC (100 − P) × potentiel^α / débit moyen × facteur de budget (seulement pour les DC-GBR). Pour l'ordonnanceur IA, α = 0 (`m_alpha{0.0}`, membre privé, l. 247 du .h) et `LastAvgTPutWeight` = 1000 (fixé par le script d'exemple, l. 324-326).
- L'ordonnanceur QoS natif (TdmaQos) utilise le même poids QoS, mais avec α = 1 (attribut `FairnessIndex`) et une fenêtre de moyenne de 99. L'ordonnanceur à équité proportionnelle (TdmaPF) trie par potentiel^α / débit moyen, sans priorité ni budget de délai.
- Les champs `m_rlcTransmissionQueueHolDelay` (ms) et `m_delayBudget` sont dans `NrMacSchedulerLC` (`nr-mac-scheduler-lcg.h:67,73`).
- Point pratique : ns3gym lance chaque épisode par `./ns3 run …`, qui recompile si une source a changé. On ne doit donc **jamais** modifier le C++ pendant qu'un entraînement tourne. Les modifications sont préparées dans `rapport-B/staging/`, vérifiées par compilation isolée (hors de `build/`), puis appliquées entre deux runs (fichier verrou `rapport-B/HOLD`).
- Pour B, le wrapper Python lance directement l'exécutable `build/contrib/nr/examples/ns3.49-gsoc-nr-rl-sched-b-optimized` puis se connecte (ns3gym `startSim=False`). Il n'y a donc plus de recompilation à chaque reset.

## 1. Récompense B (attribut `RewardMode`)

Formule, calculée à chaque décision (fenêtre de 5 slots = 5 ms) :

```
r = log1p(D / 10) − w_J × max(0 ; 0,7 − J_long) − w_D × V
```

- **D** : débit total des données nouvelles servies pendant la fenêtre (Mbit/s), comme aujourd'hui (`m_dlNewDataBytes`).
- **J_long** : indice de Jain des débits par UE, calculé sur une **fenêtre glissante** des `FairnessWindowSlots` derniers slots (historique par fenêtre de décision, `std::deque`). Par défaut, 5 slots : c'est l'ancien Jain de fenêtre. Pour B : 200 slots (200 ms). Justification : avec un trafic non saturé et en rafales, un UE peut légitimement ne rien recevoir pendant 5 ms parce qu'il n'a rien à recevoir. Un Jain sur 5 ms pénalise alors le hasard du trafic, pas l'ordonnanceur. 200 ms couvrent environ une période ON/OFF (100 ms + 100 ms) et réagissent encore assez vite pour qu'un agent avec gamma 0,5 relie la pénalité à ses actions récentes.
- **V** : part des flux de trafic dont le délai en tête de file (HOL) dépasse leur budget de délai (`m_delayBudget`) à l'instant de la décision. Les flux pris en compte sont les LC de budget > 0 qui ont déjà eu des données (cela exclut le bearer par défaut et les SRB, qui n'ont jamais de données). Le dénominateur est donc fixe une fois le régime établi (7 flux : 5 best-effort + 2 à délai critique). V ∈ [0 ; 1], borné à 1 dans la formule. J'ai choisi la **part de flux en dépassement** plutôt que le retard moyen normalisé. Elle se lit directement comme un critère QoS (« proportion de flux hors budget ») et ne peut pas être dominée par un seul flux best-effort très en retard.
- **w_J = 1** : c'est l'attribut existant `RewardJainPenalty`, déjà à 1,0 ; on le réutilise au lieu de créer un doublon. **w_D = 1** : nouvel attribut `RewardDelayPenalty`. Avec w_D = 1, un flux sur 7 en dépassement coûte 0,14. C'est l'ordre de grandeur de l'écart de log1p(D/10) entre deux politiques qui différent de quelques Mbit/s. Aucun terme ne domine donc par construction. La pénalité de Jain ne joue que sous 0,7 (comme avant).
- Les composantes (D, Jw = Jain de la fenêtre, Jl = J_long, V, Vc = V restreint aux flux GBR/DC-GBR, r) sont envoyées à Python dans la chaîne `extraInfo` (uniquement en mode 1 ; en mode 0 la chaîne reste vide comme avant).

Nouveaux attributs de `ns3::NrMacSchedulerTdmaAi` (valeurs par défaut = ancien comportement) :

| Attribut | Défaut | B | Rôle |
|---|---|---|---|
| `RewardMode` | 0 | 1 | 0 : récompense actuelle (code inchangé), 1 : récompense B |
| `FairnessWindowSlots` | 5 | 200 | fenêtre glissante de J_long (utilisée seulement en mode 1) |
| `RewardDelayPenalty` | 1,0 | 1,0 | w_D (utilisé seulement en mode 1) |
| `DlSortMode` | 0 | 0 (PPO), 1 ou 2 (références) | 0 : poids IA × poids QoS ; 1 : métrique QoS seule = TdmaQos ; 2 : métrique PF seule = TdmaPF |

`DlSortMode` sert à mesurer TdmaQos et TdmaPF **avec exactement le même code de récompense B** que PPO. Les vraies classes `NrMacSchedulerTdmaQos` et `NrMacSchedulerTdmaPF` n'envoient en effet ni observation ni récompense. Dans les modes 1 et 2, l'ordonnanceur IA reprend la fonction de tri de TdmaQos (ou une copie mot pour mot de celle de TdmaPF), la mise à jour de débit moyen de TdmaQos (`UpdateDlQosMetric`), et α = `FairnessIndex` (défaut 1). Le script B met alors `LastAvgTPutWeight` à 99, la valeur par défaut des deux classes natives. Les poids IA sont ignorés. **Vérification prévue** : une simulation B avec la vraie classe TdmaQos (resp. TdmaPF) et la même simulation avec l'IA en mode 1 (resp. 2) doivent donner le même rapport du moniteur de flux.

## 2. Scénario B (nouveau script `contrib/nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc`)

C'est une copie adaptée de `gsoc-nr-rl-based-sched.cc`, qui reste intact. Tous les paramètres sont des options en ligne de commande. On peut donc ajuster le scénario (étape 4) sans recompiler.

- **Topologie** : une gNB à 10 m de hauteur (UMi), 5 UE à 1,5 m, placés à `ueDistances` = 20, 60, 120, 200 et 300 m (UE j → distance j, angles répartis). Les distances sont fixes par UE : la qualité radio varie de l'UE 1 (excellent) à l'UE 5 (faible). Le reste est inchangé : 4 GHz, 10 MHz, numérologie 0, 43 dBm, UMi sans ombrage, table MCS 2, TDMA.
- **Rôles** : le même tirage `std::shuffle(mt19937(seed))` de {1,2,1,2,1} que le script d'origine désigne les 2 UE qui ont aussi un flux à délai critique. La graine du tirage est `flowSeed` (par défaut = `simSeed`). Cela permet de croiser 3 affectations × 3 graines de trafic à l'évaluation. À l'entraînement, `flowSeed` = `simSeed` change à chaque épisode : l'affectation reste aléatoire d'un épisode à l'autre.
- **Trafic best-effort** : un flux par UE, 5QI 9 (non-GBR, priorité 90, budget 300 ms), ON/OFF à durées exponentielles (ON moyen 100 ms, OFF moyen 100 ms), paquets de 1200 octets, débit moyen `beRateMbps` (débit crête = 2 × moyenne). Il remplace le trafic saturé à 24 Mbit/s.
- **Trafic à délai critique** : pour les 2 UE tirés, un flux DC-GBR **5QI 82** (priorité 19, budget **10 ms**, MDBV 255 octets), périodique, paquets de 200 octets, 1 Mbit/s (GBR = MBR = 1 Mbit/s), donc ≤ 2 Mbit/s. J'ai choisi 5QI 82 plutôt que 87 (budget 5 ms) parce que l'agent ne décide que toutes les 5 ms. Un budget de 5 ms serait inatteignable pour toute politique qui réagit avec un retard d'une fenêtre. Avec 10 ms, le budget est atteignable si on sert le flux dans la fenêtre suivante.
- **Charge** : la capacité est mesurée d'abord avec `--saturation=1` (un flux CBR de 24 Mbit/s par UE) en tourniquet (TdmaRR, temps égal par UE). Le débit crête de l'UE i vaut environ 5 × son débit en tourniquet. La charge, en part du temps radio, vaut ρ = Σ_i (débit offert_i / débit crête_i). `beRateMbps` est choisi pour que ρ ≈ 0,8 (cible 70-90 %). La mesure et le choix sont dans `REFERENCES_B.md`.
- **Mesures** : le rapport du moniteur de flux donne, par flux, le débit offert et reçu, le délai moyen, le **délai au 95e percentile** (histogramme à 0,1 ms) et la **part de paquets au-delà du budget**. Il donne aussi la correspondance UE → RNTI → distance → nombre de flux.
- Durée d'un épisode : 10 s de simulation (applications à 0,4 s), comme à l'entraînement actuel, soit environ 1920 décisions.

## 3. Observation B

Les 4 champs actuels ne suffisent pas pour B. **RNTI** et **débit moyen** ne disent rien de la qualité radio. **Priorité** et **HOL** ne décrivent que le LC « principal ». Un UE dont le flux critique a un buffer vide un instant affiche la priorité 90, et l'agent ne sait plus qu'il porte un flux critique. Il manque aussi la quantité de données en attente : avec un trafic en rafales, servir en premier un UE au buffer presque vide ne coûte presque rien.

Ajouts : nouvel attribut `ObservationFields` de `NrMacSchedulerAiNs3GymEnv` (défaut 4 = ancien comportement, 9 pour B) et 5 champs de `UeObservation` remplis par `NrMacSchedulerUeInfoAi::FillDlExtraObservation`. Ils sont aussi remplis pour les UE inactifs, qui gardent ainsi leur MCS et leur rôle. Normalisation dans `ns3_gymnasium_wrapper_B.py` (`normalize_b`), toutes les valeurs sont dans [0, 1] :

| col | champ | normalisation |
|---|---|---|
| 0 | RNTI | /5 |
| 1 | priorité du LC principal | /100 |
| 2 | HOL du LC principal (ms) | /1000, borné |
| 3 | débit moyen (Mbit/s) | /30, borné |
| 4 | **MCS DL** | /28 |
| 5 | **budget de délai du LC principal (ms)** | /300 |
| 6 | **buffer DL (octets)** | log1p(b)/log1p(1e7) |
| 7 | **urgence** = max sur les LC actifs de HOL/budget | /2, borné (1 = HOL au double du budget) |
| 8 | **a un LC GBR/DC-GBR** | 0/1 |

## 4. Action

L'action reste **MultiBinary « fort / faible » par UE** (poids ×100 entre fort et faible, ACTION_SCALE 2,3), comme pour 8004. Raisons :
1. les références imitables (« priority », « equal », et TdmaQos à α près) sont des règles sur les poids. « equal » est exactement représentable (tous forts), et « priority » aussi ;
2. l'imitation par maximum de vraisemblance d'une règle binaire est exacte (précision 100 % pour 8004), ce qui garantit l'égalité « évaluation à 0 pas = professeur » demandée à l'étape 5 ;
3. une action continue rouvrirait le problème déjà observé (5001 à 8003) : la politique gaussienne converge vers « equal » au lieu de trouver l'ordre.

Si TdmaQos ou TdmaPF est la meilleure référence, il n'y a pas de poids IA à imiter. On imitera alors la meilleure de « priority » et « equal » en récompense B, et le rapport le dira.

## 5. Fichiers modifiés ou créés (lignes = version d'origine → version modifiée)

Tous les originaux sont sauvegardés dans `~/rl5g-project/backups/2026-12-09_B/ns3-opt/…` (même chemin relatif).

| Fichier | Modification |
|---|---|
| `contrib/nr/model/nr-mac-scheduler-tdma-ai.h` | includes (l. 13-18) ; déclaration `ComputeDlWindowRewardB` (après l. 192 → l. 198-214) ; membres `m_rewardMode`, `m_fairnessWindowSlots`, `m_rewardDelayPenalty`, `m_dlSortMode`, historique de Jain, ensemble des LC de trafic, `m_lastRewardInfo` (après l. 257 → l. 280-288) |
| `contrib/nr/model/nr-mac-scheduler-tdma-ai.cc` | 4 attributs (l. 81 → l. 83-110) ; α selon `DlSortMode` (l. 94-96 → l. 124-126) ; tri selon `DlSortMode` (l. 106 → l. 137-154) ; mise à jour de débit moyen QoS en modes 1/2 (l. 131, 141 → l. 180-184, 195-199) ; nouvelle fonction `ComputeDlWindowRewardB` (après l. 281 → l. 340-442) ; choix de la récompense et purge initiale dans `NotifyDlSlot` (l. 313-314 → l. 474-481) ; champs étendus des UE inactifs (l. 329 → l. 497) ; `extraInfo` en mode 1 (l. 337 → l. 505) |
| `contrib/nr/model/nr-mac-scheduler-ue-info-ai.h` | 5 champs de `UeObservation` avec initialiseurs par défaut (après l. 81 → l. 82-87) ; déclaration `FillDlExtraObservation` (après l. 158 → l. 165-173) |
| `contrib/nr/model/nr-mac-scheduler-ue-info-ai.cc` | includes (l. 10-13) ; fin de `GetDlObservation` et nouvelle `FillDlExtraObservation` (l. 103-110 → l. 107-147) |
| `contrib/nr/model/nr-mac-scheduler-ai-ns3-gym-env.h` | membre `m_obsFields{4}` (l. 172) |
| `contrib/nr/model/nr-mac-scheduler-ai-ns3-gym-env.cc` | attribut `ObservationFields` (l. 38 → l. 39-49) ; forme de l'espace et de l'observation (l. 64-97 → l. 76-118) |
| `contrib/nr/examples/CMakeLists.txt` | nouvelle cible `gsoc-nr-rl-sched-b` (après l. 212) |
| `contrib/nr/examples/gsoc-nr-rl-sched-b/gsoc-nr-rl-sched-b.cc` | **nouveau** script de scénario B |
| `python/ns3_gymnasium_wrapper_B.py` | **nouveau** (copie adaptée de `ns3_gymnasium_wrapper.py`) |
| `python/evaluate_B.py` | **nouveau** : références et évaluation B |
| `python/train_ppo_B.py` | **nouveau** (copie adaptée de `train_ppo_binary_bc.py`) |

Pourquoi l'ancien comportement est conservé avec les valeurs par défaut :
- avec `RewardMode` = 0, c'est l'ancienne fonction `ComputeDlWindowReward` qui est appelée, sans changement, et `extraInfo` reste vide ;
- avec `DlSortMode` = 0, le tri, α et la mise à jour du débit moyen suivent les chemins d'origine ;
- avec `ObservationFields` = 4, l'observation envoyée est octet pour octet la même. Les nouveaux champs de la structure sont calculés mais jamais envoyés.

Ces affirmations sont vérifiées par le test de non-régression de l'étape 3.

**Temps de compilation estimé** : la bibliothèque `libnr` (3 fichiers .cc du modèle recompilés, plus tous les fichiers qui incluent `nr-mac-scheduler-ue-info-ai.h` : `nr-module.h` l'inclut indirectement, donc beaucoup d'exemples et de tests), puis l'édition de liens. Comptez 5 à 20 minutes sur 8 cœurs. La compilation isolée des 4 fichiers modifiés (vérification de syntaxe dans `/tmp`) a réussi sans erreur.
