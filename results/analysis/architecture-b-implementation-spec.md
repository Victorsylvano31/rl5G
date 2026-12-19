# Spécification d’implémentation — Architecture B (TDMA-AI, ns3-gym)

**Objet.** Transformer l’action de classement actuelle en allocation de parts cibles de service par UE, par déficit, pour cinq UE DL, avec une décision toutes les cinq slots NR. Cette spécification décrit un plan d’implémentation ; aucun code n’a été modifié, compilé ou exécuté pour la produire.

**Périmètre vérifié.** `ns3-try`, ns-3.49, 5G-LENA v5.3 et le module `contrib/opengym` de cette copie. L’architecture cible conserve OpenGym/ZeroMQ, ne modifie pas RR/PF/Max Rate, et n’inclut pas l’implémentation PPO.

Les mentions **Fait confirmé** décrivent directement les sources. **Décision proposée** est le contrat recommandé. **À valider** signale un paramètre ou une mesure qui doit être figé avant implémentation.

## 1. Vérifications des chemins qui conditionnent l’architecture

### 1.1 Où le scheduler est appelé et qui est considéré actif

- `NrGnbMac::DoSlotDlIndication()` construit `SchedDlTriggerReqParameters` et appelle le scheduler (`contrib/nr/model/nr-gnb-mac.cc:617-684`). `NrMacSchedulerNs3::DoSchedDlTriggerReq()` traite CQI/HARQ et appelle `ScheduleDl()` (`nr-mac-scheduler-ns3.cc:2682-2772`). `ScheduleDl()` calcule les allocations DL du slot (`:1957-2018`). Ce chemin possède le `SfnSf` de l’occasion courante ; `SfnSf::Normalize()` retourne un numéro de slot global (`contrib/nr/model/sfnsf.cc:98-105`).
- `ComputeActiveUe()` parcourt le map complet des UE, calcule les octets DL RLC par LC et ne met dans `ActiveUeMap` que les UE avec `totBuffer > 0` et `harqV.CanInsert()` (`nr-mac-scheduler-ns3.cc:1423-1476`). Le candidat de scheduling courant signifie donc « données DL en attente et processus HARQ disponible pour une nouvelle transmission », pas simplement « UE configuré ».
- `m_ueMap` contient les représentations de tous les UE connus, clé `uint16_t` RNTI, mais est membre privé du scheduler (`contrib/nr/model/nr-mac-scheduler-ns3.h:1070-1140`). Il est renseigné dans `DoCschedUeConfigReq()` (`nr-mac-scheduler-ns3.cc:592-646`) et vidé dans `DoCschedUeReleaseReq()` (`:656-684`). La classe AI n’a actuellement pas d’API pour obtenir ce registre complet.
- Le vecteur transmis au callback actuel n’est qu’une projection des UE actifs : `GetUeVectorFromActiveUeMap()` aplatit la map (`nr-mac-scheduler-tdma.cc:40-54,120-121`); `GetUeObservationsDl()` produit une observation par élément (`nr-mac-scheduler-tdma-ai.cc:153-165`). Ce n’est pas une source suffisante pour conserver cinq rangées fixes lorsque des UE sont inactifs.

**Conséquence confirmée :** une décision fixe, y compris sans trafic, ne peut pas rester accrochée à `AssignRBGTDMA()`, car cette fonction n’est utilisée que pour de nouvelles données. Il faut un point de décision au niveau du déclenchement DL par slot, qui peut voir le registre complet, puis laisser le cœur d’allocation appliquer l’action quand une ressource et des candidats existent.

### 1.2 Granularité TDMA, HARQ et attribution effective

- `AssignRBGTDMA()` prépare une liste, puis à chaque tour de `while (resources>0)` appelle la notification AI avant le tri et l’allocation (`nr-mac-scheduler-tdma.cc:120-153`). Un tour donne un symbole entier et le groupe complet de RBG assignables à un seul UE (`:185-218`). Aujourd’hui, c’est donc une notification par itération de symbole, non par slot.
- `DoScheduleDl()` réserve les symboles de contrôle et UL, programme d’abord les retransmissions HARQ, puis appelle `DoScheduleDlData()` pour les nouvelles données si des symboles et des UE actifs restent (`nr-mac-scheduler-ns3.cc:2562-2668`). Le comportement par défaut `CanShareRetxSymbols()` retourne `false` (`nr-mac-scheduler-ns3.h:1040-1052`); seul OFDMA le surcharge (`nr-mac-scheduler-ofdma.h:99`). Pour TDMA-AI, les symboles HARQ sont hors du budget discrétionnaire des nouvelles données.
- `DoScheduleDlData()` matérialise les allocations en DCI. `CreateDlDci()` peut échouer et le scheduler ignore alors cette allocation (`nr-mac-scheduler-ns3.cc:1510-1568`). En cas de succès, la DCI est ajoutée à `slotAlloc` (`:1551-1553,1624-1658`).
- La boucle TDMA possède une phase « reap » après la sélection symbolique : elle retire des symboles à un UE et les ajoute à un autre (`nr-mac-scheduler-tdma.cc:221-293`). Elle appelle toutefois le callback `SuccessfulAssignmentFn` pour le récepteur **et** le donneur (`:279-284`), même si le donneur vient de perdre un symbole. Les callbacks `AssignedDlResources()`/`NotAssignedDlResources()` ne sont donc pas une source fiable de comptabilisation du service final.
- Une partie des ressources attribuées peut être refusée lors de la création de DCI (`nr-mac-scheduler-ns3.cc:1551-1568`). Le compteur de service engagé doit donc être basé sur les DCI nouvelle transmission réellement produits, après réallocation et filtre TBS, pas sur le nombre de callbacks de succès.

**Unité retenue : équivalent de symbole DL pleine bande.** Elle correspond à l’acte TDMA (un symbole entier, même masque de RBG assignables) et ne confond pas ressource radio avec débit TB variable selon MCS/canal. Pour un DCI nouvelle transmission réussi, le service est `m_numSym` symboles. Les retransmissions HARQ ne sont pas imputées aux parts cibles contrôlées par l’agent. Elles restent incluses dans le débit utile livré mesuré au récepteur. Si des configurations futures activent le partage de HARQ en TDMA, l’unité devra être réexaminée.

### 1.3 Identités et ordre : correction du rapport précédent

Les RNTI de la représentation UE sont `uint16_t` (`nr-mac-scheduler-ue-info-ai.h:73-82`), mais `Weights` est une map dont la clé est `uint8_t` (`:50-64`). Dans `ExecuteActions()`, le RNTI est inséré dans cette map (`nr-mac-scheduler-ai-ns3-gym-env.cc:111-125`). La conversion peut tronquer les RNTI au-delà de 255 ou faire collisionner des clés ; le cas est peu probable pour cinq UE au début d’un scénario, mais le type n’est pas correct pour un registre général.

**Correction importante à la lecture précédente :** `NrMacSchedulerTdma::SortUeVector()` appelle `std::stable_sort`, pas `std::sort` (`nr-mac-scheduler-tdma.cc:309-314`). Les égalités préservent l’ordre d’entrée pour ce tri. Toutefois, l’ordre des lignes demeure non canonique : chaque notification parcourt le vecteur d’allocation, puis les actions précédentes le reclassent (`:151-154`; `nr-mac-scheduler-tdma-ai.cc:153-165`). Le mapping index→RNTI est cohérent à l’intérieur d’une notification (`nr-mac-scheduler-ai-ns3-gym-env.cc:119-124`), mais le rang n’est pas une identité stable dans le temps. Le nouvel environnement doit trier le registre par RNTI et utiliser ce même registre pour observations et actions.

### 1.4 Métriques actuellement disponibles

- Les champs d’observation existants sont RNTI, nombre de LC actives, LCID principale, 5QI, priorité, HOL, taille TB et débit moyen (`nr-mac-scheduler-ue-info-ai.h:73-83`). La méthode actuelle choisit une LC principale (`nr-mac-scheduler-ue-info-ai.cc:39-110`); l’environnement n’en sérialise que RNTI, priorité, HOL et débit (`nr-mac-scheduler-ai-ns3-gym-env.cc:78-94`).
- `ComputeActiveUe()` calcule `totBuffer` en sommant `GetTotalSizeOfLCPlusOverheads()` de chaque LC (`nr-mac-scheduler-ns3.cc:1430-1472`). Cette taille inclut les octets des files LC plus estimations RLC/MAC (`nr-mac-scheduler-lcg.cc:155-171`); elle n’est pas strictement un compte d’octets applicatifs utiles.
- Par LC, le scheduler conserve taille de file de transmission, retransmission, STATUS, HOL de transmission en ms, budget de délai, PER, type de ressource, 5QI, priorité et GBR DL (`nr-mac-scheduler-lcg.h:64-78`). Le nombre de LC actives est accessible. Le débit moyen/potentiel se trouvent dans `NrMacSchedulerUeInfoQos` (`nr-mac-scheduler-ue-info-qos.h:319-324`). Le potentiel est défini pour une ressource assignable (symbole ou RBG) et n’est pertinent que s’il est recalculé au même instant pour chaque UE.
- `UpdateDlAiMetric()` calcule l’EWMA scheduler en Mbit/s à partir de TB size et durée de slot (`nr-mac-scheduler-ue-info-ai.cc:15-26`); ce n’est pas un compteur de bytes délivrés avec succès. `LastAvgTPutWeight` est un coefficient de l’EWMA, initialisé à 99 (`nr-mac-scheduler-tdma-qos.cc:35-41,65-76`; stockage par défaut `tdma-qos.h:186-188`), pas une durée en ms. L’exemple le fixe à 1000 (`gsoc-nr-rl-based-sched.cc:299-302`).
- Le constructeur `NrMacSchedulerUeInfoAi` initialise le slot period, mais pas `m_selectedDl` ni `m_selectedLcResTypeDl` (`nr-mac-scheduler-ue-info-ai.h:39-47,265-272`). La récompense existante lit ces champs (`nr-mac-scheduler-ue-info-ai.cc:166-198`). Leur initialisation explicite reste obligatoire avant tout calcul. Le reward agrégé existant n’est pas réutilisable tel quel (`nr-mac-scheduler-tdma-ai.cc:193-217`).

### 1.5 Mesure de goodput réellement disponible

Le scénario installe des `UdpServer` chez les UE et des `UdpClient` chez l’hôte distant (`gsoc-nr-rl-based-sched.cc:452-462,531-589`). `UdpServer` expose la trace `RxWithAddresses` (`src/applications/model/udp-server.cc:48-51`) et déclenche cette trace à la réception avant de retirer `SeqTsHeader` (`:133-150`). Il expose aussi `GetReceived()`, mais seulement un nombre de paquets (`udp-server.cc:86-89`; déclaration `udp-server.h:51-67`). Ce sont des sources plus proches du goodput que la taille TB scheduler.

Le `FlowMonitor` est installé, mais `CheckForLostPackets()` et `GetFlowStats()` ne sont appelés qu’après `Simulator::Run()` (`gsoc-nr-rl-based-sched.cc:601-625`). Le code actuel ne calcule donc pas un débit FlowMonitor par fenêtre pendant les décisions. Proposition : compter les bytes payload reçus dans le callback `RxWithAddresses`, en copiant le paquet et en retirant `SeqTsHeader` dans la copie; conserver un compteur par flow, puis sommer par UE. Garder FlowMonitor comme mesure d’évaluation post-run et contrôle croisé, pas comme une source déjà disponible au reward.

## 2. Contrat Python ↔ C++ proposé

### 2.1 Observation fixe

**Space** : `Box(low=0.0, high=1.0, shape=(5,7), dtype=float32)`.

Les cinq rangées proviennent d’un registre RNTI persistant créé à la configuration de l’UE, ordonné une fois par RNTI croissant. Le registre complet doit être accessible au point de décision : aujourd’hui `m_ueMap` est privé (`nr-mac-scheduler-ns3.h:1070-1140`). Ajouter un hook/accès contrôlé au registre complet lors de l’enregistrement/libération, ou fournir une vue complète triée au hook DL. Ne pas reconstruire les rangées depuis `ActiveUeMap`. Les UE inactifs conservent leur rangée; le RNTI n’est pas une variable continue de la matrice. L’identité `row → RNTI` est envoyée dans `info` et conservée pour l’épisode.

| Colonne | Nom | Calcul à chaque frontière de fenêtre | Source vérifiée / règle |
|---:|---|---|---|
| 0 | `eligible` | 1 si l’UE a une file DL en attente **et** peut accepter une nouvelle transmission HARQ à cette frontière; sinon 0 | Conditions de `ComputeActiveUe()` (`nr-mac-scheduler-ns3.cc:1430-1474`). Un UE avec backlog mais aucun HARQ libre peut garder `queue_norm>0` avec masque 0. |
| 1 | `queue_norm` | `clip(log(1+Q/Qref)/log(1+Qcap/Qref),0,1)` | `Q` est la demande courante agrégée par LC, en octets, calculée comme `GetTotalSizeOfLCPlusOverheads()`; `Qcap` et `Qref` doivent être mesurés/fixés dans la configuration, sans utiliser les résultats du jeu de test. Unité brute vérifiée par `UePtrAndBufferReq.second` (`nr-mac-scheduler-ns3.h:388-394`). |
| 2 | `hol_pdb_norm` | maximum des LC DL en file de `clip((HOL_ms/PDB_ms)/rhoCap,0,1)` | HOL est ms (`nr-mac-scheduler-lcg.h:67`), budget `Time` (`:73`), créé depuis le 5QI (`nr-mac-scheduler-lcg.cc:16-26`). Si une LC en file a `PDB<=0`, refuser la configuration ou marquer invalide dans `info`; jamais de division par zéro. `rhoCap` est fixé sur entraînement/validation. |
| 3 | `priority_norm` | priorité la plus urgente des LC DL en file : `pEff=(p==0 ? 100 : min(p,100))`, puis `(100-pEff)/99` | Le code non-GBR substitue 100 à la priorité nulle lors du tri (`nr-mac-scheduler-ue-info-ai.cc:87-96`). Si aucune LC en file, 0 et masque 0. |
| 4 | `avg_rate_norm` | `clip(avgTputDl/Rref,0,1)` | EWMA `m_avgTputDl` en Mbit/s (`nr-mac-scheduler-ue-info-ai.cc:23-25`; champ `nr-mac-scheduler-ue-info-qos.h:319-324`). `Rref>0` est fixé et gelé avant l’évaluation finale. Documenter qu’il s’agit du débit scheduler TB. |
| 5 | `potential_rate_norm` | `clip(potentialTputDl/Pref,0,1)` | Champ `nr-mac-scheduler-ue-info-qos.h:322-323`; le calcul actuel est effectué par `BeforeDlSched()` avec une ressource assignable avant la boucle TDMA (`nr-mac-scheduler-tdma.cc:140-143`; doc `nr-mac-scheduler-tdma-qos.h:164-173`). Au point de décision par slot, recalculer pour tous les UE éligibles avec la même hypothèse d’un symbole DL; UE non éligible reçoit 0. Si ce recalcul uniforme n’est pas implémenté, substituer une métrique vérifiée plutôt qu’un potentiel périmé. |
| 6 | `active_lc_norm` | `min(nActiveLc/Lref,1)` | Compte des LC DL contenant des octets transmis/retransmis/STATUS; le nombre existe dans `UeObservation.numLcs`, mais calculer sans appeler `front()` sur une liste vide. `Lref` est figé dans la configuration. |

**Règles d’inactivité.** `eligible=0` pour les rangées sans candidat de nouvelle transmission. HOL, priorité, potentiel et nombre de LC sans valeur courante sont à zéro. `avg_rate_norm` peut garder l’EWMA historique pour informer le retour après silence (choix recommandé), car `m_avgTputDl` est une métrique persistante. Toute valeur est finie, bornée `[0,1]` et validée avant sérialisation.

**Cycle de vie du RNTI.** Enregistrement à `DoCschedUeConfigReq()` (`nr-mac-scheduler-ns3.cc:592-646`); à libération (`:656-684`), la rangée devient tombstone `eligible=0`, sans décaler les autres rangées. Si un RNTI est réutilisé, l’épisode doit soit interdire cette réutilisation, soit associer une génération/slot explicite. Pour le premier scénario : exactement cinq RNTI distincts et aucune release pendant l’épisode; le nombre `ueNum` seul ne prouve pas cette propriété.

### 2.2 Action de parts de service

**Space** : `Box(low=0.0, high=1.0, shape=(5,), dtype=float32)`, parts cibles globales sur les cinq rangées : `p_i≥0`, `Σp_i=1` à une tolérance d’arrondi explicite.

L’action n’est pas forcée à zéro pour un UE inactif. C++ projette les parts sur l’ensemble de candidats (E_j) à chaque occasion de ressource :

$$
p_{i,j}^{E}=p_i/\sum_{k\in E_j}p_k,\quad i\in E_j.
$$

Les rangées hors (E_j) ne reçoivent ni cible ni service sur cette occasion. Si (E_j\ne\varnothing) mais la somme des parts actives vaut zéro (action valide globalement concentrée sur des UE inactifs), utiliser une distribution uniforme sur (E_j) et noter `share_fallback=true` dans `info`. Valider côté Python et C++ : type float Box, shape `(5,)`, valeurs finies dans `[0,1]`, somme proche de 1. La map d’application doit être indexée par `uint16_t RNTI`, jamais par la clé `uint8_t` actuelle.

`ExecuteActions()` effectue un cast sans vérifier son résultat, copie les données sans contrôler shape/longueur/borne, boucle `m_numUes` et indexe `m_observation` (`nr-mac-scheduler-ai-ns3-gym-env.cc:111-125`). OpenGym appelle le callback mais ignore son booléen de retour (`contrib/opengym/model/opengym_interface.cc:281-285,378-387`). Donc `return false` seul ne signale pas l’erreur à Python. Le nouvel environnement garde la dernière action valide et expose `action_valid=false`/raison dans l’info suivante si l’action est rejetée; ne jamais mettre à jour partiellement le registre.

### 2.3 `done` et `info`

- Le scheduler AI répond actuellement `false` pour `GetIsGameOverDl()` (`nr-mac-scheduler-tdma-ai.cc:181-185`). Le terminal de simulation vient d’OpenGym : `OpenGymInterface::IsGameOver()` retourne callback OU `m_simEnd` (`opengym_interface.cc:296-316`). L’exemple appelle `myGymEnv->NotifySimulationEnd()` après `Simulator::Run()` (`gsoc-nr-rl-based-sched.cc:703-709`).
- Conserver cette terminaison. À l’instant final, calculer et renvoyer le reward de la fenêtre partielle restante, puis `done=true`; aucune action terminale n’est appliquée. C++ marque `m_simEnd`, envoie l’état terminal puis retourne après la réponse (`opengym_interface.cc:256-285,297-303`).
- `extraInfo` est un `string` dans le proto et l’exemple AI le laisse vide (`nr-mac-scheduler-tdma-ai.cc:241-251`; `nr-mac-scheduler-ai-ns3-gym-env.cc:104-108,128-143`). `ns3env.py` renvoie ce champ brut comme `info` (ou `{}` s’il est vide), sans analyse JSON (`contrib/opengym/model/ns3gym/ns3gym/ns3env.py:179-204,421-431`). Spécification minimale : sérialiser un objet JSON UTF-8 dans `extraInfo`; le client de test le parse en dict. Cela évite de modifier le protocole ou réécrire ns3-gym.
- Champs d’info requis : rangée→RNTI, slot début/fin, action validée, mask actif/éligible, parts demandées et renormalisées, service réel/symbole équivalent par UE, raison de fallback, débit goodput par UE/flow, compte de QoS échantillons/violations, invalidités métriques, et flags `no_offered_load`/`terminal_partial`.

## 3. Horloge de décision et ordre temporel

**Décision proposée : une action aux frontières des fenêtres de cinq slots NR.** À numérologie 0, un slot fait 1 ms selon `m_slotPeriod=0.001/2^numerology` (`nr-mac-scheduler-ue-info-ai.h:39-46`), donc cinq slots correspondent à 5 ms. Pour le code, la frontière vient de `SfnSf::Normalize()` (`sfnsf.cc:98-105`), pas d’un compteur de callbacks symbole. Un latch sur l’encodage du slot garantit au plus une décision par slot si plusieurs appels internes surviennent. Si un type de slot ne déclenche pas la voie DL dans une configuration, compter le temps à partir d’un événement slot MAC; ne pas déduire « cinq appels DL = cinq slots » sans tracer le `SfnSf`.

Le point à ajouter est dans la voie par slot `NrMacSchedulerNs3::ScheduleDl()` après création de l’état du slot et `ComputeActiveUe()`, mais avant `DoScheduleDl()` (`nr-mac-scheduler-ns3.cc:1957-2018`). Ce hook doit être appelé même quand le map des UE actifs est vide; contrairement à la notification actuelle dans la boucle TDMA (`nr-mac-scheduler-tdma.cc:145-150`), il n’est pas conditionné à l’allocation d’un nouveau symbole. Le scheduler de base peut fournir le registre RNTI complet au hook car il possède `m_ueMap`; le type et accès actuels sont dans `nr-mac-scheduler-ns3.h:1070-1140`.

| Temps / évènement | État attendu |
|---|---|
| Slot frontière (k), avant action | Finaliser la fenêtre précédente: payload reçu, snapshots QoS, compteur DCI nouvelle transmission, offre trafic. Calculer `reward_{k-1}`; première fenêtre `reward=0`. Construire `obs_k` sur cinq rangées stables. |
| Échange Gym | C++ appelle `Notify()` une fois; OpenGym transmet obs/reward/done et bloque en `recv()` jusqu’à l’action (REQ C++ `opengym_interface.cc:256-285`; REP Python `ns3env.py:179-234`). |
| Après validation action | Enregistrer `p_k`, effacer compteurs et déficits fenêtre précédente. L’action prend effet pour les opportunités nouvelle donnée de ce slot après ressources réservées au contrôle/UL/HARQ. |
| Dans le slot | C++ applique le déficit à chaque ressource DL nouvelle donnée, sans aller-retour Python. Les DCI HARQ ne sont pas reclassées par cette politique. |
| Jusqu’à (k+5) | Garder `p_k`; compter nouvelles données, DCI succès, réceptions applicatives et QoS. |
| Frontière (k+5) | Renvoyer `obs_{k+5}`, `reward_k` mesurant uniquement la fenêtre où `p_k` était appliqué, et attendre `p_{k+5}`. |
| Fin de simulation | Fermer la fenêtre partielle, calculer reward résiduel, transmettre `done=true`, n’appliquer aucune action terminale. |

L’interaction est synchrone à la frontière de fenêtre, mais l’allocation interne entre frontières reste dans ns-3. Le temps simulé n’avance pas pendant l’attente Python. Le simulateur n’attend pas une action par symbole.

## 4. Algorithme C++ de déficit

### 4.1 État par UE et fenêtre

Conserver `targetShare p_i`, déficit `D_i` en symboles équivalents, `targetService_i` (diagnostic somme des parts renormalisées × occasions), `actualService_i` (somme des symboles de DCI nouvelle transmission), et les flags backlog/candidat HARQ/buffer satisfait/libéré. À l’ouverture d’une fenêtre : `D_i=0`, `targetService_i=0`, `actualService_i=0` pour les cinq UE. Pas de dette reportée entre fenêtres; cela rend l’action de chaque fenêtre interprétable. Si les tests démontrent qu’un reset crée un biais systématique, la dette reportée bornée devient une version ultérieure.

### 4.2 Sélection à chaque occasion symbole

1. Construire (E_j), UE backlogged, `harqV.CanInsert()`, et admissible aux critères buffer/TBS. Le contrôle de passage actuel est `GetTBS >= max(buffer,10*activeLC)` (`nr-mac-scheduler-tdma.cc:156-175`); il doit être respecté, pas contourné.
2. Si (E_j) est vide, ne pas distribuer de crédit de service. Si le symbole ne peut servir aucun UE à cause des conditions TBS/queue, le laisser inutilisé; ne pas créer de dette artificielle.
3. Projeter `p_i` sur (E_j). Pour chaque candidat, créditer (D_i←D_i+p^E_{i,j}) et incrémenter `targetService_i` de (p^E_{i,j}).
4. Choisir l’UE admissible de (E_j) dont (D_i) est maximal; attribuer le symbole dans la boucle TDMA et soustraire 1 de son déficit provisoire. Égalité : tie-break déterministe par RNTI croissant, non par ordre d’insertion/hash.
5. À la fin de la fabrication DCI, confirmer le service seulement pour les DCI nouvelle transmission non nulles. Réconcilier état provisoire avec DCI finales. Allocation échouée ne débite pas le UE; symbole réaffecté lors de `reap` débite son récepteur final et non le donneur initial. Tester ceci spécifiquement car les callbacks succès actuels rapportent les deux côtés du transfert (`nr-mac-scheduler-tdma.cc:279-284`).

Pour le choix max-déficit dans la boucle, ne pas confondre part cible et score PPO : l’action est persistée cinq slots; le score de tri est un état C++ dérivé de (D_i). Ne pas demander une action Python dans le `while(resources>0)`.

**File vide/inactivité.** Une rangée inactive reste dans obs avec `eligible=0`. Un UE sans données ne reçoit aucune part exécutée, n’accumule pas de dette; sa dette est ramenée à zéro quand `Q_i=0`. Quand il redevient éligible au milieu de la fenêtre, sa part globale `p_i` est incluse et renormalisée avec les autres candidats à la prochaine occasion. Un UE backlogged mais sans HARQ libre conserve sa file, mais `eligible=0` pour cette occasion; il n’accumule pas de dette pendant le blocage HARQ. Si tous les UE sont inactifs, l’échange fixe peut encore avoir lieu au boundary; action conservée, aucun service crédité, reward de trafic nul si aucune source n’a offert de données, déficits à zéro.

**Fin de fenêtre et saturation.** Déficits et agrégats de service de la fenêtre sont effacés seulement après calcul/émission du reward. Compteurs de goodput côté application snapshotés puis remplacés par zéro. Cumuls absolus de diagnostic conservés séparément mais jamais utilisés par erreur dans le reward suivant.

### 4.3 Où enregistrer le service final

Ne pas utiliser `AssignedDlResources()`/`NotAssignedDlResources()` comme compteurs de service : ils sont invoqués à chaque passage symbole et pendant `reap`, où la sémantique du callback ne correspond pas au détenteur final (`nr-mac-scheduler-tdma-ai.cc:97-115`; `nr-mac-scheduler-tdma.cc:204-218,279-284`). Utiliser le point où `DoScheduleDlData()` obtient une DCI valide et l’ajoute à `slotAlloc` (`nr-mac-scheduler-ns3.cc:1551-1553,1624-1658`), limité aux DCI nouvelle transmission. Ajouter `dci->m_numSym` au service final du RNTI. Remonter le résultat à l’allocateur B pour réconcilier le déficit provisoire.

Les octets `dci->m_tbSize` ou `AssignBytesToDlLC()` (`:1600-1605`) sont des indicateurs scheduler mais ne prouvent pas la réception. Le TB peut être retenté/perdu et inclut structures MAC/RLC; ce n’est pas le reward de goodput.

## 5. Reward et compteurs

### 5.1 Mesures et portée

À chaque fenêtre Δ :

- (B_{i,l}) : octets payload uniques reçus à l’application par UE (i), flow (l), durant la fenêtre. Implémenter par `UdpServer::RxWithAddresses`; la trace contient un paquet avant le retrait du `SeqTsHeader` (`src/applications/model/udp-server.cc:48-51,133-150`). Dans le callback du scénario, copier le paquet, retirer `SeqTsHeader` dans la copie, prendre sa taille payload, puis incrémenter le compteur du flow/UE. Ne pas réutiliser `UdpServer::GetReceived()` pour les bytes : il ne compte que les paquets (`udp-server.cc:86-89`).
- (O_{i,l}) : octets offerts/émis par le client pour déterminer les UE/flows ayant une demande dans la fenêtre. L’exemple connaît clients et ports (`gsoc-nr-rl-based-sched.cc:448-450,471-527,531-589`), mais le compteur Tx par fenêtre doit être ajouté/vérifié. UE sans offre ne doit pas être pénalisé comme affamé.
- (R_i = 8\sum_l B_{i,l}/\Delta), bit/s de goodput payload reçu. (R_{ref}>0) est calibré sur entraînement/validation, pas sur test. Δ est le temps réellement écoulé; fin anticipée = durée partielle réelle.
- Pour LC DL en file et PDB valide, échantillonner à chaque frontière de slot ρ=`HOL_ms/PDB_ms`; compter `max(0,ρ−1)^2`. PDB vient du 5QI (`nr-mac-scheduler-lcg.cc:16-26`), HOL vient de l’état scheduler/BSR. Si aucun échantillon actif, `V_delay=0`; `PDB<=0` est une invalidité de configuration, jamais un dénominateur accepté.
- Pour chaque flow GBR actif et offert, mesurer (R_{i,l}/g_{i,l}) avec débit garanti (g_{i,l}>0). L’exemple configure un flow DC-GBR avec `gbrDl=5e6` bps (`gsoc-nr-rl-based-sched.cc:517-527`). La correspondance flow→UE/GBR doit venir des apps/règles configurées; ne pas supposer qu’une observation de LC principale représente toutes les LC. Si cette correspondance n’est pas construite, reporter la pénalité GBR plutôt que l’estimer à partir du débit total UE.
- (J) : Jain fairness sur les UE ayant (O_i>0) : ((\sum_iR_i)^2/(N_{off}\sum_iR_i^2)). Aucun UE avec offre => `no_offered_load=true`, reward neutre 0 et (J) non défini. Si offre positive mais tous (R_i=0), poser `J=0`. Un seul UE ayant offert et reçu donne `J=1`.

### 5.2 Fonction de récompense proposée

$$
r_t = \log\!\left(1+\frac{\sum_{i\in off} R_i}{R_{ref}}\right)
       - \lambda_D V_{D,t}
       - \lambda_G V_{G,t}
       - \lambda_F\max(0,J_{min}-J_t)^2
$$

avec :

$$
V_{D,t}=\operatorname{mean}_{(i,l,s)\in\mathcal{A}_t}
       [\max(0, HOL_{i,l,s}/PDB_{i,l}-1)^2],\quad
V_{G,t}=\operatorname{mean}_{(i,l)\in\mathcal{G}_t}
       [\max(0,1-R_{i,l}/g_{i,l})^2].
$$

(ℐ_t) contient les échantillons LC en file avec PDB positif ; (ᵊ_t) contient les flows GBR avec offre positive et `g>0`. Ensemble vide => moyenne 0. `J_min` est l’exigence d’équité retenue. `R_ref`, `J_min` et seuils QoS sont des décisions scientifiques à enregistrer avant l’évaluation.

Ne pas choisir λ au jugé. Traiter les pénalités comme contraintes (maximum delay-violation rate, minimum GBR satisfaction, minimum Jain) et calibrer les multiplicateurs sur l’ensemble d’entraînement/validation par mise à jour duale ou recherche monotone jusqu’au respect des seuils. Les geler avant test et rapporter l’ablation sans chaque pénalité. `reward`, toutes ses composantes et tous les dénominateurs sont contrôlés par `isfinite`; invalidité entraîne un reward neutre explicitement signalé ou une assertion de test, jamais NaN/Inf silencieux.

**Initialisation/terminaison.** Première observation : `reward=0`, pas de fenêtre antérieure. À un boundary normal, reward mesure exclusivement l’action de la fenêtre précédente; reset des compteurs après capture. Au stop, calculer une fenêtre terminale partielle avant `done=true`. Une fenêtre sans offre réseau ne pénalise pas la politique. Une fenêtre offerte mais sans réception donne débit zéro et violations correspondantes si files/QoS actives.

**Métriques d’évaluation seulement.** Débit FlowMonitor par flow, délai moyen, jitter, pertes et throughput agrégé post-simulation sont des mesures de rapport/validation (actuellement calculées après `Run()`, `gsoc-nr-rl-based-sched.cc:621-693`). Le reward en ligne s’appuie sur bytes applicatifs reçus et compteurs QoS fenêtrés. TB bytes, MCS/CQI, symboles demandés/attribués restent des métriques d’explication du scheduler, pas du goodput.

## 6. Fichiers et fonctions à modifier

| Fichier | Responsabilité actuelle vérifiée | Changement d’architecture B | Dépendances | Risques à gérer |
|---|---|---|---|---|
| `contrib/nr/model/nr-mac-scheduler-ns3.h` | Déclare `ActiveUeMap`, `UePtrAndBufferReq`; `m_ueMap` privé (`:388-398,1070-1140`) | Ajouter un hook DL au boundary avec `SfnSf`, vue stable de tous les UE et candidats actifs; exposer/maintenir la liste RNTI. Prévoir registre à la configuration/libération. | `DoCschedUeConfigReq/ReleaseReq`, `ScheduleDl`, TDMA-AI | API de base touchant tous les schedulers; hook no-op par défaut, ne pas changer RR/PF/MR. |
| `contrib/nr/model/nr-mac-scheduler-ns3.cc` | Inscrit/libère UE; construit active map; réserve HARQ puis appelle nouvelles données; produit DCI (`:592-684,1423-1476,1957-2018,2562-2668,1510-1677`) | Appeler le hook une fois par frontière `SfnSf` même sans active map; donner registre complet; compter DCI nouvelles transmissions après validation; transmettre résultat service au déficit. | `nr-gnb-mac.cc:617-684`; `SfnSf::Normalize`; chemins TBS/HARQ | Hook à la mauvaise place produit reward/obs après action; double appel; DCI annulée ou HARQ comptée par erreur. |
| `contrib/nr/model/nr-mac-scheduler-tdma.cc/.h` | Callback par symbole, une allocation full-band TDMA, tri et reap (`:103-218,221-314,326-363`) | Remplacer le callback intra-symboles par consommation de l’action cachée; choisir candidat par plus grand déficit; produire comptage provisoire et réconcilier après reap. Ajouter tie-break RNTI. | Action cible du scheduler AI, comptabilisation DCI dans base NR | Le reap/TBS peut modifier le gagnant; état provisoire annulable; ne pas impacter TDMA non-AI. |
| `contrib/nr/model/nr-mac-scheduler-tdma-ai.h/.cc` | Active AI par callback; poids `Weights`; comparer poids; observation/reward par vecteur actif (`:22-54,75-115,137-165,193-287`) | Garder `targetShare`/déficit par RNTI; recevoir hook slot; construire observation registre fixe; appliquer le choix par déficit; supprimer `GetUeRewardsDl()` pour le reward fenêtré. | Base hook, UE info AI, env Gym | Ne pas laisser poids historiques influencer l’ordre; suivre releases et map uint16. |
| `contrib/nr/model/nr-mac-scheduler-ue-info-ai.h/.cc` | Infos AI et LC principale, métriques par symbole, reward historique (`:39-47,73-83,154-198,265-272`) | Initialiser tous membres bool/enum; construire métriques agrégées tolérantes à LC vide; retirer clé RNTI uint8; exposer helpers queue/QoS/potentiel avec validation. | LCG/BSR, obs `(5,7)`, reward window | Agrégats UE masquent une LC; éviter calcul non défini et champs périmés. |
| `contrib/nr/model/nr-mac-scheduler-ai-ns3-gym-env.h/.cc` | Box `(m_numUes,4)` et action `(m_numUes,)`; sérialise lignes présentes et indexe `m_observation[i]` (`:46-69,78-145`) | Box `(5,7)` et `(5,)`; recevoir snapshot registre fixe; action Box validée et mappée RNTI uint16; conserver action précédente si invalide; transmettre reward fenêtre/done/info JSON. | Base slot hook, action shares, Flow Rx accumulator | OpenGym ignore le bool ExecuteActions; rendre le rejet visible par info; gérer terminal partiel. |
| `contrib/nr/examples/gsoc-nr-rl-based-sched/gsoc-nr-rl-based-sched.cc` | Configure scenario/apps, Gym, FlowMonitor post-run et terminal (`:90-130,215-218,281-303,452-589,601-625,703-709`) | Configurer 5 UE; construire map flow/address→slot/RNTI et GBR/PDB; connecter Rx trace payload, Tx/offered counters; fournir l’accumulateur reward à env; fixer fenêtre et terminal partial. | UdpServer RxWithAddresses; Gym env; attaches UE | Applications créées avant RNTI effectif; conserver mapping index UE puis joindre au registre; éviter double-compte payload. |
| `src/applications/model/udp-server.cc/.h` | Expose trace RX avant retrait du header et compte packets (`:48-51,86-89,133-150`) | Aucun changement requis si l’exemple connecte la trace; callback du scénario retire `SeqTsHeader` sur copie et compte bytes. | Scénario exemple | trace compte le paquet pré-strip; oublier header gonfle le goodput. |
| `contrib/opengym/model/opengym_interface.cc` et `contrib/opengym/model/ns3gym/ns3gym/ns3env.py` | REQ/REP bloquant; envoie obs/reward/done; wrapper rend info brute (`opengym_interface.cc:214-285,296-316`; `ns3env.py:179-234,421-431`) | Aucune modification protocolaire; info JSON string parsée par client applicatif. | C++ Gym env | OpenGym ignore le bool ExecuteActions; échange synchrone bloque ns-3 pendant attente Python. |
| `contrib/nr/test/nr-test-scheduler-ai.cc` | Test AI enregistré conditionnellement avec OpenGym (`contrib/nr/CMakeLists.txt:25-50`) | Ajouter tests d’identité, masque, action, déficit et commit DCI/reap; utiliser le fixture faux PHY/SAP. | CMake NR existant | Tests unitaires sans socket ns3-gym et sans simulation longue. |
| `contrib/nr/CMakeLists.txt` | Regroupe sources AI/OpenGym et test AI (`:25-50,471-473`) | Aucun changement si tests ajoutés au fichier test existant et helpers dans sources listées; sinon déclarer les nouveaux fichiers. | Configuration OpenGym existante | Garder les sources conditionnelles à OpenGym. |
| Nouveau Python test, par ex. `contrib/nr/examples/gsoc-nr-rl-based-sched/test_architecture_b_contract.py` | Aucun test de contrat B trouvé dans l’arborescence inspectée | Tests purs pour action/normalisation/info JSON/shape, sans simulation. | Venv existant `ns3gym` | Ne pas initialiser une simulation dans les tests purs. |

Pas besoin de modifier les autres schedulers. Aucun changement de Protobuf ni CMake OpenGym n’est requis pour les shapes Box, le champ `info` string ou l’échange Gym existant.

## 7. Stratégie de tests progressive

1. **Tests unitaires C++ de calcul de déficit (aucun ns-3-Gym).** Injecter actions et masques artificiels; contrôler projection, sélection max-déficit, service, reset et entrées invalides. Cas: parts `(1,0,0,0,0)`, parts égales, p mass sur UE inactifs, candidat unique, masque vide, backlog nul, TBS satisfait, HARQ indisponible. Critères : aucune division par zéro; somme de cible = occasions effectivement données aux candidats; pas de service/dette pour mask 0.
2. **Tests C++ de réconciliation finale.** Injecter allocation provisoire puis DCI final: DCI normal, échec `CreateDlDci`, symbole déplacé par reap, symbole HARQ-only. Critères : seul le RNTI dans le DCI nouvelle transmission reçoit du service; les retransmissions ne modifient pas `actualService`; service total égal à la somme des `m_numSym` DCI nouvelles transmissions.
3. **Contrat obs/actions Python sans simulation.** Assert `obs.dtype=float32`, `obs.shape==(5,7)`, `observation_space.contains(obs)`, valeurs finies/bornées; `action.dtype=float32`, shape `(5,)`, Box contains, valeurs finies, somme=1. Parse info JSON et assert mapping de cinq RNTI distincts.
4. **Identité stable.** Injecter les mêmes cinq RNTI en ordre actif différent, avec poids différents et ties; observer plusieurs fenêtres. Critère : chaque RNTI occupe toujours son même index; action[i] met à jour ce RNTI; inclure RNTI >255 pour détecter troncature/collision.
5. **Masque.** Vecteurs de cinq masques tous actifs, un UE vide, UE backlogged mais HARQ indisponible, tous vides, RNTI libéré. Rangées fixes et valeurs finies restent vraies; si aucun actif, aucune allocation et info `no_eligible_ue=true`.
6. **Déficit/parts.** Sur capacité déterministe, parts égales donnent parts réalisées à erreur de quantification au plus une unité pour UE saturés/éligibles; action concentrée donne service au UE ciblé tant que buffer/TBS le permet; UE inactif n’accumule pas; fenêtre suivante repart avec déficit zéro. Comparer les parts attendues conditionnellement aux masques successifs (E_j), pas à `p_i` lorsque l’UE est inéligible.
7. **Reward/action et fenêtre.** Faux provider Rx produit B_i par fenêtre connue; vérifier reward au boundary `k+5` correspond exactement à action `p_k`; premier reward=0; flow silencieux exclu par Tx/offered=0; offre positive mais rx nul -> débit zéro et violations QoS; reward fini; fenêtre terminale partielle incluse une fois.
8. **Test ZeroMQ Python isolé.** Réutiliser ns3-gym actuel; valider une obs complète, une action valide, nouvelle obs/reward/info, fin done. Vérifier une interaction par boundary de cinq slots et aucune par symbole. Ce n’est pas une expérience PPO.
9. **Test scénario ns-3 cinq UE.** Smoke court TDMA-AI, numérologie 0, flux DL démarrant/arrêtant à instants connus, période avec UE inactifs, et cas d’offre nulle. Acceptance : cinq rangées et mapping constant à chaque boundary; obs/action conforms; service DCI concorde avec counters; reward delta Rx exact; pas de NaN/Inf; done terminal propre. Comparer bytes reçus avec FlowMonitor post-run en documentant les en-têtes.
10. **Non-régression schedulers.** Suites existantes TDMA-RR/PF/MR avant/après; allocations identiques quand la stratégie B n’est pas active. Ne pas modifier leurs implémentations.

Le dépôt contient `nr-test-scheduler-ai.cc` qui utilise un faux PHY/SAP (`contrib/nr/test/nr-test-scheduler-ai.cc:44-71`) et est ajouté au test NR si OpenGym activé (`contrib/nr/CMakeLists.txt:25-50`). Aucun `test_ns3env_box_serialization.py` ni test contractuel B n’a été trouvé dans l’arborescence inspectée de `ns3-try`; confirmer son autre emplacement ou créer un test Python ciblé.

## 8. Étapes indépendantes et critères d’acceptation

### Étape 0 — Geler paramètres expérimentaux

Déclarer `Qref/Qcap`, `Rref/Pref`, `rhoCap/Lref`, `Jmin`, seuils QoS/multiplicateurs, numérologie 0, fenêtre 5 slots et critères d’offre. **Acceptation :** source documentée, valeurs séparées entraînement/validation/test, identiques entre comparaisons.

### Étape 1 — Helper pur de parts et déficit

Ajouter un petit helper C++ indépendant du transport Gym : action array de cinq parts, masque, déficit, sélection unitaire et API de commit/réconciliation de service final. Test unitaire d’abord dans le test AI déjà enregistré. **Acceptation :** tests déterministes sections 7.1/7.2 passent; helper sans callback Gym/Python; aucun comportement changé pour scheduler non-AI.

### Étape 2 — Registre RNTI et observation stable

Ajouter/enregistrer les cinq UE à `DoCschedUeConfigReq`, transmettre registre complet au hook slot, garder rangées stables après libération. Corriger la clé d’action à `uint16_t`. Rendre observation sûre avec zéro LC, construire les sept colonnes section 2.1. **Acceptation :** test identité RNTI non consécutive/>255, mapping constant pendant cinq UE, exactement cinq rangées même avec zéro candidat, aucun `front()` vide.

### Étape 3 — Box Gym et validation du contrat

Modifier `NrMacSchedulerAiNs3GymEnv` pour `(5,7)` et `(5,)`, validation type/shape/bornes/somme, rangement par RNTI, info JSON. À erreur, garder action précédente complète et marquer diagnostic; pas de map partielle. **Acceptation :** tests Python et unitaires shape; round-trip OpenGym d’action valide; valeur invalide détectée.

### Étape 4 — Horloge décisionnelle

Ajouter hook slot dans `ScheduleDl` avec latch `SfnSf::Normalize()`, frontière de cinq slots, exécution même sans active map. Enlever le `Notify()` du `while` par symbole AI; sélection interne reste à chaque symbole mais localement. **Acceptation :** trace de test montre notification par fenêtre et `SfnSf` espacés de cinq; au plus un callback par slot; aucune interaction aux symboles intermédiaires.

### Étape 5 — Brancher déficit à TDMA et DCI finale

Remplacer comparator poids par score dérivé du déficit. Garder contrôles buffer/TBS et règle HARQ. Introduire état provisoire pour chaque tour; valider/commettre après production DCI finale, restaurer sur échec et rapprocher reap. **Acceptation :** tests service exact; action uniforme/concentrée donnent parts mesurées distinctes; aucune variation scheduler non-AI; HARQ exclu du service cible.

### Étape 6 — Goodput, QoS et reward terminal

Dans l’exemple, relier `RxWithAddresses` des `UdpServer` aux compteurs payload flow/UE; ajouter compteurs Tx/offered, snapshot QoS à chaque slot, provider de reward au Gym env. Calculer reward par formule et fenêtre terminale partielle. **Acceptation :** tests sur valeurs connues; paquet envoyé mais non reçu n’ajoute pas goodput; plusieurs flows sommés pour débit UE, GBR évalué par flow; dénominateurs validés; résultat fini.

### Étape 7 — Test d’intégration Python ↔ ns-3, sans PPO

Test ZeroMQ court avec cinq UE et action déterministe, puis cas silencieux et UE qui devient actif. **Acceptation :** obs `(5,7)` float32, action `(5,)` float32, row→RNTI stable, reward de l’action précédente, info parsable, done vrai, code retour 0. Aucun entraînement/expérience scientifique.

### Étape 8 — Comparaison contrôlée avant PPO

Comparer parts constantes/fixes aux baselines RR/PF/Max Rate et meilleure configuration fixe, mêmes canaux/traffic/seed; analyser Jain, pire UE, QoS et coût. **Acceptation :** quantité commandée par `p_i` est mesurable dans service/Dci et distinguable du simple tri avant chantier PPO.

## 9. Risques majeurs

1. **Registre RNTI inaccessible au callback actuel.** Gym ne voit qu’`activeUe`; `m_ueMap` est privé. Le hook complet et le cycle register/release sont nécessaires, pas une simple correction de forme Python.
2. **Comptage via callbacks incorrect.** Reap peut appeler le callback succès du donneur comme du receveur; compte après DCI finale seulement.
3. **Synchronisation/position du hook.** Une notification dans `AssignRBGTDMA` rate fenêtres sans données et reste une décision symbole. Position hook slot et latch SfnSf à tester.
4. **HARQ/TBS réduisent budget de service.** Les parts n’agissent que sur nouvelles données restantes; faire porter les retransmissions dans les parts crée double compte et prétend contrôler une ressource réservée séparément.
5. **Goodput applicatif pas branché.** Trace RX existe mais l’exemple utilise FlowMonitor seulement après Run. Il faut instrumentation application→env.
6. **QoS multi-LC agrégée.** Un seul HOL/priorité par UE masque un flow; reward GBR par flow, observation agrégée au pire cas.
7. **Normalisation/saturation.** Qcap, Qref, Rref, Pref, rhoCap, Lref fixés sans fuite test; clipping peut masquer les extrêmes, compter les clips dans info.
8. **OpenGym ignore le bool ExecuteActions.** Le rejet doit être visible dans l’état suivant ou arrêter explicitement; `return false` seul ne suffit pas.
9. **Agent synchrone bloque le simulateur.** Cinq slots réduit les exchanges, mais le temps Python/IPC suspend ns-3; tracer le temps mural d’attente.
10. **`info` est string.** Sans parse JSON côté agent, il ne devient pas un dict. Le protocole ns3-gym n’a pas à être changé.

## 10. Points à valider avant implémentation

- Confirmer que `DoSlotDlIndication()` du scénario est appelé une fois pour chaque numéro `SfnSf` pertinent, y compris slots sans données; sinon la cadence se base sur un timer slot MAC, pas sur le compte des appels DL.
- Fixer les références de normalisation et vérifier PDB/priorités réels des flows cinq UE.
- Décider si débit moyen historique est conservé dans les rangées inactives (recommandé) et comment les RNTI libérés sont représentés si le scénario évolue.
- Confirmer que SeqTsHeader retiré sur copie donne le payload mesuré voulu, puis rapprocher RX avec FlowMonitor post-run; déterminer Tx/offered trace pour exclure absence de demande.
- Fixer `Jmin`, seuils delay/GBR, méthode de multiplicateurs et règle pour fenêtre avec un seul flow offert.
- Fixer tolérance de somme action et comportement d’action invalide (dernière action valide + info diagnostic recommandé).
- Vérifier recalcul de `potentialTputDl` pour l’ensemble des cinq UE; sinon remplacer la feature, ne pas transmettre une valeur périmée.
- Confirmer que symbole pleine bande reste une unité valable avec les configurations de bande/notching; figer bande et numérologie du premier scénario.

## 11. Première étape clairement délimitée

La première modification, une fois autorisée, devrait être **uniquement l’helper C++ pur de déficit et ses tests unitaires**, sans connecter OpenGym, sans changer l’observation, sans déplacer callback slot, sans toucher reward ou PPO. Contrat de cet helper : recevoir cinq parts valides et un masque candidat; renormaliser sur les candidats; donner le prochain RNTI par plus grand déficit avec tie-break RNTI; accepter un vecteur de service final pour réconciliation; vider tous les déficits au début de fenêtre. Acceptance limitée : scénarios déterministes des sections 7.1 et 7.2 passent et aucune source scheduler/interface Python ne change. Cela fournit un composant vérifiable avant de brancher le chemin d’évènements.

**Ordre recommandé :** helper/tests → registre RNTI/observation → Box/actions → horloge cinq slots → sélection et comptage DCI → reward Rx/QoS/done → smoke ns-3/Python → validation contre baselines. Aucun PPO avant acceptation des étapes de contrat et de service.
