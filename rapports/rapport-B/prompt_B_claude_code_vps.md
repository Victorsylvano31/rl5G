# Prompt pour Claude Code sur le VPS : scénario B « QoS réelle »

## 1. Installation et lancement sur le VPS (à faire une seule fois par Sylva)

Connecte-toi au VPS depuis ton ordinateur, avec ton mot de passe :

```bash
ssh rl5g-vps
```

Sur le VPS, installe Claude Code (utilisateur `sylva`, jamais root) :

```bash
curl -fsSL https://claude.ai/install.sh | bash
# Ouvre un nouveau shell, puis :
claude --version
```

Enregistre le prompt ci-dessous (section 2) dans un fichier sur le VPS :

```bash
mkdir -p ~/rl5g-project/rapport_B
nano ~/rl5g-project/rapport_B/PROMPT_B.md   # colle toute la section 2, puis Ctrl+O, Entrée, Ctrl+X
```

Lance Claude Code dans une session tmux détachée, pour qu'il continue quand tu fermes ton ordinateur :

```bash
tmux new -s claudeB
cd ~/rl5g-project
claude
```

- **Première fois** : Claude Code affiche un lien de connexion. Ouvre-le sur ton téléphone ou ton ordinateur, connecte-toi à ton compte Claude, puis colle le code obtenu dans le terminal.
- **Mode de permission** : dans Claude Code, appuie sur `Shift+Tab` jusqu'au mode *auto*. Ce mode le laisse travailler sans te demander d'accord à chaque commande. Si le mode *auto* n'existe pas sur ton compte, relance avec `claude --dangerously-skip-permissions`. Ce mode n'a aucune limite : ne l'utilise qu'avec l'utilisateur `sylva`, jamais avec root, et une fois la sauvegarde de l'étape 0 faite.
- Tape ensuite dans Claude Code : `Lis ~/rl5g-project/rapport_B/PROMPT_B.md et exécute-le entièrement.`
- Détache-toi avec `Ctrl+B` puis `D`. Tu peux maintenant fermer ton ordinateur.
- Pour revenir voir où il en est : `ssh rl5g-vps`, puis `tmux attach -t claudeB`. Tu peux aussi lire `~/rl5g-project/rapport_B/JOURNAL.md`.

---

## 2. LE PROMPT (copier tout ce qui suit dans PROMPT_B.md)

Tu travailles seul, sans supervision, sur un VPS Linux (utilisateur `sylva`), pour un mémoire de Master 2 en français : « Optimisation des ressources radio par apprentissage par renforcement profond (PPO) dans les réseaux 5G ». Personne ne répondra à tes questions pendant des heures. Tu dois donc décider seul en suivant les règles ci-dessous. Quand une règle te dit de t'arrêter, arrête-toi et documente.

### 2.1 Règles absolues (ne jamais enfreindre)

1. **Ne jamais modifier, compiler ni lancer quoi que ce soit dans `~/rl5g-project/ns3`.** C'est l'original intact. On travaille uniquement dans `~/rl5g-project/ns3-opt`.
2. Jamais `sudo`, jamais root. Aucun `rm -rf`. Ne supprime aucun fichier de résultats, de logs ou de modèles existant. Pour remplacer un fichier, crée une nouvelle version avec un nouveau nom.
3. Avant de modifier un fichier C++ ou Python existant, copie-le dans `~/rl5g-project/backups/2026-12-09_B/` en gardant son chemin relatif.
4. Toute nouvelle fonctionnalité C++ s'ajoute comme **nouvel attribut ns-3**, avec une valeur par défaut qui garde **exactement** l'ancien comportement. Les anciens résultats doivent rester reproductibles sans changer leur commande.
5. Chaque script Python modifié devient une **copie avec un nouveau nom**. Les originaux restent intacts. Exemples : `train_ppo_binary_bc.py` → `train_ppo_B.py`, et `ns3_gymnasium_wrapper.py` → `ns3_gymnasium_wrapper_B.py`.
6. Tous les entraînements et toutes les simulations longues tournent dans des **sessions tmux détachées** avec un nom clair. Ne tue jamais une session tmux que tu n'as pas créée, en particulier `ppo1`, `ppo3` et `claudeB`.
7. **N'invente jamais aucun chiffre.** Chaque chiffre du rapport doit venir d'un fichier que tu cites.
8. Terminologie du mémoire : l'ordonnanceur de référence s'appelle « ordonnanceur QoS natif (TdmaQos) ». Ne l'appelle **jamais** « PF ». « PF » ne désigne que le vrai `NrMacSchedulerTdmaPF`, à nommer « ordonnanceur à équité proportionnelle (TdmaPF) ».
9. Tiens un journal à jour dans `~/rl5g-project/rapport_B/JOURNAL.md`. Pour chaque étape, note l'heure, ce que tu fais, la commande exacte, le résultat chiffré et le chemin des fichiers. Écris dans le journal **avant** de lancer une commande longue, puis à nouveau après.

### 2.2 Contexte déjà établi (vérifié, ne pas refaire)

- **Code** : ns-3 avec 5G-LENA (module NR) et ns3-gym, dans `~/rl5g-project/ns3-opt`. L'ordonnanceur IA se trouve dans `contrib/nr/model/nr-mac-scheduler-tdma-ai.cc`, `nr-mac-scheduler-ue-info-ai.*` et `nr-mac-scheduler-ai-ns3-gym-env.cc`. Le côté Python est dans `~/rl5g-project/ns3-opt/python/`, avec `ns3_gymnasium_wrapper.py`, `train_ppo_*.py` et `evaluate_binary.py`.
- **Scénario actuel** : 5 UE, trafic saturé, 24,224 Mbit/s par flux. Deux UE ont 2 flux, avec la priorité 25 (5QI 87, DC-GBR). Les trois autres ont 1 flux, avec la priorité 68. Une décision est prise tous les 5 slots (attribut `DlDecisionPeriod`).
- **Observation** : Box(0,1,(5,4)). Pour chaque UE : RNTI/5, priorité/100, délai en tête de file/10000 et débit moyen/60 (`ns3_gymnasium_wrapper.py:78`, `train_ppo_saturation.py:28`).
- **Action** : bornée à [-1,1], multipliée par `ACTION_SCALE` = 2,3, puis passée dans un softmax pour donner le poids IA. Le tri utilise « poids IA × poids QoS » (`ns3_gymnasium_wrapper.py:87-88`).
- **Récompense actuelle** (`nr-mac-scheduler-tdma-ai.cc:263-279`, patch opt-C-windowed-reward) : log1p(débit total / 10 Mbit/s) − 1,0 × max(0 ; 0,7 − Jain), où l'indice de Jain est calculé sur la seule fenêtre de 5 slots.
- **Mécanisme identifié** : l'ordonnanceur TDMA (`nr-mac-scheduler-tdma.cc:145-205`) donne chaque symbole entier à l'UE en tête du tri. Si deux UE de même rôle ont des poids différents, un seul prend toute la fenêtre. L'indice de Jain tombe alors à 0,2 et la récompense à environ 1,2997.
- Le **délai en tête de file** (`m_rlcTransmissionQueueHolDelay`) et le **budget de délai** du flux (`m_delayBudget`) sont déjà disponibles dans `nr-mac-scheduler-ue-info-qos.h:170-175`.
- **Résultats déjà obtenus** (ne pas refaire), en récompense moyenne sur les 10 affectations :
  - « priority » 1,7426 ; « equal » 1,4652 ; « fixed » 1,3760 ;
  - PPO seul, affectation aléatoire (5001 à 8003) : environ 1,465, il converge vers « equal » ;
  - imitation de « priority » puis PPO (8004) : 1,742651.
  - Débits avec « priority » : environ 9,4 Mbit/s par UE à 1 flux et 11,1 par UE à 2 flux. Délai DC-GBR de « priority » : 3703,7 ms (le pire).
- **Hyperparamètres PPO** utilisés jusqu'ici : ceux de SB3 par défaut (lr 3e-4, gamma 0,99, gae_lambda 0,95, ent_coef 0, 10 époques, réseau 64×64), avec `n_steps` 2000 et `batch_size` 100. Pour 8004 : gamma 0 et lr 1e-4. Script : `python/train_ppo_binary_bc.py`.
- **Vitesse mesurée** : environ 75 minutes pour 100 000 pas, évaluations comprises.

### 2.3 Objectif de B

Construire un scénario « QoS réelle » où **aucune règle simple n'est optimale**, puis montrer si PPO, après une imitation de la meilleure référence, trouve un **meilleur compromis débit / délai / équité** que les ordonnanceurs standard. Les références sont TdmaQos, TdmaPF, « priority » et « equal ». Un résultat négatif bien mesuré est acceptable. Un résultat gonflé ne l'est pas.

### 2.4 Étapes (dans cet ordre)

#### Étape 0 : sauvegarde (obligatoire avant toute chose)
- Copie `ns3-opt/results/`, `logs/` et `ns3-opt/python/` vers `~/rl5g-project/backups/2026-12-09_B/` avec `cp -a` ou `rsync -a`.
- Note la taille dans le journal.

#### Étape 1 : graines de confirmation 8005 et 8006 (à lancer tout de suite, en arrière-plan)
- Rejoue exactement le réglage de 8004 : `train_ppo_binary_bc.py`, gamma 0, lr 1e-4, 100k pas, n_steps 2000, batch 100. Seules la graine et le nom des sorties changent (`ppo_binary_bc_g0_5ue_seed8005_*` et `..._seed8006_*`).
- Lance-les **l'une après l'autre** dans une seule session tmux `bin_bc2`, chacune suivie de son évaluation finale sur les 10 affectations (`evaluate_binary.py`). Utilise des ports libres : vérifie avec `ss -ltnp` avant de lancer.
- Ne les attends pas : passe à l'étape 2 pendant qu'elles tournent. Pour ne pas fausser leurs mesures, **ne lance aucune autre simulation longue en parallèle**. La lecture de code et la compilation sont autorisées.
- Quand elles sont terminées, note dans le journal la moyenne et l'écart-type sur 8004, 8005 et 8006 : récompense, favours, Jain, débits par UE à 1 flux et à 2 flux, délai DC-GBR.

#### Étape 2 : conception (lecture seule)
Lis le code, puis écris `~/rl5g-project/rapport_B/DESIGN_B.md` avec :
1. **La récompense B**, ajoutée comme attribut `RewardMode`, où 0 correspond à l'ancien comportement par défaut. Proposition :
   `r = log1p(D/10) − w_J × max(0 ; 0,7 − J_long) − w_D × V`
   - D : débit total de la fenêtre, en Mbit/s.
   - J_long : indice de Jain calculé sur une **fenêtre glissante longue**. Ajoute un attribut `FairnessWindowSlots`, par défaut 5 (ancien comportement), et 200 pour B.
   - V : part des flux dont le délai en tête de file dépasse leur budget de délai (`m_delayBudget`), ou retard moyen normalisé par ce budget, borné à 1.
   - w_J et w_D sont des attributs, à 1,0 par défaut pour B. Justifie ces choix dans DESIGN_B.md.
2. **Le scénario B** (nouveau script, copie de l'actuel, l'original reste intact) :
   - UE à des **distances différentes** de la gNB, pour avoir des qualités radio hétérogènes : par exemple 20, 60, 120, 200 et 300 m, à ajuster pour que tous restent connectés.
   - **Trafic non saturé et variable** : ON/OFF ou Poisson, avec une charge totale d'environ 70 à 90 % de la capacité mesurée.
   - Des flux à **délai critique** avec un budget atteignable : DC-GBR 5QI 82 à 87, ou GBR 5QI 1 à 4, à faible débit (≤ 2 Mbit/s par flux), plus des flux de données best-effort à fort débit.
   - L'affectation aléatoire des rôles d'un épisode à l'autre est conservée.
3. **L'observation B** : vérifie si les 4 champs suffisent. Sinon, ajoute dans une copie du wrapper et via un attribut C++ : la qualité radio (CQI ou MCS normalisé), le budget de délai normalisé et l'occupation du buffer. Garde la normalisation dans [0,1].
4. **Les fichiers exacts à modifier**, avec les numéros de ligne, et une estimation du temps de compilation.

#### Étape 3 : implémentation et compilation
- Sauvegarde, puis modifie uniquement `ns3-opt`, avec les attributs et leurs valeurs par défaut.
- Compile avec `./ns3 build` (ou la commande déjà utilisée dans ce dossier, à retrouver dans les logs ou l'historique). En cas d'erreur, diagnostique et corrige. Au bout de 3 échecs du même type, arrête-toi et documente.
- **Test de non-régression obligatoire** : rejoue la politique « equal » et la politique « priority » dans l'**ancien** scénario, avec les attributs par défaut, sur l'affectation 1-2. Tu dois retrouver 1,465227 et 1,742604 à 1e-4 près. Sinon, tu as cassé quelque chose : corrige avant d'aller plus loin.

#### Étape 4 : mesure des références dans le scénario B (POINT DE DÉCISION)
- Pour chaque référence (TdmaQos, TdmaPF, « priority », « equal »), lance au moins 3 graines de simulation sur au moins 3 affectations, avec la même durée d'épisode que l'entraînement.
- Mesure : la récompense B, le débit total, le débit par UE, l'indice de Jain sur l'épisode, la part de flux en dépassement de budget, et le délai moyen et au 95e percentile des flux à délai critique.
- Écris le tableau dans `rapport_B/REFERENCES_B.md`.
- **Décision automatique** :
  - Si une référence domine nettement les autres sur **tous** les critères, le scénario est trop simple. Ajuste le scénario une seule fois (charge, distances, budgets), documente pourquoi, puis remesure.
  - Si, après cet ajustement, une règle simple domine encore, **arrête B** : écris la conclusion dans le rapport et passe à l'étape 7.
  - Sinon, retiens comme « professeur » pour l'imitation la référence qui a la meilleure récompense B.

#### Étape 5 : test court d'apprentissage
- Écris `train_ppo_B.py`, une copie de `train_ppo_binary_bc.py` adaptée.
  - **Action** : garde l'action « fort / faible » par UE (MultiBinary) si le professeur est une règle sur les poids. Sinon, utilise une action continue bornée. Justifie ce choix dans DESIGN_B.md.
  - **Imitation** : imite le professeur. Si c'est TdmaQos ou TdmaPF, qui n'ont pas de poids IA, imite « priority » ou « equal » selon celui qui obtient la meilleure récompense B, et dis-le clairement.
  - **PPO** : gamma 0,5 (il y a maintenant un effet de file d'attente, donc on ne met plus gamma à 0), lr 1e-4, n_steps 2000, batch 100, ent_coef 0,01.
- Lance une graine sur 50 000 pas, dans la session tmux `B_test`.
- **Critères** : pas de NaN, l'évaluation à 0 pas est égale à celle du professeur, et la récompense ne s'effondre pas. Si un critère échoue, diagnostique, corrige une fois, puis relance. Au second échec, arrête-toi et documente.

#### Étape 6 : entraînement complet
- Lance 3 graines (9001, 9002, 9003) de 300 000 pas, en parallèle si le VPS a au moins 6 cœurs libres (vérifie avec `nproc` et `uptime`), sinon l'une après l'autre. Chaque graine tourne dans sa propre session tmux (`B9001`, etc.) et est suivie d'une évaluation finale sur les mêmes graines et affectations que l'étape 4.
- Surveille toutes les 30 minutes (sans boucle active : utilise `sleep 1800` entre deux lectures de log) : pas atteints, récompense d'entraînement, entropie et évaluations intermédiaires. Note-les dans le journal.
- **Critère de succès, fixé à l'avance** : PPO bat le professeur en récompense B **et** sur au moins un critère QoS (dépassements de budget ou délai au 95e percentile), sans perdre plus de 2 % de débit total. Ce critère doit tenir en moyenne sur les 3 graines, avec un écart supérieur à l'écart-type.

#### Étape 7 : rapport final
Écris `~/rl5g-project/rapport_B/RAPPORT_FINAL_B.md`, en français, avec :
1. Les graines 8004, 8005 et 8006 (moyenne ± écart-type) face à « equal » et « priority ».
2. Le scénario B, la récompense B et l'observation B : ce qui a changé, avec les fichiers et les attributs.
3. Le tableau des références dans B.
4. Les résultats de PPO dans B (moyenne ± écart-type), par UE et par critère, avec les débits par UE comme dans les tableaux précédents.
5. Une conclusion honnête : ce que PPO apporte, ce qui vient de l'imitation, et les limites.
6. La liste de tous les fichiers produits, et les figures matplotlib en PNG dans `rapport_B/figures/` : courbes d'entraînement, barres de débit par UE et distribution des délais.

### 2.5 Conditions d'arrêt générales
- Si l'espace disque libre tombe sous 5 Go, arrête-toi (`df -h ~`).
- Si une erreur se répète 3 fois, arrête-toi et documente.
- Si une action risque de toucher `~/rl5g-project/ns3` ou de supprimer des résultats, ne la fais pas.
- Dans tous les cas, finis par mettre à jour le journal et le rapport avec l'état exact et la prochaine étape conseillée.
