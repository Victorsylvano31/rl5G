# PROMPT C : PPO résiduel par-dessus TdmaPF (scénario B)

À exécuter **seulement après** avoir terminé l'étape 7 du prompt B (rapport final B écrit). Toutes les règles absolues de la section 2.1 du prompt B restent valables : jamais `~/rl5g-project/ns3`, ni `sudo`, ni `rm -rf`, sauvegarde avant toute modification, nouveaux attributs avec l'ancien comportement par défaut, nouveaux noms de fichiers, tmux détaché, aucun chiffre inventé, terminologie TdmaQos / TdmaPF. Continue le même journal `~/rl5g-project/rapport-B/JOURNAL.md`, dans une nouvelle section « C ».

## Pourquoi

Dans B, PPO a imité « priority » (1,3721) puis s'est dégradé (environ 1,34) avec gamma 0,5 et ent_coef 0,01. La meilleure référence est TdmaPF (1,4114 ± 0,0211, avec 7,6 % hors budget et un p95 DC-GBR de 5,27 ms). Le PPO résiduel part **exactement** de TdmaPF et n'apprend qu'une correction bornée.

## Principe

Score de tri de l'UE i = métrique PF_i × exp(s × a_i), où a_i ∈ [-1, 1] est l'action de PPO et s l'échelle de correction (par défaut ln 2 ≈ 0,693, donc un facteur entre ×0,5 et ×2). Quand a = 0, on obtient exactement TdmaPF.

## Étapes

### C1. Vérification (lecture seule)
- Dans `ns3-opt`, vérifie ce que fait `DlSortMode = 2` dans l'ordonnanceur IA : est-ce que le poids IA **multiplie la métrique PF** ? Cite les lignes.
- Fais le test : action constante a = 0 (soit un poids IA identique pour tous) en `DlSortMode = 2`, dans le scénario B, sur les mêmes 9 épisodes que REFERENCES_B.md. Tu dois retrouver la récompense B de TdmaPF (1,4114 ± 0,02). Si ce n'est pas le cas, explique l'écart avant d'aller plus loin.

### C2. Implémentation minimale
- Si le poids IA multiplie déjà la métrique PF en `DlSortMode = 2`, **rien à modifier en C++** : passe directement à C3.
- Sinon, ajoute un mode (nouvel attribut, ancien comportement par défaut) dans lequel le score vaut métrique PF × poids IA. Sauvegarde le code, compile, puis refais le test de non-régression de l'ancien scénario (1,465227 et 1,742610) et le test C1.
- Crée `python/train_ppo_C.py`, une copie de `train_ppo_B.py` :
  - action continue Box(-1, 1, (5,)), poids IA = exp(s × a) avec s = ln 2. **Pas de softmax.** Si le C++ normalise les poids, vérifie que a = 0 donne bien la même métrique pour tous ;
  - **initialisation** : moyenne de la politique à 0 (couche de sortie initialisée à zéro) et log_std_init = -1,5, soit une std d'environ 0,22. Pas d'imitation nécessaire ;
  - **régularisation vers TdmaPF** : ajoute à la récompense une pénalité −β × moyenne(a_i²), avec β = 0,05. Note-le dans le rapport ;
  - **PPO** : gamma 0,3, gae_lambda 0,9, ent_coef 0, lr 1e-4, n_steps 2000, batch 100, n_epochs 10, clip_range 0,1, réseau 64×64. Justifie gamma 0,3 : le délai crée une dépendance sur quelques décisions ;
  - l'observation B reste inchangée.

### C3. Test court
- Une graine (9101), 30 000 pas, dans la session tmux `C_test`. L'évaluation à 0 pas doit donner la récompense de TdmaPF à ±0,02. Pas de NaN.
- Si l'évaluation baisse de plus de 0,03 sous TdmaPF à 30k, divise lr par 3 et β × 2, puis relance une fois. Au second échec, arrête-toi et documente.

### C4. Entraînement complet
- 3 graines (9101, 9102, 9103) de 300 000 pas, en parallèle si au moins 6 cœurs sont libres, chacune dans sa propre session tmux (`C9101`…). Évalue toutes les 20k pas sur 3 épisodes. Évaluation finale sur les **mêmes 9 épisodes** que REFERENCES_B.md.
- Surveille toutes les 30 minutes avec `sleep 1800`. Note les mesures dans le journal.
- **Succès, fixé à l'avance** : la moyenne des 3 graines dépasse TdmaPF en récompense B d'un écart supérieur à l'écart-type de TdmaPF (> 1,4114 + 0,0211) **ou** réduit la part hors budget d'au moins 25 % (< 0,057) sans perdre plus de 2 % de débit total.

### C5. Comparaison optionnelle (seulement s'il reste du temps et que C4 est fini)
- Optimise par CMA-ES (paquet `cma`, à installer avec pip dans le venv existant, sans sudo) une règle à 3 paramètres : a_i = tanh(θ1 × retard_i/budget_i + θ2 × (1 − débit_i/débit_moyen) + θ3). Évalue-la sur les 9 épisodes. Cela permet de dire si PPO apporte plus qu'une optimisation directe.

### C6. Rapport
Écris `~/rl5g-project/rapport-B/RAPPORT_C.md`, avec :
- le tableau final face à TdmaPF, TdmaQos, priority, equal et PPO-B (moyenne ± écart-type sur les 9 épisodes) : récompense B, débit total, débit par UE, Jain, part hors budget, délai moyen et p95 des flux DC-GBR ;
- les courbes dans `rapport-B/figures/C_*.png` ;
- une conclusion honnête : PPO améliore-t-il TdmaPF, et sur quel critère ? Sinon, que peut-on en conclure ?
- la liste des fichiers produits.

Conditions d'arrêt : les mêmes que dans la section 2.5 du prompt B.
