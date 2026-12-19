# Optimisation des ressources radio par apprentissage par 
# renforcement profond dans les réseaux 5G
Code et résultats du mémoire de Master 2 — Université de 
l'Itasy, décembre 2026. **Auteur :** VICTOR Sylvano 
**Encadreur :** Professeur RAZAFINDRAKOTO Nicolas Raft
## Résumé
Ce dépôt contient les scripts d'entraînement PPO, les 
résultats d'évaluation et les sources C++ modifiées du 
simulateur ns-3.49 / 5G-LENA v5.3. L'agent PPO apprend à 
régler les poids de l'ordonnanceur TDMA pour optimiser le 
débit et l'équité entre utilisateurs dans un réseau 5G 
NR.
## Structure
python/ Scripts Python (entraînement, évaluation, 
wrappers ns3-gym) scripts/ Scripts shell results/ 
Résultats CSV et courbes d’apprentissage results/plots/ 
Graphiques finaux results/B/ Résultats du scénario 
enrichi (B, C, D, CMA-ES) rapports/ Rapports techniques 
des essais sources/ Fichiers C++ modifiés de ns-3 env/ 
Versions des dépendances
## Prérequis
- ns-3.49 avec 5G-LENA v5.3 et ns3-gym - Python 3.12, 
PyTorch 2.15.0, Stable-Baselines3 2.9.2, Gymnasium 1.4.0
## Utilisation
```bash source ~/rl5g-project/venv-rl/bin/activate cd 
~/rl5g-project/ns3-opt ``` Évaluer les références : 
`python3 python/evaluate_randomized.py priority` 
Entraîner PPO (saturé) : `python3 
python/train_ppo_saturation.py --seed 3001` Imitation + 
PPO : `python3 python/train_ppo_binary_bc.py --seed 8004 
--gamma 0 --port 5555`
## Licence
MIT
READMEEOF
