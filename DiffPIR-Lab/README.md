# DiffPIR Interactive Lab

Interface locale en français pour VS Code. Python 3.10 recommandé. Les simulations fonctionnent sans modèle. La restauration appelle le code officiel dans un processus séparé.

## 1. Installation
Décompresser le ZIP, ouvrir ce dossier dans VS Code, puis ouvrir un terminal.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lab.txt
 git clone https://github.com/yuanzhi-zhu/DiffPIR.git
```
Linux/macOS : `python3.10 -m venv .venv` puis `source .venv/bin/activate`.
Dans VS Code, choisir l'interpréteur `.venv` via Python: Select Interpreter.

## 2. Interface pédagogique
```sh
python -m streamlit run app.py
```
Ouvrir http://localhost:8501. Les pages de théorie et simulation ne nécessitent pas PyTorch.

## 3. Moteur réel (NVIDIA, environnement historique)
Le dépôt utilise PyTorch 1.13/CUDA 11.7. Vérifier le pilote avec `nvidia-smi`. Installer les dépendances dans le même environnement :
```sh
python -m pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install opencv-python==4.7.0.72 hdf5storage==0.1.19 h5py==3.8.0 blobfile==2.0.1 matplotlib==3.6.3 scipy==1.10.0 lpips==0.1.4 tqdm
```
Cette sélection évite les trois distributions OpenCV concurrentes du requirements original. Elle n'a pas été validée par une installation réelle ici. Sur CPU, installer les roues CPU correspondantes; la compatibilité et les performances du dépôt sur CPU ne sont pas garanties. Si le dépôt importe motionblur, suivre son README pour installer https://github.com/LeviBorodenko/motionblur dans le dossier DiffPIR. Consulter les erreurs du journal pour les dépendances supplémentaires.

Télécharger les poids depuis https://github.com/yuanzhi-zhu/DiffPIR/blob/main/model_zoo/README.md et placer dans `DiffPIR/model_zoo/` sous les noms exacts `diffusion_ffhq_10m.pt` ou `256x256_diffusion_uncond.pt`. Ne charger que les poids de confiance des auteurs. LPIPS peut télécharger les poids VGG au premier lancement.

## 4. Première expérience
Relancer Streamlit, ouvrir Restauration réelle, importer une image propre (visage pour FFHQ), choisir deblur, 20 étapes, lambda=7, zeta=0.3, seed=42. Désactiver LPIPS pour le premier test si nécessaire. Lancer. Le dépôt produit lui-même l'observation dégradée; la sortie est réelle si le processus réussit. Les fichiers sont dans runs/lab_... et DiffPIR/results/. Le journal console.log permet de diagnostiquer les erreurs.

## 5. Optimisation
Choisir une variable, garder image, seed, modèle, tâche et autres paramètres constants. Exemple lambda 3,7,12; puis zeta 0,0.3,0.8; puis iter_num 20,50,100. Exporter le CSV. Le temps inclut le chargement du modèle. iter_num est un nombre demandé, pas un compteur mesuré de NFE. Le bruit nominal est divisé par 255 dans le dépôt; son dataset multiplie ensuite par 2 lors de la génération AWGN. Le rayon du flou pédagogique n'est pas le kernel réel. Le script réel fixe kernel_std selon blur_mode et utilise un facteur aléatoire pour le flou gaussien.

## 6. Code et modification contrôlée
app.py : interface et simulations. engine.py : préparation, configuration YAML, lancement, lecture des résultats. Le moteur génère DiffPIR/lab_runner.py à partir de main_ddpir.py sans modifier l'original. Il remplace uniquement les boucles de balayage internes par un appel test_rho(config), avec border adapté. Ainsi lambda et zeta sont les valeurs effectives, sans multiplicateurs cachés. Si le dépôt évolue, la génération peut échouer : vérifier le code avant adaptation. Les paramètres sont enregistrés pour chaque essai. Les images sont recadrées à 256×256. La restauration directe d'une image déjà dégradée n'est pas implémentée.

## 7. Présentation
Introduction → dégradation → diffusion → algorithme → hyperparamètres → code → restauration → optimisation → article. Préparer quelques essais réels avant la soutenance pour éviter l'attente GPU. Les chiffres publiés sont séparés des mesures locales.

## Validation
Syntaxe Python vérifiée. Pas de test d'inférence GPU ni de validation de l'installation complète dans cet environnement. Aucun poids inclus. Source : https://github.com/yuanzhi-zhu/DiffPIR ; article https://arxiv.org/abs/2305.08995.
