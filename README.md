# SMART-AGRICULTURE

Projet fil rouge — tableau de bord agriculture de précision (Streamlit, notebook, ML).

## Objectifs

- Créer la base de données  
- Charger les fichiers météo et drying  
- Exposer une API  
- Préparer le ML  

## Dépôt

- **Clone :** [https://github.com/mogue123/SMART-AGRICULTURE.git](https://github.com/mogue123/SMART-AGRICULTURE.git)  
- **Branche `dev` (GitHub) :** [https://github.com/mogue123/SMART-AGRICULTURE/tree/dev](https://github.com/mogue123/SMART-AGRICULTURE/tree/dev)  

---

## Cloner le projet et se placer sur `dev`

1. Installer [Git pour Windows](https://git-scm.com/download/win) (une fois par machine).

2. Ouvrir **Git Bash** ou **PowerShell**, aller dans le dossier où vous voulez le projet (adapter le chemin) :

   ```bash
   cd "C:/Users/VOTRE_NOM/Documents/Projects"
   ```

3. Cloner le dépôt :

   ```bash
   git clone https://github.com/mogue123/SMART-AGRICULTURE.git
   ```

4. Entrer dans le dossier du projet :

   ```bash
   cd SMART-AGRICULTURE
   ```

5. Mettre à jour les références distantes et passer sur `dev` :

   ```bash
   git fetch origin
   git checkout dev
   ```

   (équivalent : `git switch dev`)

6. Vérifier la branche active :

   ```bash
   git status
   ```

   → doit afficher `On branch dev`.

### Variante — cloner directement sur `dev`

```bash
cd "C:/Users/VOTRE_NOM/Documents/Projects"
git clone -b dev https://github.com/mogue123/SMART-AGRICULTURE.git
cd SMART-AGRICULTURE
git status
```

### Récapitulatif des commandes (clone puis `dev`)

```bash
cd "C:/Users/VOTRE_NOM/Documents/Projects"
git clone https://github.com/mogue123/SMART-AGRICULTURE.git
cd SMART-AGRICULTURE
git fetch origin
git checkout dev
git status
```

---

## Lancer l’application Streamlit

Dans le dossier du projet, avec Python 3 :

```bash
pip install -r requirements.txt
streamlit run smartagri_front.py
```

*(Sur Windows, le projet fournit aussi `run_smartagri_front.bat` si vous utilisez l’environnement prévu par l’équipe.)*
