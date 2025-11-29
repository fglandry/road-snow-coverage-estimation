Projet INFO4304 - Vision par ordinateur
François-Guillaume Landry
Le 13 avril 2022

INSTRUCTIONS SUR COMMENT UTILISER LE CODE

Le code contient trois notebooks Jupyter. Chaque notebook contient des explications
au sujet des fichiers en entrée qui sont nécessaires et des fichiers qui sont créés
en sortie.

Un exemple d'ensemble de données de quelques images a été ajouté dans le dossier 'Dataset' pour
montrer le format attendu des fichiers d'images.

Les notebooks doivent être exécutés dans l'ordre suivant :

1. segmentation_caracteristiques.ipynb 
	- Segmentation, extraction d'un vecteur de caractéristiques en utilisant des techniques de vision 
	  classiques et extraction des ROIs
	
	Ce notebook doit être exécuté en premier pour créer le dataset contenant les régions 
	d'intérêt extraites sur les images.
	
	Le notebook applique les techniques de vision classiques sur une image à la fois. Pour automatiser
	le processus pour toutes les images du dataset, le script 'driver.py' peut être utilisé.
	
	La matrice de caractéristiques extraites est enregistrée dans le fichier 
	resultats_intermediaires/vecteurs_caracteristiques_vision.csv

2. CNN_ResNet50.ipynb 
	- Entraînement d'un réseau convolutif ResNet50
	
	Ce notebook est fait pour fonctionner sur Google Colab. Les images utilisées doivent se trouver
	dans drive/MyDrive/Dataset (images complètes) et dans drive/MyDrive/Dataset/ROI (régions d'intérêt
	extraites). Le dataset d'images et les régions d'intérêt extraites avec le notebook 1 doivent être 
    téléversées sur Google Colab.
	
3. entrainement_SVM.ipynb 
	- Entraînement d'un SVM en utilisant des caractéristiques de vision classiques
	
	Les résultats finaux des prédictions sont déposés dans le fichier resulats_finaux/resultats_finaux_test.csv

Un annexe a été ajouté au code source qui contient le code qui a été utilisé pour construire la base de données en
utilisant l'API du gouvernement de l'Ontario permettant d'accéder aux images de caméras sur le bord des autoroutes.