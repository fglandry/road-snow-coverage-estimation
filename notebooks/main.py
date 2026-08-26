import json
from os import listdir
from os.path import exists, isfile, join
import pandas as pd
import subprocess

from notebook_segmentation_caracteristiques import run as run_segmentation

""" Ce script est utilisé pour rouler le notebook segmentation_caracteristiques.ipynb 
    automatiquement pour chaque image dans un dataset.
"""

CREATION_ROI = True # Utiliser le notebook segmentation_caracteristiques.ipynb pour créer les régions d'intérêt
TECHNIQUES_VISION_CLASSIQUES = False # Utiliser le notebook segmentation_caracteristiques.ipynb pour extraire les caractéristiques de vision classiques

def run_notebook(notebook_file, **arguments):
    """Pass arguments to a Jupyter notebook, run it and convert to html."""
    # Créer un fichier json d'arguments passés au notebook (incluant le nom de la caméra actuelle)
    with open('arguments.json', 'w') as fid:
        json.dump(arguments, fid)
    # Rouler le notebook
    subprocess.call([
        'jupyter',
        'nbconvert',
        '--execute',
        notebook_file,
        '--to',
        notebook_file,
        '--inplace'
    ])

if __name__ == "__main__":
    i = 0
    dataset_path = "dataset"
    roi_results_path = f"{dataset_path}/ROI_multiple"
    fichier_textures = f"{dataset_path}/resultats_intermediaires/vecteurs_caracteristiques_vision.csv"
    cameras = [f for f in listdir(dataset_path) if isfile(join(dataset_path, f))]
    
    # Ne pas refaire les données déjà traitées
    if CREATION_ROI:
        completed_cameras = [f.rsplit("_", 1)[0]+"."+f.rsplit(".", 1)[1] for f in listdir(roi_results_path) if isfile(join(roi_results_path, f))]
        #print(completed_cameras)
        cameras = list(set(cameras) - set(completed_cameras))
    if TECHNIQUES_VISION_CLASSIQUES:
        if exists(fichier_textures):
            stat_textures = pd.read_csv(fichier_textures)
            images_processed = stat_textures["camera"].unique().tolist()
            #print(images_processed)
            cameras = [c for c in cameras if c not in images_processed]
    
    # Rouler le notebook segmentation_caracteristiques.ipynb pour chaque caméra
    for cam in cameras:
        print(cam.rsplit("_", 1)[0])
        print(f"Traitement de la camera: {cam}")
        if cam.startswith("NA") or cam.startswith("Skip"):
            continue
        
        # run_notebook('SegmentationCV_Features.ipynb', filename=cam)
        cam = "0_cam_604012-0-0--1_1642867313.jpeg"
        run_segmentation(cam, use_arguments=False)

        test = 10