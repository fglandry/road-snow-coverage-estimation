import cv2
import json
import numpy as np
import math
import matplotlib.pyplot as plt

from skimage.filters import threshold_otsu


# Variables globales
INPUT_PATH = "dataset" # Dossier où se trouvent les images
DOSSIER_RESULTS_INTER = "resultats_intermediaires"   # Dossier où sauvegarder le fichier de sortie
OUTPUT_FILE = f"{DOSSIER_RESULTS_INTER}/vecteurs_caracteristiques_vision.csv" # Fichier en sortie contenant les vecteurs de caractéristiques
UTILISER_ARGUMENTS = False # Le nom de la caméra à traiter sera obtenu d'un fichier .json externe
AFFICHER_IMAGES = True

# Activation de différentes techniques de vision classique
CALCULER_LBP = True
CALCULER_GLCM = False
CALCULER_FOURIER = True
CALCULER_HISTO_LAB = False

# Enregistrement des régions d'intérêt sur le disque
SAUVER_SUR_LE_DISQUE = False
OUTPUT_FOLDER = "ROI"

def remove_header(img_originale):

    header = 65
    img1 = img_originale[header:img_originale.shape[0], 0:img_originale.shape[1]]
    if AFFICHER_IMAGES:
        # to_display = cv2.cvtColor(img1,cv2.COLOR_BGR2RGB)
        # plt.imshow(to_display)
        cv2.imwrite("output.png", img1)

    return img1

def compute_otsu_thresholding(img1):
    
    def filter_image(image, mask):
        r = image[:,:,0] * mask
        g = image[:,:,1] * mask
        b = image[:,:,2] * mask
        return np.dstack([r,g,b])

    img = img1.copy()
    img_gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    thresh = threshold_otsu(img_gray)
    img_otsu  = img_gray < thresh
    filtered = filter_image(img, img_otsu)

    if AFFICHER_IMAGES:
        #plt.imshow(img_otsu, cmap='gray')
        plt.imsave("output.png", img_otsu, cmap="gray")

    return filtered, img_gray

def threshold_with_gray_level_histogram(img_gray):
    mask = cv2.inRange(img_gray, 100, 140)
    result_masquage_couleur = cv2.bitwise_and(img_gray, img_gray, mask=mask) 
    result_masquage_couleur = result_masquage_couleur != 0 

    if AFFICHER_IMAGES:
        #plt.imshow(result_masquage_couleur, cmap='gray')
        plt.imsave("output.png", result_masquage_couleur, cmap="gray")

    return result_masquage_couleur



def extract_polygon():
    test = 10

def run_color_thresholding(img):
    filtered, img_gray = compute_otsu_thresholding(img)
    result_masquage_couleur = threshold_with_gray_level_histogram(img)
    return result_masquage_couleur

def run(camera, use_arguments=False):
    # Exemple utilisé dans ce notebook, normalement le nom de la caméra
    # est lu d'un fichier .json externe
    # camera = "0_cam_604012-0-0--1_1642867313.jpeg"

    if use_arguments:
        with open("arguments.json", "r") as f:
            arguments = json.load(f)
            camera = arguments["filename"]

    classe = camera.split("_")[0]
    path = f"{INPUT_PATH}/{camera}"
    img_originale = cv2.imread(path)

    img_no_header = remove_header(img_originale)
    
    #img = run_color_thresholding(img_no_header)
    extract_polygon(img_no_header)


