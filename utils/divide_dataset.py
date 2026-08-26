from os import listdir
from os.path import exists, isfile, join
import shutil

import numpy as np
from sklearn.model_selection import train_test_split


dataset_path = "../dataset"
cameras = [f for f in listdir(dataset_path) if isfile(join(dataset_path, f))]

classes = [c.split("_")[0] for c in cameras]

X = cameras
y = classes

# First split train vs temp (val+test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Then split temp into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(np.bincount(y_train))
print(np.bincount(y_val))
print(np.bincount(y_test))

for f in X_train:
    shutil.copyfile(f"{dataset_path}/{f}", f"{dataset_path}/stratified/train/{f}")
for f in X_val:
    shutil.copyfile(f"{dataset_path}/{f}", f"{dataset_path}/stratified/val/{f}")
for f in X_test:
    shutil.copyfile(f"{dataset_path}/{f}", f"{dataset_path}/stratified/test/{f}")

test = 10