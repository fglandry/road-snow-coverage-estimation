import PySimpleGUI as sg
import os
from PIL import ImageTk, Image

DATASET_PATH = "D:/Dropbox/_Universite/_Maitrise/Hiver2022/INFO4304/Projet/Dataset"
EVENTS_LIST = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "NA", "Skip"]

def start_GUI(list_of_files):

    def display_image(file_pointer):
        filename = list_of_files[file_pointer]
        print("Displaying: ", filename)
        photo = ImageTk.PhotoImage(Image.open(f"{DATASET_PATH}/{filename}").resize((720, 480), Image.ANTIALIAS))
        window["-IMAGE-"].update(data=photo, size=(720, 480))
    
    def update_file_name(file_pointer, classification):
        filename = list_of_files[file_pointer]
        print("Updating: ", filename)
        new_filename = classification + "_" + filename
        os.rename(f"{DATASET_PATH}/{filename}", f"{DATASET_PATH}/Classified_3/{new_filename}")

        file_pointer = file_pointer + 1
        if file_pointer > len(list_of_files):
            raise Exception("No more image to tag")
        return file_pointer

    file_pointer = 0
    layout = [[sg.Text("Hello from PySimpleGUI")], [sg.Button("OK")]]

    image_viewer_column = [
        [sg.Text("Image Tagger")],
        [sg.Text(size=(40, 1), key="-TOUT-")],
        [sg.Button("Start", size=(5,1)), sg.Button("0", size=(5,1)), sg.Button("1", size=(5,1)), sg.Button("2", size=(5,1)), sg.Button("3", size=(5,1)), sg.Button("4", size=(5,1)), \
            sg.Button("5", size=(5,1)), sg.Button("6", size=(5,1)), sg.Button("7", size=(5,1)), sg.Button("8", size=(5,1)), \
                 sg.Button("9", size=(5,1)), sg.Button("10", size=(5,1)), sg.Button("NA", size=(5,1)), sg.Button("Skip", size=(5,1))],
        [sg.Image(key="-IMAGE-", size=(720, 480))],
    ]

    # ----- Full layout -----
    layout = [
        [
            sg.Column(image_viewer_column)
        ]
    ]

    # Create the window
    window = sg.Window("Image Viewer", layout)

    # Create an event loop
    while True:
        event, values = window.read()
        if event == sg.WIN_CLOSED:
            break
        elif event == "Start":
            display_image(file_pointer) 
        elif event in EVENTS_LIST:  # A file was chosen from the listbox
            try:
                print("File pointer before: ", file_pointer)
                file_pointer = update_file_name(file_pointer, event)
                display_image(file_pointer)
                print("File pointer after: ", file_pointer)

            except Exception as e:
                print(f"An exception happened when running the GUI: {str(e)}")

    window.close()

def get_files():
    pass

if __name__ == "__main__":
    list_of_files = os.listdir(DATASET_PATH)
    start_GUI(list_of_files)

        
