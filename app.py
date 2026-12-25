import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing import image
#VGG16-Acierta bastante en quemaduras de tercer y algunas de primer grado, casi nunca de segundo
#RestNet-Acierta varias en quemaduras de primer y segundo grado pero no mucho en tercer grado
#Efficientnet - No reconoce la mayoria - DESCARTADO
# Cargar el modelo VGG16 entrenado
modelo = load_model('best_modelRN50.h5')

# Clases (ajusta esto según tus clases reales)
clases = ['Primer grado', 'Segundo grado', 'Tercer grado']

# Crear ventana principal
ventana = tk.Tk()
ventana.title("Clasificación de quemaduras")
ventana.geometry("500x500")

# Etiqueta para mostrar imagen
panel = tk.Label(ventana)
panel.pack()

# Etiqueta para mostrar resultado
resultado_label = tk.Label(ventana, text="", font=("Arial", 16))
resultado_label.pack()

def cargar_imagen():
    ruta_imagen = filedialog.askopenfilename()
    if not ruta_imagen:
        return

    # Mostrar la imagen
    img = Image.open(ruta_imagen)
    img_resized = img.resize((224, 224))  # Tamaño requerido por VGG16
    img_tk = ImageTk.PhotoImage(img_resized)
    panel.config(image=img_tk)
    panel.image = img_tk

    # Procesar imagen para el modelo
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predecir
    prediccion = modelo.predict(img_array)
    clase_predicha = clases[np.argmax(prediccion)]

    resultado_label.config(text=f"Predicción: {clase_predicha}")

# Botón para subir imagen
btn_subir = tk.Button(ventana, text="Seleccionar imagen", command=cargar_imagen)
btn_subir.pack()

# Ejecutar ventana
ventana.mainloop()
