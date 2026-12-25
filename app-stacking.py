import sys
import os
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.preprocessing import image
import tkinter.ttk as ttk  # Agrega esto junto con los otros imports

# --- Función para rutas relativas ---
def recurso_relativo(ruta):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, ruta)
    return os.path.abspath(ruta)

# --- Cargar modelos ---
vgg_model = load_model(recurso_relativo("modelo1.h5"))
resnet_model = load_model(recurso_relativo("modelo_final_resnet50.h5"))
stacking_model = joblib.load(recurso_relativo("stacking.pkl"))

clases = ['Primer grado', 'Segundo grado', 'Tercer grado']
colores = ['green', 'orange', 'red']

# --- Ventana principal ---
ventana = tk.Tk()
ventana.title("Clasificador de Quemaduras")
ventana.geometry("650x720")
ventana.resizable(False, False)

# --- Fondo con imagen ---
bg_image = Image.open(recurso_relativo("fondos/fondo_11.png"))
bg_image = bg_image.resize((650, 720))
bg_photo = ImageTk.PhotoImage(bg_image)
bg_label = tk.Label(ventana, image=bg_photo)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

# --- Título con sombra ---
sombra = tk.Label(ventana, text="Clasificador de Quemaduras",
                    font=("Helvetica", 20, "bold"), bg="#d0d0d0", fg="#aaa")
sombra.place(x=147, y=52)

titulo = tk.Label(ventana, text="Clasificador de Quemaduras",
                    font=("Helvetica", 20, "bold"), bg="#f0f0f0", fg="#003366")
titulo.place(x=145, y=50)

# --- Cuadro para imagen ---
frame_img = tk.Frame(ventana, bg="#ffffff", width=300, height=300, relief="solid", bd=3)
frame_img.place(relx=0.5, y=235, anchor="center")

panel = tk.Label(frame_img, text="Aquí se mostrará la imagen\nseleccionada de la quemadura",
                    bg="#ffffff", font=("Arial", 10), justify="center")
panel.pack(expand=True)

# --- Resultado inicial ---

resultado_label = tk.Label(ventana, text="Aquí se mostrará el resultado de la predicción",
                            font=("Arial", 14, "italic"), bg="#f0f0f0", fg="#333")
resultado_label.place(relx=0.5, y=420, anchor="center")

# --- ComboBox para seleccionar modelo ---
modelos = ["VGG16", "ResNet50", "Stacking"]
modelo_var = tk.StringVar(value="Stacking")
combo_modelo = ttk.Combobox(ventana, values=modelos, textvariable=modelo_var, state="readonly", font=("Arial", 12))
combo_modelo.place(relx=0.5, y=470, anchor="center")

# --- Área de texto para explicación del modelo ---
explicacion_text = tk.Text(ventana, height=4, width=60, font=("Arial", 10), bg="#f8f8f8", fg="#003366", wrap="word")
explicacion_text.place(relx=0.5, y=590, anchor="center")
explicacion_text.insert("1.0", "Seleccione un modelo y cargue una imagen para ver la explicación aquí.")
explicacion_text.config(state="disabled")

# --- Función de predicción modificada ---
def cargar_imagen():
    ruta_imagen = filedialog.askopenfilename()
    if not ruta_imagen:
        return

    img = Image.open(ruta_imagen).convert('RGB')
    img_resized = img.resize((224, 224))
    img_tk = ImageTk.PhotoImage(img_resized)
    panel.config(image=img_tk, text="")
    panel.image = img_tk

    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)

    modelo_seleccionado = modelo_var.get()
    explicacion = ""

    if modelo_seleccionado == "VGG16":
        vgg_input = vgg_preprocess(np.copy(img_array))
        vgg_pred = vgg_model.predict(vgg_input)[0]
        final_pred = np.argmax(vgg_pred)
        resultado_label.config(text=f"🔥 Predicción: {clases[final_pred]}", fg=colores[final_pred])
        explicacion = (
            "Modelo usado: VGG16\n"
            f"Probabilidades: {vgg_pred}\n"
            f"El modelo VGG16 predijo que la quemadura es de {clases[final_pred]} "
            "basándose en las características visuales extraídas de la imagen."
        )
    elif modelo_seleccionado == "ResNet50":
        resnet_input = resnet_preprocess(np.copy(img_array))
        resnet_pred = resnet_model.predict(resnet_input)[0]
        final_pred = np.argmax(resnet_pred)
        resultado_label.config(text=f"🔥 Predicción: {clases[final_pred]}", fg=colores[final_pred])
        explicacion = (
            "Modelo usado: ResNet50\n"
            f"Probabilidades: {resnet_pred}\n"
            f"El modelo ResNet50 predijo que la quemadura es de {clases[final_pred]} "
            "analizando patrones profundos en la imagen."
        )
    else:  # Stacking
        vgg_input = vgg_preprocess(np.copy(img_array))
        resnet_input = resnet_preprocess(np.copy(img_array))
        vgg_pred = vgg_model.predict(vgg_input)[0]
        resnet_pred = resnet_model.predict(resnet_input)[0]
        combined_features = np.concatenate([vgg_pred, resnet_pred]).reshape(1, -1)
        final_pred = stacking_model.predict(combined_features)[0]
        resultado_label.config(text=f"🔥 Predicción: {clases[final_pred]}", fg=colores[final_pred])
        explicacion = (
            "Modelo usado: Stacking (VGG16 + ResNet50)\n"
            f"VGG16: {vgg_pred}\nResNet50: {resnet_pred}\n"
            f"El modelo Stacking combinó las predicciones de VGG16 y ResNet50 "
            f"para deducir que la quemadura es de {clases[final_pred]}."
        )

    # Mostrar explicación en el área de texto
    explicacion_text.config(state="normal")
    explicacion_text.delete("1.0", "end")
    explicacion_text.insert("1.0", explicacion)
    explicacion_text.config(state="disabled")

# --- Botón con estilo y eventos ---
def on_enter(e):
    btn_subir.config(bg="#cce6ff")
def on_leave(e):
    btn_subir.config(bg="#ffffff")
def on_click(e):
    btn_subir.config(bg="#99ccff")
def on_release(e):
    btn_subir.config(bg="#cce6ff")

btn_subir = tk.Button(ventana, text="Seleccionar Imagen", command=cargar_imagen,
                        font=("Arial", 12, "bold"), bg="#ffffff", fg="#003366",
                        relief="solid", bd=2, cursor="hand2", padx=20, pady=10)
btn_subir.place(relx=0.5, y=515, anchor="center")

btn_subir.bind("<Enter>", on_enter)
btn_subir.bind("<Leave>", on_leave)
btn_subir.bind("<ButtonPress-1>", on_click)
btn_subir.bind("<ButtonRelease-1>", on_release)

ventana.mainloop()