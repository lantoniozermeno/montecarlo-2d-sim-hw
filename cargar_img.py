from PIL import Image
import numpy as np
from scipy.ndimage import binary_dilation

path_image = "mapa0.png"

def cargar_mapa(path_imagen, umbral=128, dilatacion=1):
    imagen = Image.open(path_imagen).convert('L')
    imagen_array = np.array(imagen)
    
    # Convertir a binario: 1 = obstáculo, 0 = libre
    mapa_binario = np.where(imagen_array < umbral, 1, 0)

    # Engrosar obstáculos (dilatar)
    if dilatacion > 0:
        estructura = np.ones((2 * dilatacion + 1, 2 * dilatacion + 1))  # Kernel cuadrado
        mapa_binario = binary_dilation(mapa_binario, structure=estructura).astype(int)

    return mapa_binario

# Procesar imagen con dilatación de 1 píxel
mapa = cargar_mapa(path_image, dilatacion=1)

# Guardar en archivo binario
np.save("mapa_guardado.npy", mapa)