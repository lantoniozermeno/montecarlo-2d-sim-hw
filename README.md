# Simulación de Localización Monte Carlo con Pygame y C++

Esta es una simulación 2D del algoritmo de Localización Monte Carlo (MCL) para un robot móvil. Utiliza Pygame para la visualización y una extensión C++ (compilada con Pybind11) para realizar cálculos de raycasting de manera eficiente.

## Preparación del Mapa

La simulación necesita un archivo de mapa en formato `.npy`. El código ya viene con un mapa, pero si quieres incluir el tuyo puedes generar este archivo a partir de una imagen (como PNG, JPG, BMP) usando el script `make_map.py`.

1.  **Prepara tu Imagen de Mapa:**
    * Crea o consigue una imagen que represente tu mapa.
    * Las áreas **negras u oscuras** se convertirán en **obstáculos (1)**.
    * Las áreas **blancas o claras** se convertirán en **espacio libre (0)**.
    * Se recomienda usar imágenes simples en blanco y negro para mayor claridad. Guarda tu imagen (p. ej., `mapa_ejemplo.png`).

2.  **Modifica `make_map.py` (si es necesario):**
    * Abre el archivo `make_map.py`.
    * Cambia `path_image = "mapa0.png"` para que apunte a **tu archivo de imagen**.
    * Puedes ajustar los parámetros en la función `cargar_mapa`:
        * `umbral`: El valor de gris (0-255) por debajo del cual un píxel se considera obstáculo.
        * `dilatacion`: Número de píxeles para "engrosar" los obstáculos. Un valor de `1` o `2` puede ayudar a evitar que el robot atraviese paredes delgadas virtualmente.

3.  **Ejecuta el Script de Creación de Mapa:**
    * Asegúrate de estar en el directorio correcto y con el entorno virtual activado.
    ```bash
    python make_map.py
    ```
    * Esto creará (o sobrescribirá) el archivo `mapa_guardado.npy` en el mismo directorio.

**¡Importante!** Debes generar el archivo `mapa_guardado.npy` **antes** de intentar ejecutar la simulación principal.

## Archivos Necesarios (Post-Instalación)

Asegúrate de que los siguientes archivos estén presentes en el directorio principal antes de ejecutar la simulación:

* `montecarlo_pygame.py`: El script principal de la simulación.
* `mapa_guardado.npy`: El archivo del mapa procesado (generado en el paso anterior).
* `raycast_cpp...so` o `raycast_cpp.pyd`: El módulo C++ compilado.
* (Opcional) Los archivos fuente `.cpp`, `setup.py`, `make_map.py` y la imagen original del mapa no son estrictamente necesarios para *correr* la simulación una vez compilado y generado el mapa, pero sí para modificarla o regenerar el mapa.

## Cómo Ejecutar la Simulación

1.  Asegúrate de haber completado todos los pasos de **Instalación y Configuración** y de haber generado `mapa_guardado.npy` en **Preparación del Mapa**.
2.  Activa tu entorno virtual (si creaste uno).
3.  Ejecuta el script principal de Python:
    ```bash
    python montecarlo_pygame.py
    ```

## Configuración de la Simulación

Puedes ajustar varios parámetros directamente en la sección `=== CONFIGURATION ===` del archivo `montecarlo_pygame.py`:

* `CELL_SIZE`: Tamaño visual de cada celda del mapa en píxeles.
* `SPEED`: Velocidad de movimiento del carrito (unidades por ciclo).
* `NUM_PARTICLES`: Número de partículas usadas en el filtro.
* `NUM_RAYS`: Número de rayos láser simulados por el sensor Lidar.
* `FOV`: Campo de visión del Lidar (en radianes).
* `MAX_RANGE`: Alcance máximo de los rayos del Lidar.
* `SENSOR_NOISE`: Desviación estándar del ruido simulado en las mediciones del sensor. Afecta cómo se calculan los pesos.
* `RESET_ERROR_THRESHOLD`: Umbral de error cuadrático medio para activar el reinicio total de partículas si el robot se considera perdido.
* `pos_noise`, `angle_noise`: Desviación estándar del ruido añadido al movimiento de las partículas.

## Controles

* **Flecha Arriba:** Mover el carrito hacia adelante.
* **Flecha Abajo:** Mover el carrito hacia atrás.
* **Flecha Izquierda:** Girar el carrito a la izquierda.
* **Flecha Derecha:** Girar el carrito a la derecha.
* **Tecla 'd':** Activar/Desactivar el modo Debug (muestra la posición real del carrito en rojo y sus rayos en azul).
* **Tecla 'r':** Forzar un reinicio/re-inicialización de todas las partículas.