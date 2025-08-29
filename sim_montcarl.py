import pygame
import numpy as np
import random
import math
import raycast_cpp

# === CONFIGURACIÓN ===
TAM_CELDA = 2  # Tamaño de cada celda del mapa en píxeles
VELOCIDAD = 5  # Velocidad del carrito

# === Cargar el mapa ===
mapa = np.load("mapa_guardado.npy")
ALTO, ANCHO = mapa.shape

# === Inicializar pygame ===
pygame.init()
pantalla = pygame.display.set_mode((ANCHO * TAM_CELDA, ALTO * TAM_CELDA))
pygame.display.set_caption("Simulador con carrito")

# === Funcion para encotnrar posicion libre en el mapa ===
def encontrar_posicion_libre(mapa):
    alto, ancho = mapa.shape
    while True:
        x = random.randint(0, ancho - 1)
        y = random.randint(0, alto - 1)
        if mapa[y][x] == 0:  # 0 = libre
            return x, y

# === Función para partículas ===
def inicializar_particulas(mapa, num_particulas):
    alto, ancho = mapa.shape
    particulas = []

    while len(particulas) < num_particulas:
        x = random.randint(0, ancho - 1)
        y = random.randint(0, alto - 1)
        if mapa[y][x] == 0:
            theta = random.uniform(0, 2 * math.pi)
            particulas.append({
                'x': x,
                'y': y,
                'theta': theta,
                'peso': 1.0 / num_particulas
            })

    return particulas

# === Función para mover partículas al mismo ritmo que el carrito ===
def mover_particulas(particulas, dx, dy, dtheta, mapa, ruido_pos=0.9, ruido_ang=0.4):
    for p in particulas:
        # Movimiento con ruido
        nuevo_x = p['x'] + dx + random.gauss(0, ruido_pos)
        nuevo_y = p['y'] + dy + random.gauss(0, ruido_pos)
        nuevo_theta = p['theta'] + dtheta + random.gauss(0, ruido_ang)

        # Asegurar que theta esté entre 0 y 2π
        nuevo_theta %= 2 * math.pi

        # Validar que no se meta en obstáculos
        if (0 <= int(nuevo_x) < mapa.shape[1] and
            0 <= int(nuevo_y) < mapa.shape[0] and
            mapa[int(nuevo_y)][int(nuevo_x)] == 0):
            p['x'] = nuevo_x
            p['y'] = nuevo_y
            p['theta'] = nuevo_theta

# === Función para hacer el raycasting del carrito ===
# def raycast(mapa, x, y, angulo, max_range=100):
#     """
#     Lanza un rayo desde (x, y) en dirección `angulo`.
#     Devuelve la distancia recorrida antes de chocar con un obstáculo.
#     """
#     paso = 0.5  # resolución del rayo
#     distancia = 0

#     while distancia < max_range:
#         test_x = int(x + distancia * math.cos(angulo))
#         test_y = int(y + distancia * math.sin(angulo))

#         if (0 <= test_x < mapa.shape[1] and 0 <= test_y < mapa.shape[0]):
#             if mapa[test_y][test_x] == 1:
#                 break  # chocó con obstáculo
#         else:
#             break  # fuera del mapa

#         distancia += paso

#     return distancia

def actualizar_pesos_batch(particulas, mapa, sensor_dists, num_rayos, max_range, fov):
    sigma = 90 # desviación estándar del error del sensor
    for p in particulas:
        # Crear un array de ángulos para esta partícula
        angles = np.linspace(p['theta'] - fov/2, p['theta'] + fov/2, num_rayos)
        # Llamar a la función vectorizada
        dists = raycast_cpp.raycast_batch(mapa, p['x'], p['y'], angles, max_range, 0.5)
        # dists es un array de distancias; calcular el error entre estas y sensor_dists (que debe ser también un array)
        error = dists - sensor_dists  # sensor_dists es un numpy array obtenido para el robot
        # Usar log-probabilidades para evitar underflow
        log_peso = - np.sum((error**2) / (2 * sigma**2))
        p['peso'] = np.exp(log_peso)
    
    # Normalizar los pesos
    total = sum(p['peso'] for p in particulas)
    if total > 0:
        for p in particulas:
            p['peso'] /= total
    else:
        for p in particulas:
            p['peso'] = 1.0 / len(particulas)


# === Función para aresamplear partículas ===
def resamplear_particulas(particulas):
    N = len(particulas)
    nuevos = []
    index = int(random.random() * N)
    beta = 0.0
    mw = max(p['peso'] for p in particulas)

    for _ in range(N):
        beta += random.uniform(0, 2.0 * mw)
        while beta > particulas[index]['peso']:
            beta -= particulas[index]['peso']
            index = (index + 1) % N
        p = particulas[index]
        nuevos.append({
            'x': p['x'],
            'y': p['y'],
            'theta': p['theta'],
            'peso': 1.0 / N  # reiniciamos el peso tras el resampleo
        })

    return nuevos

def numero_efectivo(particulas):
    pesos = np.array([p['peso'] for p in particulas])
    return 1.0 / np.sum(pesos ** 2)

# === Función para calcular estimacion de filtro partículas ===
def estimar_posicion(particulas):
    x_est = sum(p['x'] * p['peso'] for p in particulas)
    y_est = sum(p['y'] * p['peso'] for p in particulas)
    sin_sum = sum(math.sin(p['theta']) * p['peso'] for p in particulas)
    cos_sum = sum(math.cos(p['theta']) * p['peso'] for p in particulas)
    theta_est = math.atan2(sin_sum, cos_sum)
    return x_est, y_est, theta_est





# === Carrito ===           O==Ob
carrito_x, carrito_y = encontrar_posicion_libre(mapa)
carrito_theta = random.uniform(0, 2 * math.pi)
# === Partículas ===        *****
particulas = inicializar_particulas(mapa, 1600) # === numero de partículas ===  

map_surface = pygame.Surface((ANCHO * TAM_CELDA, ALTO * TAM_CELDA)) # === Se dibuja el mapa ===  
map_surface.fill((255, 255, 255))

for y in range(ALTO):
    for x in range(ANCHO):
        if mapa[y, x] == 1:
            pygame.draw.rect(map_surface, (0, 0, 0),
                             (x * TAM_CELDA, y * TAM_CELDA, TAM_CELDA, TAM_CELDA))

# Bandera para modo depuración
debug_mode = True
# === Función para dibujar ===
def dibujar(sensor_dists, angles_robot):
    pantalla.fill((255, 255, 255))  
    pantalla.blit(map_surface, (0, 0))

    if not debug_mode:
        carrito_centro = (
            int(carrito_x * TAM_CELDA + TAM_CELDA // 2),
            int(carrito_y * TAM_CELDA + TAM_CELDA // 2)
        )
        radio = max(10, TAM_CELDA)
        longitud = 25
        punta_x = int(carrito_centro[0] + longitud * math.cos(carrito_theta))
        punta_y = int(carrito_centro[1] + longitud * math.sin(carrito_theta))
        pygame.draw.circle(pantalla, (255, 0, 0), carrito_centro, radio)
        pygame.draw.line(pantalla, (0, 255, 0), carrito_centro, (punta_x, punta_y), 8)

    # Dibujar partículas
    for p in particulas:
        intensidad = int(255 * p['peso'])
        intensidad = max(50, min(255, intensidad))
        pygame.draw.circle(
            pantalla,
            (0, 0, intensidad),
            (int(p['x'] * TAM_CELDA + TAM_CELDA // 2), int(p['y'] * TAM_CELDA + TAM_CELDA // 2)),
            2
        )

    # Dibujar rayos con sensor_dists y angles_robot
    carrito_centro = (
        int(carrito_x * TAM_CELDA + TAM_CELDA // 2),
        int(carrito_y * TAM_CELDA + TAM_CELDA // 2)
    )
    for i, angulo in enumerate(angles_robot):
        distancia = sensor_dists[i]
        end_x = int((carrito_x + distancia * math.cos(angulo)) * TAM_CELDA + TAM_CELDA // 2)
        end_y = int((carrito_y + distancia * math.sin(angulo)) * TAM_CELDA + TAM_CELDA // 2)
        pygame.draw.line(pantalla, (0, 0, 255), carrito_centro, (end_x, end_y), 1)

    pygame.display.flip()



# === Loop principal ===
reloj = pygame.time.Clock()
ejecutando = True
while ejecutando:
    reloj.tick(60)

    # (A) Manejo de eventos y control del carrito
    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            ejecutando = False

    teclas = pygame.key.get_pressed()
    dx, dy, dtheta = 0, 0, 0

    if teclas[pygame.K_LEFT]:
        dtheta = -math.radians(10)
    if teclas[pygame.K_RIGHT]:
        dtheta = math.radians(10)

    carrito_theta = (carrito_theta + dtheta) % (2 * math.pi)

    if teclas[pygame.K_UP]:
        dx = math.cos(carrito_theta) * VELOCIDAD
        dy = math.sin(carrito_theta) * VELOCIDAD
    if teclas[pygame.K_DOWN]:
        dx = -math.cos(carrito_theta) * VELOCIDAD
        dy = -math.sin(carrito_theta) * VELOCIDAD

    # (B) Mover carrito
    nuevo_x = carrito_x + int(dx)
    nuevo_y = carrito_y + int(dy)
    if 0 <= nuevo_x < ANCHO and 0 <= nuevo_y < ALTO and mapa[nuevo_y, nuevo_x] == 0:
        carrito_x, carrito_y = nuevo_x, nuevo_y

    # (C) Mover partículas con ruido
    mover_particulas(particulas, dx, dy, dtheta, mapa)

    # (D) Obtener medición actual del sensor (raycast_batch)
    num_rayos = 32
    fov = math.radians(120)
    max_range = 200

    angles_robot = np.linspace(carrito_theta - fov/2,
                               carrito_theta + fov/2,
                               num_rayos)

    # Lectura real del carrito
    sensor_dists = raycast_cpp.raycast_batch(
        mapa, carrito_x, carrito_y, angles_robot, max_range, 0.5
    )

    # (E) Actualizar pesos de las partículas con esa medición
    actualizar_pesos_batch(particulas, mapa, sensor_dists, num_rayos, max_range, fov)

    # (F) Verificar Neff y resamplear si hace falta
    Neff = numero_efectivo(particulas)
    if Neff < 0.5 * len(particulas):
        particulas = resamplear_particulas(particulas)

    # (G) Dibujar todo (carrito, partículas, rayos)
    dibujar(sensor_dists, angles_robot)  # Pásale sensor_dists si lo necesitas para dibujar

pygame.quit()