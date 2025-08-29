import pygame
import numpy as np
import random
import math
import raycast_cpp

# === CONFIGURACION ===
CELL_SIZE = 2  # Size of each map cell in pixels / Si el carro atraviesa paredes, hacer mas grande
SPEED = 5
NUM_PARTICLES = 300
NUM_RAYS = 25
FOV = math.radians(90)
MAX_RANGE = 600
SENSOR_NOISE = 15  # Standard deviation of sensor error
RESET_ERROR_THRESHOLD = (SENSOR_NOISE * 2)**2 # Argumento para reiniciar cuando el error es muy grande

# Load map
map_data = np.load("mapa_guardado.npy")
HEIGHT, WIDTH = map_data.shape

# Initialize pygame
pygame.init()
screen = pygame.display.set_mode((WIDTH * CELL_SIZE, HEIGHT * CELL_SIZE)) # La multiplicacion es para ajustar el tamano de la pantalla
pygame.display.set_caption("Montecarlo")

# === Helper Functions ===
def find_free_position(map_data):
    """Find a random free position on the map."""
    while True:
        x, y = random.randint(0, WIDTH - 1), random.randint(0, HEIGHT - 1)
        if map_data[y, x] == 0:
            # Devuelve coordenadas en el centro de la celda para consistencia
            return x + 0.5, y + 0.5

def init_particles(map_data, count):
    """Initialize particles randomly across the map."""
    particles = []
    free_cells_y, free_cells_x = np.where(map_data == 0)
    if len(free_cells_x) == 0:
        raise ValueError("El mapa no tiene celdas libres para inicializar partículas.")

    for _ in range(count):
        idx = random.randrange(len(free_cells_x))
        x, y = free_cells_x[idx], free_cells_y[idx]
        particles.append({
            'x': x + 0.5, # Centro de la celda
            'y': y + 0.5, # Centro de la celda
            'theta': random.uniform(0, 2 * math.pi),
            'weight': 1.0 / count
        })
    return particles

def move_particles(particles, dx, dy, dtheta, map_data, pos_noise=0.6, angle_noise=0.2):
    """Move particles with added noise."""
    for p in particles:
        noisy_dx = dx + random.gauss(0, pos_noise)
        noisy_dy = dy + random.gauss(0, pos_noise)
        noisy_dtheta = dtheta + random.gauss(0, angle_noise)

        # Calcular nueva posición tentativa
        new_x = p['x'] + noisy_dx
        new_y = p['y'] + noisy_dy
        new_theta = (p['theta'] + noisy_dtheta) % (2 * math.pi)

        # Verificar colisión simple basada en la celda destino
        map_x, map_y = int(new_x), int(new_y)

        if (0 <= map_x < WIDTH and 0 <= map_y < HEIGHT and
            map_data[map_y, map_x] == 0):
            # Si la celda está libre, actualizar la partícula
            p.update(x=new_x, y=new_y, theta=new_theta)

def update_weights(particles, map_data, sensor_dists, angles_robot):
    """Update particle weights based on sensor measurements."""
    max_log_weight = -np.inf

    for p in particles:
        # Asegurar que la partícula esté dentro de límites válidos antes del raycasting
        if not (0 <= p['x'] < WIDTH and 0 <= p['y'] < HEIGHT):
             p['log_weight'] = -np.inf # Peso muy bajo si está fuera del mapa
             continue

        # Calcular ángulos desde la perspectiva de la partícula
        angles = np.linspace(p['theta'] - FOV/2, p['theta'] + FOV/2, NUM_RAYS)
        try:
            # Usar las coordenadas de la partícula para el raycasting
            dists = raycast_cpp.raycast_batch(map_data, p['x'], p['y'], angles, MAX_RANGE, 0.5)

            # Calcular el error cuadrático total
            # Asegurarse de que sensor_dists tenga la misma longitud que dists
            if len(dists) == len(sensor_dists):
                error = dists - sensor_dists
                # Modelo de probabilidad Gaussiano (en espacio logarítmico)
                log_likelihood = -np.sum((error**2) / (2 * SENSOR_NOISE**2))
                p['log_weight'] = log_likelihood
                if log_likelihood > max_log_weight:
                    max_log_weight = log_likelihood
            else:
                 # Error inesperado si las longitudes no coinciden
                 p['log_weight'] = -np.inf

        except Exception as e:
            # Capturar errores del raycasting (ej. posición fuera de rango)
            print(f"Error en raycast para partícula {p}: {e}")
            p['log_weight'] = -np.inf # Asignar peso muy bajo

    # Convertir de log-weights a weights usando la técnica log-sum-exp para estabilidad
    total_weight = 0
    if max_log_weight > -np.inf: # Si al menos una partícula tuvo un peso válido
        for p in particles:
            # Evitar underflow restando el máximo log-weight antes de exponenciar
            p['weight'] = math.exp(p.get('log_weight', -np.inf) - max_log_weight)
            total_weight += p['weight']
    else:
        # Si todas las partículas tuvieron peso inválido (raro, pero posible)
        # Asignar pesos uniformes como fallback
        print("Advertencia: Todas las partículas tuvieron pesos inválidos.")
        total_weight = 0 # Se manejara abajo

    # Normalizar pesos
    if total_weight > 1e-9: # Evitar división por cero
        for p in particles:
            p['weight'] /= total_weight
    else:
        # Si el peso total es casi cero (ej. todas las particulas en paredes o error)
        # Reasignar pesos uniformes para evitar colapso total
        print("Advertencia: Peso total cercano a cero. Reasignando pesos uniformemente.")
        uniform_weight = 1.0 / len(particles)
        for p in particles:
            p['weight'] = uniform_weight

def resample_particles(particles):
    """Resample particles based on their weights."""
    weights = [p['weight'] for p in particles]
    # Verificar si los pesos son válidos para random.choices
    if not np.all(np.isfinite(weights)) or np.sum(weights) <= 0:
         print("Error: Pesos inválidos para remuestreo. Reinicializando...")
         return init_particles(map_data, len(particles))

    indices = random.choices(range(len(particles)), weights=weights, k=len(particles))
    
    new_particles = []
    for i in indices:
        # Crear una *nueva* copia del diccionario para evitar referencias compartidas
        new_particles.append({
            'x': particles[i]['x'],
            'y': particles[i]['y'],
            'theta': particles[i]['theta'],
            'weight': 1.0 / len(particles) # Peso uniforme después de remuestrear
        })
    return new_particles

def effective_particles(particles):
    """Calculate effective number of particles."""
    weights = np.array([p['weight'] for p in particles])
    # Prevenir division por cero si los pesos son invalidos
    sum_sq_weights = np.sum(weights**2)
    if sum_sq_weights <= 1e-9:
        return 0
    return 1.0 / sum_sq_weights

def estimate_position(particles):
    """Estimate position from particle distribution."""
    if not particles: return 0, 0, 0 # Si no hay particulas

    # Asegurarse de que los pesos sumen 1 (o cerca) para un promedio ponderado correcto
    total_weight = sum(p['weight'] for p in particles)
    if abs(total_weight - 1.0) > 1e-6:
        print(f"Advertencia: Los pesos no suman 1 ({total_weight}). Normalizando para estimación.")
        temp_particles = []
        norm_factor = 1.0 / total_weight if total_weight > 1e-9 else 0
        for p in particles:
            temp_p = p.copy()
            temp_p['weight'] *= norm_factor
            temp_particles.append(temp_p)
        particles_to_use = temp_particles
    else:
        particles_to_use = particles


    x = sum(p['x'] * p['weight'] for p in particles_to_use)
    y = sum(p['y'] * p['weight'] for p in particles_to_use)

    sin_sum = sum(math.sin(p['theta']) * p['weight'] for p in particles_to_use)
    cos_sum = sum(math.cos(p['theta']) * p['weight'] for p in particles_to_use)
    theta = math.atan2(sin_sum, cos_sum)

    return x, y, theta

def draw_map():
    """Create a surface with the map drawn on it."""
    surface = pygame.Surface((WIDTH * CELL_SIZE, HEIGHT * CELL_SIZE))
    surface.fill((255, 255, 255))
    for y in range(HEIGHT):
        for x in range(WIDTH):
            if map_data[y, x] == 1:
                pygame.draw.rect(surface, (0, 0, 0),
                               (x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE))
    return surface

# === Initialization ===
# Usar coordenadas flotantes para la posicion real
cart_x, cart_y = find_free_position(map_data)
cart_theta = random.uniform(0, 2 * math.pi)
particles = init_particles(map_data, NUM_PARTICLES)
map_surface = draw_map()

# === Main Loop ===
clock = pygame.time.Clock()
running = True
debug_mode = False # Cambia a True para ver el carro real

while running:
    dt = clock.tick(30) / 1000.0 # Delta time en segundos

    # Event handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_d: # Tecla 'd' para alternar debug
                debug_mode = not debug_mode
            if event.key == pygame.K_r: # Tecla 'r' para forzar reinicio
                print("Forzando reinicio de partículas...")
                particles = init_particles(map_data, NUM_PARTICLES)


    # --- Control y Movimiento del Robot Real ---
    keys = pygame.key.get_pressed()
    dtheta_step = math.radians(100) * dt # Rotacion por segundo
    speed_step = SPEED * 10 * dt # Movimiento por segundo (ajusta el 10)

    current_dtheta = 0
    if keys[pygame.K_LEFT]: current_dtheta = -dtheta_step
    if keys[pygame.K_RIGHT]: current_dtheta = dtheta_step
    cart_theta = (cart_theta + current_dtheta) % (2 * math.pi)

    current_dx = 0
    current_dy = 0
    if keys[pygame.K_UP]:
        current_dx, current_dy = math.cos(cart_theta) * speed_step, math.sin(cart_theta) * speed_step
    if keys[pygame.K_DOWN]:
        current_dx, current_dy = -math.cos(cart_theta) * speed_step, -math.sin(cart_theta) * speed_step

    # Mover carrito real (con verificacion de colision)
    new_x_cart = cart_x + current_dx
    new_y_cart = cart_y + current_dy
    map_cx, map_cy = int(new_x_cart), int(new_y_cart)

    if (0 <= map_cx < WIDTH and 0 <= map_cy < HEIGHT and map_data[map_cy, map_cx] == 0):
        cart_x, cart_y = new_x_cart, new_y_cart
    else:
        # Si hay colision, no actualizamos la posicion, pero si la orientación
        # Resetear dx, dy a 0 para el movimiento de particulas
        current_dx = 0
        current_dy = 0

    #    Pasamos el movimiento *antes* de la corrección por colisión
    move_particles(particles, current_dx, current_dy, current_dtheta, map_data)

    #    Usamos la posición actualizada del carro real (cart_x, cart_y)
    angles_robot = np.linspace(cart_theta - FOV/2, cart_theta + FOV/2, NUM_RAYS)
    sensor_dists_real = np.array(raycast_cpp.raycast_batch(map_data, cart_x, cart_y, angles_robot, MAX_RANGE, 0.5))
    # Añadir ruido gaussiano a las mediciones reales (simulando sensor ruidoso)
    # sensor_dists_noisy = sensor_dists_real + np.random.normal(0, SENSOR_NOISE / 10, size=sensor_dists_real.shape) # Ajusta la escala del ruido
    # sensor_dists_noisy = np.maximum(0, sensor_dists_noisy) # Asegurar que no sean negativas

    # 3. Actualizar pesos de las particulas
    update_weights(particles, map_data, sensor_dists_real, angles_robot) # Pasamos las lecturas reales

    # Estimar la pose basada en las partículas actuales
    est_x, est_y, est_theta = estimate_position(particles)

    # Predecir las mediciones del sensor desde la pose *estimada*
    angles_est = np.linspace(est_theta - FOV/2, est_theta + FOV/2, NUM_RAYS)
    try:
        predicted_dists = np.array(raycast_cpp.raycast_batch(map_data, est_x, est_y, angles_est, MAX_RANGE, 0.5))

        # Calcular el error entre la prediccion y la medicion real
        if len(predicted_dists) == len(sensor_dists_real):
             error = predicted_dists - sensor_dists_real
             mean_squared_error = np.mean(error**2)

             # Comparar con el umbral y reiniciar si es necesario
             if mean_squared_error > RESET_ERROR_THRESHOLD:
                 print(f"Error de localización alto detectado ({mean_squared_error:.2f} > {RESET_ERROR_THRESHOLD:.2f}). Reiniciando partículas.")
                 particles = init_particles(map_data, NUM_PARTICLES)

        else:
             print("Advertencia: Discrepancia en número de rayos entre predicción y realidad.")

    except Exception as e:
        print(f"Error durante el chequeo de consistencia (raycast desde estimada): {e}")

    # --- Remuestreo (Resampling) ---
    # Remuestrear si el numero efectivo de particulas es bajo
    n_eff = effective_particles(particles)
    if n_eff < 0.5 * len(particles):
        # print(f"N_eff bajo ({n_eff:.2f}), remuestreando.")
        particles = resample_particles(particles)

    # --- Dibujo ---
    screen.fill((255, 255, 255))
    screen.blit(map_surface, (0, 0))

    # Dibujar partículas
    max_weight = max(p['weight'] for p in particles) if particles else 1.0
    for p in particles:
        # Escalar color/intensidad basado en el peso relativo al maximo para mejor visualizacion
        relative_weight = p['weight'] / max_weight if max_weight > 1e-9 else 1.0
        intensity = int(200 * relative_weight) + 55 # Mapear a un rango visible (azul)
        color = (0, 0, max(0, min(255, intensity)))
        pygame.draw.circle(screen, color,
                          (int(p['x'] * CELL_SIZE),
                          int(p['y'] * CELL_SIZE)), 5) # Radio 2

    # Dibujar pose estimada
    est_center_px = (int(est_x * CELL_SIZE), int(est_y * CELL_SIZE))
    est_tip_px = (int(est_center_px[0] + 15 * math.cos(est_theta)), # Linea más corta para la estimada
                 int(est_center_px[1] + 15 * math.sin(est_theta)))
    pygame.draw.circle(screen, (0, 255, 0), est_center_px, 5) # Círculo verde para estimada
    pygame.draw.line(screen, (0, 255, 0), est_center_px, est_tip_px, 3) # Línea verde

    # Dibujar carro real (si esta en modo debug)
    if debug_mode:
        cart_center_px = (int(cart_x * CELL_SIZE), int(cart_y * CELL_SIZE))
        cart_tip_px = (int(cart_center_px[0] + 25 * math.cos(cart_theta)), # Linea mas larga para real
                      int(cart_center_px[1] + 25 * math.sin(cart_theta)))
        pygame.draw.circle(screen, (255, 0, 0), cart_center_px, max(4, CELL_SIZE//2)) # Circulo rojo para real
        pygame.draw.line(screen, (255, 0, 0), cart_center_px, cart_tip_px, 4) # Linea roja

        # Dibujar rayos del sensor real (en modo debug)
        for dist, angle in zip(sensor_dists_real, angles_robot):
             end_x = cart_x + dist * math.cos(angle)
             end_y = cart_y + dist * math.sin(angle)
             pygame.draw.line(screen, (0, 0, 255),
                             (int(cart_x * CELL_SIZE), int(cart_y * CELL_SIZE)),
                             (int(end_x * CELL_SIZE), int(end_y * CELL_SIZE)), 1)

    pygame.display.flip()

pygame.quit()