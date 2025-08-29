#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <cmath>

namespace py = pybind11;

// Función individual ya existente
double raycast(py::array_t<int> mapa, double x, double y, double theta, double max_range, double paso) {
    auto buf = mapa.unchecked<2>(); // acceso rápido sin verificación de límites
    int height = buf.shape(0);
    int width = buf.shape(1);
    
    double distancia = 0.0;
    while (distancia < max_range) {
        int tx = static_cast<int>(x + distancia * std::cos(theta));
        int ty = static_cast<int>(y + distancia * std::sin(theta));
        if (tx < 0 || tx >= width || ty < 0 || ty >= height)
            break;
        if (buf(ty, tx) == 1)
            break;
        distancia += paso;
    }
    return distancia;
}

// Función vectorizada que recibe un array de ángulos y retorna un array de distancias
py::array_t<double> raycast_batch(py::array_t<int> mapa, double x, double y, py::array_t<double> angulos, double max_range, double paso) {
    auto buf = mapa.unchecked<2>();
    int height = buf.shape(0);
    int width = buf.shape(1);
    
    // Acceso al array de ángulos
    auto angulos_buf = angulos.unchecked<1>();
    int num_rayos = angulos_buf.shape(0);
    std::vector<double> distancias(num_rayos, 0.0);
    
    for (int i = 0; i < num_rayos; i++) {
        double theta = angulos_buf(i);
        double distancia = 0.0;
        while (distancia < max_range) {
            int tx = static_cast<int>(x + distancia * std::cos(theta));
            int ty = static_cast<int>(y + distancia * std::sin(theta));
            if (tx < 0 || tx >= width || ty < 0 || ty >= height)
                break;
            if (buf(ty, tx) == 1)
                break;
            distancia += paso;
        }
        distancias[i] = distancia;
    }
    
    // Crear un array de numpy a partir del vector
    return py::array_t<double>(distancias.size(), distancias.data());
}

PYBIND11_MODULE(raycast_cpp, m) {
    m.def("raycast", &raycast,
          py::arg("mapa"),
          py::arg("x"),
          py::arg("y"),
          py::arg("theta"),
          py::arg("max_range") = 100.0,
          py::arg("paso") = 0.5,
          "Raycast 2D sobre mapa binario");
    m.def("raycast_batch", &raycast_batch,
          py::arg("mapa"),
          py::arg("x"),
          py::arg("y"),
          py::arg("angulos"),
          py::arg("max_range"),
          py::arg("paso"),
          "Raycast para un vector de ángulos");
}
