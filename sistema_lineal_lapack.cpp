#include <iostream>
#include <vector>
#include <lapacke.h>

int main() {
    int n = 3;

    // Matriz A (column-major)
    std::vector<double> A = {
        3, 1, 2,
        6, 3, 4,
        3, 1, 5
    };

    // Vector b
    std::vector<double> b = {0, 1, 3};

    std::vector<int> ipiv(n);

    int info = LAPACKE_dgesv(
        LAPACK_COL_MAJOR,
        n, 1,
        A.data(), n,
        ipiv.data(),
        b.data(), n
    );

    if (info != 0) {
        std::cerr << "Error resolviendo el sistema Ax=b\n";
        return 1;
    }

    std::cout << "Solucion del sistema Ax=b:\n";
    for (int i = 0; i < n; i++) {
        std::cout << "x[" << i << "] = " << b[i] << std::endl;
    }

    return 0;
}

