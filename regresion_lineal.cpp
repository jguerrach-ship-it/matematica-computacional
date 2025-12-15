#include <iostream>
#include <vector>
#include <cblas.h>
#include <lapacke.h>

int main() {
    int m = 3; // numero de muestras
    int n = 2; // numero de variables (incluye bias)

    // Matriz X (column-major)
    std::vector<double> X = {
        1, 1, 1,   // columna 1
        1, 2, 3    // columna 2
    };

    // Vector y
    std::vector<double> y = {1, 2, 2};
    // X^T X
    std::vector<double> XtX(n * n);

    cblas_dgemm(
        CblasColMajor, CblasTrans, CblasNoTrans,
        n, n, m,
        1.0,
        X.data(), m,
        X.data(), m,
        0.0,
        XtX.data(), n
    );
    // X^T y
    std::vector<double> Xty(n);

    cblas_dgemv(
        CblasColMajor, CblasTrans,
        m, n,
        1.0,
        X.data(), m,
        y.data(), 1,
        0.0,
        Xty.data(), 1
    );
    // Resolver (X^T X) w = X^T y
    std::vector<int> ipiv(n);

    int info = LAPACKE_dgesv(
        LAPACK_COL_MAJOR,
        n, 1,
        XtX.data(), n,
        ipiv.data(),
        Xty.data(), n
    );

    if (info != 0) {
        std::cerr << "Error resolviendo el sistema (info=" << info << ")\n";
        return 1;
    }
    std::cout << "Pesos de la regresion lineal:\n";
    for (int i = 0; i < n; i++) {
        std::cout << "w[" << i << "] = " << Xty[i] << std::endl;
    }

    return 0;
}

