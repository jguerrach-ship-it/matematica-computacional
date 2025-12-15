#include <iostream>
#include <fstream>
#include <vector>
#include <cblas.h>

int main() {
    int n;

    std::ifstream fileA("A.txt");
    std::ifstream fileB("B.txt");

    if (!fileA || !fileB) {
        std::cerr << "Error al abrir archivos\n";
        return 1;
    }

    fileA >> n;
    fileB >> n;

    std::vector<double> A(n * n), B(n * n), C(n * n);

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            fileA >> A[i + j * n];

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            fileB >> B[i + j * n];

    fileA.close();
    fileB.close();
    cblas_dgemm(
        CblasColMajor,
        CblasNoTrans,
        CblasNoTrans,
        n, n, n,
        1.0,
        A.data(), n,
        B.data(), n,
        0.0,
        C.data(), n
    );
    std::ofstream fileC("C.txt");

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            fileC << C[i + j * n] << " ";
        }
        fileC << "\n";
    }

    fileC.close();

    std::cout << "Multiplicacion completada. Resultado en C.txt\n";

    return 0;
}

