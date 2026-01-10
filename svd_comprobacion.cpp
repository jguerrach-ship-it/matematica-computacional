#include <iostream>
#include <vector>
#include <lapacke.h>

int main() {
    // Matriz del ejemplo (Slides 3.2, pág. 32)
    // A = [3 1; 1 3]
    int m = 2, n = 2;

    std::vector<double> A = {
        3.0, 1.0,
        1.0, 3.0
    };

    std::vector<double> S(2);
    std::vector<double> U(4);
    std::vector<double> VT(4);

    // Vector requerido por LAPACKE
    std::vector<double> superb(std::min(m, n) - 1);

    int info = LAPACKE_dgesvd(
        LAPACK_ROW_MAJOR,
        'A', 'A',
        m, n,
        A.data(), n,
        S.data(),
        U.data(), m,
        VT.data(), n,
        superb.data()
    );

    if (info > 0) {
        std::cerr << "Error: la SVD no convergió.\n";
        return 1;
    }

    std::cout << "Valores singulares:\n";
    for (double s : S) {
        std::cout << s << " ";
    }
    std::cout << std::endl;

    return 0;
}

