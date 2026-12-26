#include "kernel.cuh"

#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    std::vector<float> a{1.0F, 2.0F, 3.0F};
    std::vector<float> b{4.0F, 5.0F, 6.0F};
    std::vector<float> c(3, 0.0F);
    vectorAddCUDA(a.data(), b.data(), c.data(), 3);
    for (std::size_t i = 0; i < c.size(); ++i) {
        if (std::fabs(c[i] - (a[i] + b[i])) > 1e-6F)
            return 1;
    }
    std::cout << "PASS installed static library consumer\n";
    return 0;
}
