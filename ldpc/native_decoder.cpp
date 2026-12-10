// Build from the project root (64-bit MinGW):
// g++ -O2 -shared -static ldpc/native_decoder.cpp -o ldpc/decode_soft.dll
#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#define LDPC_SUM_PRODUCT_ONLY
#include "binary_soft_decoder/Matrix.h"

// SumProduct needs only the check degrees and the message slots for each bit.
// Scanning H by row, then column, gives the same order as the MATLAB alist.
struct LDPC {
    int m, n, rmax = 0;
    std::vector<int> row_weight, col_weight;
    std::vector<std::vector<std::pair<int, int>>> slots;

    LDPC(const unsigned char* h, int rows, int cols)
        : m(rows), n(cols), row_weight(rows), col_weight(cols), slots(cols) {
        for (int row = 0; row < m; ++row) {
            for (int bit = 0; bit < n; ++bit) {
                if (h[row * n + bit]) {
                    slots[bit].emplace_back(row, row_weight[row]++);
                    ++col_weight[bit];
                }
            }
            rmax = std::max(rmax, row_weight[row]);
        }
    }

    std::pair<int, int> msgs_col(int bit, int edge) const { return slots[bit][edge]; }
};

#include "binary_soft_decoder/decode_soft.cpp"

#ifdef _WIN32
#define LDPC_EXPORT __declspec(dllexport)
#else
#define LDPC_EXPORT
#endif

extern "C" LDPC_EXPORT int decode_sum_product(const unsigned char* h, int rows, int cols,
                                              const double* llr, unsigned char* word) {
    try {
        LDPC graph(h, rows, cols);
        std::vector<double> input(llr, llr + cols), posterior(cols);
        std::vector<int> hard(cols);
        SumProduct(graph, input, 50, posterior, hard, nullptr);
        std::copy(hard.begin(), hard.end(), word);
        return 0;
    } catch (...) {
        return -1;
    }
}
