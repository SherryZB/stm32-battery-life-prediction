/* Host sanity test: compare C int8 inference against Python reference values. */
#include <stdio.h>
#include <math.h>
#include "model_int8.h"
#include "test_vectors.h"

int main(void)
{
    printf("TinyMLP 51-32-1 int8 inference: host verification\n");
    printf("model bytes (W1 int8 + b1 int32 + W2 int8 + b2 int32) = %d\n",
           (int)sizeof(MODEL_W1_Q) + (int)sizeof(MODEL_B1_Q) + (int)sizeof(MODEL_W2_Q) + (int)sizeof(MODEL_B2_Q));
    double max_err_log = 0.0, max_err_cycle = 0.0;
    for (int k = 0; k < TEST_N; ++k) {
        float lp = model_predict_log_life(TEST_XS[k]);
        float cy = model_predict_cycle_life(TEST_XS[k]);
        double el = fabs((double)lp - TEST_REF_LOGS[k]);
        double ec = fabs((double)cy - TEST_REF_CYCLES[k]);
        if (el > max_err_log) max_err_log = el;
        if (ec > max_err_cycle) max_err_cycle = ec;
        printf("case %d: C log-life=%.5f (py %.5f)  C cycle-life=%.1f (py %.1f)\n",
               k, lp, (double)TEST_REF_LOGS[k], cy, (double)TEST_REF_CYCLES[k]);
    }
    printf("max |diff| log-life = %.6f, cycle-life = %.3f cycles\n", max_err_log, max_err_cycle);
    return 0;
}
