/* Auto-generated host/ARM inference. TinyMLP 51 -> 32 ReLU -> 1, int8 weights & activations, int32 accumulation. */
#include "model_int8.h"
#include <math.h>

static int8_t clamp_s8(int32_t v) { if (v > 127) return 127; if (v < -127) return -127; return (int8_t)v; }

float model_predict_log_life(const float *raw_x)
{
    int8_t xq[MODEL_N_FEATURES];
    int8_t hq[MODEL_HIDDEN];
    int32_t acc;
    float hf;
    float h_scale;
    h_scale = (float)(MODEL_SX * MODEL_SW1) / (float)MODEL_SH;
    for (int i = 0; i < MODEL_N_FEATURES; ++i) {
        float z = (raw_x[i] - MODEL_X_MEAN[i]) * MODEL_X_INV_SCALE[i];  /* z / sx */
        int32_t q = (int32_t)(z >= 0 ? z + 0.5f : z - 0.5f);
        xq[i] = clamp_s8(q);
    }
    for (int j = 0; j < MODEL_HIDDEN; ++j) {
        acc = MODEL_B1_Q[j];
        for (int i = 0; i < MODEL_N_FEATURES; ++i) acc += (int32_t)MODEL_W1_Q[j * MODEL_N_FEATURES + i] * (int32_t)xq[i];
        hf = (float)acc * h_scale;
        if (hf <= 0.0f) { hq[j] = 0; }
        else { int32_t qh = (int32_t)(hf + 0.5f); if (qh > 127) qh = 127; hq[j] = (int8_t)qh; }
    }
    acc = MODEL_B2_Q[0];
    for (int j = 0; j < MODEL_HIDDEN; ++j) acc += (int32_t)MODEL_W2_Q[j] * (int32_t)hq[j];
    float yn = (float)acc * (float)(MODEL_SH * MODEL_SW2);
    return yn * (float)MODEL_SD_Y + (float)MODEL_MU_Y;
}

float model_predict_cycle_life(const float *raw_x)
{
    return expf(model_predict_log_life(raw_x));
}
