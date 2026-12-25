/*
 * Battery Edge AI demo for STM32F103C8T6 (Blue Pill on HLK-LD60G80G-Kit V2.0 carrier).
 *
 * Boot: prints BOOT/INFO, runs all 5 stored test vectors once (CASE ...), prints DONE, then READY.
 * Interactive (USART1 RX @115200 8N1):
 *   PING          -> PONG,BatteryEdgeAI,ready
 *   INFO          -> INFO,features=...,weight_bytes=...,sysclk_hz=...,n_cases=...
 *   RUN <k>       -> RES,idx=k,pred_cycle=...,ref_cycle=...,log_cyc_per_inf=...,log_ns_per_inf=...,full_cyc_per_inf=...,full_ns_per_inf=... ; DONE,RUN
 *   RUNALL        -> five RES lines ; DONE,RUNALL
 * Unknown command -> ERR,unknown_command
 *
 * Wiring: J14 (UART jumpers removed) lower-left CP2104 TX -> PA10, lower-right CP2104 RX -> PA9;
 *         J16 4 wires (3.3->3V3, TX0->PA3, RX0->PA2, GND->GND) may stay; radar unused.
 *         ST-Link: SWDIO/SWCLK/GND only while Type-C is plugged (never both 3.3V supplies).
 */
#include "stm32f10x.h"
#include <stdio.h>
#include <string.h>
#include "model_int8.h"
#include "test_vectors.h"

#define APP_BAUD 115200UL
#define BOOT_LOG_ITERS 200UL
#define BOOT_CYCLE_ITERS 50UL
#define CMD_LOG_ITERS 100UL
#define CMD_CYCLE_ITERS 20UL
#define CORE_BUSY_LOOPS 36000UL
#define LED_HALF_PERIOD_CYCLES 36000000UL   /* 0.5 s @ 72 MHz */

/* Cortex-M3 debug registers (old CMSIS header in this project lacks DWT struct). */
#define APP_DEMCR      (*(volatile uint32_t *)0xE000EDFCUL)
#define APP_DWT_CTRL   (*(volatile uint32_t *)0xE0001000UL)
#define APP_DWT_CYCCNT (*(volatile uint32_t *)0xE0001004UL)

static char g_line[224];
static char g_rx[48];
static uint8_t g_rx_len = 0U;

static void app_led_init(void)
{
    GPIO_InitTypeDef gpio;
    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);
    gpio.GPIO_Pin = GPIO_Pin_13;
    gpio.GPIO_Speed = GPIO_Speed_2MHz;
    gpio.GPIO_Mode = GPIO_Mode_Out_PP;
    GPIO_Init(GPIOC, &gpio);
    GPIO_SetBits(GPIOC, GPIO_Pin_13);
}

static void app_led_toggle(void)
{
    if ((GPIOC->ODR & GPIO_Pin_13) != 0U) GPIO_ResetBits(GPIOC, GPIO_Pin_13);
    else GPIO_SetBits(GPIOC, GPIO_Pin_13);
}

static void app_uart_init(uint32_t baud)
{
    GPIO_InitTypeDef gpio;
    USART_InitTypeDef uart;
    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_USART1, ENABLE);
    gpio.GPIO_Pin = GPIO_Pin_9;
    gpio.GPIO_Speed = GPIO_Speed_50MHz;
    gpio.GPIO_Mode = GPIO_Mode_AF_PP;
    GPIO_Init(GPIOA, &gpio);
    gpio.GPIO_Pin = GPIO_Pin_10;
    gpio.GPIO_Mode = GPIO_Mode_IN_FLOATING;
    GPIO_Init(GPIOA, &gpio);
    uart.USART_BaudRate = baud;
    uart.USART_WordLength = USART_WordLength_8b;
    uart.USART_StopBits = USART_StopBits_1;
    uart.USART_Parity = USART_Parity_No;
    uart.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
    uart.USART_Mode = USART_Mode_Rx | USART_Mode_Tx;
    USART_Init(USART1, &uart);
    USART_Cmd(USART1, ENABLE);
}

static void app_uart_puts(const char *s)
{
    while (*s != '\0')
    {
        while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET) { }
        USART_SendData(USART1, (uint8_t)(*s));
        s++;
    }
    while (USART_GetFlagStatus(USART1, USART_FLAG_TC) == RESET) { }
}

static void app_dwt_init(void)
{
    APP_DEMCR |= (1UL << 24);   /* TRCENA */
    APP_DWT_CYCCNT = 0UL;
    APP_DWT_CTRL |= 1UL;        /* CYCCNTENA */
}

static void app_busy_ms(uint32_t ms)
{
    while (ms-- > 0UL)
    {
        volatile uint32_t i;
        for (i = 0UL; i < CORE_BUSY_LOOPS; i++) { }
    }
}

/* Run one test vector: measure log-life path and full (expf) path by DWT, print RES/CASE line. */
static void app_emit_case(uint32_t k, uint32_t log_iters, uint32_t full_iters, const char *tag)
{
    uint32_t i;
    uint32_t start;
    uint32_t cyc_log;
    uint32_t cyc_full;
    float life = 0.0f;
    uint32_t pred;
    uint32_t ref;
    volatile float sink;

    sink = model_predict_log_life(TEST_XS[k]);   /* warm-up */
    APP_DWT_CYCCNT = 0UL;
    start = APP_DWT_CYCCNT;
    for (i = 0UL; i < log_iters; i++)
    {
        sink = model_predict_log_life(TEST_XS[k]);
    }
    cyc_log = APP_DWT_CYCCNT - start;

    APP_DWT_CYCCNT = 0UL;
    start = APP_DWT_CYCCNT;
    for (i = 0UL; i < full_iters; i++)
    {
        life = model_predict_cycle_life(TEST_XS[k]);
    }
    cyc_full = APP_DWT_CYCCNT - start;
    (void)sink;

    pred = (uint32_t)(life + 0.5f);
    ref = (uint32_t)(TEST_REF_CYCLES[k] + 0.5f);
    (void)snprintf(g_line, sizeof(g_line),
                   "%s,%lu,pred_cycle=%lu,ref_cycle=%lu,log_cyc_per_inf=%lu,log_ns_per_inf=%lu,full_cyc_per_inf=%lu,full_ns_per_inf=%lu\r\n",
                   tag, (unsigned long)k, (unsigned long)pred, (unsigned long)ref,
                   (unsigned long)(cyc_log / log_iters),
                   (unsigned long)((cyc_log / log_iters) * 1000UL / 72UL),
                   (unsigned long)(cyc_full / full_iters),
                   (unsigned long)((cyc_full / full_iters) * 1000UL / 72UL));
    app_uart_puts(g_line);
}

static void app_print_info(void)
{
    (void)snprintf(g_line, sizeof(g_line),
                   "INFO,features=%d,weight_bytes=%d,n_params=1697,sysclk_hz=%lu,n_cases=%d,baud=%lu\r\n",
                   (int)MODEL_N_FEATURES,
                   (int)(sizeof(MODEL_W1_Q) + sizeof(MODEL_B1_Q) + sizeof(MODEL_W2_Q) + sizeof(MODEL_B2_Q)),
                   (unsigned long)SystemCoreClock, (int)TEST_N, (unsigned long)APP_BAUD);
    app_uart_puts(g_line);
}

static void app_handle_command(char *cmd)
{
    uint32_t k = 0UL;
    uint32_t i;
    if (strcmp(cmd, "PING") == 0)
    {
        app_uart_puts("PONG,BatteryEdgeAI,ready\r\n");
    }
    else if (strcmp(cmd, "INFO") == 0)
    {
        app_print_info();
    }
    else if (strcmp(cmd, "RUNALL") == 0)
    {
        for (k = 0UL; k < (uint32_t)TEST_N; k++)
        {
            app_emit_case(k, CMD_LOG_ITERS, CMD_CYCLE_ITERS, "RES");
        }
        app_uart_puts("DONE,RUNALL\r\n");
    }
    else if (strncmp(cmd, "RUN ", 4) == 0)
    {
        i = 4UL;
        while ((cmd[i] >= '0') && (cmd[i] <= '9'))
        {
            k = k * 10UL + (uint32_t)(cmd[i] - '0');
            i++;
        }
        if (k < (uint32_t)TEST_N)
        {
            app_emit_case(k, CMD_LOG_ITERS, CMD_CYCLE_ITERS, "RES");
            app_uart_puts("DONE,RUN\r\n");
        }
        else
        {
            app_uart_puts("ERR,bad_index\r\n");
        }
    }
    else if (cmd[0] != '\0')
    {
        app_uart_puts("ERR,unknown_command\r\n");
    }
}

int main(void)
{
    uint32_t k;
    uint32_t last_toggle;

    app_led_init();
    app_uart_init(APP_BAUD);
    app_dwt_init();
    app_busy_ms(50UL);

    (void)snprintf(g_line, sizeof(g_line), "BOOT,BatteryEdgeAI,STM32F103C8T6,TinyMLP-51-32-1,int8,baud=%lu\r\n",
                   (unsigned long)APP_BAUD);
    app_uart_puts(g_line);
    app_print_info();
    for (k = 0UL; k < (uint32_t)TEST_N; k++)
    {
        app_emit_case(k, BOOT_LOG_ITERS, BOOT_CYCLE_ITERS, "CASE");
        app_busy_ms(10UL);
    }
    app_uart_puts("DONE,BatteryEdgeAI,demo_finished\r\n");
    app_uart_puts("READY,commands=RUN <0-4>|RUNALL|PING|INFO\r\n");

    last_toggle = APP_DWT_CYCCNT;
    while (1)
    {
        if (USART_GetFlagStatus(USART1, USART_FLAG_RXNE) != RESET)
        {
            char ch = (char)(USART_ReceiveData(USART1) & 0xFFU);
            if ((ch == '\r') || (ch == '\n'))
            {
                if (g_rx_len > 0U)
                {
                    g_rx[g_rx_len] = '\0';
                    app_handle_command(g_rx);
                    g_rx_len = 0U;
                }
            }
            else if (g_rx_len < (uint8_t)(sizeof(g_rx) - 1U))
            {
                g_rx[g_rx_len++] = ch;
            }
        }
        if ((uint32_t)(APP_DWT_CYCCNT - last_toggle) >= LED_HALF_PERIOD_CYCLES)
        {
            last_toggle = APP_DWT_CYCCNT;
            app_led_toggle();
        }
    }
}
