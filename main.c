#include <stdlib.h>
#include <time.h>
#include <stdio.h>

#define ML_IMPLEMENTATION
#include "ml.h"

#include "data.h"

typedef struct {
    int td[][3];
} Sample;

int td_or[][3] = {
    {0, 0, 0},
    {0, 1, 1},
    {1, 0, 1},
    {1, 1, 1},
};

int td_and[][3] = {
    {0, 0, 0},
    {0, 1, 0},
    {1, 0, 0},
    {1, 1, 1},
};

int td_xor[][3] = {
    {0, 0, 0},
    {0, 1, 1},
    {1, 0, 1},
    {1, 1, 0},
};

int main ()
{
    srand(time(0));

#if 1
    float ti[][2] = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1},
    };
    float to[][1] = {
        {1},
        {0},
        {0},
        {1},
    };


    Data d = d_init(4, ti, 2, to, 1);
    d_print(d);

#endif

    return 0;

    size_t arch[] = {2, 3, 5, 1};
    size_t layer_count = sizeof(arch) / sizeof(*arch);
    Model m = m_init(arch, layer_count);


    float loss = m_loss(m, td_xor);
    printf("loss = %f\n", loss);
    
    for (size_t i = 0; i < 100*1000; ++i) { 
        g_loss(m, td_xor);
        m_apply_gradient(m);
    }

    loss = m_loss(m, td_xor);
    printf("loss = %f\n", loss);
 
    // m_predict(Model m, int x, int y);
    for (int x = 0; x < 2; ++x) {
        for (int y = 0; y < 2; ++y){
            printf("%d ^ %d = %f\n", x, y, m_predict(m, x, y));
        }
    }

    m_print(m);

    return 0;
}
