#ifndef ML_H
#define ML_H

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include "data.h"

typedef struct{
    size_t count;

    float **ws;
    size_t *ws_count;

    float **bs;
    size_t *bs_count;
} Grad;


typedef struct {
    float val;
    float bias;
} Nueron;

typedef struct {
    Nueron *ns;
    size_t n_count;

    float *ws;
    size_t ws_count;
} Layer;

typedef struct {
    Layer *ls;
    size_t count;
    Grad g;
    float eps;
    float rate;
} Model;



float sigmoidf(float x);

void g_init(Grad g);
Grad g_alloc(Model m);
void g_print(Grad g);
void g_loss(Model m, Data d);

Model m_init(size_t arch[], size_t count, float eps, float rate);
void m_print(Model m);
void m_forward(Model m);
float m_predict(Model m, float *ti);
float m_loss(Model m, Data d);
void m_apply_gradient(Model m);

#endif // ML_H

#ifdef ML_IMPLEMENTATION
#ifndef ML_IMPLEMENTATION_ONCE
#define ML_IMPLEMENTATION_ONCE

float sigmoidf(float x) {
    return 1.0f / (1 + expf(-x));
}

void g_init(Grad g) {
    for (size_t i = 0; i < g.count; ++i) {
        float *ws = g.ws[i];
        size_t ws_count = g.ws_count[i];
        for (size_t j = 0; j < ws_count; ++j) {
            ws[j] = 0.0f;
        }

        float *bs = g.bs[i];
        size_t bs_count = g.bs_count[i];
        for (size_t j = 0; j < bs_count; ++j) {
            bs[j] = 0.0f;
        }
    }

}

Grad g_alloc(Model m) {
    Grad g;
    g.count = m.count;

    g.ws = malloc(g.count * sizeof(*g.ws));
    g.ws_count = malloc(g.count * sizeof(*g.ws_count));

    g.bs = malloc(g.count * sizeof(*g.bs));
    g.bs_count = malloc(g.count * sizeof(*g.bs_count));

    g.ws_count[0] = 0;
    g.ws [0] = NULL;
    g.bs_count[0] = 0;
    g.bs [0] = NULL;

    for (size_t i = 1; i < g.count; ++i) {
        Layer l = m.ls[i];

        g.ws_count[i] = l.ws_count;
        g.ws[i] = malloc(g.ws_count[i] * sizeof(**g.ws));

        g.bs_count[i] = l.n_count;
        g.bs[i] = malloc(g.bs_count[i] * sizeof(**g.bs));
 
    }

    g_init(g);
    return g;

}

void g_print(Grad g) {
    printf("------Grad------\n");
    for (size_t i = 0; i < g.count; ++i) {
        printf("Layer (%zu)[\n", i);
        size_t ws_count = g.ws_count[i];
        float *ws = g.ws[i];
        printf("    weights(%zu)[\n        ", ws_count);
        for (size_t j = 0; j < ws_count; ++j) {
            printf("%f ", ws[j]);
        }
        printf("\n    ]\n");
        
        size_t bs_count = g.bs_count[i];
        float *bs = g.bs[i];
        printf("    bias(%zu)[\n        ", bs_count);
        for (size_t j = 0; j < bs_count; ++j) {
            printf("%f ", bs[j]);
        }
        printf("\n    ]\n");
        printf("]\n");
    }

    printf("---------------\n");
}

void g_loss(Model m, Data d) {

    float initial_loss = m_loss(m, d);

    for (size_t i = 1; i < m.count; ++i) {
        Layer l = m.ls[i];

        float *gws = m.g.ws[i];

        size_t ws_count = l.ws_count;
        float *ws= l.ws;
        for (size_t j = 0; j < ws_count; ++j) {
            float saved = ws[j];
            ws[j] += m.eps;

            float loss = m_loss(m, d);
            gws[j] = (loss - initial_loss) /m.eps;

            ws[j] = saved;
        }

        float *gbs = m.g.bs[i];
        size_t n_count = l.n_count; 
        Nueron *ns = l.ns;
        for (size_t j = 0; j < n_count; ++j) {
            float saved = ns[j].bias;
            
            ns[j].bias += m.eps;
            float loss = m_loss(m, d);
            gbs[j] = (loss - initial_loss) /m.eps;

            ns[j].bias = saved;

        }

    }
}





Model m_init(size_t arch[], size_t count, float eps, float rate){
    Model m;
    m.count = count;
    m.eps = eps;
    m.rate = rate;

    m.ls = malloc(m.count * sizeof(*m.ls));

    for (size_t i = 0; i < m.count; ++i) {
        m.ls[i].n_count = arch[i];
        m.ls[i].ns = calloc(m.ls[i].n_count, sizeof(*m.ls[i].ns));
    }

    m.ls[0].ws_count = 0;
    m.ls[0].ws = NULL;

    for (size_t i = 1; i < m.count; ++i) {
        m.ls[i].ws_count = m.ls[i].n_count * m.ls[i-1].n_count;
        m.ls[i].ws = malloc(m.ls[i].ws_count * sizeof(*m.ls[i].ws));
        for (size_t j = 0; j < m.ls[i].ws_count; ++j) {
            m.ls[i].ws[j] = (2.0f * rand() / (float)RAND_MAX) - 1.0f;
        }
    }

    m.g = g_alloc(m);
    
    return m;
}

void m_print(Model m) {
    for (size_t i = 0; i < m.count; ++i) {
        printf("Layer %zu[\n", i);
        Layer l = m.ls[i];
        printf("   weights(%zu)[\n       ", l.ws_count);
        for (size_t j = 0; j < l.ws_count; ++j) {
            printf("%f ", l.ws[j]);
        }
        printf("\n   ]\n");
#if 0
        printf("    nuerons_value(%zu)[\n        ", l.n_count);
        for (size_t j = 0; j < l.n_count; ++j) {
            printf("%f ", l.ns[j].val);
        }
        printf("\n    ]");
#endif
        printf("\n]\n");


    }

}



void m_forward(Model m) {
    for (size_t i = 1; i < m.count; ++i) {
        Layer l = m.ls[i];
        Layer pl = m.ls[i-1];
        for (size_t j = 0; j < l.n_count; ++j) {
            float a = 0.0f;
            for (size_t k = 0; k < pl.n_count; ++k) {
                a += pl.ns[k].val * l.ws[(j * pl.n_count) + k];
            }
            l.ns[j].val = sigmoidf(a + l.ns[j].bias);
        }
    }
}

float m_predict(Model m, float *ti) {
    for (size_t i = 0; i < m.ls[0].n_count; ++i) {
        m.ls[0].ns[i].val = ti[i];
    }
    // m.ls[0].ns[0].val = (float)x; // hardcoded 
    // m.ls[0].ns[1].val = (float)y; // hardcoded

    m_forward(m);

    Layer res_layer = m.ls[m.count-1];
    float res = res_layer.ns[0].val;
    for (size_t i = 1; i < res_layer.n_count; ++i) {
        float a = res_layer.ns[i].val;
        if (a > res) {
            res = a;
        }
    }
    
    return res;
}

float m_loss(Model m, Data d) {
    size_t n = d.count; 
    float l = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        float target = d.to[i][0];
        float *ti = d.ti[i];

        float err = target - m_predict(m, ti);
        l += err * err;
    }

    return l/n;
}

void m_apply_gradient(Model m) {

    for (size_t i = 1; i < m.count; ++i) {
        Layer l = m.ls[i];

        for (size_t j = 0; j < l.ws_count; ++j) {
            l.ws[j] -= m.g.ws[i][j] * m.rate;
        }
        for (size_t j = 0; j < l.n_count; ++j) {
            l.ns[j].bias -= m.g.bs[i][j] * m.rate;
        }

    }
        
}



#endif // ML_IMPLEMENTATION_ONCE
#endif // ML_IMPLEMENTATION

