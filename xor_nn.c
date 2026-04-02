#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

/*
 * ==========================================================================
 *  Demo : reseau de neurones apprenant le XOR
 *  Aucune bibliotheque externe requise.
 * ==========================================================================
 *
 *  SCHEMA DU RESEAU
 *  ~~~~~~~~~~~~~~~~
 *
 *     ENTREES          COUCHE CACHEE           SORTIE
 *                       (sigmoide)            (sigmoide)
 *
 *                  +------------------+
 *                  |   Neurone H0     |
 *     x0 -------->| w00        \     |
 *       \    ,--->| w01  -> sum -> s |----.
 *        \  /    +------------------+     \
 *         \/                               \   +------------------+
 *         /\                                '->|                  |
 *        /  \    +------------------+          | w0         \     |
 *       /    '-->|   Neurone H1     |    ,---->| w1  -> sum -> s  |--> y
 *     x1 ------->| w10        \     |   /     |          /       |
 *                | w11  -> sum -> s |--'      | +bo     /        |
 *                +------------------+         +------------------+
 *                                               Neurone sortie
 *
 *  POURQUOI 2 NEURONES CACHES ?
 *  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *  Le XOR n'est pas lineairement separable : on ne peut pas tracer une
 *  seule droite qui separe les 0 des 1. La couche cachee permet de creer
 *  2 frontieres de decision qui, combinees, resolvent le probleme.
 *
 *
 *  PROPAGATION AVANT (pour une entree)
 *  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *    h0 = sigmoid( w00*x0 + w01*x1 + bh0 )
 *    h1 = sigmoid( w10*x0 + w11*x1 + bh1 )
 *     y = sigmoid( wo0*h0 + wo1*h1 + bo  )
 *
 *
 *  RETROPROPAGATION (apprentissage)
 *  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *
 *  1. Calcul erreur sortie
 *       d_out = (y - cible) * y * (1 - y)
 *                              `-----------'
 *                             derivee sigmoide
 *
 *  2. Propagation erreur vers couche cachee
 *       d_h0 = d_out * wo0 * h0 * (1 - h0)
 *       d_h1 = d_out * wo1 * h1 * (1 - h1)
 *
 *  3. Mise a jour des poids (descente de gradient)
 *       wo0 -= lr * d_out * h0       |  w10 -= lr * d_h1 * x0
 *       wo1 -= lr * d_out * h1       |  w11 -= lr * d_h1 * x1
 *       bo  -= lr * d_out            |  bh1 -= lr * d_h1
 *                                    |
 *       w00 -= lr * d_h0 * x0        |  lr = taux d'apprentissage
 *       w01 -= lr * d_h0 * x1        |       (learning rate)
 *       bh0 -= lr * d_h0             |
 *
 *  4. Repeter 10 000 fois -> erreur converge vers ~0
 *
 *
 *  TABLE DE VERITE XOR (resultat attendu)
 *  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 *     A  B  | A XOR B
 *     0  0  |    0
 *     0  1  |    1
 *     1  0  |    1
 *     1  1  |    0
 *
 * ==========================================================================
 */

/* ---------------- Activation ---------------- */

static double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

static double sigmoid_deriv(double y) /* y = sigmoid(x) deja calcule */
{
    return y * (1.0 - y);
}

/* ------------- Donnees XOR ------------------ */

static const double inputs[4][2] = {
    {0, 0},
    {0, 1},
    {1, 0},
    {1, 1},
};

static const double targets[4] = {0, 1, 1, 0};

/* ------------- Reseau ----------------------- */

typedef struct {
    /* Couche cachee (2 neurones, 2 entrees chacun + 1 biais) */
    double wh[2][2]; /* poids entrees -> caches  */
    double bh[2];    /* biais couche cachee       */

    /* Couche de sortie (1 neurone, 2 entrees + 1 biais) */
    double wo[2];    /* poids caches -> sortie    */
    double bo;       /* biais sortie              */
} Network;

/* Initialise les poids aleatoirement dans [-1, 1] */
static double rand_weight(void)
{
    return ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

static void net_init(Network *net)
{
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++)
            net->wh[i][j] = rand_weight();
        net->bh[i] = rand_weight();
        net->wo[i] = rand_weight();
    }
    net->bo = rand_weight();
}

/* Propagation avant — retourne la sortie et stocke les activations cachees */
static double forward(const Network *net, const double in[2], double hidden[2])
{
    for (int i = 0; i < 2; i++)
        hidden[i] = sigmoid(net->wh[i][0] * in[0] +
                            net->wh[i][1] * in[1] +
                            net->bh[i]);

    return sigmoid(net->wo[0] * hidden[0] +
                   net->wo[1] * hidden[1] +
                   net->bo);
}

/* Retropropagation pour un seul echantillon */
static void train_sample(Network *net, const double in[2], double target, double lr)
{
    double hidden[2];
    double output = forward(net, in, hidden);

    /* Erreur sortie */
    double d_output = (output - target) * sigmoid_deriv(output);

    /* Erreur couche cachee */
    double d_hidden[2];
    for (int i = 0; i < 2; i++)
        d_hidden[i] = d_output * net->wo[i] * sigmoid_deriv(hidden[i]);

    /* Mise a jour poids sortie */
    for (int i = 0; i < 2; i++)
        net->wo[i] -= lr * d_output * hidden[i];
    net->bo -= lr * d_output;

    /* Mise a jour poids couche cachee */
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++)
            net->wh[i][j] -= lr * d_hidden[i] * in[j];
        net->bh[i] -= lr * d_hidden[i];
    }
}

/* ---------------- Main ---------------------- */

int main(void)
{
    srand((unsigned)time(NULL));

    Network net;
    net_init(&net);

    const double lr    = 2.0;   /* taux d'apprentissage */
    const int    epochs = 10000;

    printf("=== Reseau de neurones : apprentissage du XOR ===\n\n");
    printf("Architecture : 2 entrees -> 2 caches (sigmoide) -> 1 sortie\n");
    printf("Taux d'apprentissage : %.1f\n", lr);
    printf("Nombre d'epoques    : %d\n\n", epochs);

    /* Entrainement */
    for (int e = 0; e < epochs; e++) {
        double loss = 0.0;
        for (int s = 0; s < 4; s++) {
            double hidden[2];
            double out = forward(&net, inputs[s], hidden);
            loss += 0.5 * (out - targets[s]) * (out - targets[s]);
            train_sample(&net, inputs[s], targets[s], lr);
        }
        if (e % 1000 == 0 || e == epochs - 1)
            printf("Epoque %5d | Erreur totale : %.6f\n", e, loss);
    }

    /* Resultats finaux */
    printf("\n--- Resultats apres entrainement ---\n");
    printf("  A   B  | Attendu | Sortie  | Arrondi\n");
    printf("---------|---------|---------|--------\n");
    for (int s = 0; s < 4; s++) {
        double hidden[2];
        double out = forward(&net, inputs[s], hidden);
        printf("  %.0f   %.0f  |    %.0f    | %.4f  |    %.0f\n",
               inputs[s][0], inputs[s][1], targets[s], out, round(out));
    }

    /* Affichage des poids appris */
    printf("\n--- Poids appris ---\n");
    for (int i = 0; i < 2; i++)
        printf("Neurone cache %d : w=[%.4f, %.4f] b=%.4f\n",
               i, net.wh[i][0], net.wh[i][1], net.bh[i]);
    printf("Neurone sortie  : w=[%.4f, %.4f] b=%.4f\n",
           net.wo[0], net.wo[1], net.bo);

    return 0;
}
