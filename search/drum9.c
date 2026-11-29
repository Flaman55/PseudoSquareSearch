/* drum9.c -- drum7 with the first four funnel rings joined in pairs by the CRT.
 *
 * Idea taken from residue number system comparison (Didier, El Mrabet, Glandus, Robert,
 * arXiv:2605.18415): combine first, then test once. drum7 tested a pair (u, v) on rings
 * q1, q2, q3, q4 with four lookups. drum9 keeps the residue of every list entry modulo
 * Q12 = q1 q2 and Q34 = q3 q4 (16 bits each) and a table over [0, 3 Q) holding "a nonzero
 * square mod both rings": the sum of the u, v and offset residues indexes it directly, with
 * no reduction, and two lookups test four rings. Rings 5-8 stay one byte each.
 *
 * drum7.c -- drum6 with a cheaper sort of the chunk buffers.
 *
 * drum6 sorted the 128-bit keys of a chunk by LSD radix on every 16 bits of the chunk's span
 * (6 passes at 2^94, 65536 buckets each, outside the cache). A chunk holds a few million
 * keys spread over its span, so the top ~log2(n) bits nearly order them: drum7 sorts on the
 * top bits only, in passes of 11 bits (2048 buckets), and finishes each group of equal top
 * bits by insertion sort (groups hold about one key).
 *
 * drum6.c -- drum5 with the residues of 8 funnel rings packed into each list entry.
 *
 * drum5 packed the residues of the first 4 funnel rings into 32 bits; a pair that passed
 * them (1 in 16) went to emit(), which reduced the 128-bit N modulo every further ring by
 * division. drum6 packs 8 rings into 64 bits: the first 4 are tested for every pair, the next
 * 4 only for the pairs that passed, and division is left for 1 pair in 256.
 *
 * drum5.c -- drum4 with sorted chunks instead of heaps.
 *
 * drum4 walks u = a + b in increasing order with a heap of |A| streams into list B: every
 * pop reads B at another place, so the walk waits on memory. drum5 cuts the u range into
 * chunks; for each a the b with a + b in the chunk form one contiguous run of the sorted
 * list B, read in order; the chunk's u values are then radix sorted in a buffer. The v side
 * (c + d) is built the same way for the v range the chunk needs, and u ascending is joined
 * with v by two pointers. Same drum, same funnel, same output as drum4.
 *
 * Below: the original drum4 description.
 *
 * drum4.c -- smallest pseudosquare L_p on a drum of four parts (divide and conquer).
 *
 * As in drum_funnel.c a number lives only as states on rings (8 and odd primes q <= Q),
 * every ring adds s * e_q (mod M) independently, and the pseudosquare condition says which
 * states are allowed. The drum is now split into FOUR parts A, B, C, D:
 *     u = a + b   (phase:  A small, walked by a heap;  B stored and sorted)
 *     v = c + d   (turns:  C small, walked by a heap;  D stored and sorted)
 *     N = u + v (mod M)
 * The heaps give all u in increasing order and all v in decreasing order without ever
 * storing the u or v lists (Schroeppel-Shamir), so the drum can be far larger than memory:
 * memory ~ |A| + |B| + |C| + |D|, the drum itself |A||B||C||D|.
 * For every u the matching v (N in [lo, hi)) form a window that only slides one way;
 * a small buffer holds it. Rings Q < q <= p are the funnel on what comes out.
 * The u range is cut into chunks (parallel, progress).
 *
 * build: gcc -O3 -march=native -fopenmp drum9.c -o drum9 -lm
 * run:   ./drum4 p [threads] [start_exp] [log2 heap list, default 16] [log2 stored list, default 26]
 *        ./drum4 p threads 0 hlog slog LO HI     (window mode)
 * Window mode searches only [LO, HI) (decimal) as one stage and prints the least non-square
 * candidate in it. It is L_p only if no candidate lies below LO (known from elsewhere, e.g.
 * L_379 > 10^25 by Sorenson's search). Checkpoints: drum4_p<p>_w<LO>_<HI>.ckpt.
 */
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <signal.h>
#include <unistd.h>

typedef unsigned long long u64;
typedef unsigned __int128 u128;

#define NPR 200
static int PR[NPR];
static unsigned char *QR[NPR];

static void init_primes(void) {
    int n = 0;
    for (int c = 3; n < NPR; c += 2) {
        int ok = 1; for (int d = 3; d * d <= c; d += 2) if (c % d == 0) { ok = 0; break; }
        if (ok) PR[n++] = c;
    }
    for (int j = 0; j < NPR; j++) {
        int q = PR[j]; QR[j] = calloc(q, 1);
        for (int r = 1; r < q; r++) QR[j][(long)r * r % q] = 1;
    }
}
static void print128(u128 v) {
    char b[64]; int i = 63; b[i] = 0;
    if (!v) { putchar('0'); return; }
    while (v) { b[--i] = '0' + (int)(v % 10); v /= 10; }
    fputs(b + i, stdout);
}
static u128 isqrt128(u128 n) {
    if (!n) return 0;
    u128 x = (u128)sqrtl((long double)n);
    while (x * x > n) x--;
    while ((x + 1) * (x + 1) <= n) x++;
    return x;
}
static u128 mulmod(u128 a, u128 b, u128 m) {
    u128 r = 0; a %= m;
    while (b) { if (b & 1) { r += a; if (r >= m) r -= m; } a <<= 1; if (a >= m) a -= m; b >>= 1; }
    return r;
}
static u64 inv_mod(u64 a, u64 q) { for (u64 x = 1; x < q; x++) if (a * x % q == 1) return x; return 0; }

/* contributions of one ring: allowed state s -> s * e_q mod M */
static int ring_contrib(int q, int j, u128 M, u128 *out) {
    u128 Mq = M / q; u128 e = mulmod(Mq, inv_mod((u64)(Mq % q), q), M);
    if (q == 8) { out[0] = e; return 1; }
    int k = 0;
    for (int s = 1; s < q; s++) if (QR[j][s]) out[k++] = mulmod(e, s, M);
    return k;
}

/* all sums (mod M) of a set of rings, sorted */
static int cmp128(const void *a, const void *b) {
    u128 x = *(const u128 *)a, y = *(const u128 *)b; return x < y ? -1 : x > y;
}
static u128 *sums(int *qs, int *js, int n, u128 M, u64 *len) {
    u64 L = 1; for (int i = 0; i < n; i++) L *= (qs[i] == 8 ? 1 : (qs[i] - 1) / 2);
    u128 *v = malloc(L * sizeof(u128));
    if (!v) { fprintf(stderr, "\nout of memory for a list of %.2e entries (lower the 5th argument)\n", (double)L); exit(1); }
    v[0] = 0; u64 cur = 1;
    u128 c[512];
    for (int i = 0; i < n; i++) {
        int k = ring_contrib(qs[i], js[i], M, c);
        for (u64 t = cur; t-- > 0;) {
            u128 base = v[t];
            for (int r = 0; r < k; r++) { u128 x = base + c[r]; if (x >= M) x -= M; v[t * k + r] = x; }
        }
        cur *= k;
    }
    qsort(v, L, sizeof(u128), cmp128);
    *len = L; return v;
}

/* ---- heap streams ---- */
typedef struct { u128 key; u64 i, j; } hnode;
typedef struct { hnode *h; u64 n; } heap_t;

static void sift_min(heap_t *H, u64 k) {
    hnode x = H->h[k];
    for (;;) {
        u64 c = 2 * k + 1; if (c >= H->n) break;
        if (c + 1 < H->n && H->h[c + 1].key < H->h[c].key) c++;
        if (H->h[c].key >= x.key) break;
        H->h[k] = H->h[c]; k = c;
    }
    H->h[k] = x;
}
static void sift_max(heap_t *H, u64 k) {
    hnode x = H->h[k];
    for (;;) {
        u64 c = 2 * k + 1; if (c >= H->n) break;
        if (c + 1 < H->n && H->h[c + 1].key > H->h[c].key) c++;
        if (H->h[c].key <= x.key) break;
        H->h[k] = H->h[c]; k = c;
    }
    H->h[k] = x;
}
static u64 lower_b(const u128 *v, u64 n, u128 x) {   /* first index with v[i] >= x */
    u64 lo = 0, hi = n;
    while (lo < hi) { u64 m = (lo + hi) / 2; if (v[m] < x) lo = m + 1; else hi = m; }
    return lo;
}

static u128 *LA, *LB, *LC, *LD; static u64 nA, nB, nC, nD;

/* ascending stream of a + b, starting at values >= U0 */
static void up_init(heap_t *H, u128 U0) {
    H->n = 0;
    for (u64 i = 0; i < nA; i++) {
        u64 j = U0 > LA[i] ? lower_b(LB, nB, U0 - LA[i]) : 0;
        if (j < nB) { H->h[H->n].key = LA[i] + LB[j]; H->h[H->n].i = i; H->h[H->n].j = j; H->n++; }
    }
    for (u64 k = H->n / 2; k-- > 0;) sift_min(H, k);
}
static void up_next(heap_t *H) {
    hnode *t = &H->h[0];
    if (++t->j < nB) t->key = LA[t->i] + LB[t->j];
    else { H->h[0] = H->h[--H->n]; }
    if (H->n) sift_min(H, 0);
}
/* descending stream of c + d, starting at values <= V */
static void down_init(heap_t *H, u128 V) {
    H->n = 0;
    for (u64 i = 0; i < nC; i++) {
        if (V < LC[i]) continue;
        u64 j = lower_b(LD, nD, V - LC[i] + 1);   /* first > V - c */
        if (j == 0) continue;
        j--;
        H->h[H->n].key = LC[i] + LD[j]; H->h[H->n].i = i; H->h[H->n].j = j; H->n++;
    }
    for (u64 k = H->n / 2; k-- > 0;) sift_max(H, k);
}
static void down_next(heap_t *H) {
    hnode *t = &H->h[0];
    if (t->j-- > 0) t->key = LC[t->i] + LD[t->j];
    else { H->h[0] = H->h[--H->n]; }
    if (H->n) sift_max(H, 0);
}

/* ---- funnel on the output ---- */
typedef unsigned long long rword;
static rword *RA, *RB, *RC, *RD; static int NF4; static int FQ4[8];

static int F0, F1; static u128 MM, LO, HI;
static u64 R64[NPR];   /* 2^64 mod q */
typedef struct { u128 best; u64 surv, matches; } acc_t;

static inline void emit(u128 N, acc_t *a) {
    a->matches++;
    u64 h = (u64)(N >> 64), l = (u64)N;
    for (int j = F0 + NF4; j < F1; j++) {
        u64 q = PR[j];
        u64 r = h ? ((h % q) * R64[j] + l % q) % q : l % q;
        if (!QR[j][r]) return;
    }
    a->surv++;
    u128 s = isqrt128(N);
    if (s * s != N && (!a->best || N < a->best)) a->best = N;
}

/* window buffer of v values (descending), one per shift jj */
typedef struct { u128 *v; unsigned *r; u64 head, tail, cap; } buf_t;
static inline void bpush(buf_t *B, u128 x, unsigned rr) {
    if (B->tail - B->head == B->cap) {
        u64 nc = B->cap * 2; u128 *nv = malloc(nc * sizeof(u128)); unsigned *nr = malloc(nc * sizeof(unsigned));
        for (u64 k = B->head; k < B->tail; k++) { nv[k - B->head] = B->v[k % B->cap]; nr[k - B->head] = B->r[k % B->cap]; }
        free(B->v); free(B->r); B->v = nv; B->r = nr; B->tail -= B->head; B->head = 0; B->cap = nc;
    }
    B->r[B->tail % B->cap] = rr;
    B->v[B->tail++ % B->cap] = x;
}
/* residues of the list entries on the first 8 funnel rings, packed one byte per ring */
static unsigned char *QR3[8];      /* QR3[k][r] for r < 3q */
/* residue fields of a list entry: field 0 mod Q12 (bits 0-15), field 1 mod Q34 (bits 16-31),
   fields 2-5 the rings 5-8 (one byte each, bits 32-63) */
static int NFLD; static unsigned GM[6]; static int SH[6], WD[6]; static unsigned char *GT[6];
static inline unsigned fld(rword x, int f) { return (unsigned)(x >> SH[f]) & ((1u << WD[f]) - 1); }
static rword OFF[4];               /* packed (-jj*M) mod q */
static rword *pack_res(const u128 *v, u64 n) {
    rword *r = malloc(n * sizeof(rword));
    for (u64 i = 0; i < n; i++) { rword x = 0; for (int f = 0; f < NFLD; f++) x |= (rword)(unsigned)(v[i] % GM[f]) << SH[f]; r[i] = x; }
    return r;
}
static inline int pass4(rword ur, rword vr, rword off) {     /* every field (rings 1-8) */
    int ok = 1;
    for (int f = 0; f < NFLD; f++) ok &= GT[f][fld(ur, f) + fld(vr, f) + fld(off, f)];
    return ok;
}
static inline int pass_rest(rword ur, rword vr, rword off) { /* fields 2.. (rings 5-8) */
    int ok = 1;
    for (int f = 2; f < NFLD; f++) ok &= GT[f][fld(ur, f) + fld(vr, f) + fld(off, f)];
    return ok;
}

static volatile sig_atomic_t NSIG_ = 0;
static volatile int STOP = 0;

/* ---- sorted chunks ---- */
typedef struct { u128 *k, *k2; rword *r, *r2; u64 n, cap; } vec_t;
static void vec_push(vec_t *V, u128 key, rword r) {
    if (V->n == V->cap) {
        u64 nc = V->cap ? V->cap * 2 : 1 << 16;
        V->k = realloc(V->k, nc * sizeof(u128)); V->k2 = realloc(V->k2, nc * sizeof(u128));
        V->r = realloc(V->r, nc * sizeof(rword)); V->r2 = realloc(V->r2, nc * sizeof(rword));
        if (!V->k || !V->k2 || !V->r || !V->r2) { fprintf(stderr, "\nout of memory in a chunk buffer\n"); exit(1); }
        V->cap = nc;
    }
    V->k[V->n] = key; V->r[V->n++] = r;
}
/* LSD radix sort of (key - base) on 16-bit digits, keys in [base, base + span) */
/* keys in [base, base + span): LSD radix on the top TB bits of (key - base) in passes of 11
 * bits, then insertion sort inside each group of equal top bits */
static void ins_sort(u128 *k, rword *r, u64 n) {
    for (u64 i = 1; i < n; i++) {
        u128 x = k[i]; rword y = r[i]; u64 j = i;
        while (j > 0 && k[j - 1] > x) { k[j] = k[j - 1]; r[j] = r[j - 1]; j--; }
        k[j] = x; r[j] = y;
    }
}
static int cmp_kr(const void *a, const void *b) {
    u128 x = *(const u128 *)a, y = *(const u128 *)b; return x < y ? -1 : x > y;
}
static void vec_sort(vec_t *V, u128 base, u128 span) {
    if (V->n < 2) return;
    int bits = 0; while (bits < 128 && (span >> bits)) bits++;
    int lg = 0; while (lg < 63 && (1ULL << lg) < V->n) lg++;
    int tb = lg + 1; if (tb < 11) tb = 11; if (tb > bits) tb = bits;
    int lo = bits - tb;                                   /* sort on bits [lo, bits) */
    static __thread u64 cnt[2048];
    for (int sh = lo; sh < bits; sh += 11) {
        int w = bits - sh < 11 ? bits - sh : 11; unsigned msk = (1u << w) - 1;
        memset(cnt, 0, sizeof cnt);
        for (u64 i = 0; i < V->n; i++) cnt[(unsigned)((V->k[i] - base) >> sh) & msk]++;
        u64 s = 0; for (unsigned d = 0; d <= msk; d++) { u64 t = cnt[d]; cnt[d] = s; s += t; }
        for (u64 i = 0; i < V->n; i++) {
            u64 pos = cnt[(unsigned)((V->k[i] - base) >> sh) & msk]++;
            V->k2[pos] = V->k[i]; V->r2[pos] = V->r[i];
        }
        u128 *tk = V->k; V->k = V->k2; V->k2 = tk; rword *tr = V->r; V->r = V->r2; V->r2 = tr;
    }
    if (lo == 0) return;
    /* groups of equal top bits: insertion sort, or a full sort if a group is large */
    u64 g = 0;
    while (g < V->n) {
        u128 top = (V->k[g] - base) >> lo; u64 e = g + 1;
        while (e < V->n && ((V->k[e] - base) >> lo) == top) e++;
        if (e - g > 64) {
            struct { u128 k; rword r; } *t = malloc((e - g) * sizeof *t);
            for (u64 i = g; i < e; i++) { t[i - g].k = V->k[i]; t[i - g].r = V->r[i]; }
            qsort(t, e - g, sizeof *t, cmp_kr);
            for (u64 i = g; i < e; i++) { V->k[i] = t[i - g].k; V->r[i] = t[i - g].r; }
            free(t);
        } else if (e - g > 1) ins_sort(V->k + g, V->r + g, e - g);
        g = e;
    }
}
static inline rword addres(rword x, rword y) {
    rword out = 0;
    for (int f = 0; f < NFLD; f++) { unsigned t = fld(x, f) + fld(y, f); if (t >= GM[f]) t -= GM[f]; out |= (rword)t << SH[f]; }
    return out;
}
/* all x + y with x in X, y in Y and x + y in [lo, hi), unsorted */
static void gather(const u128 *X, const rword *RX, u64 nX, const u128 *Y, const rword *RY, u64 nY,
                   u128 lo, u128 hi, vec_t *V) {
    V->n = 0;
    for (u64 i = 0; i < nX; i++) {
        u128 x = X[i]; if (x >= hi) break;                 /* X sorted */
        u64 j = lo > x ? lower_b(Y, nY, lo - x) : 0;
        u128 lim = hi - x;
        rword rx = RX[i];
        for (; j < nY && Y[j] < lim; j++) vec_push(V, x + Y[j], addres(rx, RY[j]));
    }
}
static __thread vec_t TU, TV;

/* Profile (build with -DPROF): cycles read only at the borders of the stages of a chunk and
 * around emit() (1 pair in 256 reaches it); events counted in locals and added once per
 * chunk. Compare the projection of a -DPROF build with a plain build: they must agree within
 * the noise, or the profile is not to be trusted. */
#ifdef PROF
#include <x86intrin.h>
enum { P_GU, P_SU, P_GV, P_SV, P_JOIN, P_EMIT, P_N };
static unsigned long long PCYC[P_N], PEV_U, PEV_V, PEV_PAIR, PEV_MISS1, PEV_MISS2, PEV_CH;
#define PSTAMP(x) unsigned long long x = __rdtsc()
#define PADD(i, d) __atomic_fetch_add(&PCYC[i], (d), __ATOMIC_RELAXED)
#define PEVADD(v, d) __atomic_fetch_add(&v, (d), __ATOMIC_RELAXED)
#else
#define PSTAMP(x)
#define PADD(i, d)
#define PEVADD(v, d)
#endif
static int chunk(u128 U0, u128 U1, heap_t *HL, heap_t *HR, buf_t *BF, acc_t *a) {
    (void)HL; (void)HR; (void)BF;
    u128 W = HI - LO;
    if (NSIG_ || STOP) return 0;
#ifdef PROF
    unsigned long long pairs = 0, miss1 = 0, miss2 = 0, cemit = 0;
#endif
    PSTAMP(c0);
    gather(LA, RA, nA, LB, RB, nB, U0, U1, &TU);
    PSTAMP(c1);
    vec_sort(&TU, U0, U1 - U0);
    PSTAMP(c2);
    PADD(P_GU, c1 - c0); PADD(P_SU, c2 - c1); PEVADD(PEV_U, TU.n); PEVADD(PEV_CH, 1);
    for (int jj = 0; jj < 4; jj++) {
        u128 T = LO + (u128)jj * MM;
        if (T + W <= U0) continue;                          /* every v would be negative */
        u128 vlo = T > U1 - 1 ? T - (U1 - 1) : 0, vhi = T + W - U0;   /* v in [vlo, vhi) */
        if (vlo >= 2 * MM) continue;
        if (vhi > 2 * MM) vhi = 2 * MM;
        PSTAMP(v0);
        gather(LC, RC, nC, LD, RD, nD, vlo, vhi, &TV);
        PSTAMP(v1);
        PADD(P_GV, v1 - v0);
        if (!TV.n) continue;
        vec_sort(&TV, vlo, vhi - vlo);
        PSTAMP(v2);
        PADD(P_SV, v2 - v1); PEVADD(PEV_V, TV.n);
        /* u ascending; the valid v [T - u, T + W - u) slide down: two pointers from the top */
        u64 top = TV.n, bot = TV.n;                         /* v[bot..top) valid */
        for (u64 i = 0; i < TU.n; i++) {
            if (NSIG_ || STOP) return 0;
            u128 u = TU.k[i];
            if (T + W <= u) break;
            u128 lo_v = T > u ? T - u : 0, hi_v = T + W - u;
            while (top > 0 && TV.k[top - 1] >= hi_v) top--;
            if (bot > top) bot = top;
            while (bot > 0 && TV.k[bot - 1] >= lo_v) bot--;
            rword ur = TU.r[i];
            /* per u: the four first-ring tables shifted by the u and jj residues */
            const unsigned char *t0 = GT[0] + (fld(ur, 0) + fld(OFF[jj], 0));
            const unsigned char *t1 = GT[1] + (fld(ur, 1) + fld(OFF[jj], 1));
            u64 m1 = 0, m2 = 0, k = bot;
            for (; k < top; k++) {
                rword vr = TV.r[k];
                if (!(t0[vr & 0xFFFF] & t1[(vr >> 16) & 0xFFFF])) { m1++; continue; }
                if (!pass_rest(ur, vr, OFF[jj])) { m2++; continue; }
                emit(u + TV.k[k] - (u128)jj * MM, a);
            }
            a->matches += m1 + m2;
#ifdef PROF
            pairs += top - bot; miss1 += m1; miss2 += m2;
#endif
        }
        PSTAMP(v3);
        PADD(P_JOIN, v3 - v2);
    }
#ifdef PROF
    PADD(P_EMIT, cemit); PEVADD(PEV_PAIR, pairs); PEVADD(PEV_MISS1, miss1); PEVADD(PEV_MISS2, miss2);
#endif
    return 1;
}
#if 0
static int chunk_heap(u128 U0, u128 U1, heap_t *HL, heap_t *HR, buf_t *BF, acc_t *a) {
    u128 W = HI - LO;
    up_init(HL, U0);
    int act[4];
    for (int jj = 0; jj < 4; jj++) {
        u128 T = LO + (u128)jj * MM;
        BF[jj].head = BF[jj].tail = 0;
        /* v needed: [T - u, T + W - u) for u in [U0, U1);  v < 2M */
        act[jj] = !(T + W <= U0) && !(T >= U1 - 1 + 2 * MM);
        if (act[jj]) down_init(&HR[jj], T + W > U0 ? T + W - U0 - 1 : 0);
    }
    while (HL->n && HL->h[0].key < U1) {
        if (NSIG_ || STOP) return 0;                   /* Ctrl+C / bench time up: drop this chunk */
        u128 u = HL->h[0].key;
        unsigned ur;
        { unsigned x = RA[HL->h[0].i], y = RB[HL->h[0].j]; ur = 0;
          for (int k = 0; k < NF4; k++) { unsigned t = ((x >> (8*k)) & 255) + ((y >> (8*k)) & 255); if (t >= (unsigned)FQ4[k]) t -= FQ4[k]; ur |= t << (8*k); } }
        for (int jj = 0; jj < 4; jj++) {
            if (!act[jj]) continue;
            u128 T = LO + (u128)jj * MM;
            if (T + W <= u) continue;
            u128 vlo = T > u ? T - u : 0, vhi = T + W - u;          /* [vlo, vhi) */
            heap_t *H = &HR[jj]; buf_t *B = &BF[jj];
            while (H->n && H->h[0].key >= vlo) {
                unsigned x = RC[H->h[0].i], y = RD[H->h[0].j], vr = 0;
                for (int k = 0; k < NF4; k++) { unsigned t = ((x >> (8*k)) & 255) + ((y >> (8*k)) & 255); if (t >= (unsigned)FQ4[k]) t -= FQ4[k]; vr |= t << (8*k); }
                bpush(B, H->h[0].key, vr); down_next(H);
            }
            while (B->head < B->tail && B->v[B->head % B->cap] >= vhi) B->head++;
            for (u64 k = B->head; k < B->tail; k++) {
                u128 v = B->v[k % B->cap];
                if (v < vlo) break;
                if (!pass4(ur, B->r[k % B->cap], OFF[jj])) { a->matches++; continue; }
                emit(u + v - (u128)jj * MM, a);
            }
        }
        up_next(HL);
    }
    return 1;
}
#endif

static int stage_lo, stage_hi;
static char WTAG[160];   /* window mode: "<LO>_<HI>", else empty */

/* ---- checkpoints: a stage is cut into chunks of the u range; the set of finished chunks and
   the partial result (least non-square survivor, counts) is saved every minute and on Ctrl+C,
   to drum4_p<p>_e<stage>.ckpt in the current folder. A restart with the same arguments skips the
   finished chunks; a finished stage is read back without recomputing. ---- */
static void on_signal(int sig) { (void)sig; if (++NSIG_ >= 2) _exit(130); }
static void u128_str(u128 v, char *out) {
    char b[64]; int i = 63; b[i] = 0;
    if (!v) { strcpy(out, "0"); return; }
    while (v) { b[--i] = '0' + (int)(v % 10); v /= 10; }
    strcpy(out, b + i);
}
static u128 str_u128(const char *s) { u128 v = 0; while (*s >= '0' && *s <= '9') v = v * 10 + (u128)(*s++ - '0'); return v; }
static void ckpt_save(const char *path, const char *head, int complete, u128 best, u64 surv, u64 matches,
                      const unsigned char *dn, u64 nch) {
    char tmp[300], bs[64]; snprintf(tmp, sizeof tmp, "%s.tmp", path); u128_str(best, bs);
    FILE *f = fopen(tmp, "w"); if (!f) { perror("checkpoint"); return; }
    fprintf(f, "%s\ncomplete=%d\nbest=%s\nsurv=%llu\nmatches=%llu\n", head, complete, bs,
            (unsigned long long)surv, (unsigned long long)matches);
    for (u64 i = 0; i < nch; i += 4) {
        int v = 0; for (int k = 0; k < 4 && i + k < nch; k++) v |= (dn[i + k] ? 1 : 0) << k;
        fputc("0123456789abcdef"[v], f);
    }
    fputc('\n', f);
    if (fflush(f) == 0 && fclose(f) == 0) rename(tmp, path); else perror("checkpoint");
}
/* one line per run end (finished, interrupted or bench) in drum_progress.log */
static void progress_log(const char *what, const char *tag, u64 done, u64 nch, double secs, u128 best, u64 surv) {
    FILE *lg = fopen("drum_progress.log", "a"); if (!lg) return;
    char bs[64]; u128_str(best, bs);
    time_t t = time(NULL); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
    fprintf(lg, "%s  drum9  %-11s %s  chunks %llu/%llu (%.4f %%)  this run %.0f s  survivors %llu  least non-square %s\n",
            ts, what, tag, (unsigned long long)done, (unsigned long long)nch, 100.0 * done / nch, secs,
            (unsigned long long)surv, best ? bs : "none");
    fclose(lg);
}
/* returns 1 and fills the state when the file exists and belongs to this very stage */
static int ckpt_load(const char *path, const char *head, int *complete, u128 *best, u64 *surv, u64 *matches,
                     unsigned char *dn, u64 nch) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    size_t cap = nch / 4 + 1024; char *line = malloc(cap);   /* the bitmap line: nch/4 hex digits */
    int ok = 0;
    if (line && fgets(line, (int)cap, f) && strncmp(line, head, strlen(head)) == 0 && line[strlen(head)] == '\n') {
        char bs[80]; unsigned long long a, b;
        if (fscanf(f, "complete=%d\nbest=%70s\nsurv=%llu\nmatches=%llu\n", complete, bs, &a, &b) == 4) {
            *best = str_u128(bs); *surv = a; *matches = b;
            if (fgets(line, (int)cap, f) && strlen(line) >= (nch + 3) / 4) {
                for (u64 i = 0; i < nch; i++) {
                    char ch = line[i / 4]; int v = ch <= '9' ? ch - '0' : ch - 'a' + 10;
                    dn[i] = (v >> (i % 4)) & 1;
                }
                ok = 1;
            }
        }
    }
    fclose(f); free(line);
    if (!ok) fprintf(stderr, "  checkpoint %s belongs to another run or is damaged, not used\n", path);
    return ok;
}

/* bench mode: BENCH=<seconds> in the environment. The stage runs its work units in a
   scrambled order, stops after that many seconds and prints the projected stage time. */
static double BENCH = 0;
static u64 gcd64(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
static u64 perm_k(u64 n) { if (n < 3) return 1; u64 k = (u64)(n * 0.6180339887) | 1; while (gcd64(k, n) != 1) k += 2; return k % n ? k % n : 1; }
static inline u64 scramble(u64 x, u64 n, u64 k) { return BENCH ? (u64)(((u128)x * k) % n) : x; }
static void bench_report(double setup, double work, u64 done, u64 total) {
    double f = (double)done / (double)total;
#ifdef PROF
    { unsigned long long t = 0; for (int i = 0; i < P_N; i++) t += PCYC[i];
      unsigned long long join = PCYC[P_JOIN] - PCYC[P_EMIT];   /* join includes emit */
      double c[P_N] = { PCYC[P_GU], PCYC[P_SU], PCYC[P_GV], PCYC[P_SV], (double)join, PCYC[P_EMIT] };
      double all = c[0] + c[1] + c[2] + c[3] + c[4] + c[5]; (void)t;
      const char *nm[P_N] = { "gather u", "sort u", "gather v", "sort v", "join+rings1-8", "emit (rings 9+)" };
      printf("PROF share of the cycles inside chunks:\n");
      for (int i = 0; i < P_N; i++) printf("PROF   %-16s %5.1f %%\n", nm[i], 100 * c[i] / all);
      unsigned long long pass4 = PEV_PAIR - PEV_MISS1, emits = pass4 - PEV_MISS2;
      printf("PROF chunks %llu  u %.3e  v %.3e  pairs %.3e  pass rings1-4 %.3e (1/%.1f)  emit %.3e (1/%.1f)\n",
             PEV_CH, (double)PEV_U, (double)PEV_V, (double)PEV_PAIR, (double)pass4,
             (double)PEV_PAIR / (pass4 ? pass4 : 1), (double)emits, (double)PEV_PAIR / (emits ? emits : 1));
      printf("PROF cycles per pair (join+rings1-8): %.1f  per emit: %.1f  per u (gather+sort): %.1f  per v: %.1f\n",
             c[4] / (PEV_PAIR ? PEV_PAIR : 1), c[5] / (emits ? emits : 1),
             (c[0] + c[1]) / (PEV_U ? PEV_U : 1), (c[2] + c[3]) / (PEV_V ? PEV_V : 1)); }
#endif
    printf("BENCH stage=2^%d..2^%d  setup=%.2fs  work=%.2fs  done=%.4f%%  projected_stage=%.1fs\n",
           stage_lo, stage_hi, setup, work, 100 * f, setup + (f > 0 ? work / f : 1e30));
    fflush(stdout); exit(0);
}

static u128 stage(u128 lo, u128 hi, int np, int threads, int hlog, int slog, u64 *surv, u64 *matches, char *info) {
    double tsetup = omp_get_wtime();
    /* choose the drum size by a cost model: heap pops ~ 2 sqrt(all) (+ 4 v streams), output m */
    double best = 1e300; int bq = -1;
    { long double M = 8, all = 1;
      for (int nq = 0; nq < np; nq++) {
          M *= PR[nq]; all *= (PR[nq] - 1) / 2;
          if (M < (long double)hi) continue;
          if (M > ldexpl(1, 124)) break;
          long double cap = ldexpl(1, hlog + slog);             /* largest side the memory allows */
          long double side = sqrtl(all); if (2 * side > cap) continue;   /* the A,B side holds 2 sqrt(all) */
          long double m = (long double)(hi - lo) * all / M;
          double cost = (double)(side * 2 * 13 + side / 2 * 4 * 13 + m * 1);
          if (cost < best) { best = cost; bq = nq; }
      } }
    if (getenv("DRUM_Q")) { int fq = atoi(getenv("DRUM_Q")); for (int j = 0; j < np; j++) if (PR[j] == fq) bq = j; }
    if (bq < 0) { fprintf(stderr, "no drum fits 2^%d with p=%d (raise p or memory)\n", stage_hi, PR[np - 1]); exit(1); }
    int nq = bq + 1;
    u128 M = 8; for (int j = 0; j < nq; j++) M *= PR[j];
    MM = M; LO = lo; HI = hi; F0 = nq; F1 = np;
    /* split rings: L side (A,B) gets ~2 sqrt(all), R side (C,D) ~ sqrt(all)/2;
       inside a side the heap list takes rings while it stays <= 2^hlog */
    long double all = 1; for (int j = 0; j < nq; j++) all *= (PR[j] - 1) / 2;
    long double tL = 2 * sqrtl(all), sL = 1, sR = 1;
    int side[NPR];
    for (int j = nq - 1; j >= 0; j--) {
        long double k = (PR[j] - 1) / 2;
        if (sL * k <= tL) { side[j] = 0; sL *= k; } else { side[j] = 1; sR *= k; }
    }
    int qa[NPR], ja[NPR], na = 0, qb[NPR], jb[NPR], nb = 0, qc[NPR], jc[NPR], nc = 0, qd[NPR], jd[NPR], nd = 0;
    long double hA = 1, hC = 1;
    qa[na] = 8; ja[na++] = -1;
    for (int j = 0; j < nq; j++) {
        long double k = (PR[j] - 1) / 2;
        if (side[j] == 0) {
            if (hA * k <= ldexpl(1, hlog)) { hA *= k; qa[na] = PR[j]; ja[na++] = j; }
            else { qb[nb] = PR[j]; jb[nb++] = j; }
        } else {
            if (hC * k <= ldexpl(1, hlog)) { hC *= k; qc[nc] = PR[j]; jc[nc++] = j; }
            else { qd[nd] = PR[j]; jd[nd++] = j; }
        }
    }
    LA = sums(qa, ja, na, M, &nA); LB = sums(qb, jb, nb, M, &nB);
    LC = sums(qc, jc, nc, M, &nC); LD = sums(qd, jd, nd, M, &nD);
    NF4 = 0; while (NF4 < 8 && F0 + NF4 < F1 && PR[F0 + NF4] < 170) NF4++;
    for (int k = 0; k < 8; k++) {
        free(QR3[k]); QR3[k] = 0;
        if (k < NF4) { int q = PR[F0 + k]; FQ4[k] = q; QR3[k] = calloc(3 * q + 4, 1); for (int r = 0; r < 3 * q; r++) QR3[k][r] = QR[F0 + k][r % q]; }
        else if (k < 4) { QR3[k] = malloc(768); memset(QR3[k], 1, 768); }   /* fewer than 4 rings: pass all */
    }
    /* fields: rings 1-2 and 3-4 by the CRT (a missing ring counts as modulus 1), 5-8 a byte each */
    for (int f = 0; f < 6; f++) { free(GT[f]); GT[f] = 0; }
    NFLD = 2 + (NF4 > 4 ? NF4 - 4 : 0);
    for (int f = 0; f < NFLD; f++) {
        int r0 = f < 2 ? 2 * f : f + 2, r1 = f < 2 ? 2 * f + 1 : -1;   /* rings of the field */
        unsigned q0 = r0 < NF4 ? (unsigned)FQ4[r0] : 1, q1 = (r1 >= 0 && r1 < NF4) ? (unsigned)FQ4[r1] : 1;
        GM[f] = q0 * q1; SH[f] = f < 2 ? 16 * f : 32 + 8 * (f - 2); WD[f] = f < 2 ? 16 : 8;
        GT[f] = calloc(3 * GM[f] + 4, 1);
        for (unsigned x = 0; x < 3 * GM[f]; x++)
            GT[f][x] = (r0 < NF4 ? QR[F0 + r0][x % q0] : 1) & ((r1 >= 0 && r1 < NF4) ? QR[F0 + r1][x % q1] : 1);
    }
    for (int jj = 0; jj < 4; jj++) { rword o = 0; for (int f = 0; f < NFLD; f++) { u64 g = GM[f]; u64 mg = (u64)(M % g); o |= (rword)((g - (jj * mg) % g) % g) << SH[f]; } OFF[jj] = o; }
    RA = pack_res(LA, nA); RB = pack_res(LB, nB); RC = pack_res(LC, nC); RD = pack_res(LD, nD);
    sprintf(info, "drum to %d (A %.0e B %.0e C %.0e D %.0e = %.1e states)", PR[nq - 1],
            (double)nA, (double)nB, (double)nC, (double)nD, (double)nA * nB * nC * nD);
    fprintf(stderr, "\r  [2^%d .. 2^%d]  %s\n", stage_lo, stage_hi, info);
    /* chunks of the u range [0, 2M) */
    long double pops = (long double)nA * nB + 2.0L * nC * nD;          /* rough heap work of the stage */
    /* checkpoints for long stages, bench runs included: chunks a bench finishes are done work */
    int use_ck = stage_hi >= 60 && !getenv("NO_CKPT");
    u64 nch = use_ck ? 4096 : (u64)threads * 64;      /* with checkpoints: independent of threads */
    { long double per = (long double)(getenv("CHUNK_U") ? atof(getenv("CHUNK_U")) : 4194304.0);
      long double ucount = (long double)nA * nB;     /* u values over the whole [0, 2M) */
      if (ucount / nch > per) nch = (u64)(ucount / per); (void)pops; }
    u128 step = (2 * M) / nch + 1;
    u128 bestN = 0; u64 S = 0, Mt = 0, done = 0;
    double t0 = omp_get_wtime(), tlast = t0, setup = t0 - tsetup;
    u64 PK = perm_k(nch);
    unsigned char *dn = calloc(nch, 1);
    char ckpath[256], head[256];
    if (WTAG[0]) {
        snprintf(ckpath, sizeof ckpath, "drum_p%d_w%s.ckpt", PR[np - 1], WTAG);
        snprintf(head, sizeof head, "drum-ckpt 2 p=%d window=%s nq=%d A=%llu B=%llu C=%llu D=%llu nch=%llu",
                 PR[np - 1], WTAG, nq, (unsigned long long)nA, (unsigned long long)nB,
                 (unsigned long long)nC, (unsigned long long)nD, (unsigned long long)nch);
    } else {
        snprintf(ckpath, sizeof ckpath, "drum_p%d_e%d.ckpt", PR[np - 1], stage_lo);
        snprintf(head, sizeof head, "drum-ckpt 2 p=%d lo=2^%d hi=2^%d nq=%d A=%llu B=%llu C=%llu D=%llu nch=%llu",
                 PR[np - 1], stage_lo, stage_hi, nq, (unsigned long long)nA, (unsigned long long)nB,
                 (unsigned long long)nC, (unsigned long long)nD, (unsigned long long)nch);
    }
    if (use_ck) {
        int complete = 0;
        if (ckpt_load(ckpath, head, &complete, &bestN, &S, &Mt, dn, nch)) {
            for (u64 i = 0; i < nch; i++) done += dn[i];
            if (complete) {
                fprintf(stderr, "\r  [2^%d .. 2^%d]  read from %s (stage already finished)\n", stage_lo, stage_hi, ckpath);
                free(dn); free(LA); free(LB); free(LC); free(LD); free(RA); free(RB); free(RC); free(RD);
                *surv = S; *matches = Mt; return bestN;
            }
            fprintf(stderr, "\r  [2^%d .. 2^%d]  resuming from %s: %llu of %llu chunks done\n", stage_lo, stage_hi,
                    ckpath, (unsigned long long)done, (unsigned long long)nch);
        }
    }
    u64 done0 = done;                                 /* chunks finished before this run */
    char tag[200];
    if (WTAG[0]) snprintf(tag, sizeof tag, "p=%d window %s", PR[np - 1], WTAG);
    else snprintf(tag, sizeof tag, "p=%d stage 2^%d..2^%d", PR[np - 1], stage_lo, stage_hi);
    double tsave = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        heap_t HL, HR[4]; buf_t BF[4]; acc_t a = {0, 0, 0};
        HL.h = malloc(nA * sizeof(hnode));
        for (int k = 0; k < 4; k++) { HR[k].h = malloc(nC * sizeof(hnode)); BF[k].cap = 1024; BF[k].v = malloc(1024 * sizeof(u128)); BF[k].r = malloc(1024 * sizeof(unsigned)); }
        #pragma omp for schedule(dynamic, 1)
        for (u64 cc = 0; cc < nch; cc++) {
            if (STOP || NSIG_) continue;
            u64 c = scramble(cc, nch, PK);
            if (dn[c]) continue;
            u128 U0 = step * c, U1 = U0 + step; if (U1 > 2 * M) U1 = 2 * M;
            acc_t ca = {0, 0, 0};
            if (U0 < U1 && !chunk(U0, U1, &HL, HR, BF, &ca)) continue;   /* interrupted: not counted */
            #pragma omp critical
            {
                S += ca.surv; Mt += ca.matches;
                if (ca.best && (!bestN || ca.best < bestN)) bestN = ca.best;
                dn[c] = 1; done++;
                double now = omp_get_wtime();
                if (BENCH && now - t0 > BENCH) STOP = 1;
                if (now - tlast > 2.0) {                /* any thread reports, so the line never freezes */
                    double f = (double)done / nch, el = now - t0;
                    fprintf(stderr, "\r  [2^%d .. 2^%d]  %5.1f%%  %6.0fs  ETA %6.0fs   ", stage_lo, stage_hi, 100 * f, el, el * (1 - f) / f);
                    tlast = now;
                }
                if (use_ck && now - tsave > 60) { ckpt_save(ckpath, head, 0, bestN, S, Mt, dn, nch); tsave = now; }
            }
        }
        (void)a;
        free(HL.h); for (int k = 0; k < 4; k++) { free(HR[k].h); free(BF[k].v); free(BF[k].r); }
    }
    if (BENCH) {
        if (use_ck) {
            ckpt_save(ckpath, head, done == nch, bestN, S, Mt, dn, nch);
            progress_log("bench", tag, done, nch, omp_get_wtime() - t0, bestN, S);
        }
        bench_report(setup, omp_get_wtime() - t0, done - done0, nch);
    }
    if (use_ck) {
        if (NSIG_) {
            ckpt_save(ckpath, head, 0, bestN, S, Mt, dn, nch);
            progress_log("interrupted", tag, done, nch, omp_get_wtime() - t0, bestN, S);
            fprintf(stderr, "\n  interrupted: %llu of %llu chunks saved in %s; run the same command to resume\n",
                    (unsigned long long)done, (unsigned long long)nch, ckpath);
            exit(130);
        }
        ckpt_save(ckpath, head, 1, bestN, S, Mt, dn, nch);
        progress_log("finished", tag, done, nch, omp_get_wtime() - t0, bestN, S);
        FILE *lg = fopen("drum_results.log", "a");
        if (lg) { char bs[64]; u128_str(bestN, bs);
                  if (WTAG[0])
                      fprintf(lg, "p=%d window %s  %.1fs this run  survivors %llu  least non-square %s\n", PR[np - 1],
                              WTAG, omp_get_wtime() - t0, (unsigned long long)S, bestN ? bs : "none");
                  else
                      fprintf(lg, "p=%d stage 2^%d..2^%d  %.1fs this run  survivors %llu  least non-square %s\n", PR[np - 1],
                              stage_lo, stage_hi, omp_get_wtime() - t0, (unsigned long long)S, bestN ? bs : "none");
                  fclose(lg); }
    }
    free(dn);
    free(LA); free(LB); free(LC); free(LD); free(RA); free(RB); free(RC); free(RD);
    *surv = S; *matches = Mt;
    return bestN;
}

int main(int argc, char **argv) {
    init_primes();
    if (getenv("BENCH")) BENCH = atof(getenv("BENCH"));
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    int p = argc > 1 ? atoi(argv[1]) : 199;
    int threads = argc > 2 ? atoi(argv[2]) : omp_get_max_threads();
    int e0 = argc > 3 ? atoi(argv[3]) : 0;
    int hlog = argc > 4 ? atoi(argv[4]) : 16;
    int slog = argc > 5 ? atoi(argv[5]) : 26;
    int np = 0; while (np < NPR && PR[np] <= p) np++;
    for (int j = 0; j < NPR; j++) { u128 t = ((u128)1 << 64) % PR[j]; R64[j] = (u64)t; }
    double t0 = omp_get_wtime();
    u128 lo = 1, hi = 1 << 10, found = 0; u64 surv, matches;
    if (e0 >= 10) { lo = (u128)1 << e0; hi = lo * 2; }
    char info[256];
    if (argc > 7) {                                   /* window mode: one stage [LO, HI) */
        lo = str_u128(argv[6]); hi = str_u128(argv[7]);
        if (hi <= lo) { fprintf(stderr, "window: need LO < HI\n"); return 1; }
        snprintf(WTAG, sizeof WTAG, "%s_%s", argv[6], argv[7]);
        stage_lo = (int)log2l((long double)lo); stage_hi = (int)ceill(log2l((long double)hi));
        found = stage(lo, hi, np, threads, hlog, slog, &surv, &matches, info);
        fprintf(stderr, "\r  window done in %.1fs, %s, out of drum %.2e, survivors %llu\n",
                omp_get_wtime() - t0, info, (double)matches, (unsigned long long)surv);
        printf("p=%d  window [%s, %s)  least non-square candidate=", p, argv[6], argv[7]);
        if (found) print128(found); else fputs("none", stdout);
        printf("  time=%.2fs  threads=%d\n", omp_get_wtime() - t0, threads);
        return 0;
    }
    while (!found) {
        stage_lo = (int)(log2l((long double)lo) + 0.5); stage_hi = (int)(log2l((long double)hi) + 0.5);
        double ts = omp_get_wtime();
        found = stage(lo, hi, np, threads, hlog, slog, &surv, &matches, info);
        if (stage_hi >= 30)
            fprintf(stderr, "\r  [2^%d .. 2^%d]  done in %.1fs, %s, out of drum %.2e, survivors %llu%s\n",
                    stage_lo, stage_hi, omp_get_wtime() - ts, info, (double)matches,
                    (unsigned long long)surv, found ? "  -> found" : "");
        if (!found) { lo = hi; hi *= 2; }
    }
    double dt = omp_get_wtime() - t0;
    printf("p=%d  L_p=", p); print128(found);
    printf("  time=%.2fs  searched up to 2^%d  threads=%d%s\n", dt,
           (int)(log2l((long double)hi) + 0.5), threads, e0 >= 10 ? "  (started at 2^e0)" : "");
    return 0;
}
