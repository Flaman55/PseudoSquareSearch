/* count_squares.c - exact count of the perfect squares that pass every test of the L_p search.
 *
 * A square n^2 is "1 mod 8 and a nonzero quadratic residue modulo every odd prime q <= p" exactly when
 * n is odd and coprime to every odd prime <= p.  This program counts such n in [a, b) with a segmented
 * bit sieve over odd numbers.  The count is an end-to-end checksum for the search: the number of perfect
 * squares that survive the whole funnel must equal it exactly.
 *
 *   gcc -O2 -o count_squares count_squares.c
 *   ./count_squares a b [p=379] [sums]   (n ranges over [a, b); n^2 in [LO,HI) <=> a = ceil(sqrt(LO)), b = ceil(sqrt(HI)))
 *
 * With a 4th argument "sums" it also prints three order-independent aggregates over the surviving n:
 *   sum of n mod 2^64, sum of n^2 mod 2^64 (= sum of the squares N themselves mod 2^64), xor of n.
 * A bare count can hide a lost square behind a duplicated or out-of-window one; these aggregates cannot
 * (except with probability ~2^-64), so compare them too.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEG_BITS (1u << 20)            /* odd numbers per segment: 128 KB of bits */

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s a b [p]\n", argv[0]); return 1; }
    unsigned long long a = strtoull(argv[1], 0, 10), b = strtoull(argv[2], 0, 10);
    int p = argc > 3 ? atoi(argv[3]) : 379;
    int sums = argc > 4;
    unsigned long long sum_n = 0, sum_n2 = 0, xor_n = 0;
    int primes[128], np = 0;
    for (int n = 3; n <= p; n += 2) {
        int ok = 1;
        for (int d = 3; d * d <= n; d += 2) if (n % d == 0) { ok = 0; break; }
        if (ok) primes[np++] = n;
    }
    unsigned long long first = a | 1ull;                     /* first odd n >= a */
    if (first >= b) { printf("0\n"); return 0; }
    unsigned long long total_odd = (b - first + 1) / 2;      /* odd n in [first, b) */
    static uint64_t seg[SEG_BITS / 64];
    unsigned long long count = 0;
    unsigned long long next[128];                            /* next index (in odd-number units) to strike, per prime */
    for (int i = 0; i < np; i++) {
        unsigned long long q = (unsigned long long)primes[i];
        unsigned long long r = first % q;                    /* want first + 2*i0 == 0 mod q */
        unsigned long long i0 = 0;
        if (r) {
            unsigned long long need = q - r;                 /* 2*i0 == need mod q */
            i0 = (need % 2 == 0) ? need / 2 : (need + q) / 2;
        }
        next[i] = i0;
    }
    for (unsigned long long base = 0; base < total_odd; base += SEG_BITS) {
        unsigned long long len = total_odd - base < SEG_BITS ? total_odd - base : SEG_BITS;
        memset(seg, 0, sizeof seg);
        for (int i = 0; i < np; i++) {
            unsigned long long q = (unsigned long long)primes[i], j = next[i];
            for (; j < base + len; j += q) seg[(j - base) >> 6] |= 1ull << ((j - base) & 63);
            next[i] = j;
        }
        unsigned long long words = len >> 6, struck = 0;
        for (unsigned long long w = 0; w < words; w++) struck += (unsigned long long)__builtin_popcountll(seg[w]);
        if (len & 63) struck += (unsigned long long)__builtin_popcountll(seg[words] & ((1ull << (len & 63)) - 1));
        count += len - struck;
        if (sums) {
            for (unsigned long long w = 0; w * 64 < len; w++) {
                uint64_t alive = ~seg[w];
                if ((w + 1) * 64 > len) alive &= (1ull << (len & 63)) - 1;
                while (alive) {
                    unsigned long long n = first + 2 * (base + w * 64 + (unsigned long long)__builtin_ctzll(alive));
                    sum_n += n; sum_n2 += n * n; xor_n ^= n;
                    alive &= alive - 1;
                }
            }
        }
    }
    if (sums) printf("%llu sum_n=%llu sum_n2=%llu xor_n=%llu\n", count, sum_n, sum_n2, xor_n);
    else printf("%llu\n", count);
    return 0;
}
