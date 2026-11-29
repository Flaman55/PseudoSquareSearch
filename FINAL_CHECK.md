# L_379 window [10^25, 1.23 10^25): final check (2026-11-29)

drum11 finished the window on 2026-11-29 09:45 (Europe/Warsaw) after 127.4 h of computing in
11 runs (see RUN_REPORT.md):

    matches     8333099135024742
    survivors   32347117620
    non-squares 1
    squares     32347117619   (survivors - non-squares)
    least non-square  12299505549823064272744801

## Completeness check

Every n^2 with n odd and coprime to every odd prime <= 379 passes every test of the search, so
the survivors that are squares must be exactly these. Their number in the window was computed
twice, independently of the search program:

- checks/count_squares.c (segmented bit sieve over odd n, written by Claude Fable 5.1):
  32347117619.
- checks/verify_square_count.c (plain byte sieve over all n, written by Claude Opus 5.5) over
  n in [3162277660169, 3507135583351), 74 odd primes 3 .. 379; 8.5 min on 2 cores):
  32347117619.

Both equal the program's square count, so no part of the window was lost.

## Result

The only non-square that passes the tests for all odd primes up to 379 in [10^25, 1.23 10^25)
is N0 = 12299505549823064272744801 (N0 = 1 mod 8; a quadratic residue mod every odd prime up to
389; a non-residue mod 397). With Sorenson's bound L_379 > 10^25 (arXiv:1001.3316):

    L_379 = L_383 = L_389 = 12299505549823064272744801,   L_397 > 1.23 10^25.

N0 had been published before as an unverified candidate; this run shows that it is the least.

## Cross-check with the published GPU search (A. Eastwood)

Source: https://github.com/AlexanderEastwood/psuedosquares (commits of 2026-09-14), draft
certificate docs/certificate.json, status DRAFT_INDEPENDENT_REVIEW_PENDING. It reports a search
of [10^25 + 1, 2*10^25 + 1) in 7,716,406 GPU batches with five non-square survivors for p = 379:

    12299505549823064272744801   first failing prime 397   (N0)
    15650149438046685889225369   397
    16097006495958886408753441   383
    19836943388271112639203721   383
    19849113888816140052681001   389

- The arithmetic of all five was checked here (N = 1 mod 8, non-square, first failing prime as
  stated).
- Only N0 lies in our window [10^25, 1.23 10^25); our run found exactly one non-square there.
  The two searches agree.
- Its certificate reports 122,862,466,131 squares passing all tests in its interval. The same
  sieve (checks/verify_square_count.c with the interval changed to
  n in [3162277660169, 4472135955000)) gives 122,862,466,131: the reported count is the right one.
- In every batch of that certificate, passed = squares + found: no rejected candidates appear in
  the public part. Its full ledgers and GPU code are not public, so its coverage above 1.23 10^25
  (and its bound L_397 > 2 10^25) is not verified by this run.
