# PseudoSquareSearch: L_379 = L_383 = L_389

Author: Artur Flamandzki.

Paper: A. Flamandzki, *An independent exhaustive verification of L_379 = L_383 = L_389 =
12299505549823064272744801*, Zenodo, 2026, https://doi.org/10.5281/zenodo.24659268

The pseudosquare L_p is the least non-square N ≡ 1 (mod 8) that is a quadratic residue modulo
every odd prime q ≤ p. Sorenson (2010, arXiv:1001.3316) showed L_379 > 10^25. In 2026
A. Eastwood published the candidate

    N0 = 12299505549823064272744801

from a GPU search of [10^25, 2·10^25), with the minimum marked as pending independent review
(https://github.com/AlexanderEastwood/psuedosquares).

This repository contains an independent exhaustive search of the window
[10^25, 1.23·10^25) with a different method:

- N0 is the only non-square in the window that is a quadratic residue modulo every odd prime
  up to 379. It is a residue up to 389 and a non-residue mod 397.
- Completeness: every square n² with n odd and coprime to every odd prime ≤ 379 passes every
  test, so the search must report all of them. It reports 32,347,117,619 squares; two
  independent sieve programs (`checks/`) give the same number.

With Sorenson's bound this gives

    L_379 = L_383 = L_389 = 12299505549823064272744801,   L_397 > 1.23·10^25.

The run and the checks, including checks against Eastwood's published data, are in
[FINAL_CHECK.md](FINAL_CHECK.md); the log of every run is in [RUN_REPORT.md](RUN_REPORT.md).

## Contents

- `search/drum11.c`: the search program (meet-in-the-middle CRT drum over the primes up to 89,
  bit-parallel test of the primes 97 … 151, division by the primes 157 … 379).
- `search/drum9.c`: the earlier version that computed the first 4.46 % of the window; drum11
  resumed from its checkpoint. On 2,400 chunks of the window the two give identical counts
  of matches and survivors.
- `search/drum_p379_w…_12300000000000000000000000.ckpt`: the final checkpoint (`complete=1`;
  bitmap of all 8,495,188 chunks, counts of matches, survivors, non-squares).
- `search/drum_progress.log`, `search/drum_results.log`: the logs of the run.
- `search/make_run_report.py`: writes RUN_REPORT.md from the logs and the checkpoint.
- `checks/verify_square_count.c`, `checks/count_squares.c`: two independent counts of the
  squares that pass every test.
- `PseudoSquareSearch/DrumSquare.lean` (Lean 4.35.0 + Mathlib v4.35.0): the pseudosquare
  conditions are one condition, N a unit square modulo M = 8·∏q, which is what the drum
  enumerates.

## Reproduce

Linux or WSL, GCC. The four lists take about 2.5 GB of RAM; the run used 24 threads on a
64 GB machine:

    gcc -O3 -march=native -fopenmp search/drum11.c -o search/drum11 -lm
    cd search && ./drum11 379 24 0 20 26 10000000000000000000000000 12300000000000000000000000

The program resumes from the checkpoint of the same window; with the published checkpoint it
reports the finished result at once. To repeat the computation, start in an empty folder.
Single chunks can be checked without a checkpoint: `CHUNK_RANGE=3195297:3195298 ./drum11 …`
runs the chunk that holds N0.

Square counts:

    gcc -O3 -fopenmp checks/verify_square_count.c -o verify_square_count -lm && ./verify_square_count
    gcc -O2 checks/count_squares.c -o count_squares && ./count_squares 3162277660169 3507135583351 379

## Use of AI

The programs were written with Claude Opus 5.5 and Claude Fable 5.1 (Anthropic), under the
author's direction.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
