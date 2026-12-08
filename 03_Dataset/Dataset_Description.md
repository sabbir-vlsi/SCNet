# Fictional two-hour communication records

All 2,000 records were generated from random draws. A record represents an invented pair over 28 days. No identity, conversation text, verified behavioral history or relationship outcome exists. Routine names are scenario labels. Parameter ranges are assumptions, not empirical estimates of how people communicate.

## Loading

    import numpy as np
    z = np.load("Testing_Dataset/signals.npz", allow_pickle=False)
    counts, injection, routine = z["x"], z["y"], z["drift"]

x is the integer count per bin. y marks injected intervals. event is the integer type (0 none, 1 point, 2 context, 3 short, 4 long, 5 collective, 6 period, 7 burst, 8 disruption). drift marks s>0 including any smoothed shoulders. Evaluate drift FPR on drift & ~y and drift recall on drift & y. id is the independent NumPy default_rng seed. aux has axes [record, feature, bin]. Features are an exponential waiting-time proxy of mean 120/rate, lognormal response-delay proxy with log mean 3.1−0.35ℓ and log SD 0.58, and gamma duration with shape 2 and scale 1.7√rate. Units are minutes. These are simulated positive proxies, not timestamps of reconstructed conversations. Aux, masks, routine names, event metadata and generation seeds are never input to the models.

| Split | Seeds, inclusive | Records | With injections |
|---|---|---:|---:|
| Training | 110000–110999 | 1000 | 903 |
| Validation | 220000–220299 | 300 | 277 |
| Testing | 330000–330499 | 500 | 441 |
| OOD_Test | 440000–440199 | 200 | 179 |

Within validation, rows 0–149 select epochs and compare variants. Rows 150–299 set score cutoffs. Each manifest hash covers the little-endian int16 message count vector. The metadata events use type@start+length in zero-based bins with an exclusive stop. Width is the pre-smoothing rectangle. The two interventions have at least two intervening bins and may intersect benign changes.

## Generative equations

Let g(q)=A cos(q)+0.29 cos(2q+0.8) and θ=2πt/P+φ+0.15 sin(2πt/84+ψ). Draw b∼U(.55,2), A∼U(.35,1.05), c∼U(.1,.45), independent phases φ,ψ∼U(0,2π). Before interventions ℓ=b+g(θ+δs)+c cos(2πt/84+ψ)+a s+z−I, where z follows AR(1) with coefficient .62 and independent zero-mean Gaussian innovations of SD .26. Initial pre-record state is zero. The ordinary P=12. Draw onset uniformly from integers 18–225 and width 20–89. A fair coin applies a nine-point box average to s. In routine order exam, work, holiday, illness, travel, routine, level offsets are (−.75,−.25,.48,−.9,−.3,.2) plus U(−.35,.35) and shifts are (.45,1,.8,.2,1.9,1.3) with random sign. One to three ordinary inactivity intervals subtract U(.5,2) for 1–6 bins each.

With probability .90 insert two uniformly selected event types. v∼U(.65,1.65), sign ±, j is local bin. Add the following terms to ℓ.

| Type | Length | Log-rate increment |
|---|---|---|
| point | 1 | ±(v+.8) |
| context | 3–12 | g(θ+2.3)−g(θ) |
| short | 2–6 | ±v |
| long | 25–60 | ±v |
| collective | 8–26 | ±v(.4+.6 cos πj) |
| period | 14–46 | g(θ+.66j)−g(θ) |
| burst | 4–16 | (v+.55) times an independent Bernoulli(.45) |
| disruption | 6–35 | −v−1.1 |

Sample count ∼ Poisson(exp(clip(ℓ,−4,4.5))). The interval mask may be positive despite negligible or zero observable perturbation. A disturbance and ordinary change may cancel. This is intentional label ambiguity.

OOD uses P∼U(10,11), innovation SD .45, an added .7 in s starting at index 200, and lengths 60–96 for long and period events. It is a joint stress condition. No causal attribution to one factor follows. Run Dataset_Generation.py from the parent of 03_Dataset to reconstruct the archive in that folder. Avoid overwriting your only copy. Python and NumPy versions are recorded with the training code.
