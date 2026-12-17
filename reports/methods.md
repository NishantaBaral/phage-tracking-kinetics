# Inferring bond counts and binding kinetics from single-particle motion

**Nishanta Baral and Brenda Alvarez · Hackathon research report · 17 December 2026**

[Two-page summary](summary.pdf) · [Illustrated report](tracking.pdf) · [Analysis notebook](../notebooks/results.ipynb) · [Code and data requirements](../REPRODUCE.md)

## Abstract

Several bonds slow a particle moving on a membrane. The difficulty in reading the bond count from motion is that a slow step can also arise by chance, or because the particle itself moves slowly. We used a continuous-time hidden Markov model (HMM) with a separate mobility multiplier for each track. Across 1,109,999 observations in three labeled six-site movies, the model recovered **56.1% of counts exactly** and **96.9% within one bond**. A version with a common mobility scale recovered 49.1% exactly. In a separate comparison of the number of available sites, the likelihood-based decision was correct for 35 of 36 known movies. On three additional movies with known kinetics, the mean absolute percentage error was 5.6% for total bond loss and 47.5% for release alone. Both release and digestion remove a bond, so their individual rates are difficult to recover from motion.

Comparing the fitted rates across conditions, bond formation rises almost in proportion to LPS concentration while bond loss stays nearly constant. Conditions that share a particle type, site count and concentrations separate into two kinetic groups.

The submission contains predictions for every requested position. Of the 75 test movies, 63 were assigned six sites and 12 were assigned 18. The organizers hold the challenge answers.

## 1. Data and evaluation

The challenge supplies trajectories for 9NA and P22 particles on a supported lipid membrane containing lipopolysaccharide (LPS). Each record identifies a movie, track, frame, observation time and planar position. We estimate one positive integer bond count per record. We also estimate the initial formation rate, two loss rates and the diffusion coefficient associated with one anchor for each movie.

| Split | Movies | Tracks | Recorded positions | What is known |
|---|---:|---:|---:|---|
| Count examples | 3 | 1,412 | 1,109,999 | Per-position bond count |
| Kinetic examples | 3 | 1,987 | 1,091,224 | Four movie-level parameters |
| Main | 75 | 37,532 | 28,022,954 | Condition, including site count |
| Test | 75 | 39,750 | 28,189,652 | Timing, track count and labeling fraction |

**Count validation.** We rotated the held-out movie. Shared motion parameters were estimated from the other two labeled movies. For the held-out movie, we refitted the baseline mobility, formation rate and total loss rate using only its positions. All positions contribute equally to the pooled score. The three movies informed model development, so the evaluation describes performance on these examples and cannot establish performance across other conditions.

**Three different measurements.** Exact count accuracy asks whether the inferred number of bonds is correct at an observation. Site classification asks whether a movie allows six or 18 bonds. Model confidence is the probability assigned to a chosen count. These quantities have different denominators and cannot substitute for one another.

## 2. Statistical model

![State transitions for a six-site particle](../figures/states.png)

Let $K_t$ be the number of bonds and $N$ the maximum. For a positive state $k$, the rate of gaining one bond and the rate of losing one bond are

$$
q_{k,k+1}=k_{\mathrm{on}}(N-k)c(t), \qquad
q_{k,k-1}=(k_{\mathrm{off}}+k_{\mathrm{dig}})k.
$$

The relative amount of LPS available at the start is one. We use a steady level in the count decoder and investigate a falling level separately for the rate estimates. State zero is absorbing. The transition matrix over an observation gap of duration $\Delta t$ is $\exp(Q\Delta t)$ for the steady model. This allows several unobserved changes during a gap. A track ending more than three frames before the end of the movie is treated as a departure. End-of-movie tracks are censored. Unrelated tracking failures could violate this assumption.

For particle $i$, the effective diffusion coefficient is

$$
D_i(k)=\frac{m_i D_1}{1+\alpha(k-1)}.
$$

Here $m_i$ is fixed for that track, $D_1$ is the movie mobility scale and $\alpha$ controls the extra drag per bond. The labeled movies suggested about 13.5% particle-to-particle mobility variation. We integrate over seven possible log-mobility multipliers, using the likelihood of the entire track to weight each one.

Conditional on consecutive endpoint counts $a,b$, a displacement has a centered two-dimensional Gaussian approximation. Its variance per coordinate is

$$
v_{ab}=\big[D_i(a)+D_i(b)\big]\Delta t + 2\sigma^2.
$$

The first term approximates movement during the interval using endpoint diffusivities. The second represents position measurement error at both endpoints. This approximation does not integrate every possible intermediate motion path. We use forward and backward recursions to combine motion evidence with count transitions. The most probable marginal count at each position maximizes expected per-position correctness under the fitted model. The procedure uses future observations and is intended for offline analysis.

[HMM implementation](../src/hmm.py) · [Site comparison](../src/site_selection.py) · [Count fitting](../src/fit_movies.py)

## 3. Which observations are informative?

The selected HMM made **622,313 exact calls**. Its mean absolute error was 0.471 bonds. Adding track-specific mobility increased exact accuracy by 6.97 percentage points over the refitted shared-speed model. Selecting a whole trajectory by its joint probability gave 48.4% exact counts in a separate analysis. A neural correction fitted on two movies reached 48.3% and 44.8% in two training runs. Most of the decline occurred in the movie with slowly changing counts.

![Confusion matrix by true count](../figures/confusion.png)

The errors are asymmetric. Of 73,178 true six-bond observations, 38,968 were called five and 24,707 were called six. By contrast, 57,035 of 80,291 one-bond observations were correct. The fractional change in mobility between five and six bonds is small relative to random step variation.

| Local context | Positions | Exact | Within one |
|---|---:|---:|---:|
| Five consecutive frames with the same count | 792,419 | 58.8% | 97.7% |
| Five consecutive frames with a change | 194,183 | 45.2% | 93.8% |
| Track edge or gap | 123,397 | 55.6% | 96.2% |

The window comparison scores the center observation. Adjacent windows overlap, and observations from the same track share a motion history. The large position count therefore does not justify treating these as a million independent experiments.

**Event timing.** We matched changes in the predicted sequence one-to-one with changes in the same direction within two seconds in a contiguous segment. There were 9,125 matches out of 28,965 predicted changes and 60,005 observed changes. Precision was 31.5% and recall was 15.2%. Many counts are close to the truth even when the timing of transitions is poorly resolved.

**Calibration.** Mean confidence was 57.8%, about 1.7 points above observed accuracy. Among the 30,243 observations assigned more than 90% confidence, 95.1% were exact. We retained all observations for submission. The model’s average confidence is a useful diagnostic, with no claim that it establishes a mathematical ceiling.

[HMM results](../results/count_accuracy.csv) · [Historical comparisons](../experiments/results/comparison.csv) · [Network results](../experiments/results/network.csv) · [Window analysis](../results/by_window.csv) · [Confidence bands](../results/by_confidence_band.csv)

## 4. Deciding between six and 18 available sites

We sampled at most 250 tracks per movie using seed 157, fitted both site models to the same observations and compared their maximized log likelihoods. Both models use an initial state distribution derived from their fitted kinetics. We used the known site count for the actual main-set predictions. The comparison was evaluated on all ten known 18-site movies and two movies from each of the 13 six-site conditions.

| Known sites | Predicted six | Predicted 18 |
|---|---:|---:|
| Six | 26 | 0 |
| 18 | 1 | 9 |

Choosing six everywhere would classify 26 of these 36 movies correctly. The likelihood rule classified 35 correctly. This deliberately stratified sample has a greater share of 18-site movies than the main set. Its 97.2% classification rate should not be projected directly onto the test split.

![Impact of the chosen site model on simulated count accuracy](../figures/sites.png)

A separate simulation check comprised two six-site and four 18-site movies. All six site classifications were correct. On the four 18-site simulations the mean movie-level exact count accuracy rose from 6.2% with the six-site decoder to 29.5% with the 18-site decoder. Conversely, applying the 18-site decoder to the two six-site simulations reduced accuracy from 49.0% to 13.7%. The loss in either direction can be large. No real 18-site movie has count labels.

**Decision history.** The initial policy required perfect site validation. One false six-site decision meant every test movie would use six sites. The final policy requires perfect simulated classifications, convergence on both fits for every validation movie, no false 18-site classifications on known movies and better classification accuracy than always choosing six. If either fit fails to converge on a test movie, that movie uses six. This policy was chosen after looking at the validation results. Zero false positives among 26 movies does not guarantee zero false positives on new movies.

**Test movies.** Both fits converged on all 75. The comparison favored six sites in 63 and 18 sites in 12. Nine of the 12 had log likelihood gaps between 30 and 386. The other three were close calls, with gaps of 1.7, 8.5 and 8.7. For those three, the counts under the two site models agree at 89%, 82% and 67% of positions, so an error there would cost less than in a clear 18-site movie. The true site counts are hidden.

[Validation table](../results/site_validation.csv) · [Simulation summary](../results/site_simulations.csv) · [Policy implementation](../run_pipeline.py)

## 5. Estimating the four movie parameters

### How close were the four estimates?

We withheld one movie’s four known answers at a time. Each prediction used the saved six-site fit from positions alone. We calibrated diffusion on the other two examples and recomputed the shared LPS stock and pooled digestion share without the held-out movie. The formation adjustment used 20 separate main-set movies. The check represents the rule used where a movie has no depletion profile. It does not test the 13 movie-specific splits or the site classifier. All three examples informed model development.

| Parameter | Mean absolute log₁₀ error, all three | Mean absolute percentage error | Range of signed percentage errors |
|---|---:|---:|---:|
| Single-anchor diffusion | 0.0050 | 1.2% | −1.3% to +1.7% |
| Initial formation, adjusted | 0.0720 | 18.6% | −8.5% to +39.0% |
| Release | 0.2094 | 47.5% | −55.7% to +76.1% |
| Digestion | 0.5219 | 22.6% on two positive cases | −34.1% to −11.2% |

For each parameter, the organizer’s score averages $|\log_{10}((\hat x+\epsilon)/(x+\epsilon))|$ across movies. The offset is 0.0001 for the rates and 0.001 for diffusion. Lower is better. Percentage errors require a positive reference value. **The third movie had zero digestion and a prediction of 0.00207 s⁻¹.** That case contributes to the log score and has no percentage error. Its total loss was only 1.4% low, yet release was 55.7% low because the model assigned part of that loss to digestion.

### What drove the errors?

**Formation and total loss.** In three different movies with known kinetic parameters, the initial steady-level fits underestimated formation by 0.7–9.4% and total loss by 1.4–10.9%. The challenge asks for the initial formation rate. As LPS is depleted, an average over the movie can underestimate that initial rate.

For 20 main-set movies we fitted an explicit time trend. For the others, a decline in the number of newly appearing particles between the first and last thirds of the movie provided a proxy. The correction was fitted on the 20 profiled movies. Holding one movie out at a time, the mean absolute log-base-10 discrepancy from the fitted initial rate declined from 0.148 to 0.081. This checks agreement with another estimate. The true initial rates in those 20 movies remain unknown.

The three known examples told a different story. The adjustment increased mean absolute percentage error from 4.6% to 18.6% and mean absolute log₁₀ error from 0.0205 to 0.0720. On the zero-digestion example the adjusted estimate was 39.0% high. A decline in observed landings can arise from sampling variation. We retained the existing adjustment to avoid selecting a rule on these three examples. Its benefit on the hidden movies remains uncertain.

**Release and digestion.** Both remove one bond, and at steady LPS levels only the sum enters the count transitions. We examined how declining LPS affected new landings and bond gains. The resulting approximate profile ranges depend on a shared stock model and an allowance for error in the estimated depletion. Three movies had digestion-share ranges narrower than 35 percentage points, ten spanned 35 to under 70 points and seven spanned at least 70 points. The remaining 130 movies had no depletion profile.

For 13 movies, we used a movie-specific share. For the other 137, we assigned about 55% of total loss to digestion using the median from those 13 estimates and three known-rate examples. A movie with zero digestion can therefore receive a positive estimate. The local sensitivity table varies the split while holding total loss fixed. In the absence of a profile it spans the entire possible split.

**Diffusion.** We report $D_{\mathrm{anchor}}=D_1/0.824$ in µm²/s. The denominator is the mean calibration ratio estimated from the three known-rate movies. When each was calibrated using the other two, relative errors ranged from −1.3% to +1.7%. Only three observations support this check. Single-calibrator bounds show sensitivity to that choice and do not provide a complete confidence interval.

[Calibration check](../src/rate_checks.py) · [Four parameter scores](../results/kinetic_validation.csv) · [Steady estimates](../results/kinetic_errors.csv) · [Profile ranges](../src/profile_ranges.py) · [Sensitivity calculation](../src/analysis.py)

## 6. What the rates show across conditions

![Formation and loss against LPS concentration, and two kinetic groups with the same listed settings](../figures/kinetics.png)

These comparisons use the submitted estimates for main-set movies. Each condition has five movies, and the figure shows their median, smallest and largest values.

**Bond formation follows LPS.** We compared 9NA movies with six sites in C15, C09, C13 and C08, which span 0.167 to 6 times the reference LPS concentration. A straight-line fit to the logarithms of 20 movies gives $k_{\mathrm{on}}\propto[\mathrm{LPS}]^{1.08\pm0.03}$, where the uncertainty is the standard error of the slope. Median formation rises from 0.0027 to 0.131 s⁻¹. Median total loss stays between 0.014 and 0.018 s⁻¹. The mean count rises from 1.5 to 4.9 bonds.

**The exponent depends on the depletion correction.** The submitted formation rate refers to the start of the movie. Using the rates fitted under a steady LPS level, the exponent is 0.89 ± 0.06. Both values support a strong, roughly proportional dependence. They do not settle whether it is exactly proportional. C13 and C15 also have six times the reference particle concentration.

**Two groups share the same listed settings.** C04, C05, C09, C10, C11 and C12 all use 9NA with six sites at the reference concentrations. C05 has higher noise, and C10 and C11 have other frame times. C04 and C12 match C09 in every listed setting. Their median total loss is 0.0027 s⁻¹, against 0.0153 s⁻¹ in the other four, a ratio of 5.6. Median formation is 3.9 times lower. The largest loss rate in C04 and C12 is 0.0037 s⁻¹ and the smallest in the others is 0.0131 s⁻¹, so the 30 movies do not overlap. The organizers state that conditions with the same known settings can differ in what is unknown. The data do not tell us what that difference is.

**Digestion is visible where LPS runs down.** Between the first and last thirds of the movie, new landings fell by 26% in C02, 33% in C08 and 30% in C13. They changed by less than 1% in C15. The lower limit of the approximate 95% profile range for digestion is above zero in all 15 movies of C02, C08 and C13, with a median share of 57% of bond loss. In C15 no movie excludes zero. Landings also fell by 28% in C01, an 18-site condition for which we did not fit a depletion profile.

[Rates by condition](../results/condition_kinetics.csv) · [Fitted exponents and group ratios](../results/kinetic_findings.csv) · [Calculation](../src/findings.py)

## 7. Recording conditions and submission integrity

Among the main-set conditions, mean confidence was 71.2% at five frames per second in C10 and 40.5% at one frame every five seconds in C11. The high confidence of 82.5% in C15 accompanied a low mean estimated count of 1.48. Differences between conditions also reflect particle properties and experimental settings. These are descriptive comparisons without ground-truth scores.

The submission has 75 main-set and 75 test movies. Ten main-set movies and 12 test movies were fitted with 18 sites. The archive contains two parameter tables and 150 bond files with 56,212,606 positions. Each source track and frame appears once. The checks verify integer counts, allowed ranges, finite estimates and the organizer’s movie IDs and column order. No hidden score has been observed.

[Condition table](../results/conditions.csv) · [File checks](../src/quality.py) · [Reproduction guide](../REPRODUCE.md)
