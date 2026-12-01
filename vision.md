# Vision: Flow Matching for Stochastic Biofilm Front Dynamics

## Goal

Build a generative model that predicts the stochastic evolution of a growing two-population biofilm (drug-sensitive majority, resistant minority), before and after treatment. The model should produce ensembles of plausible futures from a given state, so we can estimate the distribution of population fates (e.g. which resistant sectors survive and take over after treatment), not just a single average prediction.

## Biological problem

- Time-lapse movies of an expanding two-population biofilm.
- Resistant cells start as a small minority and are carried along at the expanding front.
- Treatment stops growth of the sensitive population; small resistant patches at the periphery can then expand and take over.
- Key challenge: highly stochastic dynamics of a tiny subpopulation (a minority of pixels early on) determine the long-term fate after the environment changes. Standard pixel-level generative models and autoencoders tend to blur or discard such small features.

## Core approach

Use conditional flow matching to learn a stochastic transition model on a compact representation of the expanding front.

- **Model:** a neural velocity field v(x\_t, t, condition). Training pairs a noise sample x0 with a target state x1; the input is the straight-line blend x\_t = (1 - t) x0 + t x1, and the regression target is x1 - x0 (squared error loss).
- **Conditioning:** current front state, treatment status (on/off, time since treatment), and the time step to predict.
- **Generation:** start from noise, integrate the velocity field with an ODE solver (e.g. Euler, 10 to 50 steps) to produce the next state. Roll forward autoregressively. Sample many times from the same initial state to obtain an ensemble of futures.
- **Flow time sampling:** start with uniform t; later try logit-normal (as in Stable Diffusion 3) to focus on intermediate noise levels.
- **Optional later:** flow directly from current state to next state instead of from noise; minibatch optimal transport pairing for straighter flows.

## State representation

Work on the front rather than full images, since fate is decided at the periphery.

- **Front ring:** a fixed-length array of angular bins around the colony. Per bin store:
  - resistant fraction in \[0, 1\] (fractional occupancy, so sectors narrower than a bin are not lost), and
  - local front radius r(theta) (captures bulging of the front after treatment).
- **Resolution:** choose the number of bins so one bin is roughly one cell wide at the maximum radius reached in the data. Fractional occupancy acts as a safety net below that.
- **Interior context (optional):** a low-resolution 2D map of both populations behind the front, as extra conditioning, in case interior resistant cells matter after treatment.
- **Known limitations:** a radial parametrisation fails if the front folds back on itself (one angle hits the front twice). Fallback: describe the front as a closed curve sampled by arc length, with a variable-length model such as a transformer.
- Exploit symmetry: rotations (circular shifts of the ring) and reflections for data augmentation.

## Data and training plan

1. **Pretraining on cheap simulations:** Eden model, lattice / stepping-stone models, random walks of clonal boundaries on an expanding circular front. Generate large volumes with varied parameters, with and without treatment.
2. **Intermediate stage:** smaller set of costly agent-based simulations for higher fidelity.
3. **Fine-tuning on real data:** tens to about a hundred time-lapse movies, around 100 frames each. Extract front rings from segmented two-channel images (sector boundaries are clearly resolved). Consider freezing most of the network and adapting a small part to avoid overfitting.

- Mixing simulator types improves robustness to simulator-specific quirks and eases sim-to-real transfer.
- Using the same segmented ring representation for simulations and real data minimises the sim-to-real gap.

## Evaluation

Judge the model on biology, not pixel error.

- **Calibration on simulations:** rerun the simulator many times from the same initial state to get the true fate distribution; compare with the model's ensemble.
- **Fate statistics:** number of surviving resistant sectors over time, sector width distributions, time to takeover after treatment, probability of takeover per initial patch.
- **Front statistics:** boundary wandering (e.g. boundary displacement variance vs. radius), front roughness, bulge growth after treatment.
- Compare against real movies on the same statistics.

## Suggested first milestones

1. Simulator pipeline (start with stepping-stone or boundary random walks) that outputs front rings over time, with a treatment switch.
2. Ring extraction from segmented real movies, using the same format.
3. Baseline conditional flow matching model (1D circular convolutions or a small transformer over bins) predicting the next ring.
4. Autoregressive rollout and ensemble sampling; calibration check against repeated simulations.
5. Add radius profile and post-treatment dynamics; then multi-simulator pretraining and real-data fine-tuning.

## Open questions

- Do interior resistant cells contribute to takeover after treatment?
- How strongly do bulges deform the front, and is a radial parametrisation sufficient?
- Best time step between predicted frames, and how errors accumulate over long rollouts.
- Which simulator best matches real boundary statistics?
