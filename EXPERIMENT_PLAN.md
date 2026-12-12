# CSDS 423 | CBFT project plan

**Research question** — How does the amount of clean fine-tuning data affect whether connectivity-based fine-tuning (CBFT) outperforms ordinary fine-tuning (FT) at a high learning rate?

We hypothesize that as more clean data become available, high-learning-rate FT will reduce reliance on the cue while preserving clean accuracy, narrowing any advantage of CBFT. We’ll also explore whether models with similar accuracy and cue reliance are linearly connected.

## Responsibilities and progress

- [x] **Owen** completed the first 24 runs for seed 0 using 2,500–20,000 clean images.
- [ ] **Elvin** will replicate the paper’s CIFAR-10 experiment with 90% cues and run the additional learning rates (A).
- [ ] **Owen** will finish the remaining pretraining seeds for the original sample sizes and run FT and CBFT on the smaller nested subsets (B).
- [ ] **Elvin** will design the loss-barrier analysis, then run it using the saved checkpoints (C).
- [ ] **Together**, we’ll summarize the results across seeds and compare them with the paper.

Before launching the full grid, we’ll agree on which checkpoints to retain for C. Each saved model should be traceable to its pretrained checkpoint, data split, seed, subset size, draw, method and learning rate.

## Shared training design

We’ll use ResNet-18 on CIFAR-10 with class-dependent 3 × 3 box cues on 90% of pretraining images in each class. We’ll reserve the official 10,000 test images for evaluation.

- **Methods and initial learning rates** — Both FT and CBFT at 0.001, 0.01 and 0.1 in A and B.
- **Training** — Three pretraining seeds (0, 1, 2), with 20 fine-tuning epochs and cosine learning rate decay as the starting protocol.
- **Paired comparisons** — For each split, seed, sample size and draw, all six configurations start from the same pretrained checkpoint and use the same clean images and evaluation conditions. CBFT also uses pretraining batches for its auxiliary losses.

| Experiment | Pretraining images | Clean fine-tuning images | Validation images | Planned fine-tuning runs |
|---|---:|---|---:|---:|
| A. Paper split | 47,500 | 2,500 | No separate set | 18 |
| B. Original sample sizes | 25,000 | 2,500, 5,000, 10,000, 20,000 | 5,000 | 72 including completed runs |
| B. Smaller sample sizes | Same checkpoints | 250, 500, 1,000 | Same 5,000 | 540 |

## A. Replication and additional learning rates — Elvin

We’ll follow Lubana et al., *Mechanistic Mode Connectivity*, Table 1 and Appendix B.2. The paper reports FT at 0.001 and 0.01 and CBFT at 0.01. Our three additional configurations include the high-learning-rate FT baseline omitted from Table 1.

We’ll reserve 2,500 clean images per seed, disjoint from pretraining as described in the paper. The inherited script samples with replacement, so we’ll verify the saved splits. We’ll check the remaining training and evaluation settings against the paper and pilot seed 0 before running seeds 1 and 2.

With no separate validation set, we’ll use the final fine-tuning epoch for all six configurations. We’ll keep test data out of checkpoint and learning rate selection.

### Running A on Markov

From the repository root with the Python 3.11.5 environment installed in `.venv`, submit `sbatch -A ACCOUNT replication.slurm` using the approved account. This runs only seed 0. Inspect `replication-JOBID-0.log`, training histories and `runs/replication/seed0/test/all_metrics.json`. After checking the pilot, submit `sbatch -A ACCOUNT --array=1-2 replication.slurm`. Each task requests one GPU for up to eight hours. Adjust the time limit based on pilot timings. On resubmission, completed stages are skipped. Move any incomplete stage directory aside before retrying.

The replication uses the paper’s disjoint split and the project’s per-update cosine schedule, 100 pretraining epochs and fixed 90% test cue coverage for C, RC and RI. The inherited authors’ script samples with replacement and steps the CBFT scheduler once per eligible batch after warmup. Our wrapper steps after each optimizer update, twice per CBFT batch. We retain the authors’ CBFT interpolation sampler (clipped to [0.25, 0.75]). These choices make A a replication of the experimental setting, not an exact reproduction of the original code.

## B. Smaller fine-tuning sets — Owen

We’ll reuse each seed’s existing 25,000-image pretrained checkpoint and keep its data partitions fixed. For each pretraining seed, we’ll generate **10 shuffles** (draw seeds 0–9) of the existing 2,500 clean images, shuffling separately within each class.

For each shuffle, we’ll take the first 25, 50 and 100 images per class. This keeps the subsets nested within each draw.

**250 ⊂ 500 ⊂ 1,000 ⊂ 2,500 ⊂ 5,000 ⊂ 10,000 ⊂ 20,000**

Images can recur across draws. Each subset contains unique images. The draws measure sensitivity to which examples we select from the original 2,500.

- Save draw indices separately to preserve the original checkpoint’s split hash.
- Keep the existing checkpoint rule of maximizing mean no-cue and randomized-cue validation accuracy.
- Pilot draw 0 and check runtime and convergence. At batch size 256, 250 examples give only one clean batch per epoch. Count the pilot toward the 10 draws if the protocol stays unchanged.
- Run 3 pretraining seeds × 10 shuffles × 3 sizes × 2 methods × 3 rates = **540 fine-tuning runs**.

## C. Linear loss-barrier checks — Elvin

**Status — The two comparisons are agreed on. The detailed protocol is still open.**

Elvin will check for a loss barrier along the straight line in weight space between each of these pairs.

| Model pair | Question |
|---|---|
| Original cue-trained model and ordinary FT model | When ordinary FT reduces cue reliance, does a barrier appear between the pretrained and fine-tuned models? |
| CBFT model and ordinary FT model | When the methods achieve similar clean and randomized-cue accuracy, is there still a barrier between them? |

Before running these checks, Elvin will specify which experiments, seeds, draws, sample sizes and learning rates to compare, how to match and align checkpoints, which evaluation conditions to use, where to sample the path and how to quantify a barrier. We’ll interpret the results alongside the counterfactual tests. A barrier-free path alone cannot establish mechanistic similarity.

## Shared analysis

- Compare CBFT at 0.01 with FT at 0.1 as the primary contrast. Report the full grid and compare methods at matched rates.
- Report no-cue and randomized-cue accuracy together. Check whether consistent-cue accuracy tracks clean accuracy and whether randomized-image accuracy approaches 10% chance.
- Compute paired differences in percentage points on identical draws. Average draws within each pretraining seed first. Show the three seed results, their mean and standard deviation, and within-seed variability.
- Plot accuracy against clean sample size for B. Report A separately alongside Table 1. When comparing A and B at 2,500 images, use matched final epochs if available and flag any differences in checkpoint selection.
