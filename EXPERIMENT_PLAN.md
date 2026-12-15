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

Run the attempted replication first, then repeat the protocol on the subset experiment. Within each seed and fine-tuning size, compare (1) pretrained vs. ordinary FT at LR 0.1, (2) pretrained vs. CBFT at LR 0.01, and (3) ordinary FT at 0.1 vs. CBFT at 0.01. Prioritize this prespecified contrast and show endpoint NC, RC and RI accuracies alongside the barriers to indicate cue reliance.

| Phase | Seeds and clean examples | Endpoint pairs | Aligned and unaligned paths |
|---|---|---:|---:|
| Replication | Seeds 0 and 2, 2,500 images, final epochs | 6 | 12 |
| Subset experiment | Seeds 0–2, 2,500 / 5,000 / 10,000 / 20,000 images, validation-selected FT and CBFT epochs | 36 | 72 |

1. Verify checkpoint provenance against the saved metrics. For the replication, locate the six checkpoints on Markov (three per successful seed). Keep the two phases separate even at 2,500 examples because they use different pretrained models and checkpoint rules.
2. For each pair, evaluate the raw path and a path with the second model aligned to the first using the authors’ ResNet activation matching in `find_permutation.res_permute`. Match on a fixed training calibration sample per seed, reuse the permutation across evaluation conditions, and verify endpoint logits are preserved within numerical tolerance. Use the authors’ linear interpolation treatment of weights and batch-normalization statistics.
3. Evaluate mean cross-entropy at 21 points from 0 to 1 in steps of 0.05, on identical held-out CIFAR-10 images under the existing correct-cue (90% coverage) and no-cue conditions.
4. For each seed, path and condition, let d(t) be the straight line between endpoint losses. Report B = max over the grid of [L(t) − d(t)] and rho_min = max(0, B − 1e−6) / mean(endpoint losses) for a positive denominator, following Stowell, Dragonnet paper, p. 18. Calculate each metric per seed before summarizing across seeds.
5. Plot the 21 losses and endpoint chord, with raw and aligned curves and separate panels by condition. Tabulate each seed’s B and rho_min and their across-seed means. Report agreement with intervention results as exploratory evidence; matching tests one candidate permutation.

## Shared analysis

- Compare CBFT at 0.01 with FT at 0.1 as the primary contrast. Report the full grid and compare methods at matched rates.
- Report no-cue and randomized-cue accuracy together. Check whether consistent-cue accuracy tracks clean accuracy and whether randomized-image accuracy approaches 10% chance.
- Compute paired differences in percentage points on identical draws. Average draws within each pretraining seed first. Show the three seed results, their mean and standard deviation, and within-seed variability.
- Plot accuracy against clean sample size for B. Report A separately alongside Table 1. When comparing A and B at 2,500 images, use matched final epochs if available and flag any differences in checkpoint selection.
