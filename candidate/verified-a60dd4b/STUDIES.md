# Candidate verification results

## Selection

Keep the released FPGA as a fallback. The candidate and host zoom improved performance on the held-out field photos. On the clean benchmarks, the decline in deer recall was substantial. Zoom needs the original image and does not apply to 32 x 32 inputs or streaming.

## Controller comparison at 125 MHz

All variants used the same candidate weights, part, clock and implementation flow. The two controls were built solely to measure differences. Only the four-level bitstream is included.

| Controller | LUTs | Registers | DSPs | BRAM tiles | Setup slack, ns | Hold slack, ns |
|---|---:|---:|---:|---:|---:|---:|
| Four-level | 11,028 | 11,076 | 73 | 39 | +0.556 | +0.018 |
| Auto | 11,054 | 11,026 | 73 | 39 | +0.324 | +0.025 |
| Fixed | 10,926 | 11,345 | 73 | 39 | +0.529 | +0.023 |

All three met pulse width with 3.020 ns slack and passed bitstream DRC. Four-level used 102 more LUTs and 269 fewer registers than fixed for this implementation. Placement and optimization affect these differences.

## Verification coverage

* All 66 Python tests passed. Headless Chrome verified 120 zoom decisions, 12 traffic scenarios and three viewport sizes in each of the archived and regenerated demos. One preview PNG differed between the two pages. All input crops, scores and traffic decisions matched.
* The frozen candidate parameters regenerated all three ROM images and the configuration header with matching hashes. The core and SPI twins were rebuilt in a separate directory. The original weights and official release artifacts were preserved.
* All 4,000 CIFAR and 3,200 STL examples matched RTL in adaptive, selective and mirrored accuracy modes before filtering. The Open Images check matched the model for both views and both policies on all 1,000 examples.
* All 44 traffic runs of 3,116 offered frames matched the event model with no disagreements. The sweep exercised all four exits at 405 arrival offsets. At 950/s, four-level dropped 0 and Auto dropped 669. On random arrivals averaging 500/s, four-level dropped 40 and capped dropped 26.
* All 931 selected field files passed the source hash checks. The 376 fit photos were used for overlap screening. We used the existing frozen weights for the builds. The 555 held-out photos reproduced the archived paired scores, choices, stress-test results and SPI vectors. The integer model and Pi zoom path through the pin-level simulator matched all decisions.
* Icarus passed the eight center and zoom inputs, all four paired governor cases, and 16 activity-test responses. The separately compiled SPI simulator verified sequential and streamed calls, two phase settings for the four-level controller, mode changes and interrupted transfers.

## Mirrored accuracy without host zoom

The original exclusion masks are identical for both models. Class recall is in percent. The last column counts cat-to-dog and dog-to-cat mistakes combined.

| Dataset and weights | Correct | Cat | Dog | Deer | Horse | Swaps |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR release | 3,280 / 3,662 | 83.32 | 90.19 | 91.25 | 93.86 | 189 |
| CIFAR candidate | 3,123 / 3,662 | 85.20 | 86.12 | 78.37 | 90.62 | 220 |
| STL release | 2,557 / 3,116 | 82.35 | 71.93 | 88.82 | 85.34 | 206 |
| STL candidate | 2,421 / 3,116 | 78.56 | 69.79 | 75.55 | 86.85 | 271 |

The supplementary correlation screen compared original and mirrored test views with the center and seeded random training crops at three crop widths, using 16 x 16 normalized color thumbnails. At the original 0.90 threshold it flagged one retained CIFAR photo, zero retained STL photos, four Open Images whole photos and two subject views. Similarity alone does not establish a duplicate. See tools/overlap.json.

## Post-route power study

XSim ran all four workloads in separate directories from the same functional netlist and routed checkpoint. All 16 responses matched the frozen input vectors for sequence, class, exit, core cycles and score margin. The simulation used no SDF delay annotation. Vivado 2025.2 estimated the following total on-chip power using each run's SAIF switching capture.

| Workload | Four answers, ms | Estimated watts | Estimated mJ per answer |
|---|---:|---:|---:|
| Four-level, streamed at 950 offers/s | 6.459 | 0.492 | 0.794 |
| Six layers once, serialized | 8.718 | 0.440 | 0.959 |
| Selective mirror, serialized | 12.065 | 0.474 | 1.430 |
| Always mirror, serialized | 13.181 | 0.482 | 1.588 |

Each capture includes configuration, writes, polling and drain after startup. Energy is total estimated on-chip watts times capture duration divided by four. Only four-level overlaps work with the next photo. The schedules differ, so these estimates do not isolate controller savings. The Pi, board losses and camera are excluded. The ordinary implementation report uses default activity and estimates 0.661 W.

All four power reports rate confidence High. SAIF matched 22,241 of 36,422 design nets (61%). Unmatched nets include multiplier and accumulator logic. Treat the values as workload estimates with partial switching coverage. Vivado warned that it ignored clock-net activity from SAIF. The reports confirm the intended 8 ns core and 50 ns input constraints.

The full archive includes the reports and logs in activity/, controller comparisons in comparison/, results in benchmarks/ and field/, and the host driver in host/. The original build kit in tools/ describes what was pending at the time of the source commit. The top-level reports document the completed build. Machine-specific helper scripts are included for traceability. Checkpoints, raw SAIFs and the analysis-only control bitstreams remain in the local staging directory.

Local user directory names in four auxiliary compile and test logs are replaced by <USERPROFILE>. The Vivado reports and bitstream retain their original bytes.
