# Branch: `exp/phase1-online-estimator`

Dedicated **Phase 1** comparison branch (**Online Terrain & Compliance Estimator** on `SlopeSoft`).

Running the default task `Mjlab-Contact-SlopeSoft-Unitree-Go2` on this branch automatically uses:
* `EstimatorRNNModel` (blind 87-dim GRU Actor + lightweight `256 -> 64 -> 5` MLP head predicting $\hat{\phi}_t = (\hat{n}_x, \hat{n}_y, \hat{n}_z, \hat{t}_c/0.08, \hat{d}_r)$ + zero-shock residual injection into action MLP)
* `EstimatorPPO` (`L_est = 0.75 * MSE(phi_hat, phi_true)` alongside PPO surrogate + value + entropy losses)
* Automatic zero-shock transfer from `model_7800.pt` or `model_28100.pt`

## Quick GPU VPS Commands
```bash
export UV_NO_SYNC=1
for SEED in 42 43 44; do
  uv run --no-sync contact-train Mjlab-Contact-SlopeSoft-Unitree-Go2 \
    --resume-from <path/to/model_7800.pt> --agent.seed $SEED
done
uv run --no-sync contact-eval-estimator --checkpoint best --task Mjlab-Contact-SlopeSoft-Unitree-Go2
```
