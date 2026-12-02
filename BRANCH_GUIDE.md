# Branch: `exp/phase2-3-heterogeneous-dynsink`

Dedicated **Phases 1 + 2 + 3** unified branch (**Heterogeneous Non-Planar Terrains + Dynamic $d_{\text{sink,dyn},i}$ + Duration Curriculum $S \in [0.25, 0.55]$ + Online Estimator**).

Running default `Mjlab-Contact-SlopeSoft-Unitree-Go2` on this branch runs the full upgraded curriculum with:
* Per-foot local surface height $z_{\text{surf}}(x_i,y_i)$ and local unit normal $\mathbf{n}(x_i,y_i)$
* Undulating Sinusoidal 20° waves, Split-Stiffness (Left Hard / Right Soft), and Step-Change Stiffness (H→S→H & S→H→S)
* Force-dependent dynamic sinkage forgiveness $d_{\text{sink,dyn},i} = \text{clip}(0.55(t_{c,i}-0.025)(F_{z,i}/55), 0, 0.052)$
* Curriculum-expanded command duration $S: [0.34, 0.36] \to [0.25, 0.55]\text{ s}$

## Quick GPU VPS Commands
```bash
export UV_NO_SYNC=1
uv run --no-sync contact-train Mjlab-Contact-SlopeSoft-Unitree-Go2 --resume-from <path/to/model_7800.pt> --agent.seed 42
uv run --no-sync contact-analyze-sinkage --task Mjlab-Contact-SlopeSoft-Unitree-Go2 --checkpoint best
uv run --no-sync contact-eval-hetero --task Mjlab-Contact-SlopeSoft-Unitree-Go2 --checkpoint best
uv run --no-sync contact-diagnose --task Mjlab-Contact-SlopeSoft-Unitree-Go2 --checkpoint best
```
