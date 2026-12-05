# ExploreVLA: Dense World Modeling and Exploration for End-to-End Autonomous Driving

🎉 **Accepted at ECCV 2026 — Code Release Coming Soon!**
ExploreVLA has been accepted at ECCV 2026. We are currently organizing and cleaning up the codebase, and the full implementation will be open-sourced here very soon. 
Please star ⭐ and stay tuned!

## 🚧 Release TODO

- [x] Data preprocessing and configs
- [x] Model architecture and inference
- [x] Pretrained checkpoints

## ✨ Key Idea

*We use the world model's prediction uncertainty as an intrinsic reward to guide exploration toward novel yet safe trajectories.*
![World Model as Exploration Signal](https://github.com/zihaosheng/ExploreVLA/raw/html/static/images/fig1-nobg.svg)


## 🧠 Method Overview

*Overview of the ExploreVLA framework. The model integrates world modeling, uncertainty estimation, and reinforcement learning for safe exploration.*
![ExploreVLA Architecture](https://github.com/zihaosheng/ExploreVLA/raw/html/static/images/fig2.svg)

## Model Checkpoints

| Dataset | Training Stage | Weights |
|---|---|---|
| NAVSIM | Stage 1 — SFT | [Download](https://huggingface.co/zihaosheng/ExploreVLA/tree/main/unwrapped_model) |

Additional checkpoints may be added as the release progresses.


## 🚀 Quick Start

`vla_e2e.py` serves a fine-tuned checkpoint for closed-loop inference in [HUGSIM](https://github.com/hyzhou404/HUGSIM), communicating with it over a pair of named pipes (observation in, trajectory out).

1. Set up a `showo` conda environment following [Show-o](https://github.com/showlab/show-o), the base model this repo builds on.
2. Install and set up HUGSIM following [its own instructions](https://github.com/hyzhou404/HUGSIM).
3. Download the pretrained checkpoint from [huggingface.co/zihaosheng/ExploreVLA](https://huggingface.co/zihaosheng/ExploreVLA) and set your checkpoint/model paths in [`configs/e2e_navsim.yaml`](configs/e2e_navsim.yaml).
4. Launch the planner, pointing `server_output` at the scene output directory HUGSIM expects (e.g. `<HUGSIM>/sample_data/out/<scene_id>`) — this is where `obs_pipe`/`plan_pipe` get created for the two processes to talk to each other:
```bash
bash vla_e2e.sh _ /path/to/server_output
```

## 📊 Results

*Quantitative comparison on NAVSIM benchmark.*
![NAVSIM Results](https://github.com/zihaosheng/ExploreVLA/raw/html/static/images/table1.png)


## 📄 Paper

* **ExploreVLA: Dense World Modeling and Exploration for End-to-End Autonomous Driving**
* arXiv: [https://arxiv.org/abs/2604.02714](https://arxiv.org/abs/2604.02714) 


## 📚 Citation

```bibtex
@inproceedings{sheng2026explorevla,
  title={ExploreVLA: Dense World Modeling and Exploration for End-to-End Autonomous Driving},
  author={Sheng, Zihao and Ye, Xin and Luo, Jingru and Chen, Sikai and Ren, Liu},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```
