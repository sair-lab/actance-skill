<div align="center">

# Actance-driven skill learning

Code of the skill-learning experiments (Fig. 3) of the *Actance* Perspective (Nature, link to be added): two robot
skills, *hinge-rotation* and *sliding*, trained only on procedurally generated objects in simulation and evaluated
without fine-tuning on GemBench, LIBERO and CALVIN.

</div>

<table>
  <tr>
    <td align="center"><img src="media/hinge_door.gif" width="270"><br><sub>GemBench · open the door</sub></td>
    <td align="center"><img src="media/hinge_fridge.gif" width="270"><br><sub>GemBench · open the fridge</sub></td>
    <td align="center"><img src="media/hinge_laptop.gif" width="270"><br><sub>GemBench · open the laptop lid</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="media/slide_libero.gif" width="270"><br><sub>LIBERO · open the top drawer</sub></td>
    <td align="center"><img src="media/slide_calvin_left.gif" width="270"><br><sub>CALVIN · slide the door left</sub></td>
    <td align="center"><img src="media/slide_calvin_right.gif" width="270"><br><sub>CALVIN · slide the door right</sub></td>
  </tr>
</table>

## The skills

Each skill is an MLP policy that never sees images. It observes the object only through its *actance* attributes
(handle position, approach direction, motion axis, handle bar direction, joint position and range), together with the
robot's joint state, the goal and its previous action. At 20 Hz it outputs a twist of the tool centre point, the
motion of the arm's redundant degree of freedom and a gripper command, which inverse kinematics turns into joint
targets of a Franka Panda.

Each skill is trained in three stages: a scripted teacher that reads the exact object state from the simulator,
DAgger to imitate it, and PPO in MuJoCo Warp with tens of thousands of parallel environments. The training objects
are generated from fixed seeds, so no training data has to be downloaded.

```
hinge/    hinge-rotation skill: training (rev_rl, tools), GemBench evaluation (gembench_eval, gembench_export)
slide/    sliding skill: training (slide_rl, tools/train_slide.sh), LIBERO and CALVIN evaluation (tools/eval_slide.sh)
eval/     requirements of the LIBERO and CALVIN environments
tests/    equivalence tests of the evaluations and training stages
```

## Installation

```bash
# main environment (Python 3.12; training needs a CUDA 13 driver, evaluation runs on the CPU)
uv venv -p 3.12 .venv
uv pip install -p .venv -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match

# LIBERO environment (LIBERO evaluations only)
uv venv -p 3.12 .venv-libero
uv pip install -p .venv-libero -r eval/libero/requirements.txt
LIBERO_CONFIG_PATH=$PWD/.libero .venv-libero/bin/python eval/libero/setup_libero.py
```

## Checkpoints

`checkpoints/hinge.pt` (hinge-rotation) and `checkpoints/slide.pt` (sliding) are the checkpoints of Fig. 3, included
in this repository and trained by the commands below.

## Evaluation

All evaluations run on the CPU. On Intel x86 CPUs the episodes are bit-identical to those of the paper; on other CPUs
single episodes can differ through floating-point differences in the contact simulation.

### Sliding: LIBERO drawer (Fig. 3b, 3c) and CALVIN door

```bash
# once: convert CALVIN's scene (about 30 s)
git clone --recurse-submodules https://github.com/mees/calvin.git <calvin>
uv pip install -p .venv -r eval/calvin/requirements.txt
cd slide
CALVIN_PATH=<calvin> ../.venv/bin/python sim/calvin/build_calvin_mjcf.py --scene D

bash tools/eval_slide.sh ../checkpoints/slide.pt out              # all three evaluations
bash tools/eval_slide.sh ../checkpoints/slide.pt out libero       # or one of: libero, sweep, calvin
```

| Evaluation | Setting |
|---|---|
| `libero` (Fig. 3b) | top drawer of LIBERO-goal task 3, its 10 initial states |
| `sweep` (Fig. 3c) | the observed drawer orientation tilted by 5–45° in 16 directions, from the same 10 states (970 episodes) |
| `calvin` | CALVIN's sliding door (scene D), its 10 evaluation starts |

The script runs `JOBS` processes at a time (default 8, each up to 2 GB of memory) and writes every episode
(`episode.yaml`, with trajectory and contact forces) and a summary per evaluation (`out/summary_*.txt`).

### Hinge-rotation: GemBench (Fig. 3a)

GemBench's objects come from RLBench, whose licence does not allow redistribution, so they are exported once from the
GemBench test set into MuJoCo models (about 15 min). This needs a separate environment with CoppeliaSim:

```bash
mkdir -p third_party && cd third_party
wget https://www.coppeliarobotics.com/files/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
tar -xf CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
export COPPELIASIM_ROOT=$PWD/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:$LD_LIBRARY_PATH QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
git clone https://github.com/vlc-robot/robot-3dlotus.git && git -C robot-3dlotus checkout 1b3f5cb
git clone https://github.com/cshizhe/PyRep.git && git -C PyRep checkout 7962b0e
git clone https://github.com/rjgpinel/RLBench.git && git -C RLBench checkout ebdc339
conda create -y -n gembench python=3.10 && conda activate gembench
conda install -y -c conda-forge xorg-xserver-xvfb   # virtual display for CoppeliaSim
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 scipy==1.14.1 einops==0.8.0 Pillow==10.4.0 tqdm==4.66.4
pip install --no-deps -e robot-3dlotus
(cd PyRep && pip install -r requirements.txt && pip install .)
(cd RLBench && pip install -r requirements.txt && pip install .)
mkdir -p gembench/test_dataset   # GemBench test set (2.3 GB)
wget -P gembench/test_dataset https://huggingface.co/datasets/rjgpinel/GEMBench/resolve/main/test_dataset/microsteps.tar.gz
tar -xzf gembench/test_dataset/microsteps.tar.gz -C gembench/test_dataset
cd ..

# export the hinged objects to hinge/assets/gembench (about 10 min, in the gembench environment)
GEMBENCH_CODE=$PWD/third_party/robot-3dlotus COPPELIASIM_ROOT=$PWD/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 \
GEMBENCH_MICROSTEPS=$PWD/third_party/gembench/test_dataset/microsteps/seed300 \
    bash hinge/gembench_export/export_all.sh
```

Then, in the main environment (about 10 s):

```bash
cd hinge/gembench_eval
for t in close_microwave2 close_fridge2 close_laptop_lid2 open_door2 open_box2 open_microwave open_fridge \
         open_laptop_lid close_door close_box close_grill toilet_seat_up; do
  ../../.venv/bin/python ee_gembench_eval.py --checkpoint ../../checkpoints/hinge.pt --out-dir out/$t --press-rule \
      --tasks $t &
done; wait
```

Each task writes its episodes and success rate to `out/<task>`; `--video` also saves the first successful episode.

## Training

```bash
cd hinge
bash tools/make_pool.sh                 # training objects
bash tools/train_hinge_ee.sh hinge      # DAgger, then PPO

cd ../slide
bash tools/train_slide.sh slide         # training objects, DAgger, then PPO in two stages
```

| | hinge-rotation | sliding |
|---|---|---|
| PPO environments | 32,768 | 12,288 |
| PPO iterations | 10,000 | 10,000 + 3,000 |

Training runs on one GPU or on several (`GPUS=0,1`); the environments are split over them. The sliding defaults fit
one 16 GB GPU and 32 GB of memory (the released checkpoint used 32,768 environments on two GPUs). For hinge-rotation
with less GPU memory, lower the number of environments (`NUM_ENVS=16384`) and train for more iterations (`TARGET`)
until convergence.

## Equivalence tests

`tests/run_tests.sh` checks that a checkout behaves exactly like a reference commit: the evaluations above (identical
episodes and the expected numbers of the two checkpoints), short runs of every training stage, the CALVIN scene
conversion and the GemBench object export. Usage is in its header.

## Citation

*(BibTeX to be added on publication.)*

## Acknowledgements and licence

The evaluations build on [GemBench](https://github.com/vlc-robot/robot-3dlotus) and RLBench,
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [CALVIN](https://github.com/mees/calvin),
[robosuite](https://github.com/ARISE-Initiative/robosuite) and
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

This repository is released under the BSD 3-Clause licence. Third-party assets keep their licences: the Franka Panda
meshes come from robosuite (`slide/scene/ROBOSUITE_LICENSE`) and the cabinet meshes from LIBERO
(`slide/scene/LIBERO_LICENSE`). LIBERO is installed from PyPI, and the CALVIN and GemBench scenes are converted locally
from their official releases; none of them is redistributed here.
