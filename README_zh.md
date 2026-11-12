<div align="center">

# Actance 驱动的技能学习

*Actance* Perspective（Nature，链接待补）中技能学习实验（Fig. 3）的代码：两个机器人技能，*hinge-rotation*（铰链转动）和
*sliding*（滑动），只在仿真中程序化生成的物体上训练，不做任何微调，直接在 GemBench、LIBERO 和 CALVIN 上评测。

</div>

<table>
  <tr>
    <td align="center"><img src="media/hinge_door.gif" width="270"><br><sub>GemBench · 开门</sub></td>
    <td align="center"><img src="media/hinge_fridge.gif" width="270"><br><sub>GemBench · 开冰箱</sub></td>
    <td align="center"><img src="media/hinge_laptop.gif" width="270"><br><sub>GemBench · 打开笔记本盖</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="media/slide_libero.gif" width="270"><br><sub>LIBERO · 拉开上层抽屉</sub></td>
    <td align="center"><img src="media/slide_calvin_left.gif" width="270"><br><sub>CALVIN · 向左推滑门</sub></td>
    <td align="center"><img src="media/slide_calvin_right.gif" width="270"><br><sub>CALVIN · 向右推滑门</sub></td>
  </tr>
</table>

## 技能

每个技能是一个 MLP 策略，不看图像。它只通过物体的 *actance* 属性（把手位置、接近方向、运动轴、把手杆方向、关节位置和范围）
观察物体，另外输入机器人的关节状态、目标和自己的上一步动作。它以 20 Hz 输出工具中心点（TCP）的速度、手臂冗余自由度的运动
和夹爪指令，再由逆运动学转成 Franka Panda 的关节目标。

每个技能分三个阶段训练：一个从仿真器读取物体真实状态的脚本 teacher，用 DAgger 模仿它，再在 MuJoCo Warp 中用数万个并行
环境做 PPO。训练物体由固定随机种子生成，不需要下载任何训练数据。

```
hinge/    hinge-rotation 技能：训练（rev_rl, tools），GemBench 评测（gembench_eval, gembench_export）
slide/    sliding 技能：训练（slide_rl, tools/train_slide.sh），LIBERO 和 CALVIN 评测（tools/eval_slide.sh）
eval/     LIBERO 和 CALVIN 环境的依赖
tests/    评测和各训练阶段的等价性测试
```

## 安装

```bash
# 主环境（Python 3.12；训练需要 CUDA 13 驱动，评测在 CPU 上运行）
uv venv -p 3.12 .venv
uv pip install -p .venv -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match

# LIBERO 环境（只用于 LIBERO 评测）
uv venv -p 3.12 .venv-libero
uv pip install -p .venv-libero -r eval/libero/requirements.txt
LIBERO_CONFIG_PATH=$PWD/.libero .venv-libero/bin/python eval/libero/setup_libero.py
```

## Checkpoint

`checkpoints/hinge.pt`（hinge-rotation）和 `checkpoints/slide.pt`（sliding）是 Fig. 3 使用的 checkpoint，已包含在仓库中，
由下面的训练命令得到。

## 评测

所有评测都在 CPU 上运行。在 Intel x86 CPU 上，每个 episode 与论文逐位一致；在其他 CPU 上，接触仿真中的浮点差异可能使个别
episode 不同。

### Sliding：LIBERO 抽屉（Fig. 3b、3c）和 CALVIN 滑门

```bash
# 只需一次：转换 CALVIN 场景（约 30 s）
git clone --recurse-submodules https://github.com/mees/calvin.git <calvin>
uv pip install -p .venv -r eval/calvin/requirements.txt
cd slide
CALVIN_PATH=<calvin> ../.venv/bin/python sim/calvin/build_calvin_mjcf.py --scene D

bash tools/eval_slide.sh ../checkpoints/slide.pt out              # 全部三项评测
bash tools/eval_slide.sh ../checkpoints/slide.pt out libero       # 或其中一项：libero、sweep、calvin
```

| 评测 | 设置 |
|---|---|
| `libero`（Fig. 3b） | LIBERO-goal 任务 3 的上层抽屉，它的 10 个初始状态 |
| `sweep`（Fig. 3c） | 技能观察到的抽屉朝向在 16 个方向上偏转 5–45°，同样的 10 个初始状态（970 个 episode） |
| `calvin` | CALVIN 的滑门（场景 D），它的 10 个评测起点 |

脚本同时运行 `JOBS` 个进程（默认 8 个，每个最多占用 2 GB 内存），保存每个 episode（`episode.yaml`，含轨迹和接触力），
并为每项评测写一份汇总（`out/summary_*.txt`）。

### Hinge-rotation：GemBench（Fig. 3a）

GemBench 的物体来自 RLBench，其许可证不允许再分发，因此需要从 GemBench 测试集把它们导出为 MuJoCo 模型，只需一次（约
15 min）。这需要一个单独的、带 CoppeliaSim 的环境：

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
conda install -y -c conda-forge xorg-xserver-xvfb   # CoppeliaSim 的虚拟显示
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 scipy==1.14.1 einops==0.8.0 Pillow==10.4.0 tqdm==4.66.4
pip install --no-deps -e robot-3dlotus
(cd PyRep && pip install -r requirements.txt && pip install .)
(cd RLBench && pip install -r requirements.txt && pip install .)
mkdir -p gembench/test_dataset   # GemBench 测试集（2.3 GB）
wget -P gembench/test_dataset https://huggingface.co/datasets/rjgpinel/GEMBench/resolve/main/test_dataset/microsteps.tar.gz
tar -xzf gembench/test_dataset/microsteps.tar.gz -C gembench/test_dataset
cd ..

# 把铰链物体导出到 hinge/assets/gembench（约 10 min，在 gembench 环境中运行）
GEMBENCH_CODE=$PWD/third_party/robot-3dlotus COPPELIASIM_ROOT=$PWD/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 \
GEMBENCH_MICROSTEPS=$PWD/third_party/gembench/test_dataset/microsteps/seed300 \
    bash hinge/gembench_export/export_all.sh
```

然后在主环境中运行（约 10 s）：

```bash
cd hinge/gembench_eval
for t in close_microwave2 close_fridge2 close_laptop_lid2 open_door2 open_box2 open_microwave open_fridge \
         open_laptop_lid close_door close_box close_grill toilet_seat_up; do
  ../../.venv/bin/python ee_gembench_eval.py --checkpoint ../../checkpoints/hinge.pt --out-dir out/$t --press-rule \
      --tasks $t &
done; wait
```

每个任务把它的 episode 和成功率写到 `out/<task>`；加 `--video` 还会保存第一个成功的 episode。

## 训练

```bash
cd hinge
bash tools/make_pool.sh                 # 训练物体
bash tools/train_hinge_ee.sh hinge      # DAgger，然后 PPO

cd ../slide
bash tools/train_slide.sh slide         # 训练物体、DAgger，然后两阶段 PPO
```

| | hinge-rotation | sliding |
|---|---|---|
| PPO 环境数 | 32,768 | 32,768 |
| PPO 迭代次数 | 10,000 | 10,000 + 3,000 |

训练可以用单卡，也可以用多卡（`GPUS=0,1`），环境会平均分到各张卡上。显存不够时，可以减少环境数（`NUM_ENVS=16384`）。
这样每次迭代采集的数据变少，可能需要更多迭代（hinge-rotation 用 `TARGET`；sliding 的两个阶段用 `ITERATIONS` 和
`FINE_TUNE`），训练到收敛为止。

## 等价性测试

`tests/run_tests.sh` 检查当前 checkout 与参考 commit 的行为完全一致：上面的评测（episode 一致，并符合两个 checkpoint 的
预期数字）、每个训练阶段的短时运行、CALVIN 场景转换和 GemBench 物体导出。用法见脚本开头的注释。

## 引用

*（发表后补充 BibTeX。）*

## 致谢与许可证

评测基于 [GemBench](https://github.com/vlc-robot/robot-3dlotus) 和 RLBench、
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[CALVIN](https://github.com/mees/calvin)、
[robosuite](https://github.com/ARISE-Initiative/robosuite) 和
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)。

本仓库以 BSD 3-Clause 许可证发布。第三方资源保留各自的许可证：Franka Panda 网格来自 robosuite
（`slide/scene/ROBOSUITE_LICENSE`），柜子网格来自 LIBERO（`slide/scene/LIBERO_LICENSE`）。LIBERO 从 PyPI 安装，CALVIN
和 GemBench 场景由用户从官方发布版本在本地转换；本仓库不再分发它们中的任何一个。
