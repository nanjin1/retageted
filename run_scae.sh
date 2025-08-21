#!/bin/bash
#!/usr/bin/env bash
# … 你的其它设置 …

# 把项目根目录下的 humanoid_gym 加到 PYTHONPATH
export PYTHONPATH=$PWD/scae:$PYTHONPATH
python scae/scripts/fld/experiment.py --wandb_tag z_loss --dataset mix --beta_scae 1
