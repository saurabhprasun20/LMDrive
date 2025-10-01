import os


class GlobalConfig:
    """base architecture configurations"""

    # Controller
    turn_KP = 1.25
    turn_KI = 0.75
    turn_KD = 0.3
    turn_n = 40  # buffer size

    speed_KP = 5.0
    speed_KI = 0.5
    speed_KD = 1.0
    speed_n = 40  # buffer size

    max_throttle = 0.75  # upper limit on throttle signal value in dataset
    brake_speed = 0.1  # desired speed below which brake is triggered
    brake_ratio = 1.1  # ratio of speed to desired speed at which brake is triggered
    clip_delta = 0.35  # maximum change in speed input to logitudinal controller

    preception_model = "resnet50"          # keep as the repo expects; 'resnet50' is correct for R50
    preception_model_ckpt = ""

    # final LMDrive policy
    lmdrive_ckpt = "/home/prasun/Downloads/workspace/LMDrive/ckpts/LMDrive-llava-v1.5-7b-v1.0/llava-v1.5-checkpoint.pth"

    # base LLM (REQUIRED): download & point this to the base model dir
    # e.g., if you do:
    #   huggingface-cli download liuhaotian/llava-v1.5-7b --local-dir /home/prasun/Downloads/workspace/LMDrive/ckpts/llm_base
    # then set:
    llm_model = "/home/prasun/Downloads/workspace/LMDrive/ckpts/llm_base"
    
    agent_use_notice = False
    sample_rate = 2


    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
