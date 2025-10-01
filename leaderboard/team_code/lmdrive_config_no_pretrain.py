# leaderboard/team_code/lmdrive_config_no_pretrain.py
import os, importlib.util

# load the original config that ships with the repo
_here = os.path.dirname(__file__)
_orig_path = os.path.join(_here, "lmdrive_config.py")
_spec = importlib.util.spec_from_file_location("orig_cfg", _orig_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

class GlobalConfig(_mod.GlobalConfig):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # 1) don't try to preload incompatible vision weights
        self.load_pretrained = True

        # 2) pick a backbone name that exists in your registry (see list you printed)
        #    e.g. 'resnet50', 'resnet50d', 'tv_resnet50', etc.
        self.preception_model = "memfuser_baseline_e1d3_return_feature"
        self.preception_model_ckpt = (
            "/home/prasun/Downloads/workspace/LMDrive/ckpts/LMDrive-vision-encoder-r50-v1.0/vision-encoder-r50.pth.tar"
        )

        # unchanged
        self.llm_model = "/home/prasun/Downloads/workspace/LMDrive/ckpts/llava-v1.5-7b"
        self.lmdrive_ckpt = "/home/prasun/Downloads/workspace/LMDrive/ckpts/LMDrive-llava-v1.5-7b-v1.0/llava-v1.5-checkpoint.pth"


# NOTE: do NOT define module-level `preception_model = ""` here.
# The agent reads attributes from the GlobalConfig *instance*.
